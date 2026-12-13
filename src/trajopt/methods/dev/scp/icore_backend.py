"""Solve first-order multiple-shooting subproblems with ICORE.

StageModel builds the matrices for one phase. MultiphaseStageModel joins
the phases into one problem at their shared boundaries. ICoreBackend solves
the problem and returns the trajectory changes, slacks and multipliers to
TrajOpt for step acceptance and penalty updates.
"""
from itertools import zip_longest
from time import perf_counter

import cvxpy as cp
import numpy as np
from cvxpy.reductions import Chain, ConeMatrixStuffing, CvxAttr2Constr, Dcp2Cone
from cvxpy.reductions.solvers.conic_solvers.conic_solver import ConicSolver
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from trajopt.methods.common import convexify, discretize, penalties, trust_region
from trajopt.methods.common.utils.solverstate import TrialStep
from trajopt.methods.stable.scp import cost_types


class ICoreBackend:
    """Reuse ICORE's workspace across SCP iterations without reusing the previous solution."""

    def __init__(self, prepared, options):
        try:
            from icore import Solver
        except ImportError as error:
            raise ImportError("Add the sametuzun781/ICORE checkout with its compiled native "
                              "backend to PYTHONPATH to use ICORE.") from error
        self.factory = Solver
        if len(prepared.phases) == 1:
            self.model = StageModel(prepared.subproblem)
        else:
            self.model = MultiphaseStageModel(prepared)
        self.config = dict(options)
        self.options = dict(options)
        self.options.pop("solver")
        if self.options.pop("warm_start", False):
            _unsupported("warm starts")
        self.options.setdefault("backend", "cpp")
        if self.options["backend"] not in ("cpp", "c"):
            _unsupported("this ICORE implementation (use cpp or c)")
        self.solver = None

    def close(self):
        if self.solver is not None:
            self.solver.close()
            self.solver = None

    def solve(self):
        start = perf_counter()
        data = self.model.assemble(self.options.get("tolerance", 1e-8))
        packed = perf_counter()
        if self.solver is None:
            self.solver = self.factory(data, nonnegative=self.model.linear_rows,
                                       soc_sizes=self.model.soc_sizes, **self.options)
        else:
            self.solver.update(data)
        ready = perf_counter()
        result = self.solver.solve()
        retry = None
        if (result["status"] in (1, 2) and "riccati_mode" not in self.options
                and "max_iterations" not in self.options):
            # Retry the same matrices once. Keep the primary workspace for the next SCP step.
            retry = {k: result["info"][k] for k in ("status", "iterations", "primal_residual", "dual_residual", "gap")}
            retry_options = dict(self.options, riccati_mode=2)
            retry_options.setdefault("step_policy", "fixed")
            with self.factory(data, nonnegative=self.model.linear_rows, soc_sizes=self.model.soc_sizes,
                              **retry_options) as robust:
                result = robust.solve()
        solved = perf_counter()
        code = result["status"]
        status = {0: cp.OPTIMAL, 1: cp.USER_LIMIT, 2: "numerical_failure",
                  3: "invalid_model", 4: "allocation_failure"}.get(code, "unknown")
        deltas = {}
        error = None
        if code == 0 and not all(np.isfinite(result[key]).all() for key in ("x", "u", "y", "z", "residuals")):
            status = "numerical_failure"
            error = "ICORE returned nonfinite values"
        elif code == 0:
            deltas = self.model.unpack(result)
        elif code in (1, 2):
            error = f"ICORE {status} after {result['iterations']} iterations"
        if not deltas:
            self.model.clear_solution()
        timings = dict(backend_wall_s=perf_counter() - start, canonicalization_s=packed - start,
                       workspace_update_s=ready - packed, numerical_s=solved - ready)
        info = {key: result["info"][key] for key in ("iterations", "primal_residual", "dual_residual", "gap")}
        info.update(status=code, backend=self.options["backend"], kernel=result["kernel"],
                    scaled_inputs=self.model.scaled_inputs)
        if retry is not None:
            info.update(riccati_mode=2, step_policy=retry_options["step_policy"], first_failure=retry)
        return TrialStep(status, deltas, timings, error, diagnostics={"icore": info})


def _unsupported(detail):
    raise NotImplementedError(f"ICORE does not support {detail}. Select a CVXPY solver for this model.")


def _nodes(kind, count):
    if kind.startswith("initial_"):
        return slice(0, 1)
    if kind.startswith("final_"):
        return slice(count - 1, count)
    return slice(0, count)


class StageModel:
    """Map TrajOpt nodes to ICORE stages.

    ICORE requires a fixed initial state. We set it to zero and use the
    first input to choose the free variables at TrajOpt's initial node.
    This shifts node k to ICORE stage k + 1.

    Each shooting interval depends on the controls at both ends. The
    ICORE state stores the state and control changes at the left node.
    The stage input supplies the control change at the right node and
    any slack needed to relax the dynamics over that interval.
    """

    def __init__(self, block, links=()):
        self.block = block
        self.links = links
        self.N = block.index_map.N.all
        n = self.n = block.index_map.n
        self.t = n.state
        self.s = n.z + n.control
        self.width = n.z + n.nu
        self.bounds = []
        self.static = []
        self.minimax = {}
        self.rate_abs = {}
        self.cones = []
        self.buffers = {}
        self.fixed = {}
        self.terminal = []
        self.affine = []
        self.boxes = []
        self.rates = []
        self.dyn = None
        self.prev = None
        self._classify()
        self.soft = self.dyn.penalties.vb_var is not None
        linked = [i for link in links for i in link.target]
        if len(set(linked)) != len(linked) or set(linked).intersection(self.fixed):
            _unsupported(f"overlapping initial and continuity constraints on {block.name}")
        self.free0 = np.setdiff1d(np.arange(n.state), [*self.fixed, *linked])
        self.uniform = bool(block.hyperparams.discretize.get("equal_dt"))
        self.zoh = bool(block.hyperparams.flags.get("zoh_dilation"))
        self.duration = block.free_final_time and self.uniform and (self.soft or not self.zoh)
        self.nd = n.z - 1 if self.soft else 0
        self.dynamic_idx = np.delete(np.arange(n.z), self.t)
        self.nbuf = sum(c.shape[1] for c in self.buffers)
        self.nx = self.width + self.nbuf + int(self.duration)
        if any(c.type == "control_accel_limit" for c in self.rates):
            self.prev = np.arange(self.nx, self.nx + n.control)
            self.nx += n.control
        self.prev_time = None
        if self.prev is not None and block.free_final_time and not self.uniform:
            self.prev_time = self.memory(1)[0]
        initial_inputs = len(self.free0) + int(block.free_final_time) + int(self.duration)
        self.nu = n.control + self.nbuf + max(self.nd, initial_inputs)
        self.base_inputs = self.nu
        self.aux = []
        self.next_s = self.next_t = None
        if block.free_final_time:
            if not self.zoh and (not self.uniform or self.soft):
                self.next_s = self.edge_inputs(1)[0]
            if self.soft and not self.uniform:
                self.next_t = self.edge_inputs(1)[0]
        self.penalties = {}
        for link in links:
            c = link.constraint
            if c.penalties.vb_var is not None:
                nodes = slice(0, 1)
                link.slack = self.node_variables(nodes, len(link.target))
                self.penalties[c] = Buffer(self, c.penalties, nodes)
        for c in block.constraints.values():
            p = c.penalties
            if c in self.penalties or p.vb_var is None or (
                    p.vb_type == "standard" and p.norm == "l2" and p.get("w_param") is None):
                continue
            nodes = slice(0, self.N - 1) if c is self.dyn else _nodes(c.type, self.N)
            self.penalties[c] = Buffer(self, p, nodes, dynamics=c is self.dyn)
        self._prepare_terms()
        self.v = self.nu + self.nx
        # Row selectors in ICORE's [input, state] order.
        self.eye = np.eye(self.v)
        self.state = self.eye[self.nu:]
        self.U = self.state[n.z:self.s]
        self.input = self.eye[:n.control]
        self.extra = n.control + self.nbuf
        self.rows = []
        self.data = dict(A=np.zeros((self.N, self.nx, self.nx)),
                         B=np.zeros((self.N, self.nx, self.nu)),
                         b=np.zeros((self.N, self.nx)), x0=np.zeros(self.nx),
                         H=np.zeros((self.N + 1, self.v, self.v)),
                         c=np.zeros((self.N + 1, self.v)))
        # x_next = T @ [input, state] + b, with T = [B, A].
        self.T = np.zeros((self.N, self.nx, self.v))
        self._initialize()

    def memory(self, count):
        """Reserve state components carried from one stage to the next."""
        self.nx += count
        return np.arange(self.nx - count, self.nx)

    def edge_inputs(self, count):
        self.nu += count
        return np.arange(self.nu - count, self.nu)

    def node_variables(self, nodes, count):
        """Make a decision at each selected node, including the terminal node."""
        idx = self.memory(count)
        self.aux.append((nodes, idx, self.edge_inputs(count)))
        return idx

    def _classify(self):
        sp = self.block
        disc = sp.fcns.discretize
        if (sp.mesh.discretize != "ms" or sp.hyperparams.trust_region.get("second_order")
                or disc.dynamics_update_cvxpy_parameters is not discretize.dynamics_update_cvxpy_parameters_ms
                or disc.dynamics_create_cvxpy_constraints is not discretize.dynamics_create_cvxpy_constraints_ms):
            _unsupported("methods other than first-order multiple shooting")
        if sp.free_final_time and (disc.create_time_constraints is not discretize.create_time_constraints_ms
                or disc.final_time_interval_constraints is not discretize.final_time_interval_constraints_ms):
            _unsupported("custom time constraints")
        if sp.fcns.trust_region.penalty not in (trust_region.create_cost_trust_region_component,
                                                trust_region.create_cost_trust_region_scalar,
                                                trust_region.create_cost_trust_region_adaptive):
            _unsupported("this trust region")
        for c in sp.constraints.values():
            kind, spec, p = c.type, c.constraint, c.penalties
            if c.fcns.get("constraints") not in (None, penalties.constraints_sparse,
                                                  penalties.constraints_sparse_scalar):
                _unsupported(f"extra constraints on {c.name}")
            if p.vb_var is not None:
                if c.fcns.penalty not in (penalties.penalty_cost_std, penalties.penalty_cost_proxlin,
                                          penalties.penalty_cost_sparse):
                    _unsupported(f"the penalty on {c.name}")
                parts = p.parts.values() if p.get("parts") is not None else [p]
                for part in parts:
                    if (part.vb_type not in ("standard", "split", "sparse")
                            or part.norm not in ("l1", "l2")
                            or (part.get("w_param") is None and set(part.names) != {"W", "dual"})):
                        _unsupported(f"the penalty on {c.name}")
            if kind == "dynamics" and self.dyn is None:
                self.dyn = c
            elif any(c is link.constraint for link in self.links):
                continue
            elif kind in ("initial_time", "final_time", "ctcs_nonconvex_inequality"):
                continue
            elif kind in ("initial_state", "initial_control", "final_state", "final_control"):
                idx = np.atleast_1d(spec.idx) + (self.n.z if kind.endswith("control") else 0)
                if p.vb_var is not None:
                    self.affine.append((c, idx))
                elif kind.startswith("initial"):
                    for i, j in enumerate(idx):
                        if j in self.fixed:
                            _unsupported(f"overlapping initial values on {c.name}")
                        self.fixed[j] = (spec, i)
                else:
                    self.terminal.append((spec, idx))
            elif kind.endswith(("state_limits", "control_limits")):
                self.boxes.append(spec)
            elif kind in ("control_rate_limit", "control_accel_limit"):
                self.rates.append(c)
            elif kind.endswith(("nonconvex_inequality", "nonconvex_equality")):
                fn = "create_cvxpy_constraints_affine_" + kind.rsplit("_", 1)[1]
                if sp.fcns.convexify[fn] is not getattr(convexify, fn):
                    _unsupported(f"custom linearized constraints on {c.name}")
                if kind.endswith("inequality") and p.vb_var is not None:
                    first = self.width + sum(a.shape[1] for a in self.buffers)
                    self.buffers[c] = np.arange(first, first + c.shape[1])
                self.affine.append((c, None))
            elif kind.endswith("convex_inequality"):
                self.bounds.append(spec)
            else:
                _unsupported(f"constraint {c.name} ({kind})")
        if self.dyn is None:
            _unsupported("a model without dynamics")

    def _prepare_terms(self):
        sp = self.block
        grid = np.arange(self.N)
        for spec in self.bounds:
            self.static.append(StaticTerm(self, spec, grid[_nodes(spec.type, self.N)], bound=True))
        for item in sp.costs.values():
            cost = item.cost
            if cost.type in ("nonconvex_running", "nonconvex_terminal", "final_state", "final_control"):
                continue
            if cost.type == "min_time" and sp.fcns.cost.min_time in (
                    cost_types.min_time_final_node, cost_types.min_time_all_nodes):
                continue
            if cost.type in ("convex_running", "convex_terminal", "min_norm_terminal"):
                nodes = grid[-1:] if cost.type == "min_norm_terminal" else grid[np.atleast_1d(cost.nodes)]
                if len(nodes):
                    if len(np.unique(nodes)) != len(nodes) and cost.type == "convex_terminal":
                        _unsupported(f"duplicate terminal nodes in {cost.name}")
                    self.static.append(StaticTerm(self, cost, np.unique(nodes)))
                continue
            if cost.type == "nonconvex_minimax" and cost.w >= 0:
                self.minimax[item] = self.node_variables(slice(0, 1), item.ub_var.size)
                continue
            if (cost.type in ("regularization", "rate_regularization") and cost.norm_type in ("l1", "l2")
                    and cost.set in ("state", "control") and cost.w >= 0):
                if cost.norm_type == "l1":
                    if cost.type == "regularization":
                        self.static.append(StaticTerm(self, cost, grid))
                    else:
                        self.rate_abs[item] = self.edge_inputs(np.size(cost.idx))
                continue
            _unsupported(f"cost {cost.name} ({cost.type})")

    def _initialize(self):
        n, T = self.n, self.T
        T[:, n.z:self.s] = self.input
        for i in self.fixed:
            if i >= n.z:
                T[0, i] = 0
        for idx in self.buffers.values():
            T[:, idx] = self.eye[idx - self.width + n.control]
        j = self.extra
        T[0, self.free0] = self.eye[j:j + len(self.free0)]
        j += len(self.free0)
        if self.block.free_final_time:
            T[0, self.s, j] = 1
            if self.zoh:
                T[1:, self.s, self.nu + self.s] = 1
            elif self.next_s is not None:
                T[1:, self.s, self.next_s] = 1
            else:
                # With equal intervals and hard time dynamics, adjacent
                # dilations average to the total duration under linear interpolation.
                T[1:, self.s] = 2 * self.state[self.width + self.nbuf] - self.state[self.s]
            j += 1
        if self.duration:
            d = self.width + self.nbuf
            T[0, d, j] = 1
            T[1:, d, self.nu + d] = 1
        if self.prev is not None:
            T[1:, self.prev] = self.U
        if self.prev_time is not None:
            T[1:, self.prev_time] = self.state[self.t]
        unused = np.zeros((self.N, self.nu), dtype=bool)
        unused[1:, self.extra + self.nd:self.base_inputs] = True
        for nodes, idx, cols in self.aux:
            rows = np.arange(self.N)[nodes, None]
            T[rows, idx, cols] = 1.
            unused[:, cols] = True
            unused[rows, cols] = False
        for idx in self.minimax.values():
            T[1:, idx, self.nu + idx] = 1.
        for link in self.links:
            # The joint transition supplies the mapped state at this node.
            T[0, link.target] = 0.
            if link.slack is not None:
                T[0, link.target] = -T[0, link.slack] / link.target_scale[:, None]
        unused[0] = ~np.any(T[0, :, :self.nu], axis=0)
        self.idle = np.nonzero(unused)
        if self.terminal:
            self.term_idx = np.concatenate([idx for _, idx in self.terminal])
            self.data["F"] = np.eye(self.nx)[self.term_idx]
        else:
            self.data["F"] = np.empty((0, self.nx))
            self.data["f"] = np.empty(0)

    def _quadratic(self, stages, M, offset, weight, linear=0.):
        """Add 1/2 weight * r² + linear * r for r = M w + offset."""
        Mt = M.swapaxes(-1, -2)
        self.data["H"][stages] += Mt @ (weight[..., None] * M)
        self.data["c"][stages] += (Mt @ (weight * offset + linear)[..., None])[..., 0]

    def _dynamics(self):
        n, t, T = self.n, self.t, self.T
        sp, p, b = self.block, self.block.cp_params, self.data["b"]
        b.fill(0.)
        for idx, (spec, i) in self.fixed.items():
            b[0, idx] = spec.value[i] - self.ref[0, idx]
        aux = sp.index_map.indices.z.augmented
        b[0, aux] = -self.ref[0, aux]
        if self.terminal:
            self.data["f"] = np.concatenate([spec.value for spec, _ in self.terminal]) - self.ref[-1, self.term_idx]
        if sp.free_final_time and self.zoh:
            b[1:, self.s] = -np.diff(self.ref[:, self.s])
        elif sp.free_final_time and self.next_s is None:
            b[1:, self.s] = (2 * self.dt.sum() - self.ref[:-1, self.s] - self.ref[1:, self.s])
        transition = T[1:, :n.z]
        transition[:] = p.Bkp.value @ T[1:, n.z:self.width]
        transition[:, :, self.nu:self.nu + n.z] += p.Ak.value
        transition[:, :, self.nu + n.z:self.nu + self.width] += p.Bk.value
        b[1:, :n.z] = (p.z_m.value[1:] - self.ref[1:, :n.z]
                       + p.Bkp.value[:, :, -1] * b[1:, self.s, None])
        if self.soft:
            pen = self.dyn.penalties
            idx = self.dynamic_idx
            cols = self.extra + np.arange(self.nd)
            transition[:, idx, cols] = 1.
            # Eliminate the time buffer, keeping its exact penalty and readback.
            time_row = -transition[:, t].copy()
            time_offset = -b[1:, t].copy()
            transition[:, t] = 0.
            b[1:, t] = 0.
            if self.duration:
                transition[:, t] = self.state[t] + self.state[self.width + self.nbuf] / (self.N - 1)
                b[1:, t] = np.mean(self.dt) - self.dt
            elif self.next_t is not None:
                transition[:, t, self.next_t] = 1.
            time_row += transition[:, t]
            time_offset += b[1:, t]
            if self.dyn in self.penalties:
                M = np.zeros((self.N - 1, n.z, self.v))
                M[:, idx, cols] = 1.
                M[:, t] = time_row
                off = np.zeros(pen.shape)
                off[:, t] = time_offset
                self.penalties[self.dyn].assemble(self, M, off)
            else:
                self.data["H"][1:-1, cols, cols] = pen.W[:, idx]
                self.data["c"][1:-1, cols] = pen.dual[:, idx]
                self._quadratic(slice(1, -1), time_row[:, None], time_offset[:, None],
                                pen.W[:, t:t+1], pen.dual[:, t:t+1])
                self.time_buffer = time_row, time_offset
        elif sp.free_final_time and self.uniform:
            duration = self.s if self.zoh else self.width + self.nbuf
            expected = self.state[t] + self.state[duration] / (self.N - 1)
            offset = (self.ref[:-1, self.s] / (self.N - 1) if self.zoh else self.dt.mean()) - self.dt
            if (not np.allclose(transition[:, t], expected, atol=1e-12, rtol=0)
                    or not np.allclose(b[1:, t], offset, atol=1e-11, rtol=0)):
                _unsupported("inconsistent time dynamics")
        elif not sp.free_final_time:
            # Fixed time and dilation increments are zero on every node.
            if not np.allclose(b[1:, t], 0., atol=1e-11):
                _unsupported("inconsistent fixed time dynamics")
            transition[:, t] = 0.
            b[1:, t] = 0.
        stage, col = self.idle
        self.data["H"][stage, col, col] = 1.

    def _trust_weights(self):
        sp, n = self.block, self.n
        p = sp.cp_params
        weight = np.empty(self.width)
        if "tr_z" in p:
            weight[:n.z] = 0.5 * p.tr_z.value
            weight[n.z:] = 0.5 * p.tr_nu.value
            return weight
        weight[:n.state] = p.tr_x.value
        weight[self.t] = p.tr_t.value
        weight[n.z:self.s] = p.tr_u.value
        weight[self.s] = p.tr_s.value
        if n.ctcs:
            weight[sp.index_map.indices.z.ctcs] = p.tr_ctcs.value
        if n.running_cost:
            weight[sp.index_map.indices.z.running_cost] = p.tr_gamma.value
        return weight

    def _objective(self):
        sp, n = self.block, self.n
        p = sp.cp_params
        H, c = self.data["H"], self.data["c"]
        weight = self._trust_weights()
        cols = self.nu + np.arange(self.width)
        H[1:, cols, cols] += 2 * weight
        if p.dcostdx.value is not None:
            c[1:, cols[:n.z]] += p.dcostdx.value
            c[1:, cols[n.z:]] += p.dcostdu.value
        for item in sp.costs.values():
            cost = item.cost
            if cost.type == "nonconvex_running":
                idx = sp.index_map.indices.z.running_cost[cost.gamma_idx]
                c[-1, self.nu + idx] += cost.w
            elif cost.type in ("final_state", "final_control"):
                idx = np.asarray(cost.idx) + (n.z if cost.type == "final_control" else 0)
                c[-1, self.nu + idx] += cost.w
            elif cost.type == "min_time" and sp.free_final_time:
                nodes = slice(1, None) if sp.fcns.cost.min_time is cost_types.min_time_all_nodes else -1
                c[nodes, self.nu + self.t] += 1.
            elif cost.type in ("regularization", "rate_regularization"):
                idx = np.arange(n.z, self.width) if cost.set == "control" else np.arange(n.z)
                if cost.type == "regularization":
                    if cost.norm_type == "l1":
                        continue
                    H[1:, cols[idx], cols[idx]] += 2 * cost.w
                    c[1:, cols[idx]] += 2 * cost.w * self.ref[:, idx]
                else:
                    idx = np.atleast_1d(idx[cost.idx])
                    diff = self.T[1:, idx] - self.state[idx]
                    off = np.diff(self.ref[:, idx], axis=0) + self.data["b"][1:, idx]
                    if item in self.rate_abs:
                        bound = self.rate_abs[item]
                        self._le(slice(0, -1), diff - self.eye[bound], -off)
                        self._le(slice(0, -1), -diff - self.eye[bound], off)
                        c[1:-1, bound] += cost.w
                    else:
                        self._quadratic(slice(1, -1), diff, off, np.full_like(off, 2 * cost.w))
        for item, idx in self.minimax.items():
            # One shared upper bound per output, propagated to every selected node.
            nodes = np.asarray(item.nodes, dtype=int)
            jac = np.concatenate((item.dgdz_param.value, item.dgdnu_param.value), axis=2)
            self._le(nodes, jac @ self.state[:self.width] - self.state[idx], -item.g0_param.value)
            c[-1, self.nu + idx] += item.cost.w
        for term in self.static:
            term.assemble(self)

    def _le(self, nodes, matrix, rhs):
        """Store a block of inequalities. Pad inactive rows strictly inside the cone."""
        rhs = np.atleast_2d(rhs)
        rows = np.zeros((self.N + 1, rhs.shape[1], self.v))
        bounds = np.ones((self.N + 1, rhs.shape[1]))
        rows[1:][nodes] = matrix
        bounds[1:][nodes] = rhs
        self.rows.append((rows, bounds))
        start = self.linear_rows
        self.linear_rows += rhs.shape[1]
        return slice(start, self.linear_rows)

    def _affine_constraints(self):
        H, c = self.data["H"], self.data["c"]
        self.eliminated = {}
        for link in self.links:
            if link.slack is not None:
                plan = self.penalties[link.constraint]
                plan.assemble(self, self.state[link.slack], np.zeros(link.constraint.shape))
        for wrapper, idx in self.affine:
            nodes = _nodes(wrapper.type, self.N)
            stage = slice(1 + nodes.start, 1 + nodes.stop)
            pen = wrapper.penalties
            if idx is not None:
                M = self.state[idx]
                off = self.ref[nodes, idx] - wrapper.constraint.value
            else:
                M = np.zeros((*wrapper.shape, self.v))
                M[:, :, self.nu:self.nu + self.n.z] = wrapper.dgdz_param.value
                M[:, :, self.nu + self.n.z:self.nu + self.width] = wrapper.dgdnu_param.value
                off = wrapper.g0_param.value
            if wrapper.type.endswith("inequality"):
                if wrapper in self.buffers:
                    buf = self.buffers[wrapper]
                    M -= self.state[buf]
                    self._le(nodes, -self.state[buf], np.zeros(len(buf)))
                    col = self.nu + buf
                    if wrapper in self.penalties:
                        self.penalties[wrapper].assemble(self, self.state[buf], np.zeros(wrapper.shape))
                    else:
                        H[stage, col, col] += pen.W
                        c[stage, col] += pen.dual
                    if nodes.start or nodes.stop != self.N:
                        H[1:stage.start, col, col] = 1.
                        H[stage.stop:, col, col] = 1.
                self._le(nodes, M, -off)
            elif pen.vb_var is None:
                # The stage interface accepts inequalities. Enforce both sides exactly.
                self._le(nodes, M, -off)
                self._le(nodes, -M, off)
            elif wrapper in self.penalties:
                self.penalties[wrapper].assemble(self, M, off)
            else:
                self._quadratic(stage, M, off, pen.W, pen.dual)
                self.eliminated[wrapper] = stage, M, off

    def _bounds(self):
        sp, ref, t, s = self.block, self.ref, self.t, self.s
        for spec in self.boxes:
            nodes = _nodes(spec.type, self.N)
            start = self.n.z if spec.type.endswith("control_limits") else 0
            for sign, side in ((1, "upper"), (-1, "lower")):
                cols = getattr(spec, side + "_idx")
                if cols:
                    idx = start + np.asarray(cols)
                    self._le(nodes, sign * self.state[idx],
                             sign * (getattr(spec, side + "_value") - ref[nodes, idx]))
        if self.n.ctcs:
            idx = sp.index_map.indices.z.ctcs
            self._le(-1, self.state[idx], -ref[-1, idx])
        interval = self.T[1:, t] - self.state[t]
        dt = self.dt + self.data["b"][1:, t]
        edges = slice(0, -1)
        if sp.free_final_time:
            self._le(slice(None), -self.state[s], ref[:, s:s+1])
            self._le(edges, -self.state[t], ref[:-1, t:t+1])
            final = sp.find_constraint("final_time")
            if final is not None:
                for sign, limit, step in ((1, final.upper, final.dt_max), (-1, final.lower, final.dt_min)):
                    if limit is None:
                        continue
                    self._le(-1, sign * self.state[t], sign * (limit - ref[-1, t]))
                    self._le(edges, sign * interval[:, None], sign * (step - dt[:, None]))
        for wrapper in self.rates:
            spec = wrapper.constraint
            idx = self.n.z + np.asarray(spec.idx)
            limits = spec.value
            diff = self.T[1:, idx] - self.state[idx]
            off = np.diff(ref[:, idx], axis=0)
            time, base, nodes = interval, dt, edges
            if spec.type == "control_accel_limit":
                nodes = slice(1, -1)
                diff = diff[1:] - self.state[idx] + self.state[self.prev[spec.idx]]
                off = np.diff(off, axis=0)
                d = wrapper.dt_ref_param.value
                base = wrapper.dt_prod_param.value
                if self.prev_time is not None:
                    previous = self.state[t] - self.state[self.prev_time]
                    time = d[:-1, None] * interval[1:] + d[1:, None] * previous
                    base = base + d[:-1] * (dt[1:] - self.dt[1:])
                else:
                    if sp.free_final_time:
                        # Both updated intervals have the same duration.
                        base = base + d[:-1] * (dt[1:] - self.dt[1:]) + d[1:] * (dt[1:] - self.dt[:-1])
                    time = interval[1:] * (d[1:] + d[:-1])[:, None]
            for sign in (1, -1):
                self._le(nodes, sign * diff - time[:, None] * limits[:, None],
                         base[:, None] * limits - sign * off)

    def assemble(self, tolerance):
        p = self.block.cp_params
        self.ref = np.column_stack((p.z_ref.value, p.nu_ref.value))
        self.dt = np.diff(self.ref[:, self.t])
        self.data["H"].fill(0.)
        self.data["c"].fill(0.)
        self.rows.clear()
        self.cones.clear()
        self.linear_rows = 0
        self._dynamics()
        self._objective()
        self._affine_constraints()
        self._bounds()
        self.data["B"][:] = self.T[:, :, :self.nu]
        self.data["A"][:] = self.T[:, :, self.nu:]
        for nodes, matrix, rhs in self.cones:
            size = matrix.shape[1]
            G = np.zeros((self.N + 1, size, self.v))
            h = np.zeros((self.N + 1, size))
            h[:, 0] = 1.
            G[1:][nodes] = matrix
            h[1:][nodes] = rhs
            self.rows.append((G, h))
        if self.rows:
            self.data["G"], self.data["h"] = (np.concatenate(arrays, axis=1) for arrays in zip(*self.rows))
        else:
            self.data["G"] = np.empty((self.N + 1, 0, self.v))
            self.data["h"] = np.empty((self.N + 1, 0))
        self.soc_sizes = tuple(G.shape[1] for _, G, _ in self.cones)
        self.scale = self.scale_dynamics_inputs(tolerance)
        self.scaled_inputs = self.scale is not None
        return self.data

    def scale_dynamics_inputs(self, tolerance):
        """Change units for heavily penalized dynamics slacks, keeping the objective intact.

        The dual residual includes W * slack + dual. When rounding the
        linear term alone can consume 10% of the tolerance, solve for
        sqrt(W) times the slack. Only independent interval inputs change units.
        """
        if not self.nd:
            return None
        H = self.data["H"]
        cols = slice(self.extra, self.extra + self.nd)
        weight = H.diagonal(axis1=1, axis2=2)[1:-1, cols]
        linear = self.data["c"][1:-1, cols]
        large = (weight > 1.) & (np.abs(linear) * np.finfo(float).eps >= 0.1 * tolerance)
        if not np.any(large):
            return None
        scale = np.ones_like(weight)
        scale[large] = 1 / np.sqrt(weight[large])
        H[1:-1, cols, :] *= scale[:, :, None]
        H[1:-1, :, cols] *= scale[:, None, :]
        linear *= scale
        self.data["B"][1:, :, cols] *= scale[:, None, :]
        self.data["G"][1:-1, :, cols] *= scale[:, None, :]
        return scale

    def clear_solution(self):
        """Do not expose values from an earlier attempt after a failed solve."""
        for expr in [self.block.cp_cost, *self.block.cp_constraints]:
            for variable in expr.variables():
                variable.save_value(None)
        for equation in self.block.cp_dyn_constraints:
            equation.save_dual_value(None)

    def unpack(self, result):
        """Populate the same values used by the SCP acceptance and penalty updates."""
        sp = self.block
        if self.scale is not None:
            result["u"][1:, self.extra:self.extra + self.nd] *= self.scale
        x = result["x"][1:]
        dz, dnu = x[:, :self.n.z], x[:, self.n.z:self.width]
        w = np.column_stack((np.vstack((result["u"], np.zeros(self.nu))), result["x"]))
        for name, idx in (("dx", "state"), ("dt", "time"), ("dgamma", "running_cost"), ("dbeta", "ctcs")):
            var = sp.cp_vars[name]
            if isinstance(var, cp.Variable):
                var.save_value(dz[:, sp.index_map.indices.z[idx]])
        sp.cp_vars.du.save_value(dnu[:, :self.n.control])
        if sp.free_final_time:
            sp.cp_vars.ds.save_value(dnu[:, -1:])
        for item, idx in self.minimax.items():
            item.ub_var.save_value(x[-1, idx])
        for wrapper, idx in self.buffers.items():
            if wrapper not in self.penalties:
                wrapper.penalties.vb_var.save_value(x[_nodes(wrapper.type, self.N), idx])
        for wrapper, (stage, M, offset) in self.eliminated.items():
            wrapper.penalties.vb_var.save_value((M @ w[stage, :, None])[..., 0] + offset)
        # ICORE uses RHS - LHS for its transition multipliers.
        lam = -result["y"][1:, :self.n.z]
        for wrapper, plan in self.penalties.items():
            gradient = plan.unpack(w, result["z"])
            if wrapper is self.dyn:
                lam[:, self.t] = gradient[:, self.t]
        if self.soft and self.dyn not in self.penalties:
            p = self.dyn.penalties
            vb = np.empty(p.shape)
            vb[:, self.dynamic_idx] = result["u"][1:, self.extra:self.extra + self.nd]
            row, offset = self.time_buffer
            vb[:, self.t] = np.sum(row * w[1:-1], axis=1) + offset
            p.vb_var.save_value(vb)
            lam[:, self.t] = (p.W[:, self.t] * vb[:, self.t] + p.dual[:, self.t])
        for equation, dual in zip(sp.cp_dyn_constraints, lam):
            equation.save_dual_value(dual)
        return {sp.name: dict(dz=dz, dnu=dnu)}


class MultiphaseStageModel:
    """Join the phases into one horizon with a common state, input and cone layout.

    The first transition of each phase maps the previous endpoint into the
    new phase. The two boundary nodes retain their own controls, time
    dilations, costs and bounds.
    """

    def __init__(self, prepared):
        self.models = [StageModel(block, links) for block, links in _chains(prepared)]
        self.nu = max(m.nu for m in self.models)
        self.N = sum(m.N for m in self.models)
        self.nx = 0
        carried = 0
        for model in self.models:
            self.nx = max(self.nx, model.nx + carried)
            carried += len(model.data["F"])
        self.data = None

    def _allocate(self):
        N, nx, nu = self.N, self.nx, self.nu
        self.linear_rows = max(m.linear_rows for m in self.models)
        sizes = zip_longest(*(m.soc_sizes for m in self.models), fillvalue=0)
        self.soc_sizes = tuple(map(max, sizes))
        rows = self.linear_rows + sum(self.soc_sizes)
        v = nu + nx
        self.data = dict(A=np.zeros((N, nx, nx)), B=np.zeros((N, nx, nu)),
                         b=np.zeros((N, nx)), x0=np.zeros(nx),
                         H=np.zeros((N + 1, v, v)), c=np.zeros((N + 1, v)),
                         G=np.zeros((N + 1, rows, v)), h=np.zeros((N + 1, rows)))
        d = self.data
        # Inactive rows are strictly feasible. Short cones have zero vector padding.
        d["h"][:, :self.linear_rows] = 1.
        heads = np.cumsum([self.linear_rows, *self.soc_sizes])[:-1]
        d["h"][:, heads] = 1.
        self.row_blocks = []
        terminal = []
        start = carried = 0
        for i, model in enumerate(self.models):
            stop = start + model.N
            idx = np.arange(model.nu, nu)
            d["H"][start:stop, idx, idx] = 1.
            local = model.linear_rows
            blocks = [(slice(0, local), slice(0, local))]
            for size, head in zip(model.soc_sizes, heads):
                blocks.append((slice(local, local + size), slice(head, head + size)))
                local += size
            self.row_blocks.append(blocks)
            # ICORE enforces F x = f only at the end of the whole horizon.
            # Retain earlier endpoint values in the unused tail of later states.
            F = model.data["F"]
            if len(F):
                rows = np.zeros((len(F), nx))
                if i == len(self.models) - 1:
                    rows[:, :model.nx] = F
                else:
                    slots = nx - carried - 1 - np.arange(len(F))
                    d["A"][stop, slots, :model.nx] = F
                    d["A"][stop + 1:, slots, slots] = 1.
                    rows[np.arange(len(F)), slots] = 1.
                    carried += len(F)
                terminal.append(rows)
            start = stop
        d["F"] = np.vstack(terminal) if terminal else np.empty((0, nx))

    def assemble(self, tolerance):
        for model in self.models:
            model.assemble(tolerance)
        if self.data is None:
            self._allocate()
        self.scaled_inputs = any(m.scaled_inputs for m in self.models)
        d = self.data
        d["f"] = np.concatenate([m.data["f"] for m in self.models])
        start = 0
        for i, (model, blocks) in enumerate(zip(self.models, self.row_blocks)):
            a = model.data
            stop = start + model.N
            edges = slice(start, stop)
            nodes = slice(start + 1, stop + 1)
            u = slice(0, model.nu)
            x = slice(self.nu, self.nu + model.nx)
            local_x = slice(model.nu, None)
            d["A"][edges, :model.nx, :model.nx] = a["A"]
            d["B"][edges, :model.nx, u] = a["B"]
            d["b"][edges, :model.nx] = a["b"]
            for link in model.links:
                link.connect(d["A"][start], d["b"][start], self.models[i - 1], model)

            # Boundary nodes share a stage with the following initialization input.
            d["H"][edges, u, u] = a["H"][:-1, u, u]
            d["H"][edges, u, x] = a["H"][:-1, u, local_x]
            d["H"][edges, x, u] = a["H"][:-1, local_x, u]
            d["H"][nodes, x, x] = a["H"][1:, local_x, local_x]
            d["c"][edges, u] = a["c"][:-1, u]
            d["c"][nodes, x] = a["c"][1:, local_x]
            for local, joint in blocks:
                d["G"][nodes, joint, u] = a["G"][1:, local, u]
                d["G"][nodes, joint, x] = a["G"][1:, local, local_x]
                d["h"][nodes, joint] = a["h"][1:, local]
            start = stop
        return d

    def unpack(self, result):
        deltas = {}
        start = 0
        for model in self.models:
            stop = start + model.N
            # Only linear cone multipliers are used to recover penalty gradients.
            phase = dict(x=result["x"][start:stop + 1, :model.nx],
                         u=result["u"][start:stop, :model.nu],
                         y=result["y"][start:stop, :model.nx],
                         z=result["z"][start:stop + 1, :model.linear_rows])
            deltas.update(model.unpack(phase))
            start = stop
        return deltas

    def clear_solution(self):
        for model in self.models:
            model.clear_solution()


class PhaseLink:
    """Express a * source - b * target = slack in the target's coordinates."""

    def __init__(self, coupling):
        self.constraint = coupling.constraint
        source, target = coupling.source, coupling.target
        spec = self.constraint.constraint
        pieces = []
        for kind in spec.groups:
            si, ti, a, b = spec._coefficients(source, target, kind)
            if kind == "control":
                si = si + source.index_map.n.z
                ti = ti + target.index_map.n.z
            pieces.append((si, ti, a, b))
        self.source, self.target, a, self.target_scale = map(np.concatenate, zip(*pieces))
        self.ratio = a / self.target_scale
        self.slack = None

    def connect(self, A, b, previous, current):
        A[self.target, self.source] = self.ratio
        b[self.target] = self.ratio * previous.ref[-1, self.source] - current.ref[0, self.target]


def _chains(prepared):
    """Order the solver stages by connectivity without changing guess initialization."""
    incoming = {name: [] for name in prepared.phases}
    parent, child = {}, {}
    for coupling in prepared.couplings:
        src, dst = coupling.spec.source, coupling.spec.target
        if parent.setdefault(dst, src) != src or child.setdefault(src, dst) != dst:
            raise NotImplementedError("ICORE requires nonbranching phase chains")
        incoming[dst].append(PhaseLink(coupling))
    order = []
    for name in prepared.phases:
        if name in parent:
            continue
        while name is not None:
            order.append((prepared.phases[name], incoming[name]))
            name = child.get(name)
    if len(order) != len(prepared.phases):
        raise NotImplementedError("ICORE does not support cyclic phase connections")
    return order


class StaticTerm:
    """A convex cost or bound on absolute variables, shifted to each SCP reference."""

    def __init__(self, model, spec, nodes, *, bound=False):
        self.nodes = nodes
        n, width = model.n, model.width
        count = len(nodes) if bound else 1
        v = cp.Variable((width, count))
        objective = cp.sum(v)
        constraints = []
        if bound:
            expr = spec.fcn_znu(v.T[:, :n.z], v.T[:, n.z:], model.block.params)
            constraints.append(expr <= 0)
        elif spec.type == "min_norm_terminal":
            target = 0. if spec.value is None else spec.value
            objective += cp.norm(v[spec.idx, 0] - target)
        elif spec.type == "regularization":
            objective += spec.w * cp.norm1(v[n.z:, 0] if spec.set == "control" else v[:n.z, 0])
        else:
            objective += spec.w * spec.fcn_dim(v[:n.state, 0], v[n.z:model.s, 0], 0, model.block.params)
        problem = cp.Problem(cp.Minimize(objective), constraints)
        M, b, c, eq, sizes = _partition(problem, v, spec.name)
        nonneg = M.shape[1] - eq - sum(sizes)
        # Substitute the affine upper bound directly for a lone norm epigraph.
        if (bound and not eq and nonneg == 1 and len(sizes) == 1 and M.shape[2] == width + 1
                and np.all(M[:, 0, -1] > 0) and np.all(M[:, 1, -1] == -1)
                and not np.any(M[:, 2:, -1]) and not np.any(c)):
            scale = M[:, 0, -1]
            M[:, 1, :-1] += M[:, 0, :-1] / scale[:, None]
            b[:, 1] += b[:, 0] / scale
            M, b, c = M[:, 1:, :-1], b[:, 1:], c[:, :-1]
            nonneg = 0
        self.aux = model.node_variables(nodes, M.shape[2] - width)
        self.matrix, self.rhs, self.cost = M, b, c
        self.eq, self.linear, self.sizes = eq, eq + nonneg, sizes

    def assemble(self, model):
        nodes, width = self.nodes, model.width
        idx = np.r_[np.arange(width), self.aux]
        model.data["c"][1:][np.ix_(nodes, model.nu + idx)] += self.cost
        M = self.matrix @ model.state[idx]
        b = self.rhs - (self.matrix[:, :, :width] @ model.ref[nodes, :, None])[..., 0]
        if self.eq:
            model._le(nodes, -M[:, :self.eq], -b[:, :self.eq])
        if self.linear:
            model._le(nodes, M[:, :self.linear], b[:, :self.linear])
        start = self.linear
        for size in self.sizes:
            model.cones.append((nodes, M[:, start:start+size], b[:, start:start+size]))
            start += size


def _partition(problem, v, name):
    """Group rows and auxiliary variables by node, keeping each cone intact."""
    # Stop at the cone matrices. No CVXPY solver is selected or run.
    chain = Chain(reductions=[Dcp2Cone(), CvxAttr2Constr(reduce_bounds=True), ConeMatrixStuffing()])
    program, _ = chain.apply(problem)
    dims = program.cone_dims
    if dims.exp or dims.psd or dims.p3d or getattr(dims, "pnd", []):
        raise NotImplementedError(f"ICORE requires linear or second-order cones in {name}")
    program = ConicSolver.format_constraints(program, exp_cone_order=None)
    c_vector, _, matrix, b = program.apply_parameters()
    A = -matrix.tocsc()
    rows, cols = A.shape
    width, count = v.shape
    linear = dims.zero + dims.nonneg
    if linear + sum(dims.soc) != rows:
        raise NotImplementedError(f"ICORE requires linear or second-order cones in {name}")
    first = program.var_id_to_col[v.id]
    original = first + np.arange(v.size).reshape(count, width)
    # Connected rows share an auxiliary variable or a cone. A connected
    # component that touches two nodes cannot be treated as a local bound.
    r, c = A.nonzero()
    starts = np.cumsum([linear, *dims.soc[:-1]]) if dims.soc else []
    src = np.r_[r, np.arange(linear, rows)].astype(int)
    dst = np.r_[rows + c, np.repeat(starts, dims.soc)].astype(int)
    graph = coo_matrix((np.ones(len(src)), (src, dst)), shape=(rows + cols,) * 2)
    n_components, labels = connected_components(graph, directed=False)
    owner = np.zeros(n_components, dtype=int)
    owner[labels[rows + original]] = np.arange(count)[:, None]
    node = owner[labels]
    if np.any(node[rows + original] != np.arange(count)[:, None]):
        raise NotImplementedError(f"ICORE cannot separate cross-node terms in {name}")
    aux = node[rows:].copy()
    aux[original] = -1
    blocks = []
    layout = None
    for k in range(count):
        columns = np.r_[original[k], np.flatnonzero(aux == k)]
        indices = np.flatnonzero(node[:rows] == k)
        eq = np.count_nonzero(indices < dims.zero)
        sizes = tuple(size for start, size in zip(starts, dims.soc) if node[start] == k)
        if blocks and (len(columns), len(indices), eq, sizes) != layout:
            raise NotImplementedError(f"ICORE requires a common cone layout at each node of {name}")
        layout = len(columns), len(indices), eq, sizes
        cost = c_vector[columns].copy()
        cost[:width] -= 1.  # Remove the column marker in the temporary objective.
        blocks.append((A[indices][:, columns].toarray(), b[indices], cost))
    matrix, rhs, cost = map(np.stack, zip(*blocks))
    return matrix, rhs, cost, eq, sizes


class Buffer:
    """Keep the signed residual and represent its positive and negative parts.

    For a split buffer e = p - m, introduce r = p + m. The two inequalities
    r >= e and r >= -e enforce p, m >= 0. The sums used by sparse penalties
    are affine in e and r, including when the two weights differ.
    """

    def __init__(self, model, penalty, nodes, *, dynamics=False):
        self.nodes = nodes
        self.stage = slice(nodes.start + 1, nodes.stop + 1)
        self.dynamics = dynamics
        if penalty.get("parts") is None:
            parts = [(penalty, np.arange(penalty.shape[1]))]
        else:
            parts = [(p, penalty.part_indices[name]) for name, p in penalty.parts.items()]
            if not np.array_equal(np.sort(np.concatenate([idx for _, idx in parts])), np.arange(penalty.shape[1])):
                raise NotImplementedError("ICORE penalty parts must cover each column once")
        self.parts = []
        for p, idx in parts:
            if not len(idx):
                continue
            split = p.vb_type in ("split", "sparse")
            absolute = split or p.norm == "l1" or p.get("w_param") is not None
            aux = None
            if absolute:
                aux = model.edge_inputs(len(idx)) if dynamics else model.node_variables(nodes, len(idx))
            aggregate = p.get("v_penalties")
            total = None
            if aggregate is not None and aggregate.shape == (1,) and p.shape[0] > 1:
                total = model.memory(2)
            self.parts.append((p, idx, aux, total))

    def assemble(self, model, matrix, offset):
        self.bindings = []
        for p, idx, aux, total in self.parts:
            M = np.broadcast_to(matrix, (*offset.shape, model.v))[:, idx]
            b = offset[:, idx]
            if aux is None:
                model._quadratic(self.stage, M, b, p.W, p.dual)
                self.bindings.append((p, idx, M, b, None, None, None))
                continue
            R = model.eye[aux] if self.dynamics else model.state[aux]
            pos = model._le(self.nodes, M - R, -b)
            neg = model._le(self.nodes, -M - R, b)
            self.bindings.append((p, idx, M, b, R, pos, neg))
            if p.vb_type == "standard":
                weights = p.w_param.value if p.get("w_param") is not None else p.W
                model.data["c"][self.stage] += weights @ R
                if p.get("w_param") is None:
                    model.data["c"][self.stage] += (M.swapaxes(1, 2) @ p.dual[..., None])[..., 0]
                continue
            for i, (suffix, sign) in enumerate((("_p", 1.), ("_m", -1.))):
                part = (R + sign * M) * 0.5
                bias = sign * b * 0.5
                self._cost(model, self.stage, part, bias, p, suffix)
                v = p.get("v_penalties")
                if v is None:
                    continue
                row = part.sum(axis=1, keepdims=True)
                base = bias.sum(axis=1, keepdims=True)
                if total is None:
                    self._cost(model, self.stage, row, base, v, suffix)
                else:
                    # Carry the sum of earlier stages. The terminal state has no input.
                    j = total[i]
                    model.T[1:, j] = model.state[j]
                    stop = min(self.stage.stop, model.N)
                    active = slice(self.stage.start, stop)
                    count = stop - self.stage.start
                    model.T[active, j] += row[:count, 0]
                    model.data["b"][active, j] = base[:count, 0]
                    last = model.state[j][None, None, :]
                    off = np.zeros((1, 1))
                    if self.stage.stop > model.N:
                        last = last + row[-1:]
                        off = base[-1:]
                    self._cost(model, slice(-1, None), last, off, v, suffix)

    @staticmethod
    def _cost(model, stage, matrix, bias, p, suffix):
        w = p["W" + suffix].reshape(bias.shape)
        dual = p["dual" + suffix].reshape(bias.shape)
        if p.norm == "l1":
            dual = dual + w
            w = np.zeros_like(w)
        model._quadratic(stage, matrix, bias, w, dual)

    def unpack(self, w, z):
        """Restore each original variable and return the signed penalty gradient."""
        local = w[self.stage]
        gradient = np.zeros((len(local), sum(len(idx) for _, idx, _, _ in self.parts)))
        for p, idx, M, b, R, pos, neg in self.bindings:
            e = (M @ local[..., None])[..., 0] + b
            if R is None:
                p.vb_var.save_value(e)
                gradient[:, idx] = p.W * e + p.dual
                continue
            gradient[:, idx] = z[self.stage, pos] - z[self.stage, neg]
            if p.vb_type == "standard":
                p.vb_var.save_value(e)
                if p.get("w_param") is None:
                    gradient[:, idx] += p.dual
                continue
            r = local @ R.T
            for suffix, sign in (("_p", 1.), ("_m", -1.)):
                value = (r + sign * e) * 0.5
                p["vb" + suffix + "_var"].save_value(value)
                grad = self._gradient(p, suffix, value)
                v = p.get("v_penalties")
                if v is not None:
                    agg = value.sum(axis=1) if v.shape == (len(value),) else np.array([value.sum()])
                    v["vb" + suffix + "_var"].save_value(agg)
                    grad = grad + self._gradient(v, suffix, agg)[:, None]
                gradient[:, idx] += sign * 0.5 * grad
        return gradient

    @staticmethod
    def _gradient(p, suffix, value):
        return p["dual" + suffix] + p["W" + suffix] * (value if p.norm == "l2" else 1.)
