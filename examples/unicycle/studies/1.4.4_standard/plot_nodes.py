"""Discrete nodes versus nonlinear re-propagation at two dynamics tolerances, from a guess through the gap between the zones."""
import argparse, copy, os
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from trajopt.trajectory_analyzer import TrajectoryAnalyzer
from trajopt.analysis.experiments import ExperimentCase, ExperimentVariant, run_experiment

ap = argparse.ArgumentParser(); ap.add_argument("config", nargs="?", default="studies/1.4.4_standard/compare_plot.yaml")
ap.add_argument("--eps", nargs=2, type=float, default=[1e-3, 1e-5]); ap.add_argument("--waypoint", nargs=2, type=float, default=[6.0, 4.0])
ap.add_argument("--ylim", nargs=2, type=float, default=[-0.5, 1.5], help="clearance axis limits (m) for the first tolerance")
ap.add_argument("--ylim2", nargs=2, type=float, default=[-0.04, 0.12], help="clearance axis limits (m) for the second tolerance")
ap.add_argument("--out", default="plots/compare_plot/nodes_vs_propagation.pdf"); ap.add_argument("--twin", nargs=2, type=float, default=[2.0, 8.0], help="time window (s) of the clearance panels")
args = ap.parse_args()
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
traj = TrajectoryAnalyzer(args.config); base = copy.deepcopy(traj.config)
base.method.hyperparams.initial_guess.default.waypoint = [args.waypoint[0], args.waypoint[1], 1.4142, 0.7853981633974483, 0.0]
cases = []
for i, e in enumerate(args.eps):
    c = copy.deepcopy(base); c.trajectory.constraints.dynamics.eps.default = e
    cases.append(ExperimentCase(f"eps{i}", c, nominal=(i == 0)))
variants = [ExperimentVariant(v, base.analysis.methods[v]) for v in ("Variant 3a", "Variant 3b")]
exp = run_experiment(cases, variants, evaluate=True, analysis_config=base.analysis)
colors = {"Variant 3a": "C2", "Variant 3b": "C3"}
obstacles = [tuple(o) for o in base.trajectory.params.obstacles]

def node_gap(xo, xn):
    a, b = xn[:-1, :2], xn[1:, :2]; ab = b - a
    t = np.clip(np.einsum("ikj,kj->ik", xo[:, None, :2] - a[None], ab) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    return np.linalg.norm(xo[:, None, :2] - (a[None] + t[..., None] * ab[None]), axis=2).min(axis=1).max()
def clearance_along(x):
    return np.min(np.stack([np.hypot(x[:, 0] - cx, x[:, 1] - cy) - r for cx, cy, r in obstacles]), axis=0)
def clearance(x):
    return float(clearance_along(x).min())
def eps_label(e):
    return rf"$\varepsilon_{{h,{{\rm dyn}}}}=10^{{{int(round(np.log10(e)))}}}$"

fig, axes = plt.subplots(len(args.eps), 2, figsize=(6.5, 2.9 * len(args.eps)), gridspec_kw=dict(width_ratios=[1.0, 1.25]))
th = np.linspace(0, 2 * np.pi, 400)
for row in axes:
    for cx, cy, r in obstacles:
        row[0].plot(cx + r * np.cos(th), cy + r * np.sin(th), "k--", lw=1.2)
    row[1].axhline(0.0, color="k", ls="--", lw=1.2)
for run in exp.runs:
    if run.evaluation is None or not run.evaluation.phases or not run.solve_result.converged: continue
    i = int(run.case[3:]); row = axes[i]; c = colors[run.variant]
    fin = next(iter(run.evaluation.phases.values())).final
    xo, xn = np.asarray(fin.x_opt), np.asarray(fin.x_nl); to, tn = np.asarray(fin.t_opt).reshape(-1), np.asarray(fin.t_nl).reshape(-1)
    print(f"{run.variant} eps={args.eps[i]:g}: {run.solve_result.iterations} iterations, node gap {node_gap(xo, xn):.4f} m, "
          f"clearance at nodes {clearance(xo):+.4f} m, along propagation {clearance(xn):+.4f} m")
    row[0].plot(xn[:, 0], xn[:, 1], "-", color=c, lw=1.5, label=run.variant)
    row[0].plot(xo[:, 0], xo[:, 1], "o", color=c, ms=5, mfc="white", mew=1.5)
    row[1].plot(tn, clearance_along(xn), "-", color=c, lw=1.5)
    row[1].plot(to, clearance_along(xo), "o", color=c, ms=5, mfc="white", mew=1.5)
ylims = [args.ylim, args.ylim2]
for i, row in enumerate(axes):
    row[0].set_xlim(-1, 11); row[0].set_ylim(-1, 11)
    row[0].set_aspect("equal"); row[0].set_xlabel("x (m)"); row[0].set_ylabel("y (m)"); row[0].grid(alpha=0.3)
    row[1].set_ylim(*(ylims[i] if i < len(ylims) else ylims[-1])); row[1].set_xlim(*args.twin); row[1].set_xlabel("time (s)"); row[1].set_ylabel("clearance to the nearest zone (m)"); row[1].grid(alpha=0.3)
    row[1].ticklabel_format(axis="y", style="plain", useOffset=False)
    row[0].text(0.97, 0.97, eps_label(args.eps[i]), transform=row[0].transAxes, ha="right", va="top", fontsize=9)
    row[1].text(0.97, 0.04, eps_label(args.eps[i]), transform=row[1].transAxes, ha="right", va="bottom", fontsize=9)
    row[0].plot([], [], "o", color="k", ms=5, mfc="white", mew=1.5, label="nodes"); row[0].plot([], [], "-", color="k", lw=1.5, label="re-propagation")
    row[0].legend(frameon=False, loc="upper left")
fig.tight_layout(); os.makedirs(os.path.dirname(args.out), exist_ok=True); fig.savefig(args.out, bbox_inches="tight"); print("wrote", args.out)
