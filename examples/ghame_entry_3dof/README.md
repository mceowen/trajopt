# GHAME entry (Chapter 6)

Maximum-crossrange entry of the GHAME vehicle (3-DoF, bank angle and angle of attack) with heat-rate, dynamic-pressure, and load constraints. `config.yaml` is the shipped case on 50 nodes with multiple shooting (`mission.yaml`, `method.yaml`); `python main.py` or `main.ipynb` solves and plots it. The problem of the chapter, with all three path constraints, is `mission_all.yaml`; the stage configurations of the two-stage flows are in `stages/`.

The chapter studies live in `studies/`, one folder per study with its configuration files and a `main.ipynb` that runs it from this folder; outputs go to `plots/`:

| study (chapter section) | configurations | result |
|---|---|---|
| `6.4.2_ghame_entry` | `compare_all.yaml` (the transcriptions compared) | tuning screen, selected configurations, two-stage flows with converged seeds, tables and figures |
| `6.4.2_mesh_step` | (screen configuration) | mesh refinement, non-uniform hp knots, nodal margins |
| `6.4.2_dispersed` | (screen configuration) | 21 initial guesses, standalone and seeded |
| `6.4.2_budget` | (screen configuration) | seed-budget sweep |
| `6.4.2_straight_line` | `method_std.yaml`, `compare_std.yaml` (dynamics buffered), `method_term_sl.yaml`, `compare_term_sl.yaml` | straight-line guess with and without buffered dynamics |

`scripts/` holds the drivers shared by every study: `matrix.py` (screen; `--dispersed`, `--ms-nodes`, `--p-nodes`, `--hp-mesh`, `--hp-knots`, `--config`), `handoff.py` (`--seed-budget`, `--weights`, `--guess`, `--case`, `--finish-method`, `--seed-method`), `replay.py` (the acceptance test), and `variants.py`; the selection, rerun, and report scripts of each study live in that study's folder. All are run from this folder. `problem.yaml` defines the problem, `method.yaml` the method, and `mission/` holds the vehicle model and data.
