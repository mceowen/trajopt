# Quadrotor (Chapter 1)

Planar quadrotor with a no-fly zone, the first benchmark of the AutoSCvx chapter. `config.yaml` is the shipped case: Algorithm Variant 3b in the standard setting (dynamics buffered) from the waypoint guess on 20 nodes; `python main.py` or `main.ipynb` solves and plots it.

The chapter studies live in `studies/`, one folder per study with its configuration files and a `main.ipynb` that runs it from this folder; outputs go to `plots/<config name>/`:

| study (chapter section) | configurations | result |
|---|---|---|
| `1.4.3_variant1` | `sweep_std.yaml`, `sweep_term.yaml` | dual-step sweep and screen of Variant 1 |
| `1.4.4_standard` | `compare.yaml`, `compare_plot.yaml`, `dispersed.yaml`, `dispersed_tuned.yaml` | standard setting: nominal, dispersed, figures, tuned reruns |
| `1.4.5_terminal` | `compare_term.yaml`, `dispersed_term.yaml` | terminal-buffered setting: nominal, dispersed, figures |

`studies/common/` holds the method settings of each setting (`method_*.yaml`) and the variant definitions (`variants*.yaml`) that the study files inherit.

`scripts/` holds the drivers and figure scripts shared by several studies (`run_compare.py`, `run_dispersed.py`, `plot_nominal.py`, `plot_convergence.py`, `plot_weights.py`, `plot_dispersed.py`, and `make_tables.py <out.tex>`, which writes the chapter's result tables from the saved runs of this example and of `../unicycle`); scripts used by one study live in that study's folder. All are run from this folder, with a study configuration as argument where one is needed. `problem.yaml` defines the problem, `method.yaml` the method, and `mission/` holds the vehicle definition.
