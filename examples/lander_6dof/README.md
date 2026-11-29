# 6-DoF powered descent (Chapters 5 and 6)

Six-degree-of-freedom lander with glide-slope, tilt, angular-rate, gimbal, and thrust limits and a minimum-time objective. `config.yaml` is the shipped case: `mission.yaml` adds the altitude-triggered speed and angular-rate limits of Chapter 5 to `mission/problem.yaml`, solved with AutoSCvx in the standard setting (dynamics buffered) from a straight-line guess on 15 nodes; `python main.py` or `main.ipynb` solves and plots it.

The chapter studies live in `studies/`, one folder per study with its configuration files and a `main.ipynb` that runs it from this folder:

| study (chapter section) | configurations | drivers | result |
|---|---|---|---|
| `5.4.1_standalone` | `config.yaml` (shipped case) | `run_standalone.py` (in the study folder) | dense AutoSCvx alone |
| `5.4.2_dense_vs_sparse` | `compare.yaml`, `sparse.yaml` | `run_compare.py` | dense, Sparse-AutoSCvx, and scalar variant compared |
| `5.4.3_dispersed` | `dispersed.yaml` | `run_dispersed.py` | the three methods from 21 guesses |
| `6.4.3_pdg` | `mission_nostc.yaml` (no altitude-triggered constraints), `pdg_compare.yaml` | `pdg_matrix.py`, `pdg_handoff.py`, `pdg_report.py` | standalone transcriptions and seeded flows from 21 guesses |

Each study folder holds its own driver scripts, run from this folder. `problem.yaml` defines the problem, `method.yaml` the method, and `mission/` holds the vehicle definition. Flows shipped with the package: `p_to_ms.py`, `p_to_ms_to_hp.py`, and `dt_to_ct.py`, with the stage configurations in `stages/`.
