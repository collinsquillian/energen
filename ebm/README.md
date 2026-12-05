# ebm

The library behind the `energen` command: the models, their training and evaluation, the
baselines, and the figures and tables made from what the runs write. A run is one config
file (`configs/*.yaml`); its `family` picks the code below. How to run things is in the
[root README](../README.md).

| Path | What it holds |
|---|---|
| `cli.py` | the `energen` command: `data`, `train`, `eval`, `report`, `vlm`, `clip`, `status` |
| `config.py` | the `Config` dataclass, one section per family; `resumable` / `same_run` |
| `utils.py` | device, seeding, keyed generators, logger, `Pace` (time left in log lines), checkpoints |
| `fetch.py` | dataset download with the standard library only; also runs as a plain script |
| `existing.py` | which runs exist, are finished or differ from their config (for the launch scripts) |
| `status.py` | `energen status`: progress of the cluster jobs from their manifests and logs |
| `data/` | images, kinds of change, training pairs and probes of the linear model ([README](data/README.md)) |
| `model/` | the linear latent model: encoder, decoder, action, energy, losses, descent |
| `train.py`, `eval.py` | training loop and evaluation records of the linear model |
| `annealed/` | the annealed model: warp, energy network (`plain` or `resnet`), losses, descent, training, evaluation |
| `cnn.py` | the plain CNN baselines, on the views of either model (`family: cnn`) |
| `rot3d/` | objects under 3D rotation, and the VLM and CLIP runs on the same test |
| `results/` | the run folder (`runs.py`), figures (`plots.py`), LaTeX tables (`tables.py`) |

The `__init__.py` of each subpackage lists its modules in a line each.

## What is easy to get wrong

- `config`, `existing`, `fetch`, `status` and the top of `cli` load no torch: they run on a
  cluster login node that cannot load it. Commands import torch inside the function that needs
  it; tests check this (`tests/test_data.py`, `tests/test_existing.py`).
- A finished run is kept only while its saved config matches the config file
  (`config.resumable`, `config.same_run`). A new field must drop out of `resumable` at its
  default, or every run from before it counts as a different run and is moved aside.
- Training batches and test views are a function of (seed, step) or of fixed keys
  (`utils.generator`), drawn on the CPU: a resumed run needs no generator state, and MPS and
  CUDA see the same numbers. Adding or reordering a draw changes every later number.
- Training and evaluation only write records under `experiments/`; `results/` only reads them,
  so figures and tables are remade without a GPU.
