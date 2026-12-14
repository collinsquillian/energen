# ebm

The library behind the `energen` command: the models, their training and evaluation, the
baselines, and the figures and tables made from what the runs write. A run is one config
file (`configs/*.yaml`); its `family` picks the code below. Setup and the quick start are in the
[root README](../README.md); launching on the cluster is in [scripts/README.md](../scripts/README.md).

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

## Runs and their folders

`energen train --config <file>` trains one seed (`--seed`, default 0) and resumes it if the run exists.
`--name` keeps a short check apart from the full run; `--epochs` (linear), `--steps` (annealed, rot3d)
and `--images` (validation images or objects) shorten it; `--set field=value` changes any field by its
dotted name (`--set loss.land=100`), and the run keeps the value in its `config.yaml`.

A run lives in `experiments/<group>/<name>/seed<k>/`, its group named in its config: the dataset
(`mnist`, `fashion`, `kmnist`, `cifar`, `stl10`) and the kind (`models`, `baselines`, `reach`, `beyond`),
e.g. `experiments/mnist/models/annealed_supervised/seed0/`; the 3D runs are under `rot3d/` (`models`,
`baselines`, `long`, `vol3d`, `sim3d`). `energen eval --run` and `energen report --runs` find a run by
its name (`results.find_runs`, which skips `experiments/superseded/`).

| File | Written by |
|---|---|
| `config.yaml`, `train.log`, `metrics.jsonl` | every training: the resolved config, the log, one line per logged step |
| `checkpoints/last.pt` | every training, to resume from |
| `eval_val.csv` | linear model and its CNN: one block of records per validation; annealed model, its CNNs and rot3d: the records of the final model |
| `best.json`, `checkpoints/best.pt` | linear model and its CNN only: the checkpoint of highest validation accuracy at in-range angles (`train.select_on`; `last` selects nothing) |
| `eval_<split>[_<suffix>].csv` | `energen eval` |
| `result.json`, `poses.html`, `answers.jsonl` | rot3d, vlm and clip runs ([rot3d/README](rot3d/README.md)) |

## Evaluation

`energen eval --run <name>` scores every seed of a run on the test split (`--split val` or `train`
otherwise), on `eval_images` images per probe or condition (`--images N`, or `--full` for all). The
linear model and its CNN use `best.pt` (`--checkpoint last` for the final weights); the annealed model
and its CNNs always use `last.pt`, since nothing is selected. Rot3d runs have no `eval`: they are tested
at the end of training.

- `--starts N --pick last|sum` (annealed): N descents per view from un-turns spread evenly round the
  circle; the end kept is the one of lowest energy on the narrowest level (`last`) or summed over all
  levels (`sum`). Records go to `eval_<split>_starts<N><pick>.csv`, beside the one-start records.
- `--references prototypes|exemplars` (linear): compare views with the trained class prototypes or with
  `model.readout.exemplars` labelled upright training images embedded after training (the only labels the
  less supervised model sees). Records go to `eval_<split>_<references>.csv`.

`energen report --runs <names>` reads only these records (on the test split if every run has one, else
validation; `--split` to choose) and writes into `results/` (`--results` for another folder):
`figures/accuracy_<split>.pdf` and `tables/accuracy_<split>.tex` for linear runs, with
`figures/{steps,error,tracking}_<split>.pdf` and `training_<run>.pdf` for runs of the model (not its
CNN; `tracking` only where the upright view was evaluated); `figures/annealed_<split>.pdf` and
`tables/annealed_<split>.tex` for annealed runs; `tables/rot3d_val.{tex,txt}` for rot3d, vlm and clip
runs. A CNN baseline goes with the model whose views it was trained on, and the records of
`--starts` and `--references` become further rows. The figures and tables of the report are not these:
they are made by `analysis/` (`bash analysis/rebuild.sh`).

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
- Training and evaluation only write records under `experiments/`; `ebm/results/` only reads them,
  so figures and tables are remade without a GPU.
