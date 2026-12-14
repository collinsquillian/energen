# energen

Code, experiments and paper of the PHYS-240 / Neuro 240 final project
**"Training for and Probing Generalizing Invariances in Energy-Based Models"** (Jonas Witt, Harvard University,
December 2026).

- **Paper:** [`writing/report/main.pdf`](writing/report/main.pdf)
- **Slides of the final presentation (7 December 2026):** [`writing/report/slides/slides.pdf`](writing/report/slides/slides.pdf)
- **Demo video (100 seconds):** [`writing/report/demo/demo_video.mp4`](writing/report/demo/demo_video.mp4): digits turned
  back by the descent, the same for objects in 3D, and the loop a spinning object's embedding traces

## What it is

A classifier is usually made invariant to a transformation by training on transformed views. Here the
transformation is an explicit variable of an energy function instead: the model undoes it by descending the
energy at test time and only then reads the class. Models are trained on a limited range of poses and tested
inside and beyond that range, against plain CNNs given the same views. The paper has three models:

| Model | Transformation | Code | Configs |
|---|---|---|---|
| Linear latent model (Section 3.1) | rotation of an image | `ebm/model/`, `ebm/train.py` | `linear_*` |
| Annealed model (Section 3.2) | rotation, zoom and shift of an image | `ebm/annealed/` | `annealed_*` |
| Volumetric model (Section 3.3) | rotation, zoom and shift of an object in 3D | `ebm/rot3d/sim3.py` | `sim3d_vol_*` |

with CNN baselines for each (`ebm/cnn.py`, `cnn_*`, `sim3d_cnn_*`), CLIP and a vision-language model on the 3D
test (`clip_*`, `vlm_*`), on MNIST, FashionMNIST, KMNIST, CIFAR-10, STL-10 and ModelNet10.
[`configs/README.md`](configs/README.md) maps every name used in the paper to its run.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/). Inside the repository:

```bash
uv sync             # builds .venv from uv.lock (the same versions on a Mac and on the cluster)
uv run pytest       # 345 tests on synthetic images, no download, about two minutes
```

Everything is run from the repository root. The device is chosen automatically (Apple MPS, CUDA, or CPU).

## Quick start (five minutes on a laptop)

A short training of the first two models, to see the whole path from a config to a result:

```bash
uv run energen data  --config configs/linear_supervised.yaml                        # MNIST, 63 MB, once
uv run energen train --config configs/linear_supervised.yaml --epochs 1 --name linear_check
uv run energen eval  --run linear_check
uv run energen train --config configs/annealed_supervised.yaml --steps 200 --images 50 --name annealed_check
uv run energen eval  --run annealed_check --images 50
uv run energen report --runs linear_check annealed_check                            # tables and figures in results/
```

One YAML file in `configs/` describes a run completely; `--name` keeps a short check apart from the full run. A
run lives in `experiments/<group>/<name>/seed<k>/`, and running the same `train` command again resumes it.

## Reproducing the paper

There are three levels, from a minute to two days. Each reproduces the same numbers.

**1. Numbers, tables and figures from the checked-in records (about a minute, no GPU, no download).**
The repository holds the evaluation records of every run the paper reports and the measurements made on their
weights (`analysis/inputs/`, 9 MB). From these alone:

```bash
bash analysis/rebuild.sh        # every number macro, table and data figure of the paper, then the PDF
```

It writes `writing/report/figures/` and `writing/report/tables/`, checks that no number in the results is typed
by hand, and builds `writing/report/build/main.pdf` (needs `latexmk` and `pdflatex`). `git status` afterwards
shows whether anything changed: on the Mac they were made on, the outputs are reproduced byte for byte (elsewhere
the numbers and tables should be, while a PNG also depends on the installed fonts).

**2. The measurements again, from the trained weights (about 20 minutes on an Apple-silicon laptop).**
Needs the trained runs under `experiments/cluster/` (11 GB with checkpoints) and the datasets under `data/`
(`uv run energen data --config <config>` downloads the one a config names; the script says which is missing). These are not in the repository;
level 3 makes them.

```bash
bash analysis/rebuild.sh --full # descents, energy landscapes, pose statistics; then as level 1
```

**3. Every run from scratch, on a Slurm cluster (roughly two days with many GPUs).**

```bash
PLAN=1 bash scripts/launch_all.sh     # prints what would be submitted: 228 trainings (76 configs, seeds 0 1 2)
bash scripts/launch_all.sh            # downloads, a smoke check, the job arrays, a report job
bash scripts/status.sh                # progress and time left
```

[`scripts/README.md`](scripts/README.md) is the full guide: what the scripts assume (partition, one GPU per
job), the time each training takes (17 minutes for the linear model on MNIST, 40 hours for the long 3D run),
how to copy the runs back, and the run lists beyond the paper. The configs train exactly the runs the paper
reports: every saved run matches its config file.

[`analysis/README.md`](analysis/README.md) says which script makes which figure and table.

## Layout

```
ebm/          the library and the `energen` command (cli.py); every field of a run is in config.py
              linear model: data/, model/, train.py, eval.py · annealed model: annealed/ · CNN baselines: cnn.py
              objects in 3D, CLIP and the vision-language model: rot3d/ · overview tables and figures: results/
configs/      one YAML file per run; `family:` picks the model
scripts/      Slurm launchers, job scripts and run lists
analysis/     from the runs to the paper: measurements, figures, tables, numbers; inputs/ holds the records
tests/        pytest, synthetic images only
writing/      the final report (report/), its slides (report/slides/), the demo video (report/demo/), and the earlier deliverables
              (intention statement, mid-term and interim report), each as handed in
experiments/  run outputs: configs, logs, records, checkpoints (not tracked)
results/      output of `energen report` (not tracked)
data/         downloaded datasets (not tracked)
```

The folders have READMEs of their own:
[`ebm/`](ebm/README.md) (run folders, evaluation options),
[`ebm/data/`](ebm/data/README.md) (how views are drawn),
[`ebm/rot3d/`](ebm/rot3d/README.md) (the 3D models, CLIP and the vision-language model),
[`configs/`](configs/README.md), [`scripts/`](scripts/README.md), [`analysis/`](analysis/README.md),
[`writing/`](writing/README.md).

## Adding an experiment

1. Add the fields to `ebm/config.py` and the code to `ebm/`; no hyperparameter is set in code.
2. Add `configs/<name>.yaml` and train it: `uv run energen train --config configs/<name>.yaml`.
3. `uv run energen eval --run <name>`, then `uv run energen report --runs <name> ...` for an overview in `results/`.
4. For the paper: name the run in `analysis/collect.py`, copy its records with `bash analysis/rebuild.sh collect`,
   add it to the figure or table in `analysis/build/`, and rebuild (`analysis/README.md`).
