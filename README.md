# energen — probing generalization with energy-based models

PHYS-240 course project.

Paper + experiments in one place. Workspace is designed so you edit the paper
side-by-side with the code, and results flow automatically into the paper.

## Idea

Human generalization is more robust and adaptable than current algorithms'. We
test whether **energy-based models (EBMs)** with small **architectural tweaks**
learn *concepts that are hard to perturb* — measured by stability under covariate
shift and bounded adversarial perturbation. Adversarial perturbation is used as a
**probe** of concept quality, not just an attack.

## Layout

```
energen/
├── paper/            # official NeurIPS 2026 LaTeX (main.tex + sections/)
│   ├── main.tex
│   ├── sections/     # one .tex per section — edit these
│   ├── references.bib
│   └── figures/
├── ebmgen/           # the library (currently just config + utils scaffolding)
├── configs/          # one YAML per experiment (fully describes a run)
├── scripts/          # run.py (setup entry), slurm_job.sh (L4 cluster)
├── experiments/      # run outputs: checkpoints, logs (gitignored)
└── results/          # tables/ + figures/ that feed the paper (gitignored)
```

> **Status:** scaffolding only. The experiment internals (data, model,
> sampling, training, eval) are intentionally not written yet — they'll be added
> once the technical roadmap is defined. `run.py` currently just sets up a run
> (config, seed, device, run dir).

## Setup (once)

```bash
# from the repo root (one dir up), install deps into the shared uv env
uv sync
```

## Run

Run everything from **inside `energen/`**:

```bash
# sets up a run on the auto-detected device (Apple Silicon MPS locally)
python scripts/run.py --config configs/base.yaml --name smoke
```

On the cluster (dozens of single-GPU L4 nodes), once experiments exist:

```bash
for c in configs/*.yaml; do sbatch scripts/slurm_job.sh "$c"; done
```

## Build the paper

```bash
cd paper
latexmk -pdf main.tex     # output in paper/build/main.pdf
```

Uses the **official NeurIPS 2026 style** (`paper/neurips_2026.sty`, bundled). The
track is set on the `\usepackage[preprint]{neurips_2026}` line in `main.tex`
(`preprint` = named author; drop the option for anonymized submission; `final` for
camera-ready). The NeurIPS checklist (`paper/checklist.tex`) is included but
commented out at the bottom of `main.tex`.

## Intended loop (once experiments are defined)

1. Add an experiment idea as a `configs/*.yaml` (+ code in `ebmgen/`).
2. `python scripts/run.py --config configs/<x>.yaml`.
3. Collect outputs from `experiments/` into `results/` and `paper/figures/`.
4. Write up findings in `paper/sections/05_results.tex`; `latexmk -pdf`.
