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
├── docs/             # all written deliverables (see docs/README.md)
│   ├── shared/       # references.bib — one bib for every document
│   ├── report/       # official NeurIPS 2026 LaTeX (main.tex + sections/)
│   └── intention/    # project intention statement
├── ebm/              # the library (currently just config + utils scaffolding)
├── configs/          # one YAML per experiment (fully describes a run)
├── pyproject.toml    # uv workspace member: dependencies + the `energen` command
├── scripts/          # slurm_job.sh (L4 cluster)
├── experiments/      # run outputs: checkpoints, logs (gitignored)
└── results/          # tables/ + figures/ that feed the report (gitignored)
```

> **Status:** scaffolding only. The experiment internals (data, model,
> sampling, training, eval) are intentionally not written yet — they'll be added
> once the technical roadmap is defined. `energen run` currently just sets up a run
> (config, seed, device, run dir).

## Setup (once)

```bash
# from the repo root (one dir up), install deps into the shared uv env
uv sync
```

## Run

Run everything from **inside `energen/`**:

```bash
# download the dataset a config names (once; on the cluster, from the login node)
uv run energen data --config configs/rung1_mnist.yaml
# sets up a run on the auto-detected device (Apple Silicon MPS locally)
uv run energen run --config configs/base.yaml --name smoke
# tests (synthetic images, no download needed)
uv run pytest
```

`energen` is a uv workspace member of the course project two directories up, so
these share its lockfile and environment. Run `uv sync` only from that root:
from inside `energen/` it would strip the environment down to energen's own
dependencies. With the environment activated, `energen ...` and `pytest` also
work without `uv run`.

On the cluster (dozens of single-GPU L4 nodes), once experiments exist:

```bash
for c in configs/*.yaml; do sbatch scripts/slurm_job.sh "$c"; done
```

## Build the paper

```bash
cd docs/report
latexmk -pdf main.tex     # output in docs/report/build/main.pdf
```

Other documents (intention statement, future progress reports) live beside it under
`docs/`; see `docs/README.md`. The report uses the **official NeurIPS 2026 style**
(`docs/report/neurips_2026.sty`, bundled). The
track is set on the `\usepackage[preprint]{neurips_2026}` line in `main.tex`
(`preprint` = named author; drop the option for anonymized submission; `final` for
camera-ready). The NeurIPS checklist (`docs/report/checklist.tex`) is included but
commented out at the bottom of `main.tex`.

## Intended loop (once experiments are defined)

1. Add an experiment idea as a `configs/*.yaml` (+ code in `ebm/`).
2. `uv run energen run --config configs/<x>.yaml`.
3. Collect outputs from `experiments/` into `results/` and `docs/report/figures/`.
4. Write up findings in `docs/report/sections/05_results.tex`; `latexmk -pdf`.
