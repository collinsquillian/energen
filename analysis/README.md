# analysis/

From trained runs to the report's numbers, tables and data figures. Everything here is run from the
repository root.

```bash
bash analysis/rebuild.sh            # build, check, PDF: from the tracked analysis/inputs/ alone (under a minute)
bash analysis/rebuild.sh --full     # measure and collect first: needs experiments/ and data/ (about 20 minutes)
bash analysis/rebuild.sh geometry   # one step, or several in the order given
```

## Two stages, one hand-over

```
experiments/  (checkpoints, records)  ──┐  measure/  ──►  analysis/inputs/measurements/ ──┐
data/         (datasets)              ──┘  collect   ──►  analysis/inputs/records/      ──┴─►  build/  ──►  writing/report/{figures,tables}/
```

- **Measure and collect** need the trained runs and the datasets, which are not in the repository.
  `measure/` evaluates checkpoints for what the runs' own records do not hold; `collect.py` copies the
  records the report uses.
- **Build** reads `analysis/inputs/` and nothing else: no checkpoint, no dataset, no `experiments/`.
  `analysis/inputs/` is tracked (403 files, 9.2 MB), so a fresh clone can rebuild every number, table
  and figure of the report, and `tests/test_analysis.py` checks that the tracked number files and
  tables are what the tracked inputs give.

A full replication is `--full`; afterwards `git status analysis/inputs writing/report` shows whether
a measurement, a record or an output moved.

`analysis/inputs/` is not `data/` (the datasets, downloaded) and not `results/` (what `energen report`
writes); both of those are untracked.

## Steps

| Step | Module | Reads | Writes (under `analysis/inputs/`) | Time, device |
|---|---|---|---|---|
| `image_runs` | `measure/image_runs.py` | checkpoints of the linear model and its CNN on four image sets; those datasets (the annealed model's example views need its config and MNIST only) | `measurements/image_runs/` (23 files): plain descent, energy landscapes, CNN with a rotation search, CNN read from exemplars, example views | 4 min, MPS |
| `psychophysics` | `measure/psychophysics.py` | annealed model on MNIST and volumetric model, three seeds; MNIST, ModelNet10 point clouds | `measurements/psychophysics.npz` | 14 min, CPU |
| `geometry` | `measure/geometry.py` | volumetric model with and without the ranking loss, the 3D CNN trained on every pose; ModelNet10 point clouds | `measurements/geometry.npz` | under 1 min, MPS |
| `loops` | `measure/loops.py` | volumetric model and three 3D CNNs, three seeds; ModelNet10 point clouds | `measurements/loops.npz` | 1.5 min, MPS |
| `cards` | `measure/cards.py` | three ModelNet10 meshes, `loops.npz` | `measurements/cards.npz` (pictures, so that no mesh is kept here) | seconds, no model |
| `collect` | `collect.py` | `experiments/`: `config.yaml` and `eval_*.csv` of the runs it lists | `records/` (376 files) | seconds |
| `build` | `build/` | `analysis/inputs/` | `writing/report/figures/`, `writing/report/tables/` | 10 s |
| `check` | `check_numbers.py` | `writing/report/figures/numbers*.tex`, `sections/05_results.tex` | nothing; fails if a result is typed by hand or a macro is undefined | 1 s |
| `pdf` | latexmk | `writing/report/` | `writing/report/build/main.pdf` | 10 s |

The measure steps run one after the other, each in its own process: the Mac's memory allows one model
evaluation at a time. They always measure anew.

## Which module writes which file

`uv run python -m analysis.build` builds all; `uv run python -m analysis.build fig_geometry tab_linear`
or `uv run python -m analysis.build.fig_geometry` one. Figure and table numbers are those of the
report as it stands; the file names are what stays.

| Module in `build/` | Output | In the report | Inputs |
|---|---|---|---|
| `fig_roadmap.py` | `figures/fig_roadmap.{pdf,png}` | Fig. 1 | none (a schematic) |
| `fig_landscape.py` | `figures/fig_landscape.{pdf,png}` | Fig. 5 | records; `image_runs/{plain_descent,landscape,cnn_search}` |
| `fig_pose_tracking.py` | `figures/fig_pose_tracking.{pdf,png}` | Fig. 6 | records; `image_runs/examples/linear_views.npz` |
| `fig_annealed.py` | `figures/fig_annealed.{pdf,png}` | Fig. 7 | records; `image_runs/examples/annealed_views.npz` |
| `fig_boundary_stl10.py` | `figures/fig_boundary_stl10.{pdf,png}` | Fig. 8 | records |
| `fig_sim3d_and_tax.py` | `figures/fig_sim3d_and_tax.{pdf,png}` | Fig. 9 | records |
| `fig_geometry.py` | `figures/fig_geometry.{pdf,png}` | Fig. 10 | `geometry.npz`, `loops.npz`, `cards.npz` |
| `fig_mental_rotation.py` | `figures/fig_mental_rotation.{pdf,png}` | Fig. 11 | `psychophysics.npz` |
| `tab_linear.py` | `tables/tab_linear.tex` | Table 1 | records; `image_runs/cnn_exemplars` |
| `tab_annealed.py` | `tables/tab_annealed.tex` | Table 2 | records |
| `tab_sim3d.py` | `tables/tab_sim3d.tex` | Table 3 | records |
| `numbers.py` | `figures/numbers.tex` | macros of the linear and the annealed model: accuracy inside and outside the range | records; `image_runs/{plain_descent,landscape,cnn_search}` |
| `numbers_results.py` | `figures/numbers_results.tex` | every other macro of the results, and the spreads quoted in the table captions | records; `image_runs/cnn_exemplars`, `geometry.npz`, `loops.npz`, `psychophysics.npz` |

`build/records.py` loads the inputs and forms the statistics over seeds, `build/style.py` holds the
colours and fonts, `build/tabular.py` what the tables share. Figs. 2 to 4 of the report are TikZ
(`writing/report/figures/*.tikz`) and are not made here. The PDF of a figure is not tracked, its PNG is.

## Adding a figure or a table

1. If it needs a run that is not yet under `analysis/inputs/records/`, list the run and its record
   files in `collect.py` and run `uv run python -m analysis.collect`.
2. If it needs something no record holds, add a module to `measure/` that writes one file or folder
   under `analysis/inputs/measurements/` named after the module, and add the step to `rebuild.sh`.
   Seed every draw.
3. Add `build/<output name>.py` with `build(report)` that writes `<report>/figures/...` or
   `<report>/tables/...`, load through `records.py` and `paths.measurement(...)` (a missing input then
   names the command that makes it), and add the name to `OUTPUTS` in `build/__main__.py` and to
   `tests/test_analysis.py`.
4. A number quoted in the text becomes a macro in `build/numbers_results.py`.

## What `--full` needs

- `experiments/cluster/`: the runs of the report with their checkpoints. They were trained on a Slurm
  cluster with the scripts of `scripts/` (see `scripts/README.md`) and copied back. The measure stage
  loads 44 checkpoints of them (1.7 GB).
- `experiments/rot3d/sim3d/vlm_opus_sim3d_128_examples/`: the Claude run of the 3D test, made from
  the Mac with `energen vlm`; only its records are read.
- `data/`: MNIST, FashionMNIST, KMNIST, CIFAR-10 and ModelNet10 (the surface points made by
  `energen data`, and three meshes). The files opened add up to 3.3 GB, of which 2.9 GB are the point
  clouds, read in part. `rebuild.sh` names the command that fetches a missing one.

## Reproducibility

Every draw of the measure stage is seeded. On the Mac the measurements were made on (Apple silicon;
MPS, and the CPU where the table says so), `--full` writes every file of `analysis/inputs/` byte for
byte again (19 minutes on 2026-12-13), and the build stage every number file, table and PNG. Other hardware has not
been tried: the measurements may then differ in late digits, which `git diff` on `analysis/inputs/`
would show. `psychophysics` is fixed to the CPU because MPS moves its 2D arrival steps by up to 0.4.
A PNG also depends on the fonts of the machine (Helvetica, else Arial, else DejaVu Sans).
