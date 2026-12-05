# energen — probing generalization with energy-based models

PHYS-240 course project.

Paper + experiments in one place. Workspace is designed so you edit the paper
side-by-side with the code, and results flow automatically into the paper.

## Idea

Human generalization is more robust and adaptable than current algorithms'. We ask
whether **energy-based models (EBMs)** can reach an invariance by inference instead of
having it trained in: the transformation of a view (rotation; rotation, zoom and shift;
the rotation of an object in 3D) is an explicit variable of the energy, the model undoes
it by descending that energy, and only then reads the class. Models are trained on a
limited range of poses and tested inside and beyond it, against plain CNNs given the
same views. The original proposal (`PROPOSAL.md`) framed this as learning concepts that
are hard to perturb, with adversarial perturbation as a probe; adversarial probing is
not part of the code.

## Layout

```
energen/
├── ebm/              # the library; `energen` command in cli.py, every field of a run in config.py:
│                     # linear latent model: data/, model/, train.py, eval.py · annealed model: annealed/ ·
│                     # plain CNN baselines: cnn.py · objects under 3D rotation, VLM and CLIP: rot3d/ ·
│                     # figures and tables: results/ · downloads: fetch.py · which runs are done: existing.py ·
│                     # progress of the Slurm jobs: status.py
├── configs/          # one YAML per run (fully describes it); `family:` linear | annealed | cnn | rot3d | vlm | clip
├── scripts/          # Slurm: launch_all.sh + paper_suite.py (the whole suite), submit_paper.sh + *_runs.sh
│                     # (one list of runs), submit.sh (one config), slurm_*.sh (the jobs), status.sh
├── tests/            # pytest on synthetic images, no download needed
├── writing/          # all written deliverables (see writing/README.md)
│   ├── shared/       # references.bib — one bib for every document
│   ├── report/       # final report (main.tex + sections/ + figures/)
│   ├── interim/      # interim report; the final report reads its numbers and two of its figures
│   ├── midterm/      # mid-term report
│   └── intention/    # project intention statement
├── reports/          # literature reports on latent group actions; research_notes/ holds their notes
├── pyproject.toml    # dependencies + the `energen` command; uv.lock pins the versions
├── experiments/      # run outputs: checkpoints, logs (gitignored)
└── results/          # tables/ + figures/ written by `energen report` (not committed)
```

`ebm/`, `ebm/data/`, `ebm/rot3d/`, `configs/`, `scripts/` and `writing/` each have a short README of
their own: what every file holds and what is easy to get wrong there.

Config names: `<run>.yaml` is on MNIST; `<run>_{fashion,kmnist,cifar}.yaml` differ from it only in
`dataset` and `name` (a test checks it); `*_resnet_cifar.yaml` use the residual network on CIFAR-10;
`*_stl10.yaml` are STL-10 at 32, 64 and 96 pixels; `rot3d_*`, `vol3d_*` and `sim3d_*` are objects
under 3D rotation; `vlm_*` and `clip_*` ask pretrained models on the same 3D test.

> **Status:** two models, each in a supervised and a less supervised regime, are built
> end to end (training, evaluation, figures and tables). The linear latent model learns
> rotation: `configs/linear_supervised.yaml`, `configs/linear_less_supervised.yaml`. The
> annealed model learns rotation, zoom and shift: `configs/annealed_supervised.yaml`,
> `configs/annealed_less_supervised.yaml`. The loss weights are untuned.
>
> **Baselines** (`family: cnn`, `ebm/cnn.py`): a plain CNN classifier per model, its
> network and training budget taken from that model's config, trained on the labels only.
> `cnn_annealed_views` is the annealed network with one noise level (2.77M parameters, the
> model's minus 576 level-embedding weights), trained on the annealed model's views for its
> 36,000 steps of 256; `cnn_annealed_views_every_pose` the same trained on every pose the
> test reaches (an upper reference); `cnn_linear_views` the linear model's encoder and a
> linear head (241k parameters), trained on both views of its pairs for its 30 epochs.
> All run on MNIST, FashionMNIST, KMNIST and CIFAR-10. The reach and share curves of the annealed
> model (how far and how many of its inputs lie beyond the training spans; 17 runs and the matched
> CNN at their ends) run on MNIST and KMNIST only.
>
> **Beyond these:** STL-10 photos read at 32, 64 and 96 pixels (does resolution matter?), and
> objects under 3D rotation (ModelNet10): a latent model turned by a descent (`rot3d_*`), a
> volumetric version of it (`vol3d_*`) and one that also undoes zoom and shift (`sim3d_*`), each
> with feed-forward baselines, and a vision-language model and CLIP asked on the same test.

## Setup (once)

```bash
# inside energen/: builds .venv from uv.lock, the same on the Mac and on the cluster
uv sync
```

## Run

Run everything from **inside `energen/`**:

```bash
# download the dataset a config names (once; on the cluster, from the login node)
uv run energen data --config configs/linear_supervised.yaml
# train one seed on the auto-detected device (MPS locally, CUDA on the cluster);
# rerunning the same command resumes from the last checkpoint
uv run energen train --config configs/linear_supervised.yaml --seed 0
# or a short check under a name of its own, so the full run stays apart
uv run energen train --config configs/linear_supervised.yaml --epochs 1 --name linear_check
# final numbers of the selected checkpoint on the test split
uv run energen eval --run linear_supervised
# figures and tables from the records the runs wrote, into results/ and into the paper
uv run energen report --runs linear_supervised linear_less_supervised annealed_supervised annealed_less_supervised --paper writing/report
# tests (synthetic images, no download needed)
uv run pytest
```

A run lives in `experiments/<group>/<name>/seed<k>/`, its group named in its config: the
dataset (`mnist`, `fashion`, `kmnist`, `cifar`, `stl10`) and the kind (`models`, `baselines`,
`reach`, `beyond`), e.g. `experiments/mnist/models/annealed_supervised/seed0/`; the 3D runs are under
`rot3d/` (`models`, `baselines`, `long`, `vol3d`, `sim3d`). `eval --run` and
`report --runs` find a run by its name. The folder holds `config.yaml`, `train.log`,
`metrics.jsonl`, `eval_val.csv` (one block per validation), `eval_test.csv`,
`best.json` and `checkpoints/`. `best.pt` is selected on validation accuracy at
in-range angles only; `report` reads these files and nothing else.

The same commands train and evaluate the annealed model (`family: annealed` in the
config). Its run folder has no `best.json`: the final model is the model.
`energen eval --run annealed_supervised --starts 4 --pick sum` reads it from four
starts round the circle and writes `eval_test_starts4sum.csv`. For the linear model,
`energen eval --run linear_supervised --references exemplars` compares views with
labelled exemplars instead of the trained prototypes.

`energen` is a standalone uv project with its own environment in `.venv` and its
versions pinned in `uv.lock`. With the environment activated
(`source .venv/bin/activate`), `energen ...` and `pytest` also work without `uv run`.

## On the cluster

There are two ways to launch, both from the login node of a clone, inside `energen/`: the whole
suite at once (`launch_all.sh`), or one list of runs at a time (`submit_paper.sh`, below).

**The whole suite.** `scripts/launch_all.sh` builds its task lists with `scripts/paper_suite.py`:
the models and baselines on MNIST (with part of the reach and share curves), FashionMNIST,
KMNIST and CIFAR-10 (there also with the residual network), 18 of the STL-10 runs, and the joint
3D rotation, zoom and shift runs (`sim3d_*`) with CLIP; 76 configurations, 228 trainings at seeds
0 1 2. It syncs the environment (with the `clip` group), downloads every dataset with `ebm/fetch.py`
run as a plain script (standard library only, so torch is never loaded on the login node) and the
CLIP weights, makes the ModelNet10 clouds if they are missing, submits a short check
(`scripts/slurm_smoke_paper.sh`; `NO_CHECK=1` skips it), then the trainings, evaluations and CLIP
runs as Slurm job arrays (at most `MAX_PARALLEL`, 150, at a time) and a report job
(`scripts/slurm_paper_report.sh`). Arguments other than flags are seeds.

It keeps what exists: finished runs are skipped, stopped ones resume from their checkpoint, and a
run whose config has changed is moved to `experiments/superseded/<time>/` and trained afresh.
**Only `--clean` starts from a clean slate: it deletes `experiments/` and `results/`** (and
refuses while jobs named `energen*` are queued).

```bash
PLAN=1 bash scripts/launch_all.sh               # print the counts of what would be submitted; touches nothing
bash scripts/launch_all.sh                      # submit only what is not done; a run with another config is moved aside and retrained
bash scripts/launch_all.sh --sim3d              # one block only: --2d, --stl10, --sim3d, --clip-only
bash scripts/launch_all.sh --clean              # clean slate: wipes experiments/ and results/, then everything
bash scripts/status.sh                          # or `uv run energen status`: progress and time left of the jobs
```

A training that reaches its time limit is signalled five minutes before it, stops at its last
checkpoint and requeues or resubmits itself, at most `MAX_RESTARTS` (3) times
(`scripts/slurm_job.sh`, `scripts/slurm_array_task.sh`); `scripts/arm_continuations.sh` queues a
backup job for trainings that are already running.

The runs on objects under 3D rotation of `rot3d_runs.sh`, `rot3d_long_runs.sh` and `vol3d_runs.sh`,
all 33 STL-10 runs, and the full reach and share curves on MNIST and KMNIST are not in this suite;
they are launched as lists with `submit_paper.sh` (below).

### One list of runs at a time

`scripts/submit_paper.sh` launches one list, by default `scripts/paper_runs.sh` (MNIST), inside
`energen/` after `uv sync` and `uv run energen data --config configs/linear_supervised.yaml`:

```bash
mkdir -p experiments
sbatch scripts/slurm_test.sh       # first: a short pass through all of it in one job
bash scripts/submit_paper.sh       # then: four models, five baselines, the reach and share curves; seeds 0 1 2
RUNS_FILE=scripts/rot3d_runs.sh bash scripts/submit_paper.sh   # another list: fashion, kmnist, cifar, stl10,
                                                               # rot3d, rot3d_long, vol3d, sim3d
```

`submit_paper.sh` submits one training job per configuration and seed (84 from scratch for
`paper_runs.sh`), the test evaluations the paper reports, each waiting for the trainings of its run
(48), and one report job that writes `results/` and `writing/report/{tables,figures}/` (the other
lists write to `results/<list>/` only). Which runs and which evaluations is listed in the list file.
A training job that is cancelled or runs out of time resumes from its last checkpoint when it is
submitted again (`sbatch scripts/slurm_job.sh <config> <seed>`). The CLIP runs named in
`sim3d_runs.sh` are not submitted by it; `sbatch scripts/slurm_clip.sh <config> [seed]` runs one.

Launching a list again submits only what is missing. A run that already exists under `experiments/`
with exactly its config (epochs included) and trained to the end is kept, with its
evaluations; one that stopped early resumes; one with another config is moved to
`experiments/superseded/<time>/<group>/<name>/` and trained afresh; a job already queued under the same name
is not submitted twice. A run kept straight under `experiments/` from before groups is moved into
its group once no job of it or of its report is queued (by hand: `uv run --no-sync python -m ebm.existing
regroup configs/*.yaml`). `ebm/existing.py` decides, without loading torch.
`PLAN=1 bash scripts/submit_paper.sh` prints what would happen and submits nothing.

`bash scripts/submit.sh <config> [seed ...]` does the same for one configuration: one
training job per seed, then the evaluation, then the report into `results/`.

The report reads only the records of the runs, so it can be built on the Mac from a
copy without the checkpoints, one group at a time if need be:

```bash
rsync -aR --exclude checkpoints <cluster>:<path>/energen/./experiments/mnist/models .
rsync -aR --exclude checkpoints <cluster>:<path>/energen/./experiments/{mnist,fashion,kmnist,cifar} .
uv run energen report --runs linear_supervised linear_less_supervised annealed_supervised annealed_less_supervised --paper writing/report
```

### A sweep of the loss weights

`scripts/slurm_sweep.sh` moves one loss weight at a time away from its value in the config (the
list at its top: the linear and the annealed model on the four image sets, 76 runs at one seed) and
reports each set on validation into `results/sweeps/<set>/`. Nothing of it touches the test split.
With `--3d` it sweeps the latent model and its baselines on objects under 3D rotation instead (12 runs).

```bash
PLAN=1 bash scripts/slurm_sweep.sh                  # print every run, submit nothing
bash scripts/slurm_sweep.sh                         # one array job, then a report per set
bash scripts/slurm_sweep.sh --3d                    # the 3D sweep, on its own
SETS="mnist cifar" SEEDS="0 1 2" bash scripts/slurm_sweep.sh
```

A run of the sweep is its config with one field set on the command line, kept in
`experiments/sweeps/<set>/<name>/` with the value in its `config.yaml`:
`uv run energen train --config configs/linear_supervised_cifar.yaml --set loss.land=100 --name linear_supervised_cifar_land100`.

### Objects under 3D rotation

`family: rot3d` (`ebm/rot3d/`): views of ModelNet10 objects, labels only up to 30° of tilt, poses
without labels at every tilt. `scripts/rot3d_runs.sh`, twelve configs first: the latent model that is
turned by a descent (`rot3d_latent`), the same with self-training (`rot3d_latent_distill`: a tilted
view is read as the model reads the usual view of the same object), and four feed-forward baselines
with the same encoder (`rot3d_cnn_usual` labels only, `rot3d_cnn_pairs` the same pairs and poses,
`rot3d_cnn_pairs_distill` with self-training, `rot3d_cnn_every_pose` labels at every tilt: the
upper bar), each on views of 32 pixels and, with `_128`, of 128 pixels. Views are drawn on the fly
on the GPU from clouds of surface points, which `energen data --config configs/rot3d_latent_128.yaml`
makes from the meshes once (on the cluster a job of its own, `scripts/slurm_rot3d_data.sh`, which
`launch_all.sh` submits when the clouds are missing). A run is evaluated once, when its training
ends, on held-out training objects: `eval_val.csv`, `result.json`, and for the latent model
`poses.html`, the map of where the descent ends. There is no separate evaluation job and the
official test objects are not used yet. The report is `results/rot3d/tables/rot3d_val.{tex,txt}`.
The list is launched with `RUNS_FILE=scripts/rot3d_runs.sh bash scripts/submit_paper.sh`.

The ranking of resting poses (`rot3d.rank`, runs `rot3d_latent_rank_128` and
`rot3d_latent_distill_rank_128` in the same list). The slope loss alone never compares the energy of
two poses, and the descent of a trained run often rests with the object on a side or upside down, at
an energy below that of the answer. With `rank` the model descends at every training step as in its
test, from `starts` fixed first hypotheses (6: the view as given, the object laid on four sides and
upside down) and from level `descend_from` on; where a descent comes to rest further than `far`
degrees from standing, the energy there is to be above the energy at the answer, as the `contrast`
and `hard` losses of the annealed model ask in 2D. No label is used. The test of such a run descends
the same way and reads the end of lowest energy; its table has two more columns, what the blind
descent through every level reads (`Blind`) and for how many views some start found the pose,
whichever end the energy picked (`Some start`). Runs without these settings are unchanged and are
still found as done.

`scripts/rot3d_long_runs.sh`: the eight runs at 128 pixels (the latent model without and with the
ranking, each without and with self-training, and the four baselines) at ten times the length,
240,000 steps, to see where the comparison converges. With `eval_every` a run writes the test on
held-out objects every 10,000 steps into `metrics.jsonl` (`val_*`). The list asks for a time limit
of three days per training (`TIME`, held to what the partition allows); a training that runs out of
time resumes from its last checkpoint when the list is launched again. Report:
`results/rot3d_long/tables/rot3d_val.{tex,txt}`.

Two volumetric variants, selected by `rot3d.model`. `vol` (`ebm/rot3d/vol.py`, `scripts/vol3d_runs.sh`,
eight `vol3d_*` configs): the view is lifted into an 8 x 8 x 8 grid of features that is turned by 3D
resampling, read by an energy head that does not depend on the heading about the vertical, and decoded
back to views; `vol3d_128` and `vol3d_distill_128` are the counterparts of `rot3d_latent{,_distill}_rank_128`.
`sim3` (`ebm/rot3d/sim3.py`, `scripts/sim3d_runs.sh`, `sim3d_*` configs, 128 pixels): the same grid
warped by 3D rotation, zoom and a shift of the view, with labelled views within spans of zoom and
shift (`rot3d.zoom_span`, `shift_span`) and unlabelled pair views up to `pose_zoom`, `pose_shift` (in
most runs the same spans, so larger zooms and shifts are only tested), against feed-forward baselines
(`rot3d.model: flat`, some with a pose head), CLIP (`clip_*_sim3d_128*`) and the VLMs
(`vlm_*_sim3d_128*`) on the same views. Reports: `results/vol3d/`, `results/sim3d/`. The design notes are
`research_notes/vol3d_sim3_design.md`.

A vision-language model can be asked on the same test (`family: vlm`, `ebm/rot3d/vlm.py`,
`configs/vlm_haiku_rot3d_128.yaml`): Claude Haiku 5.5 is sent the same views of the same held-out
objects, 128 pixels, with one question, and its answer is held to one of the ten class names. Nothing
is trained. It runs from a machine with the clouds and a key, not from the cluster's run lists:

```bash
uv sync --group vlm        # once: the packages only `energen vlm` and `energen clip` need (a plain `uv sync` leaves them out)
ANTHROPIC_API_KEY=... uv run energen vlm --config configs/vlm_haiku_rot3d_128.yaml   # --images 20 for a quick check
```

The views go through Anthropic's batch interface; answers are kept as they come back
(`answers.jsonl`), so a second start asks only what is left. Its records have the form of a trained
run's, and `energen report --runs ... vlm_haiku_rot3d_128` adds it to the table as one more row.

`configs/vlm_haiku_rot3d_128_examples.yaml` is the same test with labels near upright, as the trained
runs have them: every request starts with three labelled upright views of training objects of every
class (`vlm.examples`, the same thirty pictures each time, drawn by `seed`), then the view in question.
`configs/vlm_opus_rot3d_128{,_examples}.yaml` ask Claude Opus 5.5 the same, on 2,000 of the 31,122 views
(`vlm.views`, drawn at random over all views by `seed`; `--views 200` asks a first part of that draw, and
a later start with more keeps those answers).

CLIP on the same test (`family: clip`, `ebm/rot3d/clip.py`): a pretrained pair of encoders for pictures
and text, never trained here, run on the Mac in minutes (its weights are downloaded once by `open_clip`;
`uv sync --group clip` installs it alone) or on a GPU node (`sbatch scripts/slurm_clip.sh <config>`;
`launch_all.sh` runs the `sim3d` ones as tasks of its job arrays).
`configs/clip_{b32,l14}_rot3d_128.yaml` read a view zero-shot, as the class whose texts lie nearest to it;
`..._probe.yaml` fit one linear layer on the frozen picture features of labelled views of the training
objects tilted by at most 30 degrees, the labels a trained run has.

```bash
uv run energen clip --config configs/clip_b32_rot3d_128_probe.yaml
```

## Build the paper

```bash
cd writing/report
latexmk -pdf main.tex     # output in writing/report/build/main.pdf
```

It builds from a clean checkout: its tables (`writing/report/tables/`) and the PNG form of its
figures are tracked. They are written by `writing/report/figures/make_report_assets.py` from the
run records under `experiments/cluster`, which are not in the repository. The report also reads the
interim report's numbers and two of its figures (`writing/interim/`). Other documents (intention statement, mid-term
and interim reports) live beside it under `writing/`; see `writing/README.md`. The report uses the
**format of the midterm and interim reports** (layout modelled on a Nature article: left-aligned title
block, bold summary paragraph, sans-serif headings, superscript citations). It is set in
the preamble of `main.tex`; there is no separate style file.

## Adding an experiment

1. Add an experiment idea as a `configs/*.yaml` (+ code in `ebm/`).
2. `uv run energen train --config configs/<x>.yaml`.
3. `uv run energen report --runs <names> --paper writing/report` collects the tables and
   figures into `results/` and `writing/report/{tables,figures}/`.
4. Write up findings in `writing/report/sections/05_results.tex`; `latexmk -pdf`.
