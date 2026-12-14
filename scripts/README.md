# scripts/

Everything that runs the experiments on a Slurm cluster: two launchers (the whole suite as job arrays, or one
list of runs at a time), the Slurm job scripts they submit, a sweep of the loss weights, and helpers for the
login node. Run every command from inside `energen/`. A run is always `configs/<name>.yaml`, trained with
`energen train` and kept in `experiments/<group>/<name>/seed<k>/` (the group is set in the config).

## What the scripts assume

- **Slurm** with a partition named `gpu` of single-GPU nodes. Every job asks for one GPU, 4 CPUs and 28 GB
  (the clouds job 8 CPUs). The runs of the paper were made on NVIDIA L4 (24 GB); the largest, the annealed model
  with the residual network on STL-10 at 96 pixels, takes about 18 GB.
- **Another partition**: `export SBATCH_PARTITION=<name>` before launching (it overrides the `#SBATCH --partition`
  lines). The time limits are then not held to the partition's maximum, because the check asks `sinfo -p gpu`;
  to keep it, replace `gpu` in the `sinfo` lines of `launch_all.sh`,
  `submit_paper.sh`, `slurm_job.sh`, `slurm_array_task.sh` and `arm_continuations.sh`. A cluster that needs an
  account: `export SBATCH_ACCOUNT=<account>`.
- **uv** in `~/.local/bin` (`curl -LsSf https://astral.sh/uv/install.sh | sh`) and the environment in `.venv`:
  the jobs of `launch_all.sh` and `slurm_job.sh` run `.venv/bin/energen` directly, so `uv sync` must build `.venv`
  (unset `UV_PROJECT_ENVIRONMENT`). The others go through `uv run`.
- At most `MAX_PARALLEL` = 150 GPU jobs of the suite at once.
- Logs: `experiments/slurm-<jobid>.out`, for arrays `experiments/slurm-<jobid>_<task>.out`.

Time per training and seed, from the logs of the paper's runs: the linear model on MNIST 17 minutes, the annealed
model on MNIST 30 minutes (its CNN baselines a few minutes), on CIFAR-10 with the residual network 3 hours, on
STL-10 35 minutes at 32 pixels and 4.5 hours at 96; the Sim(3) model 13.5 hours (24,000 steps at 2 s a step) and
40 hours for its long run (72,000 steps), its CNN baselines 15 minutes to 2.5 hours. With 150 GPUs the suite
takes roughly two days, set by the long Sim(3) runs.

## Reproducing the paper from scratch

```bash
git clone <repository> && cd <repository>/energen
uv sync                                   # .venv from uv.lock
PLAN=1 bash scripts/launch_all.sh         # touches nothing: 228 trainings, 103 evaluation and CLIP tasks
bash scripts/launch_all.sh                # downloads, a smoke check, the job arrays, a report job
bash scripts/status.sh                    # progress and time left; relaunch the line above for what did not finish
```

Then on a workstation: the four vision-language runs, which are not run on the cluster (they need the
ModelNet10 clouds and an Anthropic key, `uv sync --group vlm`, `uv run energen data --config
configs/rot3d_latent_128.yaml`, then `ANTHROPIC_API_KEY=... uv run energen vlm --config configs/<name>.yaml`
for `vlm_{haiku,opus}_sim3d_128{,_examples}`; they land in `experiments/rot3d/sim3d/`). Copy the cluster's runs
back into `experiments/cluster/` with their checkpoints (several measurements of the paper load the weights;
about 11 GB), then measure them and build every number, table and figure of the paper and the PDF:

```bash
mkdir -p experiments/cluster
rsync -a <cluster>:<path>/energen/experiments/{mnist,fashion,kmnist,cifar,stl10} experiments/cluster/
rsync -a <cluster>:<path>/energen/experiments/rot3d/sim3d experiments/cluster/      # -> experiments/cluster/sim3d
bash analysis/rebuild.sh --full     # about half an hour on an Apple-silicon laptop; analysis/README.md
```

`energen report` alone (the report jobs below) reads only the records, so for it a copy without the weights is
enough (`rsync -aR --exclude checkpoints <cluster>:<path>/energen/./experiments/mnist .`, about 120 MB for all).
The report jobs on the cluster write overview tables and figures into `results/`.

**The configs train what the paper reports.** The 2D runs of the paper were trained on the square image
(`data.crop: none`), and every 2D config names that setting, so a launch retrains them and a copied-back run of
the paper is recognised as done. The alternative `data.crop: disc` cuts the upright image to the disc before it
is turned, zoomed or shifted, which removes the edge of the square that a zoomed-out or shifted photograph
otherwise shows; no run of the paper uses it, and a run with it is another run
(`energen train --config <config> --set data.crop=disc --name <name>_disc`).

## The whole suite: `launch_all.sh`

`launch_all.sh` takes its runs from the lists in `paper_suite.py` (not from the `*_runs.sh` files): 76 configs,
228 trainings at seeds 0 1 2, which include every cluster run the paper reads.

| Block (flag) | Runs | Trainings | Evaluations, CLIP |
|---|---|---|---|
| mnist (`--2d`) | linear and annealed model, supervised and less supervised; their 5 CNN baselines; 8 points of the reach and share curves and the matched CNN at 2 of them | 57 | 30 |
| fashion, kmnist (`--2d`) | the 9 models and baselines | 27 each | 12 each |
| cifar (`--2d`) | the 3 linear runs; the 2 annealed runs and their 4 CNNs with the residual network (`*_resnet_cifar`); `linear_supervised_land100_cifar` | 30 | 14 |
| stl10 (`--stl10`) | 18 of the 33 of `stl10_runs.sh`: annealed runs with the residual network, `annealed_supervised` and `cnn_annealed_views` also with the plain one; 32, 64, 96 px | 54 | 27 |
| sim3d (`--sim3d`) | the 11 runs of `sim3d_runs.sh`; CLIP `clip_{b32,l14}_sim3d_128` (seed 0) and `..._probe` (3 seeds) | 33 | 8 (CLIP) |

Flags combine; `--clip-only` runs only the CLIP tasks; other arguments are seeds. In order, it syncs the
environment with the `clip` group (if the login node's limits stop uv, a job `slurm_env_sync.sh` does it),
downloads every dataset with `ebm/fetch.py` (standard library only, no torch on the login node) and the CLIP
weights (`paper_suite.py prefetch-clip`, into `data/clip/`), submits `slurm_rot3d_data.sh` if the ModelNet10
clouds are missing, a 15-minute smoke check `slurm_smoke_paper.sh` (`NO_CHECK=1` skips it; if it fails, the
training arrays are cancelled), then three arrays from the task files `experiments/manifests/*.tsv` (3D
trainings; 2D trainings; evaluations and CLIP, which start when the 2D trainings end) and a report job (`slurm_paper_report.sh`).

It keeps what exists: a run trained to the end with exactly its config is skipped, a stopped one resumes from its
checkpoint, and a run with another config is moved to `experiments/superseded/<time>/` and trained afresh
(`ebm/existing.py`). **`--clean` deletes all of `experiments/` and `results/` first**, also runs it does not launch;
it refuses while jobs named `energen*` are queued (not those of `submit_paper.sh`, which are named after their run).

Time limits: `TIME` (training, 2 days) and `EVAL_TIME` (8 hours), held to the partition's maximum. Five minutes
before its limit a training gets USR1, stops at its last checkpoint and requeues itself; where Slurm refuses
the requeue it submits a continuation job instead, at most `MAX_RESTARTS` = 3 times (`slurm_job.sh`,
`slurm_array_task.sh`).
`arm_continuations.sh` (`PLAN=1` to preview) queues a backup continuation for every running training, started
only if it fails or times out. `status.sh` (= `energen status`, `--all` lists every unstarted task) reads the
manifests and the queue.

## One list at a time: `submit_paper.sh`

A list `<set>_runs.sh` names its runs (`RUNS`), test evaluations (`EVALS`, `"<run>|<arguments of energen eval>"`),
report arguments (`REPORT`), and may set `TIME`, `EVAL_TIME` and `CHECK_*`. `submit_paper.sh` submits one
training job per run and seed, the evaluations (each waiting for its run's trainings) and one report job; it
keeps, resumes and sets aside exactly as `launch_all.sh` does and does not submit a job already queued under
the same name.

```bash
sbatch --export=ALL,RUNS_FILE=scripts/cifar_runs.sh scripts/slurm_test.sh   # optional: a 10-minute pass through a list
PLAN=1 RUNS_FILE=scripts/cifar_runs.sh bash scripts/submit_paper.sh        # print what would be submitted
RUNS_FILE=scripts/cifar_runs.sh bash scripts/submit_paper.sh [seeds]       # default list paper_runs.sh, seeds 0 1 2
bash scripts/submit.sh configs/<name>.yaml [seed ...]                       # one config: trainings, default evaluation, report
```

| List | Runs (trainings, evaluations at 3 seeds) | The paper reads |
|---|---|---|
| `paper_runs.sh` | MNIST: 4 models, 5 CNN baselines, all 17 reach and share points, 2 matched CNNs (84, 48) | some models and baselines, 4 reach points |
| `fashion_runs.sh` | the 9 models and baselines (27, 12) | some of them |
| `kmnist_runs.sh` | the same and the curves (84, 48) | some models and baselines, no curve |
| `cifar_runs.sh` | the 9 with the plain network (27, 12) | the 3 linear runs; the paper's annealed runs are `*_resnet_cifar` (suite only) |
| `stl10_runs.sh` | 33: the CIFAR-10 runs at 32, 64, 96 px, annealed ones with both networks (99, 48) | runs among the suite's 18 |
| `sim3d_runs.sh` | the 11 Sim(3) runs (33); CLIP by hand: `sbatch scripts/slurm_clip.sh <config> [seed]` | most of them |
| `rot3d_runs.sh`, `rot3d_long_runs.sh`, `vol3d_runs.sh` | 3D rotation: 14 runs (42); 8 at 240,000 steps (24); 8 volumetric (24) | none |

Reports go to `results/` (MNIST) or `results/<set>/`. Tests read the lists (`tests/test_data.py`,
`test_rot3d.py`, `test_stl10.py`, `test_sim3d.py`, `test_vol3d.py`): change a list together with its configs.

## A sweep of the loss weights: `slurm_sweep.sh`

One weight at a time is moved away from its value in the config (the list `SWEEP` at the top of the script):
the linear and the annealed model on the four image sets, 76 runs at one seed; with `--3d` the latent model and
its baselines on objects under 3D rotation, 12 runs. One array job, then a validation report per set into
`results/sweeps/<set>/`; nothing touches the test split. A run is its config with one field set,
`energen train --config configs/<config>.yaml --set <field>=<value> --name <config>_<field><value>`, kept in
`experiments/sweeps/<set>/`. Not in the paper.

```bash
PLAN=1 bash scripts/slurm_sweep.sh               # print every run, submit nothing
bash scripts/slurm_sweep.sh                      # or --3d; SETS="mnist cifar" SEEDS="0 1 2" MAX=8 to restrict
```

## Files

Launchers (login node): `launch_all.sh` and `paper_suite.py` (its lists; `manifest`, `prefetch-clip`, `report`);
`submit_paper.sh` with the lists `*_runs.sh`; `submit.sh` (one config); `slurm_sweep.sh`; `status.sh`;
`arm_continuations.sh`.

Job scripts (`sbatch`): `slurm_job.sh <config> [seed]` one training (2 days, continues itself);
`slurm_array_task.sh <manifest.tsv>` one task of a suite array (train, eval or clip); `slurm_eval.sh <run>
[eval arguments]` test evaluation of every seed (4 h); `slurm_report.sh <report arguments>` `energen report`;
`slurm_test.sh` a short pass through a list into `experiments/test/<list>/`; `slurm_clip.sh <config> [seed]`
one CLIP config; `slurm_smoke_paper.sh`, `slurm_paper_report.sh`, `slurm_env_sync.sh`, `slurm_rot3d_data.sh`
(ModelNet10 meshes to clouds of surface points, once) for `launch_all.sh`.
