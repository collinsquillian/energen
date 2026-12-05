# scripts/

Shell scripts that run the experiments on the Slurm cluster (single-GPU nodes of the partition `gpu`), plus
two helpers for the login node. Every script is run from inside `energen/`; a run is always
`configs/<name>.yaml`, trained with `energen train` and kept in `experiments/<group>/<name>/seed<k>/`.
Commands, setup and the meaning of the runs: the root `README.md` and `CLAUDE.md`.

There are two ways to launch, and they do not call each other.

**Run lists and `submit_paper.sh`** (one Slurm job per training, evaluation and report). A list
`<set>_runs.sh` names the runs (`RUNS`), the test evaluations (`EVALS`, `"<run>|<arguments of energen eval>"`),
where the report goes (`REPORT`), and may set `TIME`, `EVAL_TIME` and `CHECK_*`. Relaunching submits only
what is missing (`ebm/existing.py`); a run with another config is moved to `experiments/superseded/`.

```bash
sbatch --export=ALL,RUNS_FILE=scripts/cifar_runs.sh scripts/slurm_test.sh   # optional: a 10-minute pass through a list
PLAN=1 RUNS_FILE=scripts/cifar_runs.sh bash scripts/submit_paper.sh        # print what would be submitted
RUNS_FILE=scripts/cifar_runs.sh bash scripts/submit_paper.sh [seeds]       # default list paper_runs.sh, seeds 0 1 2
```

**`launch_all.sh`** (job arrays, at most `MAX_PARALLEL` = 150 GPU jobs at once). It reads its own lists in
`paper_suite.py`, which differ from the run lists (below), writes the task files `experiments/manifests/*.tsv`,
and submits a smoke check, a 3D and a 2D training array, an evaluation/CLIP array and one report job.
It keeps what exists: finished runs are skipped, stopped ones resume, and a run with another config is
moved to `experiments/superseded/<time>/` (`ebm.existing.supersede`). **Only with `--clean` does it first
delete all of `experiments/` and `results/`**, including runs it does not launch.
`PLAN=1 bash scripts/launch_all.sh` only prints the task counts.

| Run list | Runs | Also in `paper_suite.py` (launch_all) |
|---|---|---|
| `paper_runs.sh` | MNIST: 4 models, 5 CNN baselines, 17 reach/share points, 2 matched CNNs (28) | 19: 8 of the 17 curve points |
| `fashion_runs.sh`, `kmnist_runs.sh` | as MNIST without the curves (9); KMNIST with them (28) | 9 each; no KMNIST curves |
| `cifar_runs.sh` | the 9 of FashionMNIST on CIFAR-10 | 3 linear runs; the 6 annealed runs only as `*_resnet_cifar`, plus `linear_supervised_land100_cifar` |
| `stl10_runs.sh` | 33: the CIFAR-10 runs at 32/64/96 px, annealed ones with plain and resnet | 18 (no linear runs; plain only for `annealed_supervised` and `cnn_annealed_views`) |
| `rot3d_runs.sh`, `rot3d_long_runs.sh` | ModelNet10, 3D rotation: 14 runs; the 8 at 240,000 steps | none |
| `vol3d_runs.sh` | volumetric latent model (`rot3d.model: vol`), 8 runs | none |
| `sim3d_runs.sh` | 3D tilt + zoom + shift at 128 px, 11 runs; `CLIP_RUNS` (read by nothing) | all 11 and the 4 CLIP configs |

Tests read the lists (`tests/test_data.py`, `test_rot3d.py`, `test_stl10.py`, `test_sim3d.py`, `test_vol3d.py`):
change a list together with its configs.

## Files

Launchers (login node):
- `submit_paper.sh`: every run, evaluation and the report of one run list (`RUNS_FILE`, `PLAN`, `AFTER`, `TIME`, `EVAL_TIME`; arguments are seeds).
- `submit.sh <config> [seed ...]`: one config: its trainings, the default evaluation, a report.
- `launch_all.sh`: the job-array suite (`--clean`, `--2d`, `--stl10`, `--sim3d`, `--clip-only`, seeds; `PLAN`, `NO_CHECK`, `TIME`, `EVAL_TIME`, `MAX_PARALLEL`).
- `paper_suite.py`: its lists, `manifest` (task files), `prefetch-clip` (CLIP weights into `data/clip/`), `report` (one report per block).
- `slurm_sweep.sh`: the loss-weight sweep as one array, validation reports in `results/sweeps/<set>/` (`PLAN`, `SETS`, `SEEDS`, `MAX`, `--3d`).
- `status.sh`: `energen status`, progress of the `launch_all.sh` manifests (`--all`).
- `arm_continuations.sh`: queue a backup continuation for each running training (`PLAN`, `TIME`); nothing calls it.

Job scripts (`sbatch`; each asks for one GPU, 28 GB, partition `gpu`):
- `slurm_job.sh <config> [seed]`: one training (2 days; requeues or resubmits itself before its limit, `MAX_RESTARTS`).
- `slurm_eval.sh <run> [eval arguments]`: test evaluation of every seed (4 h).
- `slurm_report.sh <report arguments>`: `energen report` (30 min).
- `slurm_test.sh`: a short pass through a whole run list into `experiments/test/<list>/` (`RUNS_FILE`, `DEVICE`, `CHECK_*`).
- `slurm_array_task.sh <manifest.tsv>`: one task of a `launch_all.sh` array (train, eval or clip).
- `slurm_smoke_paper.sh`, `slurm_paper_report.sh`, `slurm_env_sync.sh`: the smoke check, report and `uv sync --group clip` job of `launch_all.sh`.
- `slurm_rot3d_data.sh`: ModelNet10 meshes to point clouds, once (`POINTS`); `launch_all.sh` submits it when they are missing.
- `slurm_clip.sh <config> [seed]`: one CLIP config by hand; nothing calls it.

## Good to know

- The job scripts of `launch_all.sh` and `slurm_job.sh` run `.venv/bin/energen` directly, so `uv sync` must
  have built `.venv` (not an environment named by `UV_PROJECT_ENVIRONMENT`); the others go through `uv run`.
- The partition is fixed in the `#SBATCH` lines (override per job with `sbatch -p` or `SBATCH_PARTITION`);
  the time-limit checks ask `sinfo -p gpu`.
- Logs: `experiments/slurm-<jobid>.out`, for arrays `experiments/slurm-<jobid>_<task>.out`.
