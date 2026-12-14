# ebm.rot3d

ModelNet10 objects seen at any 3D rotation (`family: rot3d`), with labels only near upright. The
models read a view by a descent over the pose through learned energy landscapes, wide to narrow, and
are compared with a feed-forward baseline on the same views. The same test views are also put to a
vision-language model (`family: vlm`) and to CLIP (`family: clip`). How the run lists are launched on
the cluster is in [scripts/README.md](../../scripts/README.md).

## Files

| File | What it holds |
|---|---|
| `prep.py` | ModelNet10 meshes to one cloud of surface points per object (numpy only) |
| `views.py` | rotations, the usual pose (`TOP`, `N1`, `N2`), `Shapes`: pictures drawn from the clouds, with optional zoom and shift |
| `model.py` | `Latent` (the latent that turns), `Flat` (the baseline), `build()` for every `rot3d.model`, the descent of latent and vol |
| `vol.py` | `VolumetricLatent` (`model: vol`): an 8 x 8 x 8 voxel latent turned by resampling, and its training step |
| `sim3.py` | `Sim3VolumetricLatent` (`model: sim3`): the voxel latent under rotation, zoom and shift; the group operations and its descent |
| `sim3_losses.py` | the training step of `sim3`, and of `flat` with zoom or shift; `draw_sim3_pose` draws their poses |
| `sim3_eval.py` | the Sim(3) test: sweeps of tilt, zoom and shift and joint views beyond the spans; its records and summaries |
| `losses.py` | the training step of `latent` and `flat`; hands `vol` and `sim3` on; `total()` weighs the losses of all |
| `eval.py` | the fixed test objects and views, the test over tilts (hands Sim(3) runs on to `sim3_eval.py`) |
| `poses.py`, `poses_template.html` | the page of where the descent leaves tilted views, by class (`poses.html`) |
| `train.py` | train, checkpoint, resume, then test once at the end |
| `vlm.py` | `energen vlm`: Claude asked for the class of every test view (batch interface, resumable) |
| `clip.py` | `energen clip`: CLIP zero-shot or a linear probe on the same views |

## What is given

Views are drawn on the fly, on the GPU, from clouds of surface points. Labels come only with views
tilted by at most `label_tilt` (30 degrees); poses without labels with views up to `pose_tilt` (180);
and pairs of views of one object with the rotation between them. `distill` (self-training, needs
`pair_usual`) asks that a tilted view be read as the model itself reads the usual view of the same
object; no label is used.

## Models (`rot3d.model`)

- `latent`: a latent of numbers that stay, triples and 3 x 3 blocks that turn under a fixed matrix; one
  energy per class from a head with a noise-level embedding.
- `vol`: rotation only, like `latent`, but the latent is a voxel grid turned by trilinear resampling
  and read on a cylinder about the top, so a turn of the heading by 30 degrees leaves its energy
  exactly as it was. It reuses the latent model's descent, test and pose page; only its training step
  (`vol.training_losses_vol`, with the extra pose InfoNCE loss `nce`) is its own.
- `sim3`: the voxel latent under rotation, zoom and shift (6 numbers per hypothesis). A sibling of
  `vol`, not a replacement: `vol.py` was left unchanged so that its runs stay valid. Its descent is in
  `sim3.py`, its losses in `sim3_losses.py` and its test in `sim3_eval.py`. Labelled views lie within `zoom_span` and `shift_span`, unlabelled pair
  views up to `pose_zoom` and `pose_shift` (in most runs the same spans, so larger zooms and shifts are
  only tested). The model of the report's Section 3.3.
- `flat`: the baseline, with no descent: the encoder, latent size and head width of `latent`. Matched to
  `latent` only: `vol` and `sim3` have encoders of their own and about 3.2M parameters at 128 pixels
  (4.1M with 32 voxel channels), `flat` 6.0M, so against them the baseline is about twice as large. Besides the labels it may be given
  the pairs (`contrast`: the two views of a pair agree) and the poses (`regress`: where the top points).
  With any zoom or shift span it trains on the Sim(3) views, takes the Sim(3) test and regresses all six
  numbers of the pose.

## The ranking of resting poses

The slope loss alone never compares the energy of two poses, and a trained descent often comes to rest
with the object on a side or upside down at an energy below that of the answer. With `rank` (a weight;
`latent`, `vol`, `sim3`) the model descends at every training step as in its test, from `starts` fixed
first hypotheses (1: the view as given; 6: also laid on four sides and upside down; 14: also the eight
poses between) and from level `descend_from` on; where a descent rests further than `far` degrees from
standing, the energy there is to be above the energy at the answer. No label is used. The test of such a
run descends the same way and reads the end of lowest energy.

## Runs

| List | Configs | Report |
|---|---|---|
| `scripts/rot3d_runs.sh` | `rot3d_latent`, `rot3d_latent_distill`, and the baselines `rot3d_cnn_usual` (labels only), `rot3d_cnn_pairs` (the model's pairs and poses), `rot3d_cnn_pairs_distill` (and its self-training), `rot3d_cnn_every_pose` (labels at every tilt: the upper bar); each at 32 pixels and, with `_128`, at 128 (65,536 points per object, the pair losses decode at 32); `rot3d_latent{,_distill}_rank_128` (rank 1, six starts from the fourth level) | `results/rot3d/` |
| `scripts/rot3d_long_runs.sh` | the eight 128-pixel runs of the latent model (without and with the ranking and self-training) and the four baselines, `*_128_long`: 240,000 steps, the test every 10,000 (`eval_every`) | `results/rot3d_long/` |
| `scripts/vol3d_runs.sh` | eight `vol3d_*`; `vol3d_128` and `vol3d_distill_128` are the counterparts of `rot3d_latent{,_distill}_rank_128` | `results/vol3d/` |
| `scripts/sim3d_runs.sh` | eleven trainings `sim3d_{vol,cnn}_*_128`; the CLIP runs `clip_{b32,l14}_sim3d_128{,_probe}` are submitted by hand or by `scripts/launch_all.sh` | `results/sim3d/` |

The VLM runs (`vlm_{haiku,opus}_{rot3d,sim3d}_128{,_examples}`) are in no list; they run from a machine
with the clouds and an API key. `energen report` puts every run of this family, and the vlm and clip
runs, in one table `tables/rot3d_val.{tex,txt}`; where a run descends otherwise than blind it adds
`Blind` (what the one start through every level reads) and `Some start` (for how many views some start
found the pose, whichever end the energy picked), and Sim(3) records add accuracy beyond the spans of
tilt, zoom, shift and all three.

## Running

```bash
uv run energen data  --config configs/rot3d_latent_128.yaml                  # clouds of 65,536 points, once
uv run energen train --config configs/rot3d_latent.yaml --steps 500 --images 200   # a short check
uv sync --group vlm                                                           # once: anthropic + open-clip-torch
ANTHROPIC_API_KEY=... uv run energen vlm --config configs/vlm_haiku_rot3d_128.yaml --images 20   # costs money
uv run energen clip  --config configs/clip_b32_rot3d_128_probe.yaml           # `uv sync --group clip` installs CLIP alone
```

A run goes to `experiments/<group>/<name>/seed<k>/`: `config.yaml`, `train.log`, `metrics.jsonl`,
`checkpoints/last.pt`, then at the end `eval_val.csv`, `result.json` and, for `latent` and `vol`,
`poses.html` with `poses_fragment.html` and `clips/`. `vlm` and `clip` runs write `answers.jsonl` and
the same `eval_val.csv` and `result.json`, so `energen report` lists them beside the trained runs.

**VLM** (`vlm.py`). Claude (`vlm.model`: Haiku 5.5, or Opus 5.5 in `vlm_opus_*`) is sent every view of
the test with one question; the answer is held to one of the ten class names, and one it does not give
counts as wrong. Requests go through Anthropic's batch interface and answers are kept as they come back,
so a second start asks only what is left. `vlm.examples: 3` starts every request with three labelled
upright views of training objects of every class (the same thirty pictures each time, drawn by `seed`),
the labels a trained run has. `vlm.views: 2000` (the Opus configs) asks only that many of the views,
drawn at random by `seed`: of 31,122 (798 held-out objects x 13 tilts x 3 directions), or of 27,930 in
the Sim(3) test (x 35 conditions); `--views` asks a first part of that draw, and a later start with more
keeps those answers.

**CLIP** (`clip.py`). Pretrained encoders of pictures and text, never trained here; minutes on a Mac, or
on a GPU node with `sbatch scripts/slurm_clip.sh <config> [seed]`. Zero-shot (`clip.probe: 0`) reads the
class whose texts (`clip.prompts`) lie nearest to the view. A probe fits one linear layer on the frozen
picture features of `clip.probe` labelled views of every training object, tilted by at most
`label_tilt`; its weight penalty is the one of `clip.probe_decay` that reads best on a fifth of the
training objects left out of a first fit. OpenAI's weights need the `-quickgelu` model names. Weights are
read from `data/clip/` if `scripts/paper_suite.py prefetch-clip` put them there, else downloaded once by
`open_clip`.

## What is easy to get wrong

- There is no `energen eval` for this family. The test runs at the end of training (and every
  `eval_every` steps into `metrics.jsonl` as `val_*`) on held-out *training* objects (a fifth of every
  class, by `data.split_seed`); ModelNet10's official test objects are never used. The test objects
  and views are fixed (seed 0), the same for every run, for `vlm` and for `clip`.
- `accuracy` is the descent the config asks for (`starts`, `descend_from`); `accuracy_blind` is always
  the one start through every level, and `some_close` is the share where some start found the pose.
- The zoom and shift fields (`zoom_span`, `pose_zoom`, `zoom_unit`, `shift_span`, `pose_shift`,
  `shift_unit`, `base_scale`) are read by `sim3` and `flat` only. `latent` and `vol` ignore them, while
  `vlm` and `clip` switch to the Sim(3) test as soon as a span is set (`sim3_eval.is_sim3_config`).
- Sim(3) records have `op` (tilt, zoom, shift, joint_ood), `value` and `inside` instead of `direction`;
  their summaries are `sim3_eval.summary_sim3`. The other records split inside and outside at `split_tilt`,
  or at `label_tilt` if it is unset. With `split_tilt` set, the Sim(3) test also splits zoom at 1.3 and
  shift at 3.0 instead of at the run's own spans (`sim3d_cnn_every_pose_128`, trained on wider spans).
- Finished runs are kept only while `config.same_run` matches. A new field must drop out of
  `config.resumable` at the value older runs had (as `rank`, `far`, `starts`, `descend_from`,
  `eval_every`, the voxel and the zoom and shift fields do); the `resumable` tests in
  `tests/test_rot3d.py`, `tests/test_vol3d.py` and `tests/test_sim3d.py` check this over every config.
- On MPS, `vol.sample3d` uses its own trilinear sampler (for double backward); elsewhere `grid_sample`.
  `tests/test_vol3d.py` checks that the two agree.
- `prep.py` and `__init__.py` import no torch: the clouds are made on login nodes that cannot load it.

Tests: `tests/test_rot3d.py` (latent, flat, prep, vlm, clip), `tests/test_vol3d.py`, `tests/test_sim3d.py`;
synthetic boxes stand in for ModelNet10.
