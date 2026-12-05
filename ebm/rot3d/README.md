# ebm.rot3d

ModelNet10 objects seen at any 3D rotation (`family: rot3d`), with labels only near upright. The
models read a view by a descent over the pose through learned energy landscapes, wide to narrow, and
are compared with a feed-forward baseline on the same views. The same test views are also put to a
vision-language model (`family: vlm`) and to CLIP (`family: clip`). The runs and their history are in
`CLAUDE.md`; the run lists are `scripts/{rot3d,rot3d_long,vol3d,sim3d}_runs.sh`.

## Files

| File | What it holds |
|---|---|
| `prep.py` | ModelNet10 meshes to one cloud of surface points per object (numpy only) |
| `views.py` | rotations, the usual pose (`TOP`, `N1`, `N2`), `Shapes`: pictures drawn from the clouds, with optional zoom and shift |
| `model.py` | `Latent` (the latent that turns), `Flat` (the baseline), `build()` for every `rot3d.model`, the descent of latent and vol |
| `vol.py` | `VolumetricLatent` (`model: vol`): an 8 x 8 x 8 voxel latent turned by resampling, and its training step |
| `sim3.py` | `Sim3VolumetricLatent` (`model: sim3`): the voxel latent under rotation, zoom and shift; its descent, losses and test |
| `losses.py` | the training step of `latent` and `flat`; hands `vol` and `sim3` on; `total()` weighs the losses of all |
| `eval.py` | the fixed test objects and views, the test over tilts (hands Sim(3) runs on to `sim3.py`) |
| `poses.py`, `poses_template.html` | the page of where the descent leaves tilted views, by class (`poses.html`) |
| `train.py` | train, checkpoint, resume, then test once at the end |
| `vlm.py` | `energen vlm`: Claude asked for the class of every test view (batch interface, resumable) |
| `clip.py` | `energen clip`: CLIP zero-shot or a linear probe on the same views |

## Models (`rot3d.model`)

- `latent`: a latent of numbers that stay, triples and 3 x 3 blocks that turn under a fixed matrix; one
  energy per class from a head with a noise-level embedding.
- `vol`: rotation only, like `latent`, but the latent is a voxel grid turned by trilinear resampling
  and read on a cylinder about the top, so a turn of the heading by 30 degrees leaves its energy
  exactly as it was. It reuses the latent model's descent, test and pose
  page; only its training step (`vol.training_losses_vol`, with the extra loss `nce`) is its own.
- `sim3`: the voxel latent under rotation, zoom and shift (6 numbers per hypothesis). A sibling of
  `vol`, not a replacement: `vol.py` was left unchanged so that its runs stay valid. Its descent, losses
  and test live in `sim3.py`.
- `flat`: the baseline: the same encoder, a latent of the same size, a head of the same width, no descent.
  With any zoom or shift span it trains on the Sim(3) views and takes the Sim(3) test, with a 6-number
  pose head for `regress`.

## Running

```bash
uv run energen data  --config configs/rot3d_latent_128.yaml                  # clouds of 65,536 points, once
uv run energen train --config configs/rot3d_latent.yaml --steps 500 --images 200   # a short check
uv run energen clip  --config configs/clip_b32_rot3d_128.yaml
uv run energen vlm   --config configs/vlm_haiku_rot3d_128.yaml                # needs ANTHROPIC_API_KEY, costs money
```

A run goes to `experiments/<group>/<name>/seed<k>/`: `config.yaml`, `train.log`, `metrics.jsonl`,
`checkpoints/last.pt`, then at the end `eval_val.csv`, `result.json` and, for `latent` and `vol`,
`poses.html` with `poses_fragment.html` and `clips/`. `vlm` and `clip` runs write `answers.jsonl` and
the same `eval_val.csv` and `result.json`, so `energen report` lists them beside the trained runs.

## What is easy to get wrong

- There is no `energen eval` for this family. The test runs at the end of training (and every
  `eval_every` steps into `metrics.jsonl`) on held-out *training* objects; ModelNet10's official test
  objects are never used. The test objects and views are fixed (seed 0), the same for every run,
  for `vlm` and for `clip`.
- The zoom and shift fields (`zoom_span`, `pose_zoom`, `zoom_unit`, `shift_span`, `pose_shift`,
  `shift_unit`, `base_scale`) are read by `sim3` and `flat` only. `latent` and `vol` ignore them, while
  `vlm` and `clip` switch to the Sim(3) test as soon as a span is set (`sim3.is_sim3_config`).
- Sim(3) records have `op` (tilt, zoom, shift, joint_ood), `value` and `inside` instead of `direction`;
  their summaries are `sim3.summary_sim3`. The other records split inside and outside at `split_tilt`,
  or at `label_tilt` if it is unset.
- `accuracy` is the descent the config asks for (`starts`, `descend_from`); `accuracy_blind` is always
  the one start through every level, and `some_close` is the share where some start found the pose.
- Finished runs are kept only while `config.same_run` matches. A new field must drop out of
  `config.resumable` at the value older runs had; the `resumable` tests in `tests/test_rot3d.py`,
  `tests/test_vol3d.py` and `tests/test_sim3d.py` check this over every config.
- On MPS, `vol.sample3d` uses its own trilinear sampler (for double backward); elsewhere `grid_sample`.
  `tests/test_vol3d.py` checks that the two agree.
- `prep.py` and `__init__.py` import no torch: the clouds are made on login nodes that cannot load it.

Tests: `tests/test_rot3d.py` (latent, flat, prep, vlm, clip), `tests/test_vol3d.py`, `tests/test_sim3d.py`;
synthetic boxes stand in for ModelNet10.
