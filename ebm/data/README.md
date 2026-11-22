# ebm.data

Base images, kinds of change, training pairs and evaluation probes for rung 1
(rotated MNIST / Fashion-MNIST). Module overview is in `__init__.py`.

All commands run from `energen/`. `uv run` uses the shared course environment;
with that environment activated the same commands work without the prefix.

## Commands

**Download a dataset and draw the sanity figure** (once per dataset):

```bash
uv run energen data --config configs/rung1_mnist.yaml
```

Prints the split sizes (train 55000, val 5000, test 10000) and class counts, and
writes `results/figures/data_mnist.pdf`: eight training pairs with their states
and transformations, and one validation image over the eval grid with each state
tagged seen / interp / extrap. Add `--no-figure` to only download.

**Run the tests** (synthetic images, no download needed, under a second):

```bash
uv run pytest -q
uv run pytest -q -k "rotation or mask"     # a subset by name
```

One test runs on every device that is available (cpu, mps, cuda) and checks that
it sees the same batch as the CPU.

**Build the data through the run entry point:**

```bash
uv run energen run --config configs/rung1_mnist.yaml --name smoke
```

Logs the device, the number of training images and steps per epoch, and for each
probe the number of images, states and tags, e.g.
`probe val: 2000 images x 72 states (13 seen, 12 interp, 47 extrap)`.

**Look at batches directly** (in `uv run python`, or a notebook on the course
environment):

```python
from ebm.config import Config
from ebm.data import build_data, TAGS
from ebm.utils import pick_device

cfg = Config.from_yaml("configs/rung1_mnist.yaml")
data = build_data(cfg, pick_device())

b = data.train.batch(0)                  # training pairs: a pure function of (seed, step)
print(b.x_a.shape, b.x_b.shape, b.y[:4].tolist())
print(b.phi_a[:4, 0].rad2deg(), b.t_ab[:4, 0].rad2deg())

v = next(iter(data.probes["val"]))       # eval views: every image at every eval state
print(v.x.shape, [TAGS[t] for t in v.tag[:3].tolist()])
```

**On the cluster** (not yet run there): `uv sync` from the repo root and
download on the login node, since the data root is on the shared filesystem,
then run the tests on a GPU node. `--no-sync` keeps `uv` off the network there.

```bash
uv run energen data --config configs/rung1_mnist.yaml --no-figure
srun -p gpu --gres=gpu:1 uv run --no-sync pytest -q
```

## Changing the data

Everything is a field under `data:` in the config; `configs/rung1_mnist.yaml`
lists all of them. Copy it and edit the copy.

| To change | Field | Example |
|---|---|---|
| Training range of angles | `train_states.rotation.range` | `[[-90, 90]]`, or with a gap `[[-60, -20], [20, 60]]` |
| Density of training angles | `train_states.rotation.step` | `10`, `5`, `1`; `null` = continuous |
| Angles evaluated | `eval_states.rotation` | `{range: [[-180, 180]], step: 1}` |
| Images per probe | `eval_images` | `2000`; `null` = all (use for final test numbers) |
| Dataset | `dataset` | `mnist`, `fashion_mnist` |
| Circular mask | `mask` | `circular`, `none` |

Angles are in degrees in the config and radians in tensors; positive is
counter-clockwise. Training angles are the multiples of `step` inside `range`,
so upright (0) is always among them. An eval angle is *seen* if it is trained
on, *interp* if it lies inside the training range but is not trained on, and
*extrap* if it lies outside; with equal train and eval steps nothing is interp.

## What a training batch holds

Two views, `a` and `b`, of the same images (`PairBatch` in `pairs.py`):

| Field | Shape | Meaning |
|---|---|---|
| `x_a`, `x_b` | `[B, 1, 32, 32]` | the two views, in [0, 1] |
| `phi_a`, `phi_b` | `[B, n]` | state of each view; 0 = upright; `n` = kinds of change (1 at rung 1) |
| `t_a`, `t_b` | `[B, n]` | from each view back to upright: `-phi_a`, `-phi_b` |
| `t_ab` | `[B, n]` | from view a to view b: `phi_b - phi_a = t_a - t_b` |
| `y`, `idx` | `[B]` | label; index into the base images |

The square losses use the pair and `t_ab`. The landscape loss uses each view on
its own, with target `(t_a, c_y)` or `(t_b, c_y)`.

## Splits

The split is over base images, before any view is rendered. `test` is the
official test set, `val` is 5000 images (500 per class) held out from the
official train set by `split_seed`, and `train` is the remaining 55000. Model
selection uses validation views tagged seen or interp only; extrap validation
accuracy is logged but not selected on.
