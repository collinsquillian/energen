# ebm.data

Upright images, the kinds of change, the training pairs and the evaluation probes of the
linear latent model. The annealed model and the CNN baselines load their images through
`sources.py` and draw their own views (`ebm/annealed/warp.py`). The module list is in
`__init__.py`; downloading is `ebm/fetch.py` (`uv run energen data --config ...`).

## Look at a batch

```python
from ebm.config import Config
from ebm.data import build_data, TAGS

data = build_data(Config.from_yaml("configs/linear_supervised.yaml"), "cpu")
b = data.train.batch(0)                  # a pure function of (seed, step)
print(b.x_a.shape, b.phi_a[:4, 0].rad2deg(), b.t_ab[:4, 0].rad2deg())
v = next(iter(data.probes["val"]))       # every probe image at every eval state
print(v.x.shape, [TAGS[t] for t in v.tag[:3].tolist()])
```

`energen data` also draws `results/figures/data_<dataset>.pdf`: eight training pairs and one
validation image over the eval grid, each state tagged.

## Fields of `data:` (all listed in `configs/linear_supervised.yaml`)

| To change | Field | Example |
|---|---|---|
| Training angles | `train_states.rotation` | `{range: [[-60, 60]], step: 10}`; a gap: `[[-60, -20], [20, 60]]`; `step: null` = continuous |
| Angles evaluated | `eval_states.rotation` | `{range: [[-180, 180]], step: 5}` |
| Images per probe | `eval_images` | `2000`; `null` = all (`energen eval --full`) |
| Dataset | `dataset` | `mnist`, `fashion_mnist`, `kmnist`, `cifar10`, `stl10` |
| Resolution | `canvas` | `32`; 28-pixel images are padded to it, larger ones (STL-10) reduced to it |
| Rendering | `samples`, `smooth` | `2` and `0.5`; `1` and `0` is plain resampling, which blurs only turned views |
| Crop | `crop` | `none` (the 2D runs of the report, every config in `configs/`, and any config that does not name the field): the upright image stays square, and a zoomed-out or shifted view of a photograph shows the straight edge of the square, whose slant is the rotation; `disc`: the smoothed upright image is cut to the inscribed disc (edge fading over two pixels, `disc_crop`) before it is turned, zoomed or shifted, which removes that edge (no run of the report uses it) |

## What is easy to get wrong

- Angles are degrees in configs and radians in tensors; positive is counter-clockwise.
- Training angles are the multiples of `step` inside `range`, so upright (0) is always among
  them. An eval angle is *seen* if trained on, *interp* if inside the training range but not
  trained on, *extrap* if outside; with equal train and eval steps nothing is interp.
- In a `PairBatch`, `phi_a` is the state of view a, `t_a = -phi_a` the way back to upright
  (the landscape target) and `t_ab = phi_b - phi_a` the change from view a to view b (the
  square losses). Images are `[B, C, S, S]` in [0, 1], C = 1 grey or 3 colour.
- The split is over upright images, before any view is drawn: `test` is the official test
  set, `val` is `val_size` images held out of the official training set by `split_seed`
  (not the run seed, so every run shares it), `train` the rest. Model selection reads
  validation views tagged seen or interp only.
