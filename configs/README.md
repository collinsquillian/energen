# configs/

One YAML file per run (171): it describes the run completely (no file includes another), and `family` picks the
model (`linear | annealed | cnn | rot3d | vlm | clip`). Every field and its default is in `ebm/config.py`; the header
comment of a file says what the run is and from which config it is derived. Which script launches which config:
`scripts/README.md`. A run is kept in `experiments/<group>/<name>/seed<k>/`; `group` is the dataset and the kind
(`mnist/models`, `kmnist/reach`, `stl10/baselines`, `rot3d/sim3d`, ...).

A finished run is kept only while its config matches exactly (`config.same_run`, `config.resumable`), so renaming a
field or changing a value of a config that has run starts that run afresh.

## Names

`_` stands for a decimal point in a number (`reach1_125x` = 1.125, `beyond2_5` = 2.5%).

| Name | What it is |
|---|---|
| `linear_supervised`, `linear_less_supervised` | the linear latent model, rotation only, on MNIST; supervised = labels, states and changes given; less supervised = none of them, classes read from 1,000 labelled upright exemplars (`family: linear`) |
| `annealed_supervised`, `annealed_less_supervised` | the annealed model, rotation, zoom and shift, on MNIST; less supervised = pose withheld, training views near upright (`family: annealed`) |
| `cnn_linear_views` | baseline of the linear model: its encoder and one linear layer, on both views of its pairs, its 30 epochs (`family: cnn`) |
| `cnn_annealed_views` | baseline of the annealed model: its network with one noise level, on its views, its 36,000 steps |
| `cnn_annealed_views_every_pose` | the same, trained on every tested pose (the oracle) |
| `cnn_annealed_inputs_pose` | trained on what the annealed network is shown (`cnn.train_on: inputs`): labels within the spans, a pose head on every input (`cnn.outside: pose`) |
| `cnn_annealed_inputs_labelled` | the same with every input labelled (`cnn.outside: label`) |
| `annealed_supervised_reach<r>x` | reach curve: no input of the network further from upright than r x the spans (`annealed.reach`); r = 1, 1.125, ..., 2, 2.5 |
| `annealed_supervised_reach2x_beyond<p>` | share curve at reach 2: exactly p% of the noised inputs beyond the spans (`annealed.beyond`); p = 0, 1, 2.5, 5, 10, 15, 50 |
| `cnn_annealed_inputs_pose_reach1x`, `..._reach2x_beyond50` | the matched pose CNN at the two ends of the curves |
| `<name>_fashion`, `<name>_kmnist`, `<name>_cifar` | `<name>` on FashionMNIST, KMNIST, CIFAR-10; only `dataset`, `name` and `group` differ. Every set has the four models and five baselines; KMNIST also has both curves and their two CNNs |
| `<name>_resnet_cifar` | the CIFAR-10 config with `annealed.net: resnet` (the annealed model in both regimes and its four CNNs) |
| `linear_supervised_land100_cifar` | the CIFAR-10 config with `loss.land: 100` |
| `<name>_{plain,resnet}{32,64,96}_stl10` | the annealed model (both regimes) and its two view CNNs on STL-10 at 32, 64, 96 pixels, with either network |
| `<name>_{32,64,96}_stl10` | the linear model (both regimes) and its CNN on STL-10; each STL-10 config is its CIFAR-10 config with the lines marked `STL-10` changed |
| `rot3d_latent[_distill][_rank]`, `rot3d_cnn_{usual,pairs,pairs_distill,every_pose}` | ModelNet10 objects under 3D rotation (`family: rot3d`), 32 px; `_128` = 128 px; `_distill` = self-training on pairs; `_rank` = ranking of resting poses, six starts; `_long` = the eight 128-px runs at 240,000 steps. CNNs: labels only (`usual`), the model's pairs and poses (`pairs`), labels at every tilt (`every_pose`) |
| `vol3d_128`, `vol3d_distill_*` | the volumetric latent model on the same task (`rot3d.model: vol`), without and with self-training, and its variants (`_32`, `_decode64`, `_nce_only`, `_rank_only`, `_wide`, `_long`) |
| `sim3d_vol_*_128` | 3D rotation, zoom and shift (`rot3d.model: sim3`): `extrap` (pair views within the label spans; zoom and shift beyond are only tested), `sim3d_vol_extrap_128_long` (the same at 72,000 steps instead of 24,000), `nce_only` (no ranking loss), `nodistill`, `fullpose` (pair views over the whole tested range), `wide` (32 voxel channels) |
| `sim3d_cnn_*_128` | its feed-forward baselines (`rot3d.model: flat`): `usual` (labels within the spans), `pairs` (+ pairs: contrast and pose regression), `spans` (`pairs` + self-training), `fullpose` (`spans` with pair views over the whole range), `every_pose` (labels at every tested pose) |
| `clip_{b32,l14}_{rot3d,sim3d}_128[_probe]` | CLIP ViT-B/32 or ViT-L/14 on the 3D tests, zero-shot or `_probe` = a linear layer on frozen features (`family: clip`); nothing is trained |
| `vlm_{haiku,opus}_{rot3d,sim3d}_128[_examples]` | Claude Haiku 5.5 or Opus 5.5 asked for the class (`family: vlm`); `_examples` = three labelled upright views per class first; Opus on 2,000 of the views |

Run by hand (`energen clip`, `energen vlm`): the eight `clip_*_rot3d_128*` and `vlm_*_rot3d_128*`, which are in no
run list, and the four `vlm_*_sim3d_128*`, which `scripts/paper_suite.py` only reports.

## Names in the report

What the final report (`writing/report/`) calls each run, as the report's analysis code reads them
(`analysis/build/`, `analysis/collect.py`). Means of three seeds (one for the Claude run). Figure numbers as built now.

| In the report | Runs |
|---|---|
| Linear model, supervised prototypes | `linear_supervised{,_fashion,_kmnist,_cifar}` (Table 1, Fig. 6) |
| Linear model, exemplar read-out; the "self-supervised" regime | `linear_less_supervised{,_fashion,_kmnist,_cifar}` (Table 1, Figs. 5, 6) |
| CNN (same views), linear model: classification layer, exemplar read-out | `cnn_linear_views{,_fashion,_kmnist,_cifar}`; the exemplar row is the same runs read against 1,000 upright exemplars by `analysis/measure/image_runs.py` (Table 1, Fig. 5) |
| Annealed model: without descent, one descent, four starts | `annealed_supervised{,_fashion,_kmnist}`, `annealed_supervised_resnet_cifar` (Table 2, Figs. 7, 9c, 11) |
| Annealed model trained without the pose ("pose withheld") | `annealed_less_supervised{,_fashion,_kmnist}`, `annealed_less_supervised_resnet_cifar` (Table 2) |
| CNN (same views), 2D | `cnn_annealed_views{,_fashion,_kmnist}`, `cnn_annealed_views_resnet_cifar` (Table 2, Figs. 7, 9c) |
| CNN (oracle), 2D | `cnn_annealed_views_every_pose{,_fashion,_kmnist}`, `cnn_annealed_views_every_pose_resnet_cifar` (Table 2, Figs. 7, 9c) |
| Limit of the noise | `annealed_supervised_reach{1x,1_25x,1_5x,2x}`, MNIST only (Fig. 8a) |
| STL-10 photographs | `annealed_supervised_resnet{32,64,96}_stl10`, `annealed_less_supervised_resnet*_stl10`, `annealed_supervised_plain*_stl10` ("plain network"), `cnn_annealed_views_resnet*_stl10`, `cnn_annealed_views_every_pose_resnet*_stl10` (Figs. 8b, 9c) |
| Volumetric model, 72k steps (the model of the report) | `sim3d_vol_extrap_128_long` (Table 3, Figs. 9, 10, 11) |
| Volumetric model, 24k steps | `sim3d_vol_extrap_128` (Table 3) |
| ... without the ranking loss | `sim3d_vol_nce_only_128` (Table 3, Fig. 9b) |
| CNN (same views), 3D | `sim3d_cnn_usual_128` (Table 3, Figs. 9, 10) |
| CNN (oracle), 3D | `sim3d_cnn_every_pose_128` (Table 3, Figs. 9, 10) |
| CNN (pairs) | `sim3d_cnn_spans_128`, not `sim3d_cnn_pairs_128` (Table 3, Figs. 9a, 10) |
| CLIP ViT-L/14, linear probe | `clip_l14_sim3d_128_probe` (Table 3, Fig. 9a) |
| Claude Opus 5.5, 30 examples | `vlm_opus_sim3d_128_examples`, run from the Mac and kept in `experiments/rot3d/sim3d/` (Table 3, Fig. 9a) |

The CIFAR-10 column of every annealed row is the residual network (`*_resnet_cifar`); the plain `annealed_*_cifar`
runs are not in the report. `analysis/build/numbers_results.py` also reads `sim3d_vol_nodistill_128`, `sim3d_vol_fullpose_128`
and `sim3d_cnn_fullpose_128`, but no number of theirs is printed.

## Training the report's runs again

Each config is exactly the run the report reads: `config.same_run` holds between every current config and the
saved `config.yaml` of its run, for every seed, 2D and 3D. The 2D runs were trained on the square image, so the
2D configs say `data.crop: none`; `disc` (the upright image cut to the disc before it is changed, see
`ebm/data/README.md`) is an option no run of the report uses.

```bash
uv run energen train --config configs/annealed_supervised.yaml --seed 0      # seeds 0 1 2
uv run energen eval --run annealed_supervised                         # cnn_*, linear_* and annealed_*
uv run energen eval --run annealed_supervised --starts 4 --pick sum   # annealed_* only
```

On a cluster the launch scripts do this for every run of the report (`scripts/README.md`).

## Tests

`tests/test_data.py` and `tests/test_stl10.py` check that the other-dataset, `_resnet_cifar`, `land100` and STL-10
configs differ from their source only as stated; `tests/test_cnn.py` that a 2D baseline reads what its model reads;
`tests/test_rot3d.py`, `test_vol3d.py` and `test_sim3d.py` that the 3D configs match their run lists, that their
variants differ only as named, that the 3D baselines are matched to their model, and that every `rot3d_*`,
`vol3d_*` and `sim3d_*` config takes a training step.
