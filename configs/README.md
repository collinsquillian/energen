# configs/

One YAML file per run: it describes the run completely (no file includes another), and `family` picks the
model. Every field and its default is in `ebm/config.py`; the header comment of a file says what the run is
and from which config it is derived. Which script launches which config: `scripts/README.md`.

A finished run is kept only while its config matches exactly (`config.same_run`, `config.resumable`), so
renaming a field or changing a value of a config that has run starts that run afresh.

## Names

| Pattern | What it is |
|---|---|
| `linear_{supervised,less_supervised}` | the linear latent model on rotated MNIST (`family: linear`) |
| `annealed_{supervised,less_supervised}` | the annealed model, rotation, zoom and shift (`family: annealed`) |
| `cnn_linear_views`, `cnn_annealed_views[_every_pose]`, `cnn_annealed_inputs_{pose,labelled}` | plain CNN baselines matched to a model (`family: cnn`) |
| `annealed_supervised_reach<r>x[_beyond<p>]`, `cnn_annealed_inputs_pose_reach…` | the reach and share curves and their matched CNNs; `_` stands for the decimal point (`reach1_125x` = 1.125 spans, `beyond2_5` = 2.5%) |
| `<name>_{fashion,kmnist,cifar}` | `<name>` on another dataset; only `dataset`, `name` and `group` differ |
| `<name>_resnet_cifar` | the CIFAR-10 config with `annealed.net: resnet` |
| `linear_supervised_land100_cifar` | the CIFAR-10 config with `loss.land: 100` |
| `<name>_{plain,resnet}{32,64,96}_stl10`, `<name>_{32,64,96}_stl10` | the CIFAR-10 config on STL-10 at that size; changed lines are marked `STL-10` |
| `rot3d_{latent,cnn_*}[_distill][_rank][_128][_long]` | objects under 3D rotation (ModelNet10, `family: rot3d`): 32 px unless `_128`; `_long` = 240,000 steps |
| `vol3d_*` | the volumetric latent model on the same task (`rot3d.model: vol`) |
| `sim3d_*` | 3D tilt, zoom and shift at 128 px (`rot3d.model: sim3 \| flat`) |
| `clip_{b32,l14}_{rot3d,sim3d}_128[_probe]`, `vlm_{haiku,opus}_{rot3d,sim3d}_128[_examples]` | pretrained baselines on the 3D tests (`family: clip`, `vlm`); nothing is trained |

`group` sets the folder of a run: `experiments/<group>/<name>/seed<k>/`, the dataset and the kind
(`mnist/models`, `kmnist/reach`, `rot3d/long`, ...). Tests check that the other-dataset and STL-10 configs
differ from their source only as stated (`tests/test_data.py`, `tests/test_stl10.py`) and that the 3D configs
match their run lists and take a training step (`tests/test_rot3d.py`, `test_vol3d.py`, `test_sim3d.py`).
No test covers the `*_resnet_cifar` and `land100` configs.
