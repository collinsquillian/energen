from __future__ import annotations

import copy
import math
import re
from pathlib import Path

import pytest
import torch
import yaml

from conftest import devices, rotation_set, sampler, synthetic
from ebm.config import Config, DataConfig, StateSpec, resumable, same_run
from ebm.data import EXTRAP, INTERP, SEEN, Rotation, StateSet, build_data, disc_crop, disc_mask, load_images, render
from ebm.data.sources import stratified_sample
from ebm.utils import generator

ROOT = Path(__file__).resolve().parent.parent


def small_config(**data) -> Config:
    fields = dict(val_size=100, batch_size=32, eval_images=50, eval_batch_size=64)
    return Config(data=DataConfig(**{**fields, **data}))


def images(n: int = 64, size: int = 32) -> torch.Tensor:
    return synthetic(n, size, 0)[0].unsqueeze(1)


def at(x: torch.Tensor, degrees: float, mask=None, **how) -> torch.Tensor:
    phi = torch.full((len(x), 1), math.radians(degrees))
    return render(x, phi, [Rotation()], mask, **how)


# --- rendering ---------------------------------------------------------------

def test_zero_state_is_the_original():
    x = images()
    assert torch.allclose(at(x, 0), x / 255, atol=1e-5)


@pytest.mark.parametrize("quarter_turns", [1, 2, 3])
def test_positive_rotation_is_counter_clockwise(quarter_turns):
    x = images()
    want = torch.rot90(x / 255, quarter_turns, dims=(-2, -1))   # rot90 turns counter-clockwise
    assert torch.allclose(at(x, 90 * quarter_turns), want, atol=1e-5)


def test_no_angle_is_sharper_than_another():
    x = torch.zeros(64, 1, 32, 32, dtype=torch.uint8)          # thin lines: the detail that resampling blurs
    g = torch.Generator().manual_seed(0)
    for i in range(64):
        for row, col in torch.randint(8, 24, (3, 2), generator=g).tolist():
            x[i, 0, row, 6:26] = 255
            x[i, 0, 6:26, col] = 255
    energy = lambda v: v.pow(2).sum((1, 2, 3)).mean().item()     # the same at every angle unless blur differs
    plain = [energy(at(x, a)) / energy(at(x, 0)) for a in (2, 10, 45)]
    assert max(plain) < 0.85                                     # one sample per pixel: only the unrotated view is exact
    alike = dict(samples=2, smooth=0.5)
    even = [energy(at(x, a, **alike)) / energy(at(x, 0, **alike)) for a in (0.5, 2, 10, 45, 90)]
    assert max(abs(r - 1) for r in even) < 0.03
    assert torch.allclose(at(x, 90, **alike), torch.rot90(at(x, 0, **alike), 1, dims=(-2, -1)), atol=1e-5)


def test_mask_shows_the_same_content_at_every_angle():
    x, mask = images(), disc_mask(32)
    mass = lambda m: torch.stack([at(x, a, m).sum((1, 2, 3)) for a in range(0, 360, 15)])
    masked, bare = mass(mask), mass(None)
    spread = lambda m: ((m.max(0).values - m.min(0).values) / m[0]).max().item()
    assert (at(x, 33, mask) * (1 - mask)).abs().max() == 0
    assert spread(masked) < 0.01       # nothing leaves the disc
    assert spread(bare) > 0.05         # corners leave the frame


# --- states ------------------------------------------------------------------

def test_grid_holds_multiples_of_the_step():
    assert rotation_set(-60, 60, 10).points.tolist() == [float(a) for a in range(-60, 61, 10)]
    assert rotation_set(-60, 60, 7).points.tolist() == [float(a) for a in range(-56, 57, 7)]
    assert rotation_set(-60, 60, 0.5).points.numel() == 241


def test_full_circle_counts_each_rotation_once():
    points = rotation_set(-180, 180, 5).points
    assert len(points) == 72 and points[0] == -180 and points[-1] == 175


def test_samples_stay_in_the_set():
    g = generator(0)
    grid = rotation_set(-60, 60, 10)
    assert torch.isin(grid.sample(1000, g), grid.points).all()
    assert grid.sample(1000, g).unique().numel() == 13
    gap = StateSet(StateSpec([[-60, -20], [20, 60]]), Rotation.period).sample(1000, g)
    assert ((gap.abs() >= 20) & (gap.abs() <= 60)).all() and (gap < 0).any() and (gap > 0).any()


def test_tags_against_a_training_grid():
    train, grid = rotation_set(-60, 60, 10), rotation_set(-180, 180, 5).points
    assert train.tag(grid).bincount().tolist() == [13, 12, 47]
    assert train.tag(torch.tensor([0., 5., 60., 65., 300., 355., 180.])).tolist() == \
        [SEEN, INTERP, SEEN, EXTRAP, SEEN, INTERP, EXTRAP]


def test_tags_against_continuous_training():
    whole = rotation_set(-60, 60, None).tag(rotation_set(-180, 180, 5).points)
    assert whole.bincount(minlength=3).tolist() == [25, 0, 47]
    gap = StateSet(StateSpec([[-60, -20], [20, 60]]), Rotation.period)
    assert gap.tag(torch.tensor([-40., 0., 90.])).tolist() == [SEEN, INTERP, EXTRAP]


# --- splits ------------------------------------------------------------------

def test_stratified_sample_is_balanced_sorted_and_seeded():
    y = torch.arange(1000) % 10
    idx = stratified_sample(y, 105, generator(3))
    assert sorted(y[idx].bincount().tolist()) == [10] * 5 + [11] * 5
    assert (idx[1:] > idx[:-1]).all()
    assert torch.equal(idx, stratified_sample(y, 105, generator(3)))
    assert not torch.equal(idx, stratified_sample(y, 105, generator(4)))


def test_train_and_val_partition_the_official_train_set(official):
    cfg = small_config().data
    train, val, test = (load_images(cfg, s) for s in ("train", "val", "test"))
    assert (len(train), len(val), len(test)) == (500, 100, 100)
    assert val.y.bincount().tolist() == [10] * 10
    assert train.x.shape[1:] == (1, 32, 32) and train.x.dtype == torch.uint8
    both = torch.cat([train.x, val.x]).flatten(1)
    full = torch.nn.functional.pad(synthetic(600, 28, 1)[0], (2, 2, 2, 2)).flatten(1)
    assert both.unique(dim=0).shape == full.unique(dim=0).shape == (600, 1024)
    assert torch.equal(both.unique(dim=0), full.unique(dim=0))


def test_split_ignores_the_run_seed_and_follows_split_seed(official):
    same = [load_images(small_config().data, "val").x for _ in range(2)]
    other = load_images(small_config(split_seed=1).data, "val").x
    assert torch.equal(*same) and not torch.equal(same[0], other)


# --- training pairs ----------------------------------------------------------

def test_pair_batch_contract():
    s = sampler()
    b = s.batch(0)
    assert b.x_a.shape == b.x_b.shape == (32, 1, 32, 32) and b.x_a.dtype == torch.float32
    assert b.x_a.min() >= 0 and b.x_a.max() <= 1
    assert b.phi_a.shape == b.phi_b.shape == b.t_ab.shape == (32, 1)
    assert torch.equal(b.t_ab, b.phi_b - b.phi_a)
    assert torch.equal(b.t_a, -b.phi_a) and torch.equal(b.t_b, -b.phi_b)
    assert torch.allclose(b.t_ab, b.t_a - b.t_b)
    assert torch.equal(b.y, s.images.y[b.idx])
    degrees = torch.rad2deg(torch.cat([b.phi_a, b.phi_b]))
    assert (degrees.abs() <= 60 + 1e-3).all()
    assert torch.allclose(degrees / 10, (degrees / 10).round(), atol=1e-4)


def test_views_are_related_by_t_ab():
    b = sampler().batch(0)
    moved = b.t_ab.abs().squeeze(1) > 0.3
    carried = render(b.x_a * 255, b.t_ab, [Rotation()], disc_mask(32))   # x_a turned by t_ab
    rmse = lambda a, c: (a - c)[moved].pow(2).mean().sqrt().item()
    assert rmse(carried, b.x_b) < 0.2 * rmse(b.x_a, b.x_b)


def test_each_view_returns_to_upright_by_its_own_t():
    s = sampler()
    b = s.batch(0)
    upright = render(s.images.x[b.idx], torch.zeros_like(b.phi_a), [Rotation()], disc_mask(32))
    moved = b.phi_a.abs().squeeze(1) > 0.3
    back = render(b.x_a * 255, b.t_a, [Rotation()], disc_mask(32))
    rmse = lambda a, c: (a - c)[moved].pow(2).mean().sqrt().item()
    assert rmse(back, upright) < 0.2 * rmse(b.x_a, upright)


def test_batches_are_a_function_of_seed_and_step():
    a, b = sampler(seed=0), sampler(seed=0)
    for step in (0, 5, 6, 13):                      # 6 steps per epoch: crosses epochs
        a.batch(step)
    late = b.batch(13)                              # b jumps straight to step 13, as on resume
    assert torch.equal(a.batch(13).x_a, late.x_a) and torch.equal(a.batch(13).phi_b, late.phi_b)
    assert not torch.equal(sampler(seed=1).batch(13).phi_a, late.phi_a)


def test_an_epoch_visits_each_image_at_most_once_in_a_new_order():
    s = sampler()
    epoch = lambda e: torch.cat([s.batch(e * s.steps_per_epoch + i).idx
                                 for i in range(s.steps_per_epoch)])
    first, second = epoch(0), epoch(1)
    assert first.unique().numel() == len(first) == 192
    assert not torch.equal(first, second)


def test_continuous_states_cover_the_range():
    phi = torch.rad2deg(torch.cat([sampler(step=None).batch(i).phi_a for i in range(6)]))
    assert (phi.abs() <= 60).all() and phi.unique().numel() > 150


# --- probes ------------------------------------------------------------------

def test_probe_is_every_image_at_every_state(official):
    data = build_data(small_config())
    probe = data.probes["val"]
    batches = list(probe)
    idx, phi, tag = (torch.cat([getattr(b, k) for b in batches]) for k in ("idx", "phi", "tag"))
    assert len(probe) == len(idx) == 50 * 72
    assert (idx.bincount()[probe.idx] == 72).all()
    assert probe.images.y[probe.idx].bincount().tolist() == [5] * 10
    assert tag.bincount().tolist() == [50 * 13, 50 * 12, 50 * 47]
    assert torch.equal(phi[:72], probe.states) and phi[0, 0] == pytest.approx(-math.pi)
    again = torch.cat([b.x for b in probe])
    assert torch.equal(torch.cat([b.x for b in batches]), again)


def test_probe_uses_all_images_when_uncapped(official):
    data = build_data(small_config(eval_images=None))
    assert [len(p.idx) for p in data.probes.values()] == [500, 100, 100]


# --- config and devices ------------------------------------------------------

def test_supervised_yaml_spells_out_the_defaults():
    assert Config.from_yaml(ROOT / "configs/linear_supervised.yaml").data == DataConfig()


def listed(runs: str) -> list[str]:
    """The run names of scripts/<runs>_runs.sh."""
    return re.sub(r"#[^\n]*", "", re.search(r"RUNS=\(([^)]*)\)", (ROOT / f"scripts/{runs}_runs.sh").read_text()).group(1)).split()


@pytest.mark.parametrize("name, dataset, suffix", [(name.removesuffix("_" + suffix), dataset, suffix)
                                                   for dataset, suffix in (("fashion_mnist", "fashion"), ("kmnist", "kmnist"), ("cifar10", "cifar"))
                                                   for name in listed(suffix)])
def test_other_dataset_config_differs_from_mnist_only_in_dataset(name, dataset, suffix):
    assert name in listed("paper")                                            # another dataset runs nothing MNIST does not
    mnist = Config.from_yaml(ROOT / f"configs/{name}.yaml").to_dict()
    other = Config.from_yaml(ROOT / f"configs/{name}_{suffix}.yaml").to_dict()
    assert (other.pop("name"), other["data"].pop("dataset")) == (f"{name}_{suffix}", dataset)
    assert (mnist.pop("group").split("/"), other.pop("group").split("/")[0]) == (["mnist", mnist_kind(name)], suffix)
    mnist.pop("name"), mnist["data"].pop("dataset")
    assert other == mnist


@pytest.mark.parametrize("name, field, value", [
    *((f"{base}_resnet_cifar", "annealed.net", "resnet") for base in ("annealed_supervised", "annealed_less_supervised", "cnn_annealed_views",
                                                                    "cnn_annealed_views_every_pose", "cnn_annealed_inputs_pose",
                                                                    "cnn_annealed_inputs_labelled")),
    ("linear_supervised_land100_cifar", "loss.land", 100.0)])
def test_a_cifar_variant_differs_from_its_cifar_config_only_in_the_field_its_name_says(name, field, value):
    """The *_resnet_cifar runs are the CIFAR-10 column of the report; they are in no *_runs.sh list, so the test above misses them."""
    variant = Config.from_yaml(ROOT / f"configs/{name}.yaml")
    base = Config.from_yaml(ROOT / f"configs/{name.replace('_resnet', '').replace('_land100', '')}.yaml")
    section, leaf = field.split(".")
    assert getattr(getattr(variant, section), leaf) == value != getattr(getattr(base, section), leaf)
    base.set(field, value)
    base.name = name
    assert variant == base


def mnist_kind(name: str) -> str:
    return "beyond" if "_beyond" in name else "reach" if "_reach" in name else "baselines" if name.startswith("cnn_") else "models"


def test_every_run_of_every_list_is_kept_in_a_group_of_its_dataset():
    for f in sorted((ROOT / "scripts").glob("*_runs.sh")):
        for name in listed(f.name.removesuffix("_runs.sh")):
            group = Config.from_yaml(ROOT / f"configs/{name}.yaml").group
            dataset = "rot3d" if name.startswith(("rot3d_", "vol3d_", "sim3d_")) else next((s for s in ("fashion", "kmnist", "cifar", "stl10") if name.endswith("_" + s)), "mnist")
            assert group.split("/")[0] == dataset and len(group.split("/")) == 2, (name, group)


def test_a_field_is_set_by_its_dotted_name():
    cfg = Config.from_yaml(ROOT / "configs/linear_supervised.yaml")
    cfg.set("loss.land", 10), cfg.set("annealed.contrast", 0.1), cfg.set("group", "sweeps/mnist"), cfg.set("annealed.beyond", None)
    assert (cfg.loss.land, cfg.annealed.contrast, cfg.group, cfg.annealed.beyond) == (10.0, 0.1, "sweeps/mnist", None)
    assert isinstance(cfg.loss.land, float)                                   # as a YAML file would give it
    for name in ("loss.lnad", "lss.land", "loss", "loss.land.more", "run_dir"):
        with pytest.raises(ValueError, match="no field"):
            cfg.set(name, 1)


def test_every_weight_of_the_sweep_is_a_field_of_its_config():
    text = (ROOT / "scripts/slurm_sweep.sh").read_text()
    lines = re.findall(r'^  "([\w]+)\|([\w.]+)\|([\d. ]+)"', text, re.M)
    assert len(lines) == 15
    for config, name, values in lines:
        suffixes = ("",) if config.startswith("rot3d_") else ("", "_fashion", "_kmnist", "_cifar")
        for suffix in suffixes:
            cfg = Config.from_yaml(ROOT / f"configs/{config}{suffix}.yaml")
            now = getattr(getattr(cfg, name.split(".")[0]), name.split(".")[1])
            assert now > 0 and now not in map(float, values.split()), (config, name)   # a weight that is on, at other values
            cfg.set(name, float(values.split()[0]))


def test_unknown_data_key_raises(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("data: {datset: mnist}\n")
    with pytest.raises(TypeError):
        Config.from_yaml(path)


@pytest.mark.parametrize("device", devices())
def test_every_device_sees_the_same_data(device):
    want, got = sampler().batch(7), sampler(device=device).batch(7)
    assert got.x_a.device.type == device
    assert torch.equal(want.idx, got.idx.cpu()) and torch.equal(want.phi_a, got.phi_a.cpu())
    assert torch.allclose(want.x_a, got.x_a.cpu(), atol=1e-4)
    assert torch.allclose(want.x_b, got.x_b.cpu(), atol=1e-4)


# --- what runs on the login node ----------------------------------------------

def test_the_command_line_and_the_download_load_nothing_heavy(tmp_path):
    """A login node often cannot load torch; reading a config and fetching a dataset must not need it."""
    import subprocess, sys
    code = ("import sys, ebm.cli, ebm.fetch; from ebm.config import Config; "
            f"print(Config.from_yaml({str(ROOT / 'configs/annealed_supervised.yaml')!r}).name); "
            "print([m for m in ('torch', 'torchvision', 'pandas', 'numpy', 'matplotlib') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=tmp_path).stdout
    assert out.split() == ["annealed_supervised", "[]"], out


def test_data_command_downloads_where_torch_cannot_be_loaded(tmp_path, monkeypatch, capsys):
    import sys
    from ebm import fetch as f
    from ebm.cli import main

    asked = []
    monkeypatch.setattr(f, "fetch", lambda name, root: asked.append((name, root)) or True)
    monkeypatch.setitem(sys.modules, "ebm.data", None)          # importing it now fails, as with a torch that cannot load
    main(["data", "--config", str(ROOT / "configs/linear_supervised.yaml")])
    out = capsys.readouterr().out
    assert asked == [("mnist", "./data")] and "downloaded" in out and "torch cannot be loaded here" in out


def test_datasets_are_fetched_without_torch_and_only_whole(tmp_path, monkeypatch):
    import gzip, hashlib
    from ebm import fetch as f

    mirror, files = tmp_path / "mirror", {}
    mirror.mkdir()
    for i, name in enumerate(("images", "labels")):
        blob = gzip.compress(bytes([i]) * 100)
        (mirror / f"{name}.gz").write_bytes(blob)
        files[name] = hashlib.md5(blob).hexdigest()
    source = lambda sums: {"toy": ("Toy", ["file:///nowhere/", mirror.as_uri() + "/"], sums)}
    monkeypatch.setattr(f, "SOURCES", source(files))
    assert not f.present("toy", tmp_path / "data")
    assert f.fetch("toy", tmp_path / "data") is True             # the first address fails, the second serves
    raw = tmp_path / "data/Toy/raw"
    assert (raw / "labels").read_bytes() == bytes([1]) * 100 and f.present("toy", tmp_path / "data")
    assert f.fetch("toy", tmp_path / "data") is False            # nothing to do the second time
    assert not list(raw.glob("*.part"))

    monkeypatch.setattr(f, "SOURCES", source({**files, "labels": "0" * 32}))
    with pytest.raises(RuntimeError, match="checksum"):
        f.fetch("toy", tmp_path / "other")
    assert not (tmp_path / "other/Toy/raw/labels").exists() and not f.present("toy", tmp_path / "other")
    with pytest.raises(ValueError, match="dataset must be one of"):
        f.fetch("cifar", tmp_path)


@pytest.mark.skipif(__import__("shutil").which("curl") is None, reason="no curl here")
def test_curl_downloads_where_python_cannot(tmp_path, monkeypatch):
    import gzip, hashlib, urllib.error, urllib.request
    from ebm import fetch as f

    mirror = tmp_path / "mirror"
    mirror.mkdir()
    blob = gzip.compress(b"x" * 100)
    (mirror / "images.gz").write_bytes(blob)
    monkeypatch.setattr(f, "SOURCES", {"toy": ("Toy", [mirror.as_uri() + "/"], {"images": hashlib.md5(blob).hexdigest()})})

    def refuse(*args, **kwargs):
        raise urllib.error.URLError("certificate verify failed")
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    assert f.fetch("toy", tmp_path / "data") is True
    assert (tmp_path / "data/Toy/raw/images").read_bytes() == b"x" * 100


def test_data_command_downloads_where_torch_fails_with_an_os_error(monkeypatch, capsys):
    import sys
    from ebm import fetch as f
    from ebm.cli import main

    class Unloadable:                                           # as libtorch_cpu.so: failed to map segment
        def __getattr__(self, name):
            raise OSError("libtorch_cpu.so: failed to map segment from shared object")
    monkeypatch.setattr(f, "fetch", lambda name, root: True)
    monkeypatch.setitem(sys.modules, "ebm.data", Unloadable())
    main(["data", "--config", str(ROOT / "configs/linear_supervised_kmnist.yaml")])
    assert "torch cannot be loaded here" in capsys.readouterr().out


def test_fetch_runs_as_a_script_without_the_package():
    import subprocess, sys
    out = subprocess.run([sys.executable, "-I", str(ROOT / "ebm/fetch.py"), "--help"],
                         capture_output=True, text=True, check=True).stdout
    assert "kmnist" in out and "fashion_mnist" in out and "cifar10" in out and "stl10" in out


# --- the upright image is cut to the disc before it is changed ----------------

def test_the_crop_cuts_the_upright_image_before_it_is_turned():
    x, disc, crop = torch.full((4, 1, 32, 32), 255, dtype=torch.uint8), disc_mask(32), disc_crop(32)
    assert (crop * (1 - disc)).max() == 0 and crop.max() == 1 and 0.85 < crop.sum() / disc.sum() < 0.9
    still = at(x, 0, crop=crop, samples=2, smooth=0.5)
    assert (still * (1 - disc)).abs().max() < 0.1          # a pixel past the rim is the mean of 2 x 2 points near it
    assert (still - crop).abs().max() < 0.1 and (still - crop).abs().mean() < 0.02
    assert at(x, 0, samples=2, smooth=0.5).mean() > 0.95   # left square, the corners are still there
    # turned, a disc is the same picture; a square is not
    assert (at(x, 45, crop=crop, samples=2) - at(x, 0, crop=crop, samples=2)).abs().mean() < 0.004
    assert (at(x, 45, samples=2) - at(x, 0, samples=2)).abs().mean() > 0.03


def test_build_data_takes_the_crop_from_the_config(official):
    cfg = small_config()                                   # none, as the report's runs
    assert build_data(cfg).train.renderer.crop is None
    cfg = small_config(crop="disc")
    data = build_data(cfg)
    assert torch.equal(data.train.renderer.crop, disc_crop(cfg.data.canvas))
    assert all(probe.renderer is data.train.renderer for probe in data.probes.values())
    cfg.data.crop = "square"
    with pytest.raises(ValueError, match="crop"):
        build_data(cfg)


def test_every_config_that_draws_views_of_images_names_the_crop_of_the_reports_runs():
    """The 2D runs of the report were trained on the square image; configs/ names that setting, so it retrains them."""
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        cfg = Config.from_yaml(path)
        if cfg.family in ("linear", "annealed") or (cfg.family == "cnn" and cfg.data.dataset != "modelnet10"):
            assert "crop" in yaml.safe_load(path.read_text())["data"] and cfg.data.crop == "none", path.name


def test_a_run_saved_without_the_crop_is_the_run_of_its_config_and_not_of_the_cropped_one():
    for name in ("annealed_supervised_cifar", "linear_supervised", "cnn_annealed_views", "cnn_linear_views"):
        new = Config.from_yaml(ROOT / f"configs/{name}.yaml").to_dict()
        old = copy.deepcopy(new)
        del old["data"]["crop"]                            # as the config.yaml of the report's runs was written
        assert same_run(old, new) and "crop" not in resumable(new)["data"], name
        assert DataConfig.from_dict(old["data"]).crop == "none"     # and it is evaluated on views drawn as it was trained
        new["data"]["crop"] = "disc"
        assert not same_run(old, new), name                # the cropped variant is another run
