from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from conftest import devices, synthetic
from ebm.config import Config, DataConfig, StateSpec
from ebm.data import (EXTRAP, INTERP, SEEN, BaseImages, PairSampler, Probe, Rotation, StateSet,
                      build_data, disc_mask, load_images, render)
from ebm.data.sources import stratified_sample
from ebm.utils import generator

ROOT = Path(__file__).resolve().parent.parent


def small_config(**data) -> Config:
    fields = dict(val_size=100, batch_size=32, eval_images=50, eval_batch_size=64)
    return Config(data=DataConfig(**{**fields, **data}))


def images(n: int = 64, size: int = 32) -> torch.Tensor:
    return synthetic(n, size, 0)[0].unsqueeze(1)


def at(x: torch.Tensor, degrees: float, mask=None) -> torch.Tensor:
    phi = torch.full((len(x), 1), math.radians(degrees))
    return render(x, phi, [Rotation()], mask)


def rotation_set(lo, hi, step) -> StateSet:
    return StateSet(StateSpec([[lo, hi]], step), Rotation.period)


# --- rendering ---------------------------------------------------------------

def test_zero_state_is_the_original():
    x = images()
    assert torch.allclose(at(x, 0), x / 255, atol=1e-5)


@pytest.mark.parametrize("quarter_turns", [1, 2, 3])
def test_positive_rotation_is_counter_clockwise(quarter_turns):
    x = images()
    want = torch.rot90(x / 255, quarter_turns, dims=(-2, -1))   # rot90 turns counter-clockwise
    assert torch.allclose(at(x, 90 * quarter_turns), want, atol=1e-5)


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

def sampler(seed: int = 0, device: str = "cpu", step: float | None = 10) -> PairSampler:
    x, y = synthetic(200, 32, 0)
    base = BaseImages(x.unsqueeze(1).to(device), y.to(device))
    return PairSampler(base, [Rotation()], [rotation_set(-60, 60, step)], 32, seed,
                       disc_mask(32, device))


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

def test_rung1_yaml_spells_out_the_defaults():
    assert Config.from_yaml(ROOT / "configs/rung1_mnist.yaml").data == DataConfig()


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
