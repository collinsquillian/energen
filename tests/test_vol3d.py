"""Tests for the volumetric 3D latent warp (`rot3d.model: vol`, `configs/vol3d_*.yaml`, `scripts/vol3d_runs.sh`)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import yaml

from ebm import existing, utils
from ebm.annealed.energy import any_class
from ebm.config import Config, resumable, same_run
from ebm.results import find_runs, report
from ebm.rot3d.losses import total, training_losses
from ebm.rot3d.model import build, levels, slope
from ebm.rot3d.train import train
from ebm.rot3d.views import TOP, Shapes, rot
from ebm.rot3d.vol import VolumetricLatent, sample3d

from test_rot3d import clouds

ROOT = Path(__file__).resolve().parents[1]
VOL_NAMES = [p.stem for p in sorted((ROOT / "configs").glob("vol3d_*.yaml"))]


def small_vol(tmp_path: Path, name: str = "vol3d_distill_128", **changes) -> Config:
    cfg = Config.from_yaml(ROOT / f"configs/{name}.yaml")
    cfg.data.root, cfg.out_dir, cfg.device = str(tmp_path / "data"), str(tmp_path / "experiments"), "cpu"
    a = cfg.rot3d
    a.points, a.scale, a.vol_channels = 512, 1, 8
    a.batch, a.steps, a.levels, a.eval_objects, a.log_every, a.checkpoint_every, a.eval_every = 8, 4, 3, 6, 2, 2, 0
    if a.canvas > 32:
        a.canvas = 64
        a.decode = 32 if a.decode >= 64 else 16
    a.descend_from = min(a.descend_from, 1)
    for key, value in changes.items():
        setattr(a, key, value)
    if not (tmp_path / "data").exists():
        clouds(tmp_path / "data")
    return cfg


def test_vol3d_configs_and_run_script_match_cleanly():
    text = (ROOT / "scripts/vol3d_runs.sh").read_text().split("RUNS=(")[1].split(")")[0]
    listed = sorted(w for w in text.split() if w.startswith("vol3d_"))
    assert len(VOL_NAMES) == 8 and listed == VOL_NAMES

    raw = {n: yaml.safe_load((ROOT / f"configs/{n}.yaml").read_text()) for n in VOL_NAMES}
    for n, r in raw.items():
        assert r["name"] == n and r["family"] == "rot3d" and r["group"] == "rot3d/vol3d"
        assert r["rot3d"]["model"] == "vol"
        cfg = Config.from_yaml(ROOT / f"configs/{n}.yaml")
        assert cfg.rot3d.model == "vol"

    differ = lambda a, b: {k for k in raw[a]["rot3d"] if raw[a]["rot3d"][k] != raw[b]["rot3d"][k]}
    assert differ("vol3d_distill_128", "vol3d_128") == {"pair_usual", "distill"}
    assert differ("vol3d_distill_128", "vol3d_distill_32") == {"canvas", "points", "fill", "stem"}
    assert differ("vol3d_distill_128", "vol3d_distill_nce_only_128") == {"rank"}
    assert differ("vol3d_distill_128", "vol3d_distill_rank_only_128") == {"nce"}
    assert differ("vol3d_distill_128", "vol3d_distill_decode64_128") == {"decode", "per_area"}
    assert differ("vol3d_distill_128", "vol3d_distill_wide_128") == {"vol_channels"}
    assert differ("vol3d_distill_128", "vol3d_distill_128_long") == {"steps", "eval_every"}


def test_existing_configs_stay_completely_untouched_in_resumable():
    # vol_channels, nce and per_area came with the volumetric models: a config of any other model (the latent model,
    # the flat baselines, also those of the sim3d list, and the vlm and clip runs) compares as it did before them.
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        cfg = Config.from_yaml(path).to_dict()
        if cfg["family"] == "rot3d" and cfg["rot3d"]["model"] in ("vol", "sim3"):
            assert "vol_channels" in resumable(cfg, epochs=True)["rot3d"], path.name    # a wider grid is another run
            continue
        res = resumable(cfg, epochs=True)
        if "rot3d" in res:
            assert not ({"vol_channels", "nce", "per_area"} & set(res["rot3d"])), path.name
        saved_old = yaml.safe_load(yaml.safe_dump(cfg))
        if "rot3d" in saved_old:
            for k in ("vol_channels", "nce", "per_area"):
                saved_old["rot3d"].pop(k, None)
        assert same_run(saved_old, cfg), path.name


def test_volumetric_geometry_and_c12_heading_invariance(tmp_path):
    cfg = small_vol(tmp_path)
    model = build(4, cfg.rot3d)
    assert isinstance(model, VolumetricLatent)
    views = torch.rand(5, 1, cfg.rot3d.canvas, cfg.rot3d.canvas)
    z = model.prepare(views)
    assert z.shape == (5, 8 * 8 * 8 * 8)

    # Identity and exact 90-degree cube rotation composition
    eye = torch.eye(3).expand(5, 3, 3)
    assert torch.allclose(model.turn(z, eye), z, atol=1e-6)
    rx90 = rot(torch.tensor([[math.pi / 2, 0.0, 0.0]]).expand(5, 3))
    rz90 = rot(torch.tensor([[0.0, 0.0, math.pi / 2]]).expand(5, 3))
    assert torch.allclose(model.turn(model.turn(z, rx90), rz90), model.turn(z, rz90 @ rx90), atol=1e-5)

    # Exact C_12 discrete heading-spin invariance around TOP and decoupled any_class == pose_energies
    k = torch.zeros(5, dtype=torch.long)
    R0 = rot(torch.tensor([[0.4, -0.3, 0.2]]).expand(5, 3))
    spin = rot((2.0 * math.pi / 12.0) * torch.tensor([TOP]).expand(5, 3))
    e0 = model.energies(z, R0, k)
    e_spin = model.energies(z, spin @ R0, k)
    assert torch.allclose(e0, e_spin, atol=1e-5)
    assert torch.allclose(any_class(e0), model.pose_energies(z, R0, k), atol=1e-5)

    # Chunked evaluation slope matches unchunked slope up to float precision
    g_full, o_full = slope(model, z, R0, k)
    model.chunk_eval = 2
    g_chunk, o_chunk = slope(model, z, R0, k)
    assert torch.allclose(g_full, g_chunk, atol=1e-6) and torch.allclose(o_full, o_chunk, atol=1e-6)

    # Validation guards on model-specific losses
    with pytest.raises(ValueError):
        build(4, small_vol(tmp_path, model="latent", nce=1.0).rot3d)


@pytest.mark.parametrize("name", VOL_NAMES)
def test_a_step_of_every_vol3d_config(tmp_path, name):
    cfg = small_vol(tmp_path, name)
    a = cfg.rot3d
    shapes = Shapes.load(cfg, "cpu")
    model, sigma = build(4, a), levels(a, "cpu")
    out = training_losses(model, shapes, a, sigma, 0, 0)
    wanted = {"slope", "classify", "auto", "trans", "pred"}
    wanted |= {"distill"} if a.distill else set()
    wanted |= {"nce"} if a.nce else set()
    wanted |= {"rank", "rank_share"} if a.rank else set()
    assert set(out) == wanted
    loss = total(out, a)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in (model.lift.weight, model.pose_head[0].weight, model.cls_head[0].weight))
    again = training_losses(model, shapes, a, sigma, 0, 0)                  # a batch is a function of seed and step
    assert torch.allclose(again["classify"], out["classify"], atol=1e-5)
    assert not torch.allclose(training_losses(model, shapes, a, sigma, 0, 1)["classify"], out["classify"])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="the hand-written sampler runs on MPS only")
def test_the_sampler_of_mps_agrees_with_grid_sample():
    # sample3d has two paths: grid_sample (CPU, the cluster's CUDA) and a hand-written one on MPS (the Mac's checks)
    g = torch.Generator().manual_seed(0)
    V = torch.randn(2, 3, 8, 8, 8, generator=g)
    pts = 1.3 * (2 * torch.rand(2, 500, 3, generator=g) - 1)               # inside the grid, at its faces and beyond
    w = torch.randn(2, 3, 500, generator=g)
    results = []
    for device in ("cpu", "mps"):
        v, p = (x.detach().to(device).requires_grad_() for x in (V, pts))
        out = sample3d(v, p)
        (out * w.to(device)).sum().backward()
        results.append((out.detach().cpu(), v.grad.cpu(), p.grad.cpu()))
    assert (results[0][0] == 0).any() and (results[0][0] != 0).any()       # some points fall outside, some inside
    for want, got in zip(*results):                                        # values, their gradients for V and the points
        assert torch.allclose(got, want, atol=1e-4)


def test_vol3d_trains_writes_poses_and_reports(tmp_path):
    cfg = small_vol(tmp_path, "vol3d_distill_128", steps=2, checkpoint_every=2, log_every=2)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg.to_dict()))
    assert existing.train_status(path, 0) == "new"

    run = train(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir))
    assert existing.train_status(path, 0) == "done"
    assert (run.path / "poses.html").exists()
    result = json.loads((run.path / "result.json").read_text())
    assert "ends" in result and "stand" in result["ends"]["all"]

    written = report(find_runs(tmp_path / "experiments", [cfg.name]), "val", tmp_path / "results")
    tex, text = (p.read_text() for p in written)
    assert "vol3d\\_distill\\_128 & 1 &" in tex and "vol3d_distill_128" in text
