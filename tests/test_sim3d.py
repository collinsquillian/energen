"""Tests for the Sim(3) volumetric latent warp (`rot3d.model: sim3`) and Sim(3) Flat baseline."""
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
from ebm.rot3d.model import Flat, build, levels
from ebm.rot3d.sim3 import (
    Sim3VolumetricLatent,
    sim3_compose,
    sim3_inv,
    slope_sim3,
)
from ebm.rot3d.train import train
from ebm.rot3d.views import TOP, Shapes, rot

from test_rot3d import clouds

ROOT = Path(__file__).resolve().parents[1]


def small_sim3(tmp_path: Path, model: str = "sim3", **changes) -> Config:
    cfg = Config(family="rot3d", name=f"test_sim3_{model}", group="rot3d/sim3d")
    cfg.data.dataset = "modelnet10"
    cfg.data.root = str(tmp_path / "data")
    cfg.out_dir = str(tmp_path / "experiments")
    cfg.device = "cpu"
    a = cfg.rot3d
    a.model = model
    a.canvas, a.points, a.fill, a.stem = 32, 512, 3, 0
    a.base_scale = 0.65
    a.label_tilt, a.pose_tilt = 30.0, 180.0
    a.zoom_span, a.pose_zoom, a.zoom_unit = 1.3, 1.3, 1.5
    a.shift_span, a.pose_shift, a.shift_unit = 3.0, 3.0, 4.0
    a.pair_usual, a.distill = True, 1.0
    a.scale, a.vol_channels, a.decode = 1, 8, 16
    a.levels, a.batch, a.steps = 3, 8, 2
    a.eval_objects, a.log_every, a.checkpoint_every, a.eval_every = 6, 2, 2, 0
    a.starts, a.descend_from, a.descent_steps = 6, 1, 2
    if model == "sim3":
        a.nce, a.rank = 1.0, 1.0
    else:
        a.contrast, a.regress, a.rank, a.nce = 1.0, 1.0, 0.0, 0.0
    for key, value in changes.items():
        setattr(a, key, value)
    if not (tmp_path / "data").exists():
        clouds(tmp_path / "data")
    return cfg


def test_sim3_group_composition_and_inverse():
    torch.manual_seed(0)
    B = 16
    R1 = rot(torch.randn(B, 3))
    R2 = rot(torch.randn(B, 3))
    z1 = 0.4 * torch.randn(B)
    z2 = 0.4 * torch.randn(B)
    t1 = 0.3 * torch.randn(B, 3)
    t2 = 0.3 * torch.randn(B, 3)

    # g^{-1} o g = id and g o g^{-1} = id
    Ri, zi, ti = sim3_inv(R1, z1, t1)
    R_id1, z_id1, t_id1 = sim3_compose(Ri, zi, ti, R1, z1, t1)
    R_id2, z_id2, t_id2 = sim3_compose(R1, z1, t1, Ri, zi, ti)
    eye = torch.eye(3).expand(B, 3, 3)
    assert torch.allclose(R_id1, eye, atol=1e-6)
    assert torch.allclose(z_id1, torch.zeros_like(z1), atol=1e-6)
    assert torch.allclose(t_id1, torch.zeros_like(t1), atol=1e-6)
    assert torch.allclose(R_id2, eye, atol=1e-6)
    assert torch.allclose(z_id2, torch.zeros_like(z1), atol=1e-6)
    assert torch.allclose(t_id2, torch.zeros_like(t1), atol=1e-6)

    # Action on 3D points: (g2 o g1) . x == g2 . (g1 . x)
    x = torch.randn(B, 10, 3)
    apply = lambda R, z, t, p: torch.exp(z)[:, None, None] * (p @ R.transpose(1, 2)) + t[:, None, :]
    Rc, zc, tc = sim3_compose(R2, z2, t2, R1, z1, t1)
    lhs = apply(Rc, zc, tc, x)
    rhs = apply(R2, z2, t2, apply(R1, z1, t1, x))
    assert torch.allclose(lhs, rhs, atol=1e-6)


def test_sim3_c12_heading_invariance_and_chunked_slope(tmp_path):
    cfg = small_sim3(tmp_path)
    model = build(4, cfg.rot3d)
    assert isinstance(model, Sim3VolumetricLatent)
    views = torch.rand(5, 1, 32, 32)
    z = model.prepare(views)
    assert z.shape == (5, 8 * 8 * 8 * 8)

    # Identity warp_vol
    eye = torch.eye(3).expand(5, 3, 3)
    z0 = torch.zeros(5)
    t0 = torch.zeros(5, 3)
    assert torch.allclose(model.warp_vol(z, eye, z0, t0), z, atol=1e-6)

    # Exact C_12 discrete heading-spin invariance around TOP at non-zero (u_z, u_t)
    k = torch.zeros(5, dtype=torch.long)
    R0 = rot(torch.tensor([[0.4, -0.3, 0.2]]).expand(5, 3))
    u_z = torch.tensor([-0.6, -0.2, 0.0, 0.35, 0.7])
    u_t = torch.tensor([[0.5, -0.4], [-0.3, 0.6], [0.0, 0.0], [0.7, 0.2], [-0.5, -0.5]])
    spin = rot((2.0 * math.pi / 12.0) * torch.tensor([TOP]).expand(5, 3))
    e0 = model.energies(z, R0, u_z, u_t, k)
    e_spin = model.energies(z, spin @ R0, u_z, u_t, k)
    assert torch.allclose(e0, e_spin, atol=1e-5)
    assert torch.allclose(any_class(e0), model.pose_energies(z, R0, u_z, u_t, k), atol=1e-5)

    # Chunked evaluation slope matches unchunked slope
    g_full = slope_sim3(model, z, R0, u_z, u_t, k, train=False)
    model.chunk_eval = 2
    g_chunk = slope_sim3(model, z, R0, u_z, u_t, k, train=False)
    for a_, b_ in zip(g_full, g_chunk):
        assert torch.allclose(a_, b_, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_sim3_6dof_create_graph_gradient_flow(tmp_path, device):
    cfg = small_sim3(tmp_path)
    dev = torch.device(device)
    model = build(4, cfg.rot3d).to(dev)
    views = torch.rand(4, 1, 32, 32, device=dev)
    z = model.prepare(views)
    R = rot(0.3 * torch.randn(4, 3, device=dev))
    u_z = 0.2 * torch.randn(4, device=dev)
    u_t = 0.2 * torch.randn(4, 2, device=dev)
    k = torch.zeros(4, dtype=torch.long, device=dev)
    g_rot, g_z, g_t, f = slope_sim3(model, z, R, u_z, u_t, k, train=True)
    assert g_rot.shape == (4, 3) and g_z.shape == (4,) and g_t.shape == (4, 2) and f.shape == (4,)
    loss = g_rot.pow(2).sum() + g_z.pow(2).sum() + g_t.pow(2).sum()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in (model.lift.weight, model.pose_head[0].weight))


def test_zero_resumable_regression_across_all_existing_configs():
    new_keys = {"zoom_span", "pose_zoom", "zoom_unit", "shift_span", "pose_shift", "shift_unit", "base_scale"}
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        if "sim3d_" in path.stem:
            continue
        cfg = Config.from_yaml(path).to_dict()
        res = resumable(cfg, epochs=True)
        if "rot3d" in res:
            assert not (new_keys & set(res["rot3d"])), path.name
        saved_old = yaml.safe_load(yaml.safe_dump(cfg))
        if "rot3d" in saved_old:
            for k in new_keys:
                saved_old["rot3d"].pop(k, None)
        assert same_run(saved_old, cfg), path.name


@pytest.mark.parametrize("model_kind", ["sim3", "flat"])
def test_sim3_trains_and_reports(tmp_path, model_kind):
    cfg = small_sim3(tmp_path, model=model_kind)
    path = tmp_path / f"config_{model_kind}.yaml"
    path.write_text(yaml.safe_dump(cfg.to_dict()))
    assert existing.train_status(path, 0) == "new"

    run = train(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir))
    assert existing.train_status(path, 0) == "done"
    result = json.loads((run.path / "result.json").read_text())
    assert "unseen" in result and "joint_ood" in result["unseen"]["summary"]

    written = report(find_runs(tmp_path / "experiments", [cfg.name]), "val", tmp_path / f"results_{model_kind}")
    tex, text = (p.read_text() for p in written)
    assert "Joint OOD" in tex and "Joint OOD" in text


def test_sim3d_configs_and_run_script_match():
    sim3_names = [p.stem for p in sorted((ROOT / "configs").glob("sim3d_*.yaml"))]
    text = (ROOT / "scripts/sim3d_runs.sh").read_text().split("RUNS=(")[1].split(")")[0]
    listed = sorted(w for w in text.split() if w.startswith("sim3d_"))
    assert len(sim3_names) == 11 and listed == sim3_names
    for n in sim3_names:
        r = yaml.safe_load((ROOT / f"configs/{n}.yaml").read_text())
        assert r["name"] == n and r["family"] == "rot3d" and r["group"] == "rot3d/sim3d"
        cfg = Config.from_yaml(ROOT / f"configs/{n}.yaml")
        assert cfg.rot3d.canvas == 128 and cfg.rot3d.base_scale == pytest.approx(0.65)
        assert cfg.rot3d.model in ("sim3", "flat")
    # every variant of the model differs from sim3d_vol_extrap_128 in what its name says, and in nothing else
    base = yaml.safe_load((ROOT / "configs/sim3d_vol_extrap_128.yaml").read_text())
    for suffix, fields in (("extrap_128_long", {"steps", "eval_every"}), ("fullpose_128", {"pose_zoom", "pose_shift"}),
                           ("nce_only_128", {"rank"}), ("nodistill_128", {"pair_usual", "distill"}), ("wide_128", {"vol_channels"})):
        other = yaml.safe_load((ROOT / f"configs/sim3d_vol_{suffix}.yaml").read_text())
        keys = set(base["rot3d"]) | set(other["rot3d"])
        assert {k for k in keys if base["rot3d"].get(k) != other["rot3d"].get(k)} == fields, suffix
        assert {k: v for k, v in other.items() if k not in ("rot3d", "name")} == {k: v for k, v in base.items() if k not in ("rot3d", "name")}


@pytest.mark.parametrize("name", [p.stem for p in sorted((ROOT / "configs").glob("sim3d_cnn_*.yaml"))])
def test_a_sim3d_baseline_sees_the_pictures_and_the_labels_of_the_model_for_as_long(name):
    """The CNN rows of the report's 3D table against sim3d_vol_extrap_128: the same pictures, units and budget, labels
    within the same spans (the oracle: at every tested pose, read at the model's spans), as many labelled views a step."""
    model, cnn = (Config.from_yaml(ROOT / f"configs/{n}.yaml").rot3d for n in ("sim3d_vol_extrap_128", name))
    same = ("canvas", "points", "fill", "stem", "base_scale", "zoom_unit", "shift_unit", "decode", "steps", "lr", "lr_ramp",
            "ema", "eval_objects", "close")
    assert cnn.model == "flat" and {k: getattr(cnn, k) for k in same} == {k: getattr(model, k) for k in same}
    labels = lambda a: (a.label_tilt, a.zoom_span, a.shift_span)
    if name == "sim3d_cnn_every_pose_128":
        assert labels(cnn) == (180.0, 1.5, 6.0) and cnn.split_tilt == model.label_tilt
    else:
        assert labels(cnn) == labels(model) and cnn.split_tilt is None
    labelled = lambda a: a.batch // 2 if a.pose_tilt > a.label_tilt else a.batch   # half a step is pose views (config.py)
    assert labelled(cnn) == labelled(model)


@pytest.mark.parametrize("name", [p.stem for p in sorted((ROOT / "configs").glob("sim3d_*.yaml"))])
def test_a_step_of_every_sim3d_config(tmp_path, name):
    cfg = Config.from_yaml(ROOT / f"configs/{name}.yaml")
    cfg.data.root, cfg.out_dir, cfg.device = str(tmp_path / "data"), str(tmp_path / "experiments"), "cpu"
    a = cfg.rot3d
    a.canvas, a.points, a.decode, a.scale, a.vol_channels = 64, 512, 16, 1, 8      # the same two halvings, on a smaller picture
    a.invariant, a.vectors, a.matrices = 4, 4, 2
    a.batch, a.levels, a.descend_from = 8, 3, min(a.descend_from, 1)
    clouds(tmp_path / "data")
    shapes = Shapes.load(cfg, "cpu")
    model, sigma = build(4, a), levels(a, "cpu")
    out = training_losses(model, shapes, a, sigma, 0, 0)
    if a.model == "sim3":
        wanted = {"slope", "classify"} | ({"auto", "trans", "pred"} if a.pairs else set())
        wanted |= ({"distill"} if a.distill else set()) | ({"nce"} if a.nce else set())
        wanted |= {"rank", "rank_share"} if a.rank else set()
        params = (model.lift.weight, model.pose_head[0].weight, model.cls_head[0].weight)
    else:
        wanted = {"classify"} | ({"regress"} if a.regress else set())
        wanted |= ({"contrast"} | ({"distill"} if a.distill else set())) if a.contrast else set()
        params = tuple(model.features.parameters())
    assert set(out) == wanted
    loss = total(out, a)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in params)
    again = training_losses(model, shapes, a, sigma, 0, 0)                  # a batch is a function of seed and step
    assert torch.allclose(again["classify"], out["classify"], atol=1e-5)
    assert not torch.allclose(training_losses(model, shapes, a, sigma, 0, 1)["classify"], out["classify"])


def test_sim3d_clip_and_6d_flat_pose_head(tmp_path):
    from ebm.rot3d.clip import run as run_clip
    from test_rot3d import Encoders

    # 1. Flat CNN under Sim(3) has 6-D pose head (tilt 3 + zoom 1 + shift 2)
    flat_cfg = small_sim3(tmp_path, model="flat")
    flat_model = build(4, flat_cfg.rot3d)
    assert isinstance(flat_model, Flat) and flat_model.pose[-1].out_features == 6

    # 2. CLIP Sim(3) probe + evaluation writes Joint OOD records compatible with energen report
    cfg = Config.from_yaml(ROOT / "configs/clip_b32_sim3d_128_probe.yaml")
    cfg.data.root, cfg.out_dir, cfg.device = str(tmp_path / "data"), str(tmp_path / "experiments"), "cpu"
    cfg.rot3d.points, cfg.rot3d.canvas, cfg.rot3d.eval_objects, cfg.clip.batch, cfg.clip.probe = 512, 32, 6, 5, 2
    run_clip(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir), Encoders())
    written = report(find_runs(tmp_path / "experiments", [cfg.name]), "val", tmp_path / "results_clip")
    assert "Joint OOD" in written[0].read_text()


def test_the_asked_model_sees_the_sim3d_test(tmp_path):
    from ebm.rot3d.eval import test_objects
    from ebm.rot3d.sim3_eval import sim3_test_views
    from ebm.rot3d.vlm import ask
    from test_rot3d import Service

    cfg = Config.from_yaml(ROOT / "configs/vlm_haiku_sim3d_128.yaml")
    cfg.data.root, cfg.out_dir, cfg.device = str(tmp_path / "data"), str(tmp_path / "experiments"), "cpu"
    cfg.rot3d.points, cfg.rot3d.canvas, cfg.rot3d.eval_objects, cfg.vlm.batch, cfg.vlm.poll = 512, 32, 6, 100, 0.0
    clouds(tmp_path / "data")
    service = Service()
    run = ask(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir), service)
    shapes = Shapes.load(cfg, "cpu")
    _, objects = test_objects(shapes, cfg.rot3d)
    conditions = [(op, value, inside) for op, value, inside, *_ in sim3_test_views(shapes, objects, cfg.rot3d)]
    assert len(conditions) == 13 + 9 + 9 + 4 and sum(c[2] for c in conditions) == 3 + 5 + 5    # tilt, zoom, shift, joint
    assert sum(len(b) for b in service.sent.values()) == len(conditions) * 6
    records = run.eval("val")                                               # one per operator and value, with its side
    assert list(zip(records.op, records.value, records.inside)) == conditions
    share = (shapes.y[objects] == 0).float().mean().item()                  # the stand-in names the first class
    assert records.accuracy.tolist() == pytest.approx([share] * len(conditions))
    summary = json.loads((run.path / "result.json").read_text())["unseen"]["summary"]
    assert summary["joint_ood"] == pytest.approx(share) and "zoom_out" in summary

