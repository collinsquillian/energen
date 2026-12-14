from __future__ import annotations

import logging
import math
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from conftest import devices, synthetic
from ebm import annealed
from ebm.annealed import (Net, Uprights, Warp, any_class, conditions, descend, descend_once, end_energy, inverse,
                          left_over, levels, slope, summary, toward, training_losses)
from ebm.cli import main
from ebm.config import AnnealedConfig, Config, DataConfig, WarpKind
from ebm.data import BaseImages, Renderer, Rotation, disc_crop, disc_mask
from ebm.results import Run, find_runs

ROOT = Path(__file__).resolve().parent.parent
LOG = logging.getLogger("test")
DEG = math.pi / 180


def three_kinds(**fields) -> AnnealedConfig:
    cfg = Config.from_yaml(ROOT / "configs/annealed_supervised.yaml").annealed
    for name, value in fields.items():
        setattr(cfg, name, value)
    return cfg


def uprights(n: int = 40, device: str = "cpu") -> Uprights:
    x, y = synthetic(n, 32, 0)
    return Uprights(BaseImages(x.unsqueeze(1).to(device), y.to(device)), 0.5)


def poses(n: int, seed: int = 0) -> torch.Tensor:
    """Poses of all three kinds, within the training spans."""
    return Warp(three_kinds(), DataConfig(), "cpu").poses(n, torch.Generator().manual_seed(seed))


# --- the warp ----------------------------------------------------------------

def test_inverse_leaves_nothing_over():
    q = poses(50)
    assert left_over(q, inverse(q)).abs().max() < 1e-5
    assert left_over(q, torch.zeros_like(q)).allclose(q, atol=1e-6)


def test_left_over_turn_takes_the_short_way_round():
    q, p = torch.zeros(1, 5), torch.zeros(1, 5)
    q[0, 0], p[0, 0] = 170 * DEG, 30 * DEG
    assert left_over(q, p)[0, 0].item() == pytest.approx(-160 * DEG, abs=1e-5)


def test_the_inverse_un_warp_brings_a_view_back_to_upright():
    warp, images, q = Warp(three_kinds(), DataConfig(), "cpu"), uprights(), poses(40)
    view = warp.view(images.x, q)
    upright = images.x * warp.mask
    back = warp.unwarp(view, inverse(q) / warp.unit)
    # away from the rim, where the view has lost what left the canvas
    centre = disc_mask(32, "cpu") * (torch.linspace(-1, 1, 32)[:, None] ** 2 + torch.linspace(-1, 1, 32)[None] ** 2 < 0.2)
    undone, as_given = ((back - upright) * centre).pow(2).mean(), ((view - upright) * centre).pow(2).mean()
    assert undone < 0.05 * as_given


def test_a_view_is_turned_as_the_linear_model_turns_it():
    cfg = DataConfig()
    warp, images = Warp(three_kinds(), cfg, "cpu"), uprights(8)
    raw, _ = synthetic(8, 32, 0)
    q = torch.zeros(8, 5)
    q[:, 0] = 40 * DEG
    package = Renderer([Rotation()], warp.mask, cfg.samples, cfg.smooth)(raw.unsqueeze(1), torch.full((8, 1), 40 * DEG))
    assert torch.allclose(warp.view(images.x, q), package, atol=1e-4)


def test_units_and_spans_come_from_the_config():
    warp = Warp(three_kinds(), DataConfig(), "cpu")
    assert warp.unit.tolist() == pytest.approx([90 * DEG, math.log(1.5), 0.25, 0.25, math.log(2)])
    assert warp.active.tolist() == [1, 1, 1, 1, 0] and warp.turn == 4
    alone = Warp(AnnealedConfig(), DataConfig(), "cpu")
    assert alone.active.tolist() == [1, 0, 0, 0, 0] and alone.kinds == ["rotation"]
    with pytest.raises(ValueError, match="kinds of change"):
        Warp(AnnealedConfig(kinds={"shear": WarpKind(1, 1)}), DataConfig(), "cpu")


def test_poses_stay_in_the_spans_and_a_spread_keeps_them_near_upright():
    warp, g = Warp(three_kinds(), DataConfig(), "cpu"), torch.Generator().manual_seed(0)
    even, bunched = warp.poses(4000, g), warp.poses(4000, g, spread=20)
    limit = torch.tensor([60 * DEG, math.log(1.3), 3 / 16, 3 / 16, 0])
    assert (even.abs() <= limit + 1e-6).all() and (bunched.abs() <= limit + 1e-6).all()
    assert (even[:, 4] == 0).all()
    assert (even[:, 0].abs() / DEG).mean().item() == pytest.approx(30, abs=1.5)
    assert (bunched[:, 0] / DEG).std().item() == pytest.approx(20, abs=1.5)


# --- the energy --------------------------------------------------------------

def setup(seed: int = 0, device: str = "cpu", **fields):
    torch.manual_seed(seed)
    cfg = three_kinds(**{"scale": 1, "batch": 16, "hard": 4, **fields})
    return Net(cfg.levels, 10).to(device), Warp(cfg, DataConfig(), device), levels(cfg, device), cfg


def test_levels_fall_geometrically_from_wide_to_narrow():
    sigma = levels(three_kinds(), "cpu")
    assert len(sigma) == 10 and sigma[0].item() == pytest.approx(1.0) and sigma[-1].item() == pytest.approx(2 / 90)
    assert torch.allclose(sigma[1:] / sigma[:-1], (sigma[1] / sigma[0]).expand(9), atol=1e-5)


def test_slope_is_the_gradient_of_the_any_class_energy_through_the_warp():
    net, warp, sigma, _ = setup()
    net, images = net.double(), uprights(4)
    view, u, k = warp.view(images.x, poses(4)).double(), 0.3 * torch.randn(4, 5, dtype=torch.double), torch.tensor([0, 3, 6, 9])
    warp.unit, warp.mask = warp.unit.double(), warp.mask.double()
    got, energy, classes = slope(net, warp, view, u, k)
    assert classes.shape == (4, 10) and torch.allclose(energy, any_class(classes))
    assert (got[:, 4] == 0).all()                               # no kind owns the gain
    step = torch.zeros(4, 5, dtype=torch.double)
    step[:, 1] = 1e-5
    rise = (slope(net, warp, view, u + step, k)[1] - slope(net, warp, view, u - step, k)[1]) / 2e-5
    assert torch.allclose(got[:, 1], rise, atol=1e-6)


# --- the objective -----------------------------------------------------------

def test_training_batches_are_a_function_of_seed_and_step():
    net, warp, sigma, cfg = setup()
    images = uprights()
    loss = lambda seed, step: annealed.total(training_losses(net, warp, images, cfg, sigma, seed, step), cfg).item()
    assert loss(0, 3) == loss(0, 3)
    assert loss(0, 3) != loss(0, 4) and loss(0, 3) != loss(1, 3)


def test_every_term_of_the_objective_is_there_when_asked_for():
    net, warp, sigma, cfg = setup()
    out = training_losses(net, warp, uprights(), cfg, sigma, 0, 0)
    assert {"slope", "classify", "contrast", "hard", "hard_share"} <= set(out)
    assert out["count"].sum() == 16 and out["per_level"].sum().item() == pytest.approx(16 * out["slope"].item(), rel=1e-5)
    assert out["slope"].item() == pytest.approx(4, rel=0.5)     # an untrained slope is near zero: the noise of four parameters is left
    plain = training_losses(net, warp, uprights(), three_kinds(scale=1, batch=16, contrast=0.0, hard=0), sigma, 0, 0)
    assert "contrast" not in plain and "hard" not in plain
    assert plain["slope"].item() == pytest.approx(out["slope"].item(), rel=1e-6)


def test_a_withheld_pose_is_not_read():
    """With the pose withheld the noise is added to the view as it comes: the noised un-warps do not depend on the pose."""
    net, warp, sigma, cfg = setup(pose="withheld", contrast=0.0, hard=0)
    seen = []
    net.register_forward_hook(lambda module, args, output: seen.append(args[0].detach().clone()))
    images = uprights()
    training_losses(net, warp, images, cfg, sigma, 0, 0)
    g = annealed.losses.generator(0, 1, 0)
    idx = torch.randint(len(images), (16,), generator=g)
    q = warp.poses(16, g)
    k, eps = torch.randint(10, (16,), generator=g), torch.randn(16, 5, generator=g) * warp.active
    assert torch.allclose(seen[0], warp.unwarp(warp.view(images.x[idx], q), sigma[k, None] * eps), atol=1e-6)


def test_toward_is_undone_by_left_over_and_pull_in_moves_only_what_is_out():
    q, r = poses(50), poses(50, seed=1) * 2.5
    assert torch.allclose(left_over(q, toward(q, r)), r, atol=1e-5)
    warp = Warp(three_kinds(), DataConfig(), "cpu")
    limit = warp.limit(1.0)
    u = 0.6 * torch.randn(50, 5) * warp.active
    pulled = warp.pull_in(q, u, limit)
    assert warp.within(q, pulled, limit).all()
    inside = warp.within(q, u, limit)
    assert inside.any() and (~inside).any() and torch.allclose(pulled[inside], u[inside], atol=1e-5)


def test_limit_is_reach_times_the_spans_and_a_full_circle_frees_the_turn():
    warp = Warp(three_kinds(), DataConfig(), "cpu")
    assert warp.limit(1.5)[:4].tolist() == pytest.approx([90 * DEG, 1.5 * math.log(1.3), 1.5 * 3 / 16, 1.5 * 3 / 16])
    assert warp.limit(3.0)[0] == math.inf and warp.limit(3.0)[4] == math.inf


@pytest.mark.parametrize("reach, pose", [(1.0, "given"), (1.5, "given"), (2.0, "withheld")])
def test_reach_keeps_every_input_of_the_network_within_it(reach, pose):
    """Noised un-warps, far turns of the contrast loss and the descents of the hard one: none lies further from upright."""
    net, warp, sigma, cfg = setup(reach=reach, pose=pose, batch=64, hard=16)
    images = uprights()
    shown, unwarp = [], warp.unwarp
    warp.unwarp = lambda view, u: (shown.append(u.detach()), unwarp(view, u))[1]
    out = training_losses(net, warp, images, cfg, sigma, 0, 0)
    g = annealed.losses.generator(0, 1, 0)                                  # the poses of the views, as draw makes them
    torch.randint(len(images), (64,), generator=g)
    q = warp.poses(64, g, cfg.spread)
    limit = warp.limit(reach)
    assert len(shown) > 10 and all(warp.within(q[:len(u)], u, limit).all() for u in shown)
    assert out["contrast"].item() > 0 and math.isfinite(out["hard"].item())
    free = setup(pose=pose, batch=64, hard=16)
    seen, unwarp = [], free[1].unwarp
    free[1].unwarp = lambda view, u: (seen.append(u.detach()), unwarp(view, u))[1]
    training_losses(free[0], free[1], images, free[3], free[2], 0, 0)
    assert not all(free[1].within(q[:len(u)], u, limit).all() for u in seen)       # without it, some go further


def test_reach_keeps_the_noise_of_inputs_already_within_it():
    """Draws inside the reach are those of a run without it; the slope target of a pulled-in one is the change made."""
    _, warp, sigma, cfg = setup(batch=64)
    images = uprights()
    free = annealed.losses.draw(warp, images, cfg, sigma, annealed.losses.generator(0, 1, 0))
    cfg.reach = 1.0
    held = annealed.losses.draw(warp, images, cfg, sigma, annealed.losses.generator(0, 1, 0))
    u = lambda d: d["answer"] + sigma[d["k"], None] * d["eps"]
    inside = warp.within(free["q"], u(free), warp.limit(1.0))
    assert inside.any() and not inside.all()
    assert torch.equal(held["eps"][inside], free["eps"][inside]) and warp.within(held["q"], u(held), warp.limit(1.0)).all()


@pytest.mark.parametrize("pose", ["given", "withheld"])
def test_labels_inside_scores_only_the_inputs_within_the_spans(pose):
    """The class loss of labels: inside is the cross-entropy over the noised un-warps within the spans;
    the other losses, and what the network is shown, stay as with labels: all."""
    net, warp, sigma, cfg = setup(pose=pose, batch=64, labels="all")
    images = uprights()
    every = training_losses(net, warp, images, cfg, sigma, 0, 0)
    cfg.labels = "inside"
    inside = training_losses(net, warp, images, cfg, sigma, 0, 0)
    d = annealed.losses.draw(warp, images, cfg, sigma, annealed.losses.generator(0, 1, 0))
    within = warp.within(d["q"], d["answer"] + sigma[d["k"], None] * d["eps"], warp.limit(1.0))
    assert 0.5 < within.float().mean() < 1 and inside["labelled"].item() == pytest.approx(within.float().mean().item())
    assert every["labelled"].item() == 1 and every["inside"].item() == inside["labelled"].item()
    assert torch.equal(every["slope"], inside["slope"])
    _, _, energies = annealed.slope(net, warp, d["view"], d["answer"] + sigma[d["k"], None] * d["eps"], d["k"])
    want = torch.nn.functional.cross_entropy(-energies[within], images.y[d["idx"]][within])
    assert inside["classify"].item() == pytest.approx(want.item(), rel=1e-5)


@pytest.mark.parametrize("reach, beyond, pose", [(0, 0.5, "given"), (2.0, 0.1, "given"), (2.0, 0.0, "withheld"), (1.5, 0.5, "withheld")])
def test_beyond_puts_exactly_that_share_beyond_the_spans_and_keeps_the_reach(reach, beyond, pose):
    _, warp, sigma, cfg = setup(pose=pose, batch=200, reach=reach, beyond=beyond)
    d = annealed.losses.draw(warp, uprights(), cfg, sigma, annealed.losses.generator(0, 1, 0))
    u = d["answer"] + sigma[d["k"], None] * d["eps"]
    out = ~warp.within(d["q"], u, warp.limit(1.0))
    assert out.sum().item() == round(beyond * 200)
    assert not reach or warp.within(d["q"], u, warp.limit(reach)).all()
    again = annealed.losses.draw(warp, uprights(), cfg, sigma, annealed.losses.generator(0, 1, 0))
    assert torch.equal(again["eps"], d["eps"]) and torch.equal(again["k"], d["k"])     # a pure function of (seed, step)


@pytest.mark.parametrize("reach, beyond", [(1.0, 0.1), (2.0, 1.5), (0, -0.1)])
def test_beyond_refuses_what_cannot_be_drawn(reach, beyond):
    _, warp, sigma, cfg = setup(reach=reach, beyond=beyond)
    with pytest.raises(ValueError, match="beyond"):
        annealed.losses.draw(warp, uprights(), cfg, sigma, annealed.losses.generator(0, 1, 0))


def test_runs_from_before_reach_and_labels_still_load_and_compare_equal():
    """Old runs hold cap: 0 and no labels (they scored every input): they resume as a run with labels: all, not inside."""
    raw = Config.from_yaml(ROOT / "configs/annealed_supervised.yaml").to_dict()
    every = {**raw, "annealed": {**raw["annealed"], "labels": "all"}}
    old = {**raw["annealed"], "cap": 0}
    old.pop("reach")
    old.pop("labels")
    old.pop("beyond")
    assert AnnealedConfig.from_dict(old) == AnnealedConfig.from_dict(every["annealed"])
    with pytest.raises(ValueError, match="reach"):
        AnnealedConfig.from_dict({**old, "cap": 30})
    resumable = annealed.train_module._resumable
    assert resumable({**raw, "annealed": old}) == resumable(every) != resumable(raw)


# --- inference ---------------------------------------------------------------

def test_descent_takes_the_steps_the_slope_names():
    net, warp, sigma, cfg = setup()
    view = warp.view(uprights(6).x, poses(6))
    u, after = descend_once(net, warp, view, sigma, steps=1, rate=1.0)
    first = -sigma[0] * slope(net, warp, view, torch.zeros(6, 5), torch.zeros(6, dtype=torch.long))[0]
    assert after.shape == (10, 6, 5) and torch.allclose(after[0], first, atol=1e-6) and torch.equal(after[-1], u)
    assert (u[:, 4] == 0).all()


def test_several_starts_keep_the_end_with_the_lowest_energy():
    net, warp, sigma, cfg = setup()
    view = warp.view(uprights(6).x, poses(6))
    for pick in ("last", "sum"):
        one, many = three_kinds(starts=1, pick=pick), three_kinds(starts=4, pick=pick)
        single, best = descend(net, warp, view, sigma, one)[0], descend(net, warp, view, sigma, many)[0]
        assert (end_energy(net, warp, view, best, sigma, pick) <= end_energy(net, warp, view, single, sigma, pick) + 1e-6).all()


# --- evaluation --------------------------------------------------------------

def test_conditions_sweep_each_kind_inside_and_beyond_its_span():
    c = conditions(three_kinds())
    count = lambda kind, inside: sum(1 for k, _, i in c if k == kind and i == inside)
    assert [count(k, True) for k in ("rotation", "zoom", "shift")] == [9, 5, 5]
    assert [count(k, False) for k in ("rotation", "zoom", "shift")] == [15, 4, 4]


def test_summary_adds_up_counts_before_forming_rates():
    r = pd.DataFrame({"kind": ["rotation", "rotation", "zoom"], "inside": [True, True, False], "n": [10, 30, 10],
                      "correct": [10, 0, 5], "first_look": [10, 0, 1], "close": [5, 5, 0], "left_deg": [2.0, 4.0, 9.0]})
    s = summary(r).set_index("kind")
    assert s.loc["rotation", "accuracy_inside"] == 0.25 and s.loc["all", "accuracy_outside"] == 0.5
    assert s.loc["rotation", "left_deg_inside"] == 3.0 and s.loc["zoom", "first_look_outside"] == 0.1


# --- end to end --------------------------------------------------------------

def tiny(out_dir, name: str = "tiny", **fields) -> Config:
    """500 synthetic training images, 12 steps, 20 validation images at 7 test conditions."""
    cfg = Config(family="annealed", name=name, out_dir=str(out_dir))
    cfg.data = DataConfig(val_size=100)
    cfg.annealed = AnnealedConfig(**{
        "kinds": {"rotation": WarpKind(60, 90, [-120.0, 0.0, 45.0]), "zoom": WarpKind(1.3, 1.5, [1.0, 1.5]),
                  "shift": WarpKind(3, 4, [0.0, 6.0])},
        "levels": 4, "contrast": 1.0, "hard": 4, "steps": 12, "batch": 16, "lr_ramp": 3, "decay": True,
        "log_every": 4, "checkpoint_every": 6, "descent_steps": 1, "eval_images": 20, **fields})
    return cfg


def fit(cfg: Config) -> Run:
    torch.manual_seed(cfg.seed)
    return annealed.train(cfg, torch.device("cpu"), LOG)


def test_training_writes_the_run_folder_and_a_resumed_run_ends_the_same(official, tmp_path):
    whole = fit(tiny(tmp_path / "a"))
    for path in (whole.config_path, whole.metrics_path, whole.eval_path("val"), whole.checkpoint("last")):
        assert path.exists(), path
    assert whole.metrics().step.tolist() == [4, 8, 12]
    val = whole.eval("val")
    assert len(val) == 7 and (val.n == 20).all() and val.inside.sum() == 4
    assert (val.correct <= val.n).all() and (val.first_look <= val.n).all() and (val.close <= val.n).all()
    assert Config.from_yaml(whole.config_path) == tiny(tmp_path / "a")

    class Killed(Exception):
        pass

    def die_after_six(path, model, optim, step, cfg_dict, save=annealed.train_module.utils.save_checkpoint, **extra):
        save(path, model, optim, step, cfg_dict, **extra)
        if step == 6:
            raise Killed

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(annealed.train_module.utils, "save_checkpoint", die_after_six)
        with pytest.raises(Killed):
            fit(tiny(tmp_path / "b"))
    resumed = fit(tiny(tmp_path / "b"))
    want, got = torch.load(whole.checkpoint("last")), torch.load(resumed.checkpoint("last"))
    assert got["step"] == want["step"] == 12
    for name, weight in want["model"].items():
        assert torch.equal(got["model"][name], weight), name
    assert resumed.metrics().step.tolist() == [4, 8, 12]
    with pytest.raises(ValueError, match="different config"):
        fit(tiny(tmp_path / "b", lr=5e-4))


def test_commands_run_end_to_end(official, tmp_path, monkeypatch):
    monkeypatch.setattr("ebm.utils.pick_device", lambda pref="auto": torch.device("cpu"))
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump(tiny(tmp_path / "experiments", name="cli", pose="withheld", spread=20.0).to_dict()))
    main(["train", "--config", str(config)])
    run, = find_runs(tmp_path / "experiments", ["cli"])
    main(["eval", "--run", "cli", "--out-dir", str(tmp_path / "experiments")])
    main(["eval", "--run", "cli", "--out-dir", str(tmp_path / "experiments"), "--starts", "2", "--pick", "sum"])
    one, two = run.eval("test"), run.eval("test_starts2sum")
    assert set(one.split) == {"test"} and one.n.sum() == two.n.sum() == 7 * 20
    assert set(two.starts) == {2} and (one.first_look == two.first_look).all()
    main(["report", "--runs", "cli", "--out-dir", str(tmp_path / "experiments"), "--results", str(tmp_path / "results")])
    table = (tmp_path / "results/tables/annealed_test.tex").read_text().splitlines()
    rows = [line for line in table if "descent" in line]
    assert [line.split(" & ")[2] for line in rows] == ["no descent", "descent", "descent, 2 starts"]
    assert rows[0].startswith("cli & 1 & ") and all(len(line.split(" & ")) == 11 for line in rows)
    inside = one[one.inside]
    assert rows[1].split(" & ")[3] == f"{100 * inside.correct.sum() / inside.n.sum():.1f}"
    assert (tmp_path / "results/figures/annealed_test.pdf").stat().st_size > 500


REACH = ("1x", "1_125x", "1_25x", "1_375x", "1_5x", "1_625x", "1_75x", "1_875x", "2x", "2_5x")    # the reach curve
SHARE = ("0", "1", "2_5", "5", "10", "15", "50")                                                 # the share curve, per cent, at reach 2


@pytest.mark.parametrize("name", ["annealed_supervised", "annealed_less_supervised",
                                  *(f"annealed_supervised_reach{r}" for r in REACH),
                                  *(f"annealed_supervised_reach2x_beyond{p}" for p in SHARE)])
def test_yaml_spells_out_the_defaults(name):
    cfg = Config.from_yaml(ROOT / f"configs/{name}.yaml")
    assert cfg.family == "annealed" and cfg.data == DataConfig()
    spelled, default = cfg.annealed, AnnealedConfig()
    differs = {f for f in vars(default) if getattr(spelled, f) != getattr(default, f)}
    assert differs == ({"kinds", "scale", "contrast", "hard", "steps", "decay", "labels"} | ({"pose", "spread"} if "less" in name else set())
                       | ({"reach"} if "reach" in name else set()) | ({"beyond"} if "beyond" in name else set()))
    if "reach" in name:                                                       # the name says what the run is
        assert spelled.reach == float(name.split("reach")[1].split("x")[0].replace("_", "."))
    if "beyond" in name:
        assert spelled.beyond == float(name.split("beyond")[1].replace("_", ".")) / 100


def test_build_refuses_a_config_it_cannot_run(tmp_path):
    for fields, match in (({"pose": "hidden"}, "pose"), ({"pick": "first"}, "pick"), ({"hard": 4}, "contrast")):
        cfg = Config(family="annealed", annealed=AnnealedConfig(**fields))
        with pytest.raises(ValueError, match=match):
            annealed.build(cfg, torch.device("cpu"))
    (tmp_path / "wrong.yaml").write_text("family: quadratic\n")
    with pytest.raises(ValueError, match="family"):
        Config.from_yaml(tmp_path / "wrong.yaml")


@pytest.mark.parametrize("device", devices())
def test_every_device_computes_the_same_losses(device):
    def losses(dev):
        net, warp, sigma, cfg = setup(device=dev)
        out = training_losses(net, warp, uprights(device=dev), cfg, sigma, 0, 0)
        return {k: out[k].item() for k in ("slope", "classify", "contrast", "hard")}
    assert losses(device) == pytest.approx(losses("cpu"), rel=1e-3, abs=1e-3)


# --- the upright image is cut to the disc before it is changed ----------------

def photographs(n: int = 6) -> BaseImages:
    """Images that fill their square to the edge, as a photograph does."""
    return BaseImages(torch.full((n, 1, 32, 32), 255, dtype=torch.uint8), torch.arange(n) % 10)


def turned(images: Uprights, degrees: float, zoom: float = 1 / 1.3) -> torch.Tensor:
    warp = Warp(three_kinds(), DataConfig(), "cpu")
    q = torch.zeros(len(images.x), 5)
    q[:, 0], q[:, 1] = degrees * DEG, math.log(zoom)
    return warp.view(images.x, q)


def test_cut_to_the_disc_an_upright_image_is_empty_outside_it_and_unchanged_inside():
    whole, cut, disc = Uprights(photographs(), 0.5), Uprights(photographs(), 0.5, "disc"), disc_mask(32)
    inside = disc_crop(32) == 1                            # all but the two pixels over which the edge fades
    assert (cut.x * (1 - disc)).abs().max() == 0
    assert torch.equal(cut.x * inside, whole.x * inside) and (cut.x <= whole.x).all()
    assert 0.7 < inside.float().sum() / disc.sum() < 0.8   # at 32 pixels; 0.92 at 96
    assert whole.x.min() > 0.5                             # left square, the corners are still there
    assert torch.equal(cut.y, whole.y)


def test_a_zoomed_out_view_shows_the_rotation_only_when_the_image_was_left_square():
    """The edge of the square is a straight line in the view and turns with it; a disc looks the same at every angle."""
    square, disc = Uprights(photographs(), 0.5), Uprights(photographs(), 0.5, "disc")
    told = lambda images: (turned(images, 45) - turned(images, 0)).abs().mean().item()
    assert told(square) > 0.03
    assert told(disc) < 0.004
    for degrees in (0, 20, 45, 150):                       # and the same picture is in view at every angle
        assert turned(disc, degrees).sum().item() == pytest.approx(turned(disc, 0).sum().item(), rel=0.01)


def test_a_shifted_view_of_a_disc_holds_the_same_whatever_the_rotation():
    warp, images = Warp(three_kinds(), DataConfig(), "cpu"), Uprights(photographs(), 0.5, "disc")
    q = torch.zeros(6, 5)
    q[:, 0] = torch.tensor([0.0, 30, 60, 100, 150, -170]) * DEG
    q[:, 1], q[:, 2], q[:, 3] = math.log(0.6), 0.15, -0.1  # small enough to stay in view whichever way the shift points
    seen = warp.view(images.x, q).sum((1, 2, 3))
    assert (seen / seen[0] - 1).abs().max() < 0.01


def test_the_crop_must_be_one_the_package_knows():
    with pytest.raises(ValueError, match="crop"):
        Uprights(photographs(), 0.5, "square")


def test_training_and_evaluation_draw_from_images_cut_as_the_config_says(official, tmp_path, monkeypatch):
    import sys
    module, made = sys.modules["ebm.annealed.train"], []
    real = module.Uprights

    def recording(images, smooth, crop="none"):
        made.append(crop)
        return real(images, smooth, crop)

    monkeypatch.setattr(module, "Uprights", recording)
    cfg = tiny(tmp_path)
    cfg.data.crop = "disc"
    fit(cfg)
    assert len(made) >= 2 and set(made) == {"disc"}        # the training images and those of the evaluation


def test_a_training_that_leaves_the_images_square_says_so(official, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="test"):
        fit(tiny(tmp_path / "square"))                     # none, as the report's runs
    assert "data.crop" in caplog.text
    caplog.clear()
    cfg = tiny(tmp_path / "disc")
    cfg.data.crop = "disc"
    with caplog.at_level(logging.WARNING, logger="test"):
        fit(cfg)
    assert "data.crop" not in caplog.text
