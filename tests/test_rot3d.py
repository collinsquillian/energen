"""Objects under 3D rotation (family: rot3d), on made-up clouds of points: no download needed."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from ebm import existing, utils
from ebm.config import Config
from ebm.rot3d import prep
from ebm.rot3d.eval import evaluate, summary
from ebm.rot3d.losses import total, training_losses
from ebm.rot3d.model import Latent, build, descents, levels, lowest, slope, starts
from ebm.rot3d.train import train
from ebm.rot3d.views import TOP, Shapes, rot, tilt, top_tilt, usual

ROOT = Path(__file__).resolve().parents[1]
NAMES = [p.stem for p in sorted((ROOT / "configs").glob("rot3d_*.yaml"))]


def clouds(root: Path, objects: int = 40, points: int = 512) -> None:
    """Boxes of random proportions as clouds, in the files prep.py writes; four classes, most objects for training."""
    rng = np.random.default_rng(0)
    folder = root / prep.FOLDER
    folder.mkdir(parents=True)
    at = rng.uniform(-1, 1, (objects, points, 3)) * rng.uniform(0.2, 0.7, (objects, 1, 3))
    face = rng.integers(0, 3, (objects, points))                       # every point is pushed onto a face of its box
    side = np.take_along_axis(np.abs(at).max(1, keepdims=True).repeat(points, 1), face[..., None], 2)
    np.put_along_axis(at, face[..., None], side * rng.choice([-1, 1], (objects, points, 1)), 2)
    normals = np.zeros_like(at)
    np.put_along_axis(normals, face[..., None], 1.0, 2)
    np.save(folder / "cloud_points.npy", at.astype(np.float16))
    np.save(folder / "cloud_normals.npy", np.round(127 * normals).astype(np.int8))
    meta = {"points": points, "classes": ["a", "b", "c", "d"], "labels": [i % 4 for i in range(objects)],
            "split": ["train"] * (objects - 8) + ["test"] * 8, "names": [f"o{i}" for i in range(objects)]}
    (folder / "cloud.json").write_text(json.dumps(meta))


def small(tmp_path: Path, name: str = "rot3d_latent_distill", **changes) -> Config:
    """A config of the paper made small enough for the CPU."""
    cfg = Config.from_yaml(ROOT / f"configs/{name}.yaml")
    cfg.data.root, cfg.out_dir, cfg.device = str(tmp_path / "data"), str(tmp_path / "experiments"), "cpu"
    a = cfg.rot3d
    a.points, a.scale, a.invariant, a.vectors, a.matrices = 512, 1, 4, 4, 2
    a.batch, a.steps, a.levels, a.eval_objects, a.log_every, a.checkpoint_every = 8, 4, 3, 6, 2, 2
    if a.canvas > 32:
        a.canvas = 64                                                   # the same two halvings, on a smaller picture
        a.decode = 16
    a.descend_from = min(a.descend_from, 1)                             # of the three levels left
    for key, value in changes.items():
        setattr(a, key, value)
    if not (tmp_path / "data").exists():
        clouds(tmp_path / "data")
    return cfg


LONG = [n for n in NAMES if n.endswith("_long")]                           # ten times the length, views of 128 pixels
RANKED = [n for n in NAMES if "_rank" in n and n not in LONG]              # the latent model with the ranking of resting poses
BASE = [n for n in NAMES if n not in LONG + RANKED]


def listed(file: str) -> list[str]:
    text = (ROOT / "scripts" / file).read_text().split("RUNS=(")[1].split(")")[0]
    return sorted(w for w in text.split() if w.startswith("rot3d_"))


def test_the_configs_are_six_runs_at_two_sizes_the_ranked_model_and_the_long_runs():
    assert (len(BASE), len(RANKED), len(LONG)) == (12, 2, 8)
    assert listed("rot3d_runs.sh") == sorted(BASE + RANKED) and listed("rot3d_long_runs.sh") == LONG
    raw = lambda n: yaml.safe_load((ROOT / f"configs/{n}.yaml").read_text())
    differ = lambda one, other: {k for k in one["rot3d"] if one["rot3d"][k] != other["rot3d"][k]}
    for name in [n for n in BASE if not n.endswith("_128")]:
        one, other = raw(name), raw(name + "_128")
        assert differ(one, other) == {"canvas", "points", "fill", "stem"}
        assert other["name"] == name + "_128"
    for name in RANKED:                                                     # the ranking and the descent it was found for, nothing else
        one, other = raw(name.replace("_rank", "")), raw(name)
        assert differ(one, other) == {"rank", "starts", "descend_from"} and one["group"] == other["group"]
        assert (other["rot3d"]["rank"], other["rot3d"]["starts"], other["rot3d"]["descend_from"]) == (1.0, 6, 3)
    for name in LONG:                                                       # every run of the comparison equally long
        one, other = raw(name.removesuffix("_long")), raw(name)
        assert differ(one, other) == {"steps", "eval_every"} and other["group"] == "rot3d/long"
        assert other["rot3d"]["steps"] == 10 * one["rot3d"]["steps"] == 240000
    assert {n.removesuffix("_long") for n in LONG} == {n for n in BASE + RANKED if n.endswith("_128")}
    for a, b in (("rot3d_latent", "rot3d_cnn_pairs"), ("rot3d_latent_distill", "rot3d_cnn_pairs_distill")):   # a model and its baseline
        one, other = (Config.from_yaml(ROOT / f"configs/{n}.yaml").rot3d for n in (a, b))
        keys = ("canvas", "points", "label_tilt", "pose_tilt", "pair_usual", "distill", "scale", "stem", "invariant", "vectors", "matrices",
                "steps", "batch", "lr", "ema")
        assert all(getattr(one, k) == getattr(other, k) for k in keys)


def test_a_view_follows_the_rotation_and_usual_views_keep_the_top(tmp_path):
    cfg = small(tmp_path)
    shapes = Shapes.load(cfg, "cpu")
    assert shapes.points.shape == (40, 512, 3) and len(shapes.fit) + len(shapes.val) == 32
    idx = shapes.fit[:3]
    heading = torch.tensor([0.3, 2.0, 4.0])
    view = shapes.view(idx, usual(heading))
    assert view.shape == (3, 1, 32, 32) and 0 <= view.min() and view.max() <= 1 and view.sum() > 0
    # turned about the line of sight by a quarter, the picture is the picture turned by a quarter
    quarter = rot(torch.tensor([[0.0, 0.0, math.pi / 2]]).expand(3, 3))
    assert torch.allclose(shapes.view(idx, quarter @ usual(heading)), torch.rot90(view, 1, (2, 3)), atol=0.35)
    assert (shapes.view(idx, quarter @ usual(heading)) - torch.rot90(view, 1, (2, 3))).abs().mean() < 0.02
    # a usual view leaves the top where it is; a tilt moves it by its angle
    assert torch.allclose(top_tilt(usual(heading).transpose(1, 2) @ usual(heading)), torch.zeros(3), atol=1e-2)
    T = tilt(torch.full((3,), math.radians(40.0)), torch.tensor([0.0, 1.0, 2.5]))
    assert torch.allclose(top_tilt(T), torch.full((3,), 40.0), atol=1e-2)
    assert shapes.at(64, 5).view(idx, usual(heading)).shape == (3, 1, 64, 64) and shapes.canvas == 32


def test_the_latent_turns_as_a_rotation(tmp_path):
    cfg = small(tmp_path)
    model = build(4, cfg.rot3d)
    assert isinstance(model, Latent)
    z = model.prepare(torch.rand(5, 1, 32, 32))
    g = torch.Generator().manual_seed(0)
    A, B = (rot(torch.randn(5, 3, generator=g)) for _ in range(2))
    assert torch.allclose(model.turn(model.turn(z, A), B), model.turn(z, B @ A), atol=1e-5)
    assert torch.allclose(model.turn(z, torch.eye(3).expand(5, 3, 3)), z, atol=1e-6)
    n, v = model.sizes[0], model.sizes[1]
    assert torch.equal(model.turn(z, A)[:, :n], z[:, :n])                    # the staying part stays
    blocks = z[:, n + v:].unflatten(1, (-1, 3, 3))                          # blocks: symmetric, trace 0
    assert torch.allclose(blocks, blocks.transpose(2, 3), atol=1e-6) and blocks.diagonal(dim1=2, dim2=3).sum(-1).abs().max() < 1e-5
    got, energies = slope(model, z, A, torch.zeros(5, dtype=torch.long))
    assert got.shape == (5, 3) and energies.shape == (5, 4)


@pytest.mark.parametrize("name", NAMES)
def test_a_step_of_every_config(tmp_path, name):
    cfg = small(tmp_path, name)
    a = cfg.rot3d
    shapes = Shapes.load(cfg, "cpu")
    model, sigma = build(4, a), levels(a, "cpu")
    out = training_losses(model, shapes, a, sigma, 0, 0)
    wanted = {"classify"} | ({"slope", "auto", "trans", "pred"} if a.model == "latent" else set())
    wanted |= {"distill"} if a.distill else set()
    wanted |= {"contrast", "regress"} if a.contrast else set()
    wanted |= {"rank", "rank_share"} if a.rank else set()
    assert set(out) == wanted
    loss = total(out, a)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in model.features.parameters())
    again = training_losses(model, shapes, a, sigma, 0, 0)                  # a batch is a function of seed and step
    assert torch.allclose(again["classify"], out["classify"], atol=1e-5)
    assert not torch.allclose(training_losses(model, shapes, a, sigma, 0, 1)["classify"], out["classify"])


def test_the_fixed_starts_cover_every_tilt():
    turns = starts(14, "cpu")
    top = torch.tensor(TOP)
    assert torch.allclose(turns[0], torch.eye(3), atol=1e-6)                                 # the first: the view as given
    assert torch.allclose(turns @ turns.transpose(1, 2), torch.eye(3).expand(14, 3, 3), atol=1e-5)
    tops = turns @ top
    g = torch.Generator().manual_seed(0)
    any_way = F.normalize(torch.randn(2000, 3, generator=g), dim=1)
    off = lambda count: torch.rad2deg(torch.acos((any_way @ tops[:count].T).clamp(-1, 1))).min(1).values.max()
    assert off(6) < 55 and off(14) < 38                                                      # how far a top can be from the nearest start


def test_the_ranking_puts_far_resting_poses_above_the_answer(tmp_path):
    cfg = small(tmp_path, "rot3d_latent_rank_128")
    a = cfg.rot3d
    assert (a.rank, a.starts, a.descend_from) == (1.0, 6, 1)
    shapes = Shapes.load(cfg, "cpu")
    model, sigma = build(4, a), levels(a, "cpu")
    out = training_losses(model, shapes, a, sigma, 0, 0)
    assert 0 < out["rank_share"] <= 1 and out["rank"] > 0
    plain = dict(out, rank=torch.zeros(()))
    assert torch.allclose(total(out, a) - total(plain, a), a.rank * out["rank"])
    out["rank"].backward()                                                                   # it reaches the head and the encoder
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in (model.head[0].weight, next(model.features.parameters())))
    a.far = 181.0                                                                            # nowhere is far: nothing to rank
    none = training_losses(model, shapes, a, sigma, 0, 0)
    assert none["rank"] == 0 and none["rank_share"] == 0
    for key in ("slope", "classify", "trans"):                                               # the other losses are as without it
        assert torch.allclose(none[key], out[key].detach(), atol=1e-5)
    with pytest.raises(ValueError):
        build(4, small(tmp_path, "rot3d_cnn_pairs", rank=1.0).rot3d)
    with pytest.raises(ValueError):
        build(4, small(tmp_path, "rot3d_latent", starts=3).rot3d)
    with pytest.raises(ValueError):
        build(4, small(tmp_path, "rot3d_latent", descend_from=3).rot3d)


def test_the_test_descends_as_the_run_is_configured(tmp_path):
    cfg = small(tmp_path, "rot3d_latent")
    a = cfg.rot3d
    shapes = Shapes.load(cfg, "cpu")
    model, sigma = build(4, a), levels(a, "cpu")
    blind = evaluate(model, shapes, shapes.val, a, sigma)
    assert all(r["accuracy"] == r["accuracy_blind"] and r["close"] == r["close_blind"] == r["some_close"] for r in blind)
    a.starts, a.descend_from = 6, 1
    rows = evaluate(model, shapes, shapes.val, a, sigma)
    assert all(r["some_close"] >= r["close"] for r in rows)
    for new, old in zip(rows, blind):                                                        # what does not depend on the run's descent stays
        assert all(new[k] == old[k] for k in ("accuracy_blind", "accuracy_starts", "first_look", "exact", "close_blind", "close_starts"))
    # of the ends of several starts the one of lowest energy is read
    z = model.prepare(shapes.view(shapes.val, usual(torch.zeros(len(shapes.val)))))
    ends = descents(model, z, sigma, a.descent_steps, 6, 1)
    assert ends.shape == (6, len(z), 3, 3)
    last = torch.full((len(z),), len(sigma) - 1)
    energy = lambda u: (-torch.logsumexp(-model.energies(z, u, last), 1)).detach()
    assert torch.allclose(energy(lowest(model, z, ends, sigma)), torch.stack([energy(u) for u in ends]).min(0).values, atol=1e-6)


def test_old_runs_are_still_the_runs_of_their_configs(tmp_path):
    from ebm.config import same_run
    new = small(tmp_path, "rot3d_latent").to_dict()
    old = yaml.safe_load(yaml.safe_dump(new))
    for key in ("rank", "far", "starts", "descend_from", "eval_every"):                      # a run from before these existed
        del old["rot3d"][key]
    assert same_run(old, new)
    for key, value in (("rank", 1.0), ("starts", 6), ("descend_from", 1)):
        other = yaml.safe_load(yaml.safe_dump(new))
        other["rot3d"][key] = value
        assert not same_run(old, other), key
    other = yaml.safe_load(yaml.safe_dump(new))
    other["rot3d"]["eval_every"] = 2                                                         # how often the test is looked at is not the run
    assert same_run(old, other)


def test_the_test_along_the_way_is_logged(tmp_path):
    cfg = small(tmp_path, "rot3d_latent_rank_128", eval_every=2)
    run = train(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir))
    lines = [json.loads(l) for l in run.metrics_path.read_text().splitlines()]
    along = [l for l in lines if "val_accuracy_out" in l]
    assert [l["step"] for l in along] == [2] and "val_some_close_out" in along[0]           # the end of training has its own records
    assert [l["step"] for l in lines if "rank" in l] == [2, 4]
    records = run.eval("val")
    assert {"accuracy_blind", "some_close"} <= set(records.columns)
    assert json.loads((run.path / "result.json").read_text())["ends"]["all"]["stand"]["share"] >= 0


def test_only_views_within_the_label_tilt_are_labelled(tmp_path, monkeypatch):
    cfg = small(tmp_path, "rot3d_cnn_usual", batch=16)
    shapes = Shapes.load(cfg, "cpu")
    seen = []
    view = shapes.view
    monkeypatch.setattr(shapes, "view", lambda idx, R: (seen.append(R), view(idx, R))[1])
    model = build(4, cfg.rot3d)
    training_losses(model, shapes, cfg.rot3d, levels(cfg.rot3d, "cpu"), 0, 3)
    tilts = torch.acos(((seen[0] @ torch.tensor([0.0, 1.0, 0.0])) * torch.tensor(TOP)).sum(-1).clamp(-1, 1)) * 180 / math.pi
    assert tilts[:8].max() <= 30.01                                          # the labelled half
    assert tilts[8:].max() > 30                                              # the other half: pose only, any tilt


@pytest.mark.parametrize("name", ["rot3d_latent_distill_128", "rot3d_cnn_pairs_distill"])
def test_training_writes_a_run_that_is_found_again(tmp_path, name):
    cfg = small(tmp_path, name)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg.to_dict()))
    assert existing.train_status(path, 0) == "new"
    run = train(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir))
    assert existing.train_status(path, 0) == "done"
    records = run.eval("val")
    latent = cfg.rot3d.model == "latent"
    assert set(records.objects) == {"seen", "unseen"} and set(records.weights) == {"final", "raw"}
    assert len(records) == 3 * 13 * 3 and ("close" in records) == latent
    result = json.loads((run.path / "result.json").read_text())
    assert ("ends" in result) == latent and (run.path / "poses.html").exists() == latent
    if latent:
        shares = result["ends"]["all"]
        assert abs(sum(shares[k]["share"] for k in ("stand", "near", "side", "down", "else")) - 100) < 0.5
    # another number of steps is another run; a run stopped early is resumed
    raw = cfg.to_dict()
    raw["rot3d"]["steps"] = 6
    path.write_text(yaml.safe_dump(raw))
    assert existing.train_status(path, 0) == "differs"
    raw["rot3d"]["steps"] = 4
    path.write_text(yaml.safe_dump(raw))
    (run.path / "train.log").write_text("10:00:00 step 2\n")
    assert existing.train_status(path, 0) == "resume"


def test_a_resumed_run_ends_where_an_unbroken_one_does(tmp_path, monkeypatch):
    import ebm.rot3d.train as module

    def run(name: str) -> None:
        cfg = small(tmp_path, "rot3d_latent", ema=0.9)
        cfg.name = name
        train(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir))

    utils.seed_everything(0)
    run("whole")
    # the same run, killed right after the checkpoint of step 2 ...
    real = module.training_losses

    def killed(model, shapes, a, sigma, seed, step):
        if step == 2:
            raise KeyboardInterrupt
        return real(model, shapes, a, sigma, seed, step)

    utils.seed_everything(0)
    monkeypatch.setattr(module, "training_losses", killed)
    with pytest.raises(KeyboardInterrupt):
        run("halves")
    monkeypatch.setattr(module, "training_losses", real)
    utils.seed_everything(1)                                                 # ... and submitted again: it starts from the checkpoint, not from the seed
    run("halves")
    home = small(tmp_path, "rot3d_latent").home.parent                       # the runs' group folder
    a, b = (torch.load(home / n / "seed0" / "checkpoints" / "last.pt") for n in ("whole", "halves"))
    assert a["step"] == b["step"] == 4
    for key in ("model", "average"):
        assert all(torch.allclose(a[key][k], b[key][k], atol=1e-6) for k in a[key])


def test_the_report_has_a_row_per_run(tmp_path):
    from ebm.results import find_runs, report
    for name in ("rot3d_latent", "rot3d_cnn_usual"):
        cfg = small(tmp_path, name)
        train(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir))
    written = report(find_runs(tmp_path / "experiments", ["rot3d_latent", "rot3d_cnn_usual"]), "val", tmp_path / "results")
    tex, text = (p.read_text() for p in written)
    assert "rot3d\\_latent & 1 &" in tex and "rot3d\\_cnn\\_usual & 1 &" in tex
    assert text.splitlines()[2].startswith("rot3d_latent") and "--" in text.splitlines()[3]      # a baseline has no descent
    assert "Blind" not in text and "Some start" not in text
    # a run that descends otherwise: what the blind descent reads, and whether some start found the pose
    cfg = small(tmp_path, "rot3d_latent_rank_128")
    train(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir))
    written = report(find_runs(tmp_path / "experiments", ["rot3d_latent", "rot3d_latent_rank_128", "rot3d_cnn_usual"]), "val", tmp_path / "results")
    tex, text = (p.read_text() for p in written)
    assert "Blind" in text and "Some start" in text and "rot3d\\_latent\\_rank\\_128 & 1 &" in tex
    assert len({len(l.split("&")) for l in tex.splitlines() if l.startswith("rot3d")}) == 1


def test_prep_makes_clouds_from_meshes(tmp_path):
    folder = tmp_path / prep.FOLDER / prep.FOLDER
    for name in ("box", "slab"):
        for part, count in (("train", 2), ("test", 1)):
            (folder / name / part).mkdir(parents=True)
            for i in range(count):                                           # a tetrahedron; the second file has the counts on the first line
                head = "OFF\n4 4 0\n" if i == 0 else "OFF4 4 0\n"
                (folder / name / part / f"{name}_{i}.off").write_text(head + "0 0 0\n1 0 0\n0 2 0\n0 0 3\n3 0 1 2\n3 0 1 3\n3 0 2 3\n3 1 2 3\n")
    assert not prep.present(tmp_path)
    assert prep.prepare(tmp_path, 64, workers=1) and not prep.prepare(tmp_path, 64, workers=1)
    assert prep.present(tmp_path, 64) and not prep.present(tmp_path, 65)
    points = np.load(tmp_path / prep.FOLDER / "cloud_points.npy")
    meta = json.loads((tmp_path / prep.FOLDER / "cloud.json").read_text())
    assert points.shape == (6, 64, 3) and meta["classes"] == ["box", "slab"] and meta["split"].count("test") == 2
    assert abs(np.linalg.norm(points.astype(np.float32), axis=2).max() - 1) < 1e-2          # scaled to radius 1
    assert np.ptp(points[..., 1]) > np.ptp(points[..., 2])                                  # the file's z (longest) is up: y here


# --- a vision-language model asked on the same test (family: vlm); a stand-in for the service ---
class Service:
    """Batches as the SDK shows them. Every view is answered with the first class name; `fail` requests fail once."""

    def __init__(self, fail: int = 0, stop: str = "end_turn"):
        from types import SimpleNamespace as N
        self.N, self.sent, self.fail, self.stop, self.messages = N, {}, fail, stop, N(batches=self)

    def create(self, requests):
        self.sent[f"batch{len(self.sent)}"] = list(requests)
        return self.N(id=f"batch{len(self.sent) - 1}", processing_status="in_progress")

    def retrieve(self, batch):
        return self.N(id=batch, processing_status="ended")

    def results(self, batch):
        for r in self.sent[batch]:
            if self.fail:
                self.fail -= 1
                yield self.N(custom_id=r["custom_id"], result=self.N(type="errored"))
                continue
            names = r["params"]["output_config"]["format"]["schema"]["properties"]["object"]["enum"]
            message = self.N(stop_reason=self.stop, content=[self.N(type="text", text=json.dumps({"object": names[0]}))],
                             usage=self.N(input_tokens=10, output_tokens=5))
            yield self.N(custom_id=r["custom_id"], result=self.N(type="succeeded", message=message))


def asked(tmp_path: Path, **changes) -> Config:
    cfg = Config.from_yaml(ROOT / "configs/vlm_haiku_rot3d_128.yaml")
    cfg.data.root, cfg.out_dir, cfg.device = str(tmp_path / "data"), str(tmp_path / "experiments"), "cpu"
    cfg.rot3d.points, cfg.rot3d.canvas, cfg.rot3d.eval_objects, cfg.vlm.batch, cfg.vlm.poll = 512, 64, 6, 50, 0.0
    for key, value in changes.items():
        setattr(cfg.vlm, key, value)
    if not (tmp_path / "data").exists():
        clouds(tmp_path / "data")
    return cfg


def test_the_asked_model_sees_the_views_of_the_trained_runs(tmp_path):
    import base64
    import io

    from PIL import Image

    from ebm.rot3d.eval import test_objects, test_views
    from ebm.rot3d.vlm import ask

    assert Config.from_yaml(ROOT / "configs/vlm_haiku_rot3d_128.yaml").rot3d.canvas == Config.from_yaml(ROOT / "configs/rot3d_latent_128.yaml").rot3d.canvas
    cfg, service = asked(tmp_path), Service()
    run = ask(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir), service)
    requests = [r for batch in service.sent.values() for r in batch]
    assert [len(b) for b in service.sent.values()] == [50, 50, 50, 50, 34] and len({r["custom_id"] for r in requests}) == 6 * 39
    # the first request is the first held-out object of the test in the first record's view, as a picture of the config's size
    shapes = Shapes.load(cfg, "cpu")
    _, objects = test_objects(shapes, cfg.rot3d)
    degrees, direction, T, heading = next(iter(test_views(shapes, objects)))
    picture, question = requests[0]["params"]["messages"][0]["content"]
    sent = torch.from_numpy(np.array(Image.open(io.BytesIO(base64.b64decode(picture["source"]["data"]))))) / 255
    assert torch.allclose(sent, shapes.view(objects[:1], T[:1] @ usual(heading[:1]))[0, 0], atol=1 / 255)
    assert "a, b, c, d" in question["text"] and requests[0]["params"]["model"] == "claude-haiku-5-5"
    # the records of a trained run, for held-out objects: right where the object is of the first class
    records = run.eval("val")
    share = (shapes.y[objects] == 0).float().mean().item()
    assert len(records) == 39 and set(records.objects) == {"unseen"} and set(records.model) == {"vlm"}
    assert records.accuracy.tolist() == pytest.approx([share] * 39) and records.inside.sum() == 3 * 3
    result = json.loads((run.path / "result.json").read_text())
    assert result["views"] == 6 * 39 and result["input_tokens"] == 10 * 6 * 39 and result["answered"] == 1
    assert "done: " in (run.path / "train.log").read_text()
    # asked again, nothing is sent; with the trained runs it is one more row of the table
    again = Service()
    ask(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir), again)
    assert not again.sent
    from ebm.results import find_runs, report
    text = report(find_runs(tmp_path / "experiments", [cfg.name]), "val", tmp_path / "results")[1].read_text()
    assert text.splitlines()[2].split()[:2] == [cfg.name, "1"] and "--" in text.splitlines()[2]


def test_failed_requests_are_asked_again_and_no_answer_is_a_wrong_answer(tmp_path):
    from ebm.rot3d.vlm import ask

    cfg, service = asked(tmp_path), Service(fail=7)
    assert ask(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir), service) is None      # views are left: no records yet
    assert not (cfg.run_dir / "eval_val.csv").exists()
    second = Service(stop="max_tokens")                                                       # cut off: kept, and wrong
    run = ask(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir), second)
    assert [len(b) for b in second.sent.values()] == [7]
    result = json.loads((run.path / "result.json").read_text())
    assert result["stops"] == {"end_turn": 6 * 39 - 7, "max_tokens": 7} and result["answered"] == pytest.approx(1 - 7 / (6 * 39))
    # a batch sent before the command was stopped is read by the next start, not sent again
    other = asked(tmp_path)
    other.name = "stopped"
    lost = Service()
    lost.retrieve = lambda batch: (_ for _ in ()).throw(KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        ask(other, torch.device("cpu"), utils.get_logger(other.run_dir), lost)
    lost.retrieve = lambda batch: lost.N(id=batch, processing_status="ended")
    before = len(lost.sent)
    assert ask(other, torch.device("cpu"), utils.get_logger(other.run_dir), lost) is not None and len(lost.sent) == before
    # labelled examples: the same in every request, of training objects only, one of every class and then the next
    shown, service = asked(tmp_path, examples=2), Service()
    shown.name = "examples"
    ask(shown, torch.device("cpu"), utils.get_logger(shown.run_dir), service)
    first, last = (batch[k]["params"]["messages"][0]["content"] for batch, k in ((service.sent["batch0"], 0), (service.sent["batch4"], -1)))
    assert first[:-2] == last[:-2] and first[-2] != last[-2] and len(first) == 1 + 2 * 2 * 4 + 2
    assert "8 pictures" in first[0]["text"] and [b["text"] for b in first[1:-2:2]] == ["a:", "b:", "c:", "d:"] * 2
    from ebm.rot3d.vlm import examples
    shapes = Shapes.load(shown, "cpu")
    assert examples(shapes, list("abcd"), shown) == first[:-2] and not examples(shapes, list("abcd"), asked(tmp_path))
    other_seed = asked(tmp_path, examples=2)
    other_seed.seed = 1
    assert examples(shapes, list("abcd"), other_seed) != first[:-2]
    # some of the views, drawn over all of them; asked for more later, the run keeps what it has
    some, service = asked(tmp_path, views=40), Service()
    some.name = "some"
    run = ask(some, torch.device("cpu"), utils.get_logger(some.run_dir), service)
    ids = [r["custom_id"] for r in service.sent["batch0"]]
    assert len(ids) == 40 == len(set(ids)) and len({i[:3] for i in ids}) > 10 and run.eval("val").n.sum() == 40
    assert json.loads((run.path / "result.json").read_text())["views"] == 40
    some.vlm.views = 100
    run = ask(some, torch.device("cpu"), utils.get_logger(some.run_dir), service)
    more = [r["custom_id"] for r in service.sent["batch1"]] + [r["custom_id"] for r in service.sent["batch2"]]
    assert len(more) == 60 and not set(more) & set(ids) and run.eval("val").n.sum() == 100 and len(service.sent) == 3
    # a batch is also sent before it passes the size the service takes
    from ebm.rot3d import vlm
    heavy, service = asked(tmp_path, examples=2), Service()
    heavy.name = "heavy"
    weight = len(json.dumps(vlm.request("r00_o0000", "", list("abcd"), heavy, first[:-2])))
    old, vlm.BATCH_BYTES = vlm.BATCH_BYTES, 10 * weight
    try:
        ask(heavy, torch.device("cpu"), utils.get_logger(heavy.run_dir), service)
    finally:
        vlm.BATCH_BYTES = old
    sizes = [len(b) for b in service.sent.values()]
    assert sum(sizes) == 6 * 39 and max(sizes) < 10 and len(sizes) > 6 * 39 // 10
    # a run from before examples could be shown is the run without them
    from ebm.config import same_run
    before = cfg.to_dict()
    del before["vlm"]["examples"], before["vlm"]["examples_prompt"]
    assert same_run(before, cfg.to_dict()) and not same_run(before, shown.to_dict() | {"name": cfg.name})
    # another question is another run
    with pytest.raises(ValueError):
        ask(asked(tmp_path, effort="low"), torch.device("cpu"), utils.get_logger(cfg.run_dir), Service())


# --- CLIP on the same test (family: clip); a stand-in for the two encoders ---
class Encoders:
    """Picture features: the picture, coarse; text features: fixed directions, one per text."""

    def image(self, view):
        return F.normalize(F.adaptive_avg_pool2d(view, 4).flatten(1), dim=-1)

    def text(self, texts):
        g = torch.Generator().manual_seed(sum(map(ord, "".join(texts))))
        return F.normalize(torch.randn(len(texts), 16, generator=g), dim=-1)


@pytest.mark.parametrize("name", ["clip_b32_rot3d_128", "clip_l14_rot3d_128_probe"])
def test_clip_reads_the_views_of_the_trained_runs(tmp_path, name):
    from ebm.rot3d.clip import run as read

    cfg = Config.from_yaml(ROOT / f"configs/{name}.yaml")
    assert cfg.rot3d.canvas == Config.from_yaml(ROOT / "configs/rot3d_latent_128.yaml").rot3d.canvas
    cfg.data.root, cfg.out_dir, cfg.device = str(tmp_path / "data"), str(tmp_path / "experiments"), "cpu"
    cfg.rot3d.points, cfg.rot3d.canvas, cfg.rot3d.eval_objects, cfg.clip.batch = 512, 32, 6, 5
    clouds(tmp_path / "data")
    out = read(cfg, torch.device("cpu"), utils.get_logger(cfg.run_dir), Encoders())
    records, answers = out.eval("val"), pd.read_json(out.path / "answers.jsonl", lines=True)
    assert len(records) == 39 and set(records.model) == {"clip"} and set(records.objects) == {"unseen"} and records.inside.sum() == 9
    assert len(answers) == 6 * 39 and answers.id.is_unique and (answers.answer == answers.label).mean() == pytest.approx(records.accuracy.mean())
    assert "done: " in (out.path / "train.log").read_text() and ("linear layer fit on" in (out.path / "train.log").read_text()) == bool(cfg.clip.probe)
    from ebm.results import find_runs, report
    text = report(find_runs(tmp_path / "experiments", [cfg.name]), "val", tmp_path / "results")[1].read_text()
    assert text.splitlines()[2].split()[:2] == [cfg.name, "1"]
    other = Config.from_yaml(ROOT / f"configs/{name}.yaml")
    other.data.root, other.out_dir, other.clip.prompts = cfg.data.root, cfg.out_dir, ["{name}"]
    with pytest.raises(ValueError):                           # other texts are another run
        read(other, torch.device("cpu"), utils.get_logger(cfg.run_dir), Encoders())
