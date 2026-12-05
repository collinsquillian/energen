"""The `energen` command. Run it from inside energen/, where configs/ and data/ live.

    uv run energen data   --config configs/linear_supervised.yaml    download + sanity figure
    uv run energen train  --config configs/linear_supervised.yaml    train, validate, checkpoint
    uv run energen eval   --run linear_supervised                    final numbers on the test split
    uv run energen report --runs linear_supervised                   figures and tables
    uv run energen vlm    --config configs/vlm_haiku_rot3d_128.yaml  a vision-language model on the 3D test
    uv run energen clip   --config configs/clip_b32_rot3d_128.yaml   CLIP on the 3D test
    uv run energen status                                            cluster login node: queue, progress, time left

A config's `family` picks the model: `linear` (configs/linear_*.yaml),
`annealed` (configs/annealed_*.yaml) or `cnn`, the plain CNN baseline of either
(configs/cnn_*.yaml). `train`, `eval` and `report` work for all three.
`rot3d` (configs/{rot3d,vol3d,sim3d}_*.yaml) is objects under 3D rotation: `data`,
`train` and `report`; a run is evaluated at the end of its training. `vlm` and `clip` read
pretrained models (clip at most fits a linear layer on their features); their records are those of a trained run, so `report` lists them beside the rot3d runs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .config import Config

# torch and what is built on it are imported inside the commands that compute: `data`
# must download on a login node, which often cannot load torch (little memory per user)


def data(args: argparse.Namespace) -> None:
    """Download the dataset a config names and draw a sanity figure of its views.

    Run once per dataset on a machine with internet. The download needs only the
    standard library; where torch cannot be loaded, the check that follows is skipped.
    """
    from .fetch import fetch

    cfg = Config.from_yaml(args.config)
    fetched = fetch(cfg.data.dataset, cfg.data.root)
    print(f"{cfg.data.dataset} under {cfg.data.root}: {'downloaded' if fetched else 'already there'}")
    if cfg.family == "rot3d":                                 # the meshes become clouds of points; numpy only
        from .rot3d import prep
        made = prep.prepare(cfg.data.root, max(cfg.rot3d.points, args.points))
        print(f"clouds of surface points: {'made' if made else 'already there'}")
        return
    try:
        from .data import build_data
    except (ImportError, OSError) as e:                       # a torch library that fails to load raises either
        print(f"torch cannot be loaded here ({e}); the files are in place, the splits and the figure are skipped")
        return
    built = build_data(cfg, "cpu")
    print(f"{cfg.data.dataset} under {cfg.data.root}: "
          + ", ".join(f"{s} {len(pr.images)}" for s, pr in built.probes.items()))
    for split, probe in built.probes.items():
        print(f"  {split} per class: {probe.images.y.bincount().tolist()}")
    if not args.no_figure:
        from .results import plots
        print(f"figure: {plots.data_views(built, Path('results/figures') / f'data_{cfg.data.dataset}.pdf')}")


def train(args: argparse.Namespace) -> None:
    """Train one seed of a config. An existing run of the same config is resumed."""
    from . import utils
    from .train import train as fit

    cfg = Config.from_yaml(args.config)
    for k in ("name", "seed", "device", "out_dir"):
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    for item in args.set:                                                     # e.g. loss.land=10; the run keeps it in its config.yaml
        name, _, value = item.partition("=")
        cfg.set(name, yaml.safe_load(value))
    if args.epochs is not None:
        cfg.train.epochs = args.epochs

    if args.steps is not None:
        cfg.annealed.steps = cfg.rot3d.steps = args.steps
    if args.images is not None:
        cfg.data.eval_images = cfg.annealed.eval_images = cfg.rot3d.eval_objects = args.images

    utils.seed_everything(cfg.seed)
    device = utils.pick_device(cfg.device)
    log = utils.get_logger(cfg.run_dir)
    log.info(f"run='{cfg.name}' family={cfg.family} seed={cfg.seed} dataset={cfg.data.dataset} device={device}")
    if cfg.family == "annealed":
        from .annealed import train as fit_annealed
        fit_annealed(cfg, device, log)
    elif cfg.family == "cnn":
        from .cnn import train as fit_cnn
        fit_cnn(cfg, device, log)
    elif cfg.family == "rot3d":
        from .rot3d.train import train as fit_rot3d
        fit_rot3d(cfg, device, log)
    else:
        fit(cfg, device, log)


def evaluate(args: argparse.Namespace) -> None:
    """Evaluate the selected checkpoint of every seed of a run on a held-out probe."""
    from . import utils
    from .data import build_data
    from .eval import evaluate as probe_model
    from .model import build_model
    from .results import aggregate, find_runs
    from .train import references

    for run in find_runs(args.out_dir, [args.run]):
        cfg = Config.from_yaml(run.config_path)
        if cfg.family == "annealed":
            evaluate_annealed(args, run, cfg)
            continue
        if cfg.family == "cnn":
            evaluate_cnn(args, run, cfg)
            continue
        if cfg.family == "rot3d":
            raise SystemExit(f"{run.path}: a rot3d run is evaluated at the end of its training (eval_val.csv, result.json, poses.html)")
        if args.references:
            cfg.model.readout.references = args.references
        if args.full:
            cfg.data.eval_images = None
        elif args.images is not None:
            cfg.data.eval_images = args.images
        device = utils.pick_device(args.device or cfg.device)
        built = build_data(cfg, device)
        model = build_model(cfg, int(built.train.images.y.max()) + 1).to(device)
        step = utils.load_checkpoint(run.checkpoint(args.checkpoint), model)["step"]
        model.eval()
        records = probe_model(model, built.probes[args.split], cfg.model.descent, args.split, step,
                              references(cfg, model, built))
        run.write_eval(args.split + (f"_{args.references}" if args.references else ""), records)
        acc = aggregate(records, ["readout", "tag"])
        print(f"{run.path} ({args.checkpoint}.pt, step {step}) on {args.split}:")
        print(acc[["readout", "tag", "n", "accuracy", "mean_steps"]].to_string(index=False))


def evaluate_annealed(args: argparse.Namespace, run, cfg: Config) -> None:
    """The final model of an annealed run on a split, optionally with another number of starts."""
    from . import annealed, utils

    a = cfg.annealed
    if args.starts is not None:
        a.starts = args.starts
    if args.pick is not None:
        a.pick = args.pick
    if args.full:
        a.eval_images = 10 ** 9
    elif args.images is not None:
        a.eval_images = args.images
    device = utils.pick_device(args.device or cfg.device)
    net, warp, sigma = annealed.build(cfg, device)
    step = utils.load_checkpoint(run.checkpoint("last"), net)["step"]
    net.eval()
    records = annealed.evaluate(net, warp, annealed.probe_images(cfg, args.split, device), a, sigma, args.split, step)
    run.write_eval(args.split + (f"_starts{a.starts}{a.pick}" if a.starts > 1 else ""), records)
    print(f"{run.path} (step {step}) on {args.split}, {a.starts} start(s), inside / outside the training spans:")
    print(annealed.show(annealed.summary(records)))


def evaluate_cnn(args: argparse.Namespace, run, cfg: Config) -> None:
    """The plain CNN baseline on the views its model is scored on: the final model (annealed
    views) or the selected checkpoint (linear views)."""
    from . import cnn, utils

    if args.full:
        cfg.data.eval_images, cfg.annealed.eval_images = None, 10 ** 9
    elif args.images is not None:
        cfg.data.eval_images = cfg.annealed.eval_images = args.images
    device = utils.pick_device(args.device or cfg.device)
    model = cnn.Classifier(cfg).to(device)
    which = "last" if cfg.cnn.views == "annealed" else args.checkpoint
    step = utils.load_checkpoint(run.checkpoint(which), model)["step"]
    model.eval()
    if cfg.cnn.views == "annealed":
        from .annealed import probe_images
        records = cnn.evaluate_annealed(model, cfg, probe_images(cfg, args.split, device), args.split, step)
        shown = "inside / outside the training spans:\n" + cnn.show_annealed(records)
    else:
        from .data import build_data
        from .results import aggregate
        records = cnn.evaluate_linear(model, build_data(cfg, device).probes[args.split], args.split, step)
        shown = "\n" + aggregate(records, ["tag"])[["tag", "n", "accuracy"]].to_string(index=False)
    run.write_eval(args.split, records)
    print(f"{run.path} (plain CNN, {which}.pt, step {step}) on {args.split}, {shown}")


def vlm(args: argparse.Namespace) -> None:
    """Ask a vision-language model for the class of the test views of the 3D runs. Started again, it asks only what is left."""
    from . import utils
    from .rot3d.vlm import ask

    cfg = Config.from_yaml(args.config)
    if cfg.family != "vlm":
        raise SystemExit(f"{args.config}: family is {cfg.family}, not vlm")
    for k in ("name", "device", "out_dir"):
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    if args.images is not None:
        cfg.rot3d.eval_objects = args.images
    if args.views is not None:
        cfg.vlm.views = args.views
    log = utils.get_logger(cfg.run_dir)
    log.info(f"run='{cfg.name}' family={cfg.family} model={cfg.vlm.model} dataset={cfg.data.dataset}")
    ask(cfg, utils.pick_device(cfg.device), log)


def clip(args: argparse.Namespace) -> None:
    """Read the class of the test views of the 3D runs from CLIP's features: zero-shot, or by a linear layer on them."""
    from . import utils
    from .rot3d.clip import run

    cfg = Config.from_yaml(args.config)
    if cfg.family != "clip":
        raise SystemExit(f"{args.config}: family is {cfg.family}, not clip")
    for k in ("name", "seed", "device", "out_dir"):
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    if args.images is not None:
        cfg.rot3d.eval_objects = args.images
    log = utils.get_logger(cfg.run_dir)
    log.info(f"run='{cfg.name}' family={cfg.family} model={cfg.clip.arch} dataset={cfg.data.dataset}")
    run(cfg, utils.pick_device(cfg.device), log)


def report(args: argparse.Namespace) -> None:
    """Remake every figure and table for the named runs from the records they wrote."""
    from .results import find_runs, report as write

    runs = find_runs(args.out_dir, args.runs)
    split = args.split or ("test" if all(r.eval_path("test").exists() for r in runs) else "val")
    for path in write(runs, split, args.results, args.paper):
        print(path)


def status(args: argparse.Namespace) -> None:
    """Print live Slurm queue status, per-job ETAs, and unstarted/stopped task summary (no torch loaded)."""
    from .status import show_status

    root = Path(__file__).resolve().parents[1]
    print(show_status(root, Path(args.out_dir), Path(args.manifest_dir), show_all_pending=args.all))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="energen", description="energen experiments; run from inside energen/")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("data", help="download the dataset a config names and draw a sanity figure")
    d.add_argument("--config", required=True)
    d.add_argument("--no-figure", action="store_true")
    d.add_argument("--points", type=int, default=65536, help="rot3d: surface points per object, at least (enough for views of 128 pixels)")
    d.set_defaults(func=data)

    t = sub.add_parser("train", help="train one seed of a config; resumes an existing run of it")
    t.add_argument("--config", required=True)
    t.add_argument("--name")
    t.add_argument("--seed", type=int)
    t.add_argument("--device")
    t.add_argument("--out-dir", help="keep the run under this folder instead of the config's out_dir (its group still applies)")
    t.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                   help="set a field of the config by its dotted name, e.g. loss.land=10 (repeatable); for sweeps, with --name")
    t.add_argument("--epochs", type=int, help="override train.epochs, e.g. to extend a finished run")
    t.add_argument("--steps", type=int, help="override annealed.steps or rot3d.steps")
    t.add_argument("--images", type=int, help="validation images (rot3d: objects) instead of the config's, for a quick check")
    t.set_defaults(func=train)

    e = sub.add_parser("eval", help="evaluate a run's selected checkpoint on a held-out probe")
    e.add_argument("--run", required=True, help="run name; every seed under it is evaluated")
    e.add_argument("--split", default="test", choices=["test", "val", "train"])
    e.add_argument("--checkpoint", default="best", choices=["best", "last"],
                   help="linear model and CNN on its views; the annealed model and its CNNs always use last.pt")
    e.add_argument("--full", action="store_true", help="use every image of the split, not the config's eval_images")
    e.add_argument("--images", type=int, help="images per probe or condition instead of the config's, for a quick check")
    e.add_argument("--references", choices=["prototypes", "exemplars"],
                   help="linear: compare views with these instead of the config's; records go to eval_<split>_<references>.csv")
    e.add_argument("--starts", type=int, help="annealed: descents per view; records go to eval_<split>_starts<n><pick>.csv")
    e.add_argument("--pick", choices=["last", "sum"], help="annealed: what picks among starts")
    e.add_argument("--device")
    e.add_argument("--out-dir", default="./experiments")
    e.set_defaults(func=evaluate)

    q = sub.add_parser("vlm", help="ask a vision-language model for the class of the test views of the 3D runs (needs ANTHROPIC_API_KEY)")
    q.add_argument("--config", required=True)
    q.add_argument("--name")
    q.add_argument("--device", help="where the views are drawn")
    q.add_argument("--out-dir")
    q.add_argument("--images", type=int, help="held-out objects instead of the config's, for a quick check")
    q.add_argument("--views", type=int, help="views asked instead of the config's (a first part of its draw: asked for more later, the run keeps these)")
    q.set_defaults(func=vlm)

    c = sub.add_parser("clip", help="read the class of the test views of the 3D runs from CLIP's features (downloads its weights once)")
    c.add_argument("--config", required=True)
    c.add_argument("--name")
    c.add_argument("--seed", type=int)
    c.add_argument("--device")
    c.add_argument("--out-dir")
    c.add_argument("--images", type=int, help="held-out objects instead of the config's, for a quick check")
    c.set_defaults(func=clip)

    r = sub.add_parser("report", help="remake figures and tables from the records of the named runs")
    r.add_argument("--runs", nargs="+", required=True)
    r.add_argument("--split", choices=["val", "test", "train"],
                   help="default: test if every run has test records, else val")
    r.add_argument("--out-dir", default="./experiments")
    r.add_argument("--results", default="./results")
    r.add_argument("--paper", help="also copy the output into this folder, e.g. writing/report")
    r.set_defaults(func=report)

    st = sub.add_parser("status", help="live Slurm ETAs, completion counts, and unstarted/stopped task overview")
    st.add_argument("--out-dir", default="./experiments")
    st.add_argument("--manifest-dir", default="./experiments/manifests")
    st.add_argument("--all", action="store_true", help="list every individual unstarted task")
    st.set_defaults(func=status)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
