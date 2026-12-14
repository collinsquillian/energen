"""The run lists of scripts/launch_all.sh and its three steps: task manifests, CLIP weights, reports.

`manifest` lists what is not done yet; a run that has another config is moved to experiments/superseded/<time>/
(ebm.existing.supersede). Only `manifest --clean` deletes: all of experiments/ and results/, then lists everything.
`report` writes the overview tables and figures of `energen report` per block into results/ (MNIST) and
results/<block>/. The paper's own numbers, tables and figures are made from the copied-back records by
analysis/rebuild.sh.

Imports NO torch at top level or during `manifest` / `prefetch-clip`, so it runs safely on memory-limited login nodes.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ebm import existing  # noqa: E402  (stdlib + yaml only; zero torch)
from ebm.config import Config  # noqa: E402

STAMP = time.strftime("%Y%m%d-%H%M%S")      # one folder under experiments/superseded/ per launch

# --- 1. Ordered Paper Experiment Blocks (longest-running first for optimal %150 bin-packing) ---

SIM3D_TRAINS = [
    "sim3d_vol_extrap_128_long",
    "sim3d_vol_wide_128",
    "sim3d_vol_extrap_128",
    "sim3d_vol_fullpose_128",
    "sim3d_vol_nodistill_128",
    "sim3d_vol_nce_only_128",
    "sim3d_cnn_usual_128",
    "sim3d_cnn_pairs_128",
    "sim3d_cnn_spans_128",
    "sim3d_cnn_fullpose_128",
    "sim3d_cnn_every_pose_128",
]

SIM3D_CLIPS = [
    ("clip_b32_sim3d_128", False),        # (name, multi_seed)
    ("clip_l14_sim3d_128", False),
    ("clip_b32_sim3d_128_probe", True),
    ("clip_l14_sim3d_128_probe", True),
]

SIM3D_VLMS_OPTIONAL = [
    "vlm_haiku_sim3d_128",
    "vlm_haiku_sim3d_128_examples",
    "vlm_opus_sim3d_128",
    "vlm_opus_sim3d_128_examples",
]

STL10_TRAINS = [
    # 96 px first (heaviest), then 64 px, then 32 px
    *(f"{m}_resnet{sz}_stl10" for sz in (96, 64, 32) for m in (
        "annealed_supervised", "annealed_less_supervised",
        "cnn_annealed_views", "cnn_annealed_views_every_pose",
    )),
    *(f"{m}_plain{sz}_stl10" for sz in (96, 64, 32) for m in (
        "annealed_supervised", "cnn_annealed_views",
    )),
]

CIFAR_TRAINS = [
    "annealed_supervised_resnet_cifar",
    "annealed_less_supervised_resnet_cifar",
    "cnn_annealed_views_resnet_cifar",
    "cnn_annealed_views_every_pose_resnet_cifar",
    "cnn_annealed_inputs_pose_resnet_cifar",
    "cnn_annealed_inputs_labelled_resnet_cifar",
    "linear_supervised_land100_cifar",
    "linear_supervised_cifar",
    "linear_less_supervised_cifar",
    "cnn_linear_views_cifar",
]

MNIST_CURVES = [
    "annealed_supervised_reach1x",
    "annealed_supervised_reach1_25x",
    "annealed_supervised_reach1_5x",
    "annealed_supervised_reach2x",
    "annealed_supervised_reach2x_beyond0",
    "annealed_supervised_reach2x_beyond5",
    "annealed_supervised_reach2x_beyond15",
    "annealed_supervised_reach2x_beyond50",
    "cnn_annealed_inputs_pose_reach1x",
    "cnn_annealed_inputs_pose_reach2x_beyond50",
]

MNIST_TRAINS = [
    "annealed_supervised",
    "annealed_less_supervised",
    *MNIST_CURVES,
    "cnn_annealed_views",
    "cnn_annealed_views_every_pose",
    "cnn_annealed_inputs_pose",
    "cnn_annealed_inputs_labelled",
    "linear_supervised",
    "linear_less_supervised",
    "cnn_linear_views",
]

FASHION_TRAINS = [
    "annealed_supervised_fashion",
    "annealed_less_supervised_fashion",
    "cnn_annealed_views_fashion",
    "cnn_annealed_views_every_pose_fashion",
    "cnn_annealed_inputs_pose_fashion",
    "cnn_annealed_inputs_labelled_fashion",
    "linear_supervised_fashion",
    "linear_less_supervised_fashion",
    "cnn_linear_views_fashion",
]

KMNIST_TRAINS = [
    "annealed_supervised_kmnist",
    "annealed_less_supervised_kmnist",
    "cnn_annealed_views_kmnist",
    "cnn_annealed_views_every_pose_kmnist",
    "cnn_annealed_inputs_pose_kmnist",
    "cnn_annealed_inputs_labelled_kmnist",
    "linear_supervised_kmnist",
    "linear_less_supervised_kmnist",
    "cnn_linear_views_kmnist",
]


def eval_specs_for(run_name: str) -> list[str]:
    """Return the `energen eval` argument strings required for a 2D / STL-10 run."""
    cfg = Config.from_yaml(ROOT / f"configs/{run_name}.yaml")
    if cfg.family == "rot3d":
        return []  # rot3d / sim3d evaluates at the end of training
    if cfg.family == "annealed":
        return ["", "--starts 4 --pick sum"]
    if cfg.family == "cnn":
        return [""]
    if cfg.family == "linear":
        if "supervised" in run_name and "less_supervised" not in run_name:
            return ["", "--references exemplars"]
        return [""]
    return []


def selected_blocks(blocks: list[str]) -> tuple[list[str], list[tuple[str, bool]]]:
    bset = set(blocks) if blocks else {"sim3d", "stl10", "cifar", "mnist", "fashion", "kmnist"}
    trains: list[str] = []
    clips: list[tuple[str, bool]] = []
    if "sim3d" in bset:
        trains += SIM3D_TRAINS
        clips += SIM3D_CLIPS
    if "stl10" in bset:
        trains += STL10_TRAINS
    if "cifar" in bset:
        trains += CIFAR_TRAINS
    if "mnist" in bset:
        trains += MNIST_TRAINS
    if "fashion" in bset:
        trains += FASHION_TRAINS
    if "kmnist" in bset:
        trains += KMNIST_TRAINS
    if "clip" in bset and "sim3d" not in bset:
        clips += SIM3D_CLIPS
    return trains, clips


def cmd_manifest(args: argparse.Namespace) -> None:
    seeds = args.seeds or [0, 1, 2]
    trains, clips = selected_blocks(args.blocks)
    manifest_dir = Path(args.manifest_dir)
    out_dir = Path(args.out_dir)
    results_dir = Path(args.results_dir)

    # Validate every config exists up front
    for name in trains + [c for c, _ in clips]:
        p = ROOT / f"configs/{name}.yaml"
        if not p.exists():
            raise FileNotFoundError(f"Missing config: {p}")

    if args.clean and not args.plan:
        for target in (out_dir, results_dir):
            if target.exists():
                shutil.rmtree(target)
        print(f"clean-slate: wiped {out_dir} and {results_dir}")

    train_lines: list[str] = []
    eval_lines: list[str] = []
    skipped_train = 0
    skipped_eval = 0

    for name in trains:
        cfg_rel = f"configs/{name}.yaml"
        run_submitted = False
        for s in seeds:
            if not args.clean:
                st = existing.train_status(ROOT / cfg_rel, s)
                if st == "done":
                    skipped_train += 1
                    continue
                if st == "differs" and not args.plan:
                    moved = existing.supersede(ROOT / cfg_rel, s, STAMP)
                    if moved:
                        print(f"{name} s{s} had another config, moved to {moved}")
            train_lines.append(f"train\t{cfg_rel}\t{s}")
            run_submitted = True

        for ev_arg in eval_specs_for(name):
            ev_tokens = ev_arg.split() if ev_arg else []
            if not args.clean and not run_submitted:
                if existing.eval_status(ROOT / cfg_rel, seeds, ev_tokens) == "done":
                    skipped_eval += 1
                    continue
            eval_lines.append(f"eval\t{name}\t{ev_arg}")

    # Dedicated CLIP GPU jobs run in Phase 2 alongside evaluations
    for cname, multi_seed in clips:
        cfg_rel = f"configs/{cname}.yaml"
        c_seeds = seeds if multi_seed else [0]
        for s in c_seeds:
            if not args.clean:
                st = existing.train_status(ROOT / cfg_rel, s)
                if st == "done":
                    skipped_eval += 1
                    continue
                if st == "differs" and not args.plan:
                    moved = existing.supersede(ROOT / cfg_rel, s, STAMP)
                    if moved:
                        print(f"{cname} s{s} had another config, moved to {moved}")
            eval_lines.append(f"clip\t{cfg_rel}\t{s}")

    if not args.plan:
        manifest_dir.mkdir(parents=True, exist_ok=True)
        train_3d = [l for l in train_lines if "\tconfigs/sim3d_" in l]
        train_2d = [l for l in train_lines if "\tconfigs/sim3d_" not in l]
        (manifest_dir / "train.tsv").write_text("".join(l + "\n" for l in train_lines))
        (manifest_dir / "train_3d.tsv").write_text("".join(l + "\n" for l in train_3d))
        (manifest_dir / "train_2d.tsv").write_text("".join(l + "\n" for l in train_2d))
        (manifest_dir / "eval_and_clip.tsv").write_text("".join(l + "\n" for l in eval_lines))

    print(f"summary: train_tasks={len(train_lines)} (skipped_done={skipped_train})  eval_and_clip_tasks={len(eval_lines)} (skipped_done={skipped_eval})")


def cmd_prefetch_clip(args: argparse.Namespace) -> None:
    """Download OpenAI CLIP weights to <root>/clip via stdlib urllib/curl (1 MB streaming, zero Rust/torch threads)."""
    from ebm.fetch import _download

    cache = Path(args.root) / "clip"
    cache.mkdir(parents=True, exist_ok=True)
    weights = [
        (
            "ViT-B-32-quickgelu_openai.safetensors",
            "https://huggingface.co/timm/vit_base_patch32_clip_224.openai/resolve/main/open_clip_model.safetensors",
        ),
        (
            "ViT-L-14-quickgelu_openai.safetensors",
            "https://huggingface.co/timm/vit_large_patch14_clip_224.openai/resolve/main/open_clip_model.safetensors",
        ),
    ]
    for filename, url in weights:
        dest = cache / filename
        if dest.is_file() and dest.stat().st_size > 100 * 2 ** 20:
            print(f"clip weights already present: {dest}")
            continue
        part = cache / f"{filename}.part"
        _download(url, part)
        part.replace(dest)
        print(f"clip weights ready: {dest}")


def cmd_report(args: argparse.Namespace) -> None:
    """The overview figures and tables (`energen report`) of every block whose runs are evaluated."""
    from ebm.results import find_runs, report as write_report

    out_dir = Path(args.out_dir)
    results_dir = Path(args.results_dir)

    def ready_2d(names: list[str]) -> list[str]:
        ok = []
        for n in names:
            try:
                rs = find_runs(out_dir, [n])
            except FileNotFoundError:
                continue
            if rs and all(r.eval_path("test").exists() for r in rs):
                ok.append(n)
        return ok

    def ready_3d(names: list[str]) -> list[str]:
        ok = []
        for n in names:
            try:
                rs = find_runs(out_dir, [n])
            except FileNotFoundError:
                continue
            if rs and all(r.eval_path("val").exists() for r in rs):
                ok.append(n)
        return ok

    suites = [
        ("mnist", ready_2d(MNIST_TRAINS), results_dir),
        ("fashion", ready_2d(FASHION_TRAINS), results_dir / "fashion"),
        ("kmnist", ready_2d(KMNIST_TRAINS), results_dir / "kmnist"),
        ("cifar", ready_2d(CIFAR_TRAINS), results_dir / "cifar"),
        ("stl10", ready_2d(STL10_TRAINS), results_dir / "stl10"),
        ("sim3d", ready_3d(SIM3D_TRAINS + [c for c, _ in SIM3D_CLIPS] + SIM3D_VLMS_OPTIONAL), results_dir / "sim3d"),
    ]
    for label, names, dest in suites:
        if not names:
            print(f"report [{label}]: no evaluated runs yet, skipping")
            continue
        runs = find_runs(out_dir, names)
        split = "val" if label == "sim3d" else "test"
        written = write_report(runs, split, dest)
        print(f"report [{label}]: {len(names)} configs -> {len(written)} files under {dest}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="The run lists of scripts/launch_all.sh: task manifests, CLIP weights, reports")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("manifest")
    m.add_argument("--clean", action="store_true", help="delete all of --out-dir and --results-dir first")
    m.add_argument("--plan", action="store_true")
    m.add_argument("--blocks", nargs="*", default=[])
    m.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    m.add_argument("--manifest-dir", default="experiments/manifests")
    m.add_argument("--out-dir", default="experiments")
    m.add_argument("--results-dir", default="results")
    m.set_defaults(func=cmd_manifest)

    c = sub.add_parser("prefetch-clip")
    c.add_argument("--root", default="./data")
    c.set_defaults(func=cmd_prefetch_clip)

    r = sub.add_parser("report")
    r.add_argument("--out-dir", default="./experiments")
    r.add_argument("--results-dir", default="./results")
    r.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
