"""Live cluster status & ETA dashboard (`energen status` / `bash scripts/status.sh`).

Reads the job manifests that `scripts/paper_suite.py manifest` writes (experiments/manifests/*.tsv),
the run folders and the Slurm queue. Needs the standard library, yaml, `ebm.config` and `ebm.existing`
and never loads torch; it reads only the head and tail of active Slurm logs, so it runs quickly on
memory-limited login nodes.
"""
from __future__ import annotations

import os
import re
import subprocess
from collections import Counter
from pathlib import Path

from . import existing
from .config import Config


def _head_tail(path: Path, head_bytes: int = 2048, tail_bytes: int = 8192) -> tuple[list[str], list[str]]:
    if not path.is_file():
        return [], []
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(min(size, head_bytes)).decode("utf-8", errors="replace").splitlines()
        if size > tail_bytes:
            f.seek(size - tail_bytes)
        else:
            f.seek(0)
        tail = f.read().decode("utf-8", errors="replace").splitlines()
    return head, tail


def _parse_slurm_log(log_path: Path) -> tuple[str, str, str, str]:
    """Return (gpu_short, step_str, left_str, label) from a running slurm-*.out file."""
    head, tail = _head_tail(log_path)
    gpu = "-"
    label = ""
    for line in head[:6]:
        if "gpu=" in line:
            g = line.split("gpu=", 1)[1].strip()
            gpu = g.replace("NVIDIA ", "").split(",")[0].strip() or "-"
        if line.startswith("task=") and "target=" in line:
            m_t = re.search(r"target=(\S+)", line)
            m_a = re.search(r"arg=(.*?)(?:\s+restart=\S+)?\s*$", line)   # an eval's argument holds spaces
            m_k = re.search(r"kind=(\S+)", line)
            if m_t:
                t = Path(m_t.group(1)).stem
                arg = (m_a.group(1).strip() if m_a else "")
                kind = m_k.group(1) if m_k else ""
                if kind in ("train", "clip") and arg != "":
                    label = f"{t} [s{arg}]"
                elif kind == "eval":
                    label = f"eval:{t}" + (f" ({arg})" if arg else "")
                else:
                    label = t
        elif "run='" in line and not label:
            m_r = re.search(r"run='([^']+)'", line)
            m_s = re.search(r"seed=(\d+)", line)
            if m_r:
                label = m_r.group(1) + (f" [s{m_s.group(1)}]" if m_s else "")

    step_str = "-"
    left_str = "-"
    for line in reversed(tail):
        if "left " in line:
            m_left = re.search(r"left\s+([0-9dhms ]+?)\s*$", line)
            if m_left:
                left_str = m_left.group(1).strip()
            m_step = re.search(r"(step\s+\d+|epoch\s+[\d.]+)", line)
            if m_step:
                step_str = re.sub(r"\s+", " ", m_step.group(1).strip())
            break
    if step_str == "-":
        for line in reversed(tail):
            m_step = re.search(r"(step\s+\d+|epoch\s+[\d.]+)", line)
            if m_step:
                step_str = re.sub(r"\s+", " ", m_step.group(1).strip())
                break
    return gpu, step_str, left_str, label


def _query_squeue(user: str | None = None) -> list[dict[str, str]]:
    if subprocess.run(["which", "squeue"], capture_output=True).returncode != 0:
        return []
    u = user or os.environ.get("USER", "")
    cmd = ["squeue", "-h"] + (["-u", u] if u else []) + ["-o", "%i|%t|%M|%j|%R"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return []
    rows = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split("|", 4)
        if len(parts) == 5:
            rows.append({"id": parts[0], "state": parts[1], "time": parts[2], "name": parts[3], "reason": parts[4]})
    return rows


def _expand_array_spec(job_id: str) -> tuple[str, set[int]]:
    """Parse Slurm job ID like '29236_14' or '29237_[0-102%120]' -> (base_id, set_of_indices)."""
    if "_" not in job_id:
        return job_id, set()
    base, spec = job_id.split("_", 1)
    spec = spec.strip("[]").split("%", 1)[0]
    indices: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split(":")
            lo_hi = bounds[0].split("-", 1)
            step = int(bounds[1]) if len(bounds) > 1 else 1
            if lo_hi[0].isdigit() and lo_hi[1].isdigit():
                indices.update(range(int(lo_hi[0]), int(lo_hi[1]) + 1, step))
        elif part.isdigit():
            indices.add(int(part))
    return base, indices


def _block_of(target: str) -> str:
    name = Path(target).stem
    if "sim3d" in name:
        return "3D Sim(3)" + (" CLIP" if name.startswith("clip_") else "")
    if name.endswith("_stl10"):
        return "STL-10"
    if name.endswith("_cifar"):
        return "CIFAR-10"
    if name.endswith("_fashion"):
        return "FashionMNIST"
    if name.endswith("_kmnist"):
        return "KMNIST"
    return "MNIST"


def show_status(root: Path, out_dir: Path, manifest_dir: Path, show_all_pending: bool = False) -> str:
    sq = _query_squeue()
    running_rows = [r for r in sq if r["state"] == "R"]
    pending_rows = [r for r in sq if r["state"] != "R"]

    # Track active array indices by job name
    running_by_name: dict[str, set[int]] = {}
    pending_by_name: dict[str, set[int]] = {}
    for r in sq:
        _, idxs = _expand_array_spec(r["id"])
        bucket = running_by_name if r["state"] == "R" else pending_by_name
        bucket.setdefault(r["name"], set()).update(idxs)

    lines: list[str] = []
    lines.append("=== ENERGEN CLUSTER STATUS ===")

    # 1. Manifest completion & not-started breakdown (supports both split train_3d/2d and unified train.tsv)
    train_specs = (
        [
            ("Phase 1a — 3D Trainings", manifest_dir / "train_3d.tsv", ("energen-train-3d",)),
            ("Phase 1b — 2D/STL10 Train", manifest_dir / "train_2d.tsv", ("energen-train-2d",)),
        ]
        if (manifest_dir / "train_3d.tsv").is_file() or (manifest_dir / "train_2d.tsv").is_file()
        else [("Phase 1 — Trainings", manifest_dir / "train.tsv", ("energen-train", "energen-arr"))]
    )
    for phase_title, mfile, job_prefixes in [
        *train_specs,
        ("Phase 2 — Eval & CLIP", manifest_dir / "eval_and_clip.tsv", ("energen-eval-clip",)),
    ]:
        if not mfile.is_file() or mfile.stat().st_size == 0:
            continue
        entries = [l.split("\t") for l in mfile.read_text().splitlines() if l.strip()]
        r_idxs = set()
        p_idxs = set()
        for jname, s in running_by_name.items():
            if any(jname.startswith(jp[:15]) for jp in job_prefixes):
                r_idxs |= s
        for jname, s in pending_by_name.items():
            if any(jname.startswith(jp[:15]) for jp in job_prefixes):
                p_idxs |= s

        done = running = not_started = stopped = 0
        unstarted_blocks: Counter[str] = Counter()
        unstarted_items: list[str] = []
        stopped_items: list[str] = []

        for idx, parts in enumerate(entries):
            kind = parts[0]
            target = parts[1]
            arg = parts[2] if len(parts) > 2 else ""

            if idx in r_idxs:
                running += 1
                continue

            if kind in ("train", "clip"):
                cfg_path = root / target
                cfg = Config.from_yaml(cfg_path)
                cfg.out_dir = str(out_dir)
                seed = int(arg)
                cfg.seed = seed
                p = cfg.run_dir
                has_done = (
                    ((p / "eval_val.csv").exists() if cfg.family == "clip" else (p / "checkpoints" / "last.pt").exists())
                    and (p / "train.log").exists()
                    and " done: " in ((p / "train.log").read_text(errors="replace").splitlines() or [""])[-1]
                )
                has_started = (p / "train.log").exists()
                if has_done:
                    done += 1
                elif idx in p_idxs or not has_started:
                    not_started += 1
                    unstarted_blocks[_block_of(target)] += 1
                    unstarted_items.append(f"{Path(target).stem} [s{seed}]")
                else:
                    stopped += 1
                    stopped_items.append(f"{Path(target).stem} [s{seed}]")
            elif kind == "eval":
                cfg_path = root / f"configs/{target}.yaml"
                ev_args = arg.split() if arg else []
                ev_name = existing.eval_file(cfg_path, ev_args)
                cfg = Config.from_yaml(cfg_path)
                cfg.out_dir = str(out_dir)
                seed_dirs = sorted(cfg.home.glob("seed*"))
                is_done = bool(seed_dirs) and all((sd / ev_name).exists() for sd in seed_dirs)
                if is_done:
                    done += 1
                else:
                    not_started += 1
                    unstarted_blocks[_block_of(target)] += 1
                    unstarted_items.append(f"eval:{target}" + (f" ({arg})" if arg else ""))

        total = len(entries)
        lines.append(
            f"{phase_title:24s}: {total:3d} total | {done:3d} done | {running:3d} running | "
            f"{not_started:3d} not started | {stopped:2d} stopped/incomplete"
        )
        if unstarted_blocks:
            b_str = ", ".join(f"{k}: {v}" for k, v in unstarted_blocks.items())
            lines.append(f"  -> Not started by block: {b_str}")
            if show_all_pending:
                for it in unstarted_items:
                    lines.append(f"       - {it}")
        if stopped_items:
            lines.append(f"  -> Stopped early (resume with `bash scripts/launch_all.sh`): {', '.join(stopped_items[:8])}"
                         + (f" (+{len(stopped_items) - 8} more)" if len(stopped_items) > 8 else ""))

    # 2. Pending Queue Summary (from squeue)
    if pending_rows:
        lines.append("\n--- Queued / Waiting in Slurm ---")
        for r in pending_rows:
            lines.append(f"  {r['id']:20s}  {r['state']:3s}  {r['name']:18s}  {r['reason']}")

    # 3. Running Jobs + Live ETA Table
    lines.append(f"\n--- Running GPU Jobs ({len(running_rows)} active) ---")
    if not running_rows:
        lines.append("  (no running Slurm jobs)")
    else:
        lines.append(f"  {'JOBID':<12s} {'ELAPSED':<9s} {'GPU':<8s} {'PROGRESS':<13s} {'ETA LEFT':<12s} {'TASK'}")
        lines.append("  " + "-" * 78)
        for r in running_rows:
            log_path = out_dir / f"slurm-{r['id']}.out"
            gpu, step_s, left_s, label = _parse_slurm_log(log_path)
            shown_label = label or r["name"]
            lines.append(f"  {r['id']:<12s} {r['time']:<9s} {gpu:<8s} {step_s:<13s} {left_s:<12s} {shown_label}")

    return "\n".join(lines)
