"""Device selection, seeding, logging, checkpointing."""
from __future__ import annotations

import logging
import random
import time
from pathlib import Path

import numpy as np
import torch


def pick_device(pref: str = "auto") -> torch.device:
    """auto -> cuda (L4 cluster) > mps (Apple Silicon) > cpu."""
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generator(*key: int) -> torch.Generator:
    """CPU generator that is a pure function of `key`, e.g. (seed, stream, step).

    Drawing on the CPU keeps the numbers identical on MPS and CUDA, and keying by
    step means a resumed run needs no generator state from the checkpoint.
    """
    seed = int(np.random.SeedSequence(key).generate_state(1, dtype=np.uint64)[0] >> 1)
    return torch.Generator().manual_seed(seed)


def get_logger(run_dir: Path) -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(str(run_dir))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(run_dir / "train.log")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def span(seconds: float) -> str:
    """A length of time as its two largest units: 1d 03h, 14h 23m, 23m, 40s."""
    s = int(round(seconds))
    if s >= 86400:
        return f"{s // 86400}d {s % 86400 // 3600:02d}h"
    if s >= 3600:
        return f"{s // 3600}h {s % 3600 // 60:02d}m"
    return f"{s // 60}m" if s >= 60 else f"{s}s"


class Pace:
    """What a training has taken and has left, for the end of its log lines:

        30218s  (0.34 s per step)  left 14h 22m

    The rate is that of this job: a resumed run counts from the step it resumed at, and whatever
    happens between the steps (the tests along the way, the checkpoints) is in it. What is left
    is the steps of the training; what a run does after its last step is not counted. Only lengths of
    time are printed, no time of day: the clock of a cluster node need not be set.
    """

    def __init__(self, step: int, total: int):
        self.started, self.first, self.total = time.time(), step, total

    def __call__(self, step: int) -> str:
        spent = time.time() - self.started
        each = spent / max(step - self.first, 1)
        text = f"{spent:.0f}s  ({each:.2f} s per step)"
        if step < self.total:
            text += f"  left {span(each * (self.total - step))}"
        return text


def save_checkpoint(path: Path, model, optim, step: int, cfg_dict: dict, **extra) -> None:
    """Written to a temporary file and renamed, so a killed job leaves the old checkpoint intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"model": model.state_dict(), "optim": optim.state_dict(),
         "step": step, "config": cfg_dict, **extra},
        tmp,
    )
    tmp.replace(path)


def load_checkpoint(path: Path, model, optim=None) -> dict:
    """Restore model (and optimizer) in place; returns the whole checkpoint."""
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optim is not None and "optim" in ckpt:
        optim.load_state_dict(ckpt["optim"])
    return ckpt
