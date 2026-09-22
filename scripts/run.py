#!/usr/bin/env python
"""Entry point for an experiment run.

    python scripts/run.py --config configs/base.yaml

Right now this only sets up the run (config, seed, device, run dir). The actual
train/eval logic is intentionally not written yet — add it once the technical
roadmap is defined. Run from the project/ directory.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ebmgen.config import Config
from ebmgen import utils


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--name")
    p.add_argument("--seed", type=int)
    p.add_argument("--device")
    args = p.parse_args()

    cfg = Config.from_yaml(args.config)
    for k in ("name", "seed", "device"):
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)

    utils.seed_everything(cfg.seed)
    device = utils.pick_device(cfg.device)
    log = utils.get_logger(cfg.run_dir)
    log.info(f"run='{cfg.name}' dataset={cfg.dataset} device={device}")

    # TODO: build data/model, train, evaluate — once the roadmap is defined.
    log.info("setup complete; no experiment defined yet")


if __name__ == "__main__":
    main()
