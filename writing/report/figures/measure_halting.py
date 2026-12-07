"""Halting steps of the annealed MNIST model across zoom and shift (Fig. 11b), written to
results/psychophysics/halting_zoom_shift.npz. Run from energen/:

    uv run --no-sync python writing/report/figures/measure_halting.py

The first measurements.npz (2026-12-05) also held halting steps; its script was found again on 2026-12-07 and its
keys that the report still uses are rebuilt by measure_mental.py. This one rebuilds its halting rule for panel b and extends the zoom sweep beyond 1.5x (the log mirror of 0.55x is 1.82x).

Descent: as ebm.annealed.inference.descend_once (10 levels x 3 steps, rate 1, one start), then on the narrowest
level, up to CAP steps in all. A view halts at the first step t (0 = before any step) at which the any-class free
energy of the un-warped view on the level of that step falls below the threshold: the median first-look free energy
(widest level, u = 0) of the same test digits shown at the canonical pose. A view that never halts counts CAP in
`steps`; Fig. 11b plots `steps_halted` (mean over the views that halt) and `never` (share that never halts), since
4-20% of views never halt and their CAP would otherwise set the mean.
Of the rules tried, this one reproduces the 31 published rotation, zoom and shift points of measurements.npz best
(0.9 steps RMS). The other kinds are drawn within their training spans, as in ebm.annealed.eval.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

ENERGEN = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ENERGEN))
from ebm import utils  # noqa: E402
from ebm.annealed import any_class, build, probe_images, slope  # noqa: E402
from ebm.annealed.warp import OWNS, left_over  # noqa: E402
from ebm.config import Config  # noqa: E402

RUN = "experiments/cluster/mnist/models/annealed_supervised/seed{}"
SEEDS, N, CAP, QUANTILE = (0, 1, 2), 1000, 100, 0.5
ZOOM = [0.55, 0.6, 0.65, 1 / 1.3, 0.88, 1.0, 1.14, 1.3, 1.4, 1.5, 1.65, 1.75, 1 / 0.55, 2.0]
SHIFT = [-6.0, -4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5, 6.0]


@torch.no_grad()
def halting(net, warp, sigma, view, q, tau, steps_per_level):
    """[B] halting step, [B] log zoom left at the halt, [B] class read at the halt (narrowest level)."""
    B, K, dev = len(view), len(sigma), view.device
    u = torch.zeros(B, 5, device=dev)
    halt = torch.full((B,), CAP, device=dev)
    u_halt = torch.zeros(B, 5, device=dev)
    for t in range(CAP + 1):
        k = 0 if t == 0 else min((t - 1) // steps_per_level, K - 1)
        if t:
            u = u - sigma[k] * slope(net, warp, view, u, torch.full((B,), k, device=dev))[0]
        f = any_class(net(warp.unwarp(view, u), torch.full((B,), k, device=dev)))
        new = (f <= tau) & (halt == CAP)
        halt[new], u_halt[new] = t, u[new]
    u_halt[halt == CAP] = u[halt == CAP]
    zoom_left = left_over(q, u_halt * warp.unit)[:, 1]
    read = net(warp.unwarp(view, u_halt), torch.full((B,), K - 1, device=dev)).argmin(1)
    return halt.float(), zoom_left, read


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    out = {"zoom_vals": np.array(ZOOM), "shift_vals": np.array(SHIFT), "cap": CAP, "n": N}
    for kind, vals in (("zoom", ZOOM), ("shift", SHIFT)):
        for name in ("steps", "steps_halted", "steps_median", "never", "zoom_left", "acc"):
            out[f"{kind}_{name}"] = np.zeros((len(SEEDS), len(vals)))
    for s in SEEDS:
        run = ENERGEN / RUN.format(s)
        cfg = Config.from_yaml(run / "config.yaml")
        cfg.data.root = str(ENERGEN / "data")
        net, warp, sigma = build(cfg, dev)
        utils.load_checkpoint(run / "checkpoints" / "last.pt", net)
        net.eval()
        imgs = probe_images(cfg, "test", dev)
        x, y = imgs.x[:N], imgs.y[:N]
        with torch.no_grad():
            zero = torch.zeros(len(x), 5, device=dev)
            canon = warp.unwarp(warp.view(x, zero), zero)     # resampled twice, as every image the descent scores
            first = any_class(net(canon, torch.zeros(len(x), dtype=torch.long, device=dev)))
        tau = torch.quantile(first, QUANTILE)
        for kind, vals in (("zoom", ZOOM), ("shift", SHIFT)):
            for i, v in enumerate(vals):
                q = warp.poses(len(x), utils.generator(0, 5, 1000 + i))
                q[:, OWNS[kind][0]] = warp.value(kind, v)
                t, zl, read = halting(net, warp, sigma, warp.view(x, q), q, tau, cfg.annealed.descent_steps)
                out[f"{kind}_steps"][s, i] = t.mean().item()
                out[f"{kind}_steps_halted"][s, i] = t[t < CAP].mean().item()
                out[f"{kind}_steps_median"][s, i] = t.median().item()
                out[f"{kind}_never"][s, i] = (t == CAP).float().mean().item()
                out[f"{kind}_zoom_left"][s, i] = math.exp(zl.abs().median().item())
                out[f"{kind}_acc"][s, i] = (read == y).float().mean().item()
            print(f"seed {s} {kind}: " + " ".join(f"{m:.1f}" for m in out[f"{kind}_steps"][s]), flush=True)
    path = ENERGEN / "results/psychophysics/halting_zoom_shift.npz"
    np.savez(path, **out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
