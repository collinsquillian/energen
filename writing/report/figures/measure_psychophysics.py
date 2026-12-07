"""Reproducible 3-seed psychophysics measurements for Figure 10 (Panels a & d) and the final slide.

Rebuilds the two measurements without CAP = 100 halting artifacts or representational circularity:
  1. Panel a (Arrival chronometry, 3 seeds): unclipped single-start descent from upright (u = 0 in 2D across
     all 10 levels = 30 steps; R = I with `descend_from = 3` in 3D = 21 steps, matching `sim3d_vol_extrap_128_long`'s
     actual inference schedule). Records per-step residual angle/tilt and the first arrival step at which the
     view enters <= 15 deg of upright (among views that converge to <= 15 deg at the end of descent).
  2. Panel d (Non-circular Shepard generalization test, 3 seeds): behavioural decision consistency
     P(y_hat(x_{gamma, theta}) == y_hat(x_{0, 0})) plotted against internal canonical feature distance
     d = ||h(W(u_hat) x_{gamma, theta}) - h(W(u_hat) x_{0, 0})||_2 / mean ||h(W(u_hat) x_{0, 0})||_2
     across unmodelled 2D shear gamma in [0, 1.2] at 0 deg (upright) and 120 deg (OOD rotation, 4-start
     canonicalization), comparing 1-parameter exponential exp(-k1 * d) and Gaussian exp(-k2 * d^2) fits
     constrained through (0, 1).

Run from `energen/`:
    MPLCONFIGDIR=/tmp/mplcache .venv/bin/python writing/report/figures/measure_psychophysics.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ENERGEN = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ENERGEN))

from ebm import utils  # noqa: E402
from ebm.annealed import any_class, build as build_ann, descend as descend_ann, probe_images, slope  # noqa: E402
from ebm.annealed.warp import OWNS, left_over  # noqa: E402
from ebm.config import Config  # noqa: E402
from ebm.data.transforms import disc_mask  # noqa: E402
from ebm.rot3d import model as rot3d, sim3, views as V  # noqa: E402
from ebm.rot3d.eval import test_objects  # noqa: E402

# Avoid Apple Silicon E-core OpenMP contention on small conv batches (matches demo/live.py)
torch.set_num_threads(4)

DEG = math.pi / 180.0
SEEDS = (0, 1, 2)
ABS_ANGLES_2D = [0, 30, 60, 90, 120, 150, 180]
TILTS_3D = [0, 15, 30, 45, 60, 90, 120, 150, 180]
SHEARS = np.round(np.arange(0.0, 1.21, 0.15), 2)
ARRIVAL_DEG = 15.0
N_2D = 300     # 300 stratified test digits per seed (half +|theta|, half -|theta| = 900 views per |theta|)
N_3D = 80      # 80 held-out unseen 3D shapes per tilt per seed (= 240 views per tilt across 3 seeds)
N_SHEP = 150   # 150 stratified test digits per seed (= 450 digits per shear across 3 seeds)


def fit_exp_rate(x: np.ndarray, y: np.ndarray, power: int = 1, hi: float = 40.0) -> tuple[float, float]:
    """Fit y ~ exp(-k * x^power) constrained through (0, 1) via pure-NumPy coarse-to-fine grid refinement."""
    xp = x ** power
    lo = 0.0
    best_k = 1.0
    for _ in range(4):
        ks = np.linspace(lo, hi, 2001)
        mse = np.mean((y[None, :] - np.exp(-ks[:, None] * xp[None, :])) ** 2, axis=1)
        idx = int(np.argmin(mse))
        best_k = float(ks[idx])
        step = (hi - lo) / 2000.0
        lo, hi = max(0.0, best_k - 4 * step), best_k + 4 * step
    ss_res = float(np.sum((y - np.exp(-best_k * xp)) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return best_k, 1.0 - ss_res / max(ss_tot, 1e-12)


def affine_supersampled(x: torch.Tensor, theta: torch.Tensor, samples: int = 2) -> torch.Tensor:
    s = x.shape[-1]
    grid = F.affine_grid(theta, [len(x), x.shape[1], samples * s, samples * s], align_corners=False)
    hi = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return F.avg_pool2d(hi, samples)


def shear_and_rotate(x: torch.Tensor, gamma: float, deg: float) -> torch.Tensor:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    a = torch.tensor([[1.0, gamma], [0.0, 1.0]], device=x.device) @ torch.tensor([[c, -s], [s, c]], device=x.device)
    theta = torch.cat([a, torch.zeros(2, 1, device=x.device)], dim=1)[None].expand(len(x), 2, 3)
    return affine_supersampled(x, theta) * disc_mask(x.shape[-1], x.device)


def measure_2d_chronometry(dev: torch.device) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    n_ang = len(ABS_ANGLES_2D)
    first_arr = np.zeros((len(SEEDS), n_ang))
    conv_share = np.zeros((len(SEEDS), n_ang))
    step_medians = np.zeros((len(SEEDS), n_ang, 31))

    signs = torch.where(torch.arange(N_2D) % 2 == 0, 1.0, -1.0).to(dev)

    for s in SEEDS:
        run = ENERGEN / f"experiments/cluster/mnist/models/annealed_supervised/seed{s}"
        cfg = Config.from_yaml(run / "config.yaml")
        cfg.data.root = str(ENERGEN / "data")
        net, warp, sigma = build_ann(cfg, dev)
        utils.load_checkpoint(run / "checkpoints/last.pt", net)
        net.eval()

        imgs = probe_images(cfg, "test", dev)
        x = imgs.x[:N_2D]
        spl = cfg.annealed.descent_steps
        K = len(sigma)

        for i, deg in enumerate(ABS_ANGLES_2D):
            q = torch.zeros(len(x), 5, device=dev)
            q[:, OWNS["rotation"][0]] = signs * warp.value("rotation", float(deg))
            v = warp.view(x, q)

            u = torch.zeros(len(x), 5, device=dev)
            rem_list = [left_over(q, u * warp.unit)[:, 0].abs().cpu().numpy() / DEG]

            for k in range(K):
                lvl = torch.full((len(x),), k, dtype=torch.long, device=dev)
                for _ in range(spl):
                    u = u - sigma[k] * slope(net, warp, v, u, lvl)[0]
                    rem_list.append(left_over(q, u * warp.unit)[:, 0].abs().cpu().numpy() / DEG)

            rem_arr = np.stack(rem_list, axis=1)  # [N_2D, 31]
            step_medians[s, i] = np.median(rem_arr, axis=0)
            ok = rem_arr[:, -1] <= ARRIVAL_DEG
            conv_share[s, i] = float(ok.mean())
            first_arr[s, i] = float((rem_arr[ok] <= ARRIVAL_DEG).argmax(axis=1).mean())

        print(
            f"[2D seed {s} | {time.perf_counter()-t0:.1f}s] first<=15°: "
            + ", ".join(f"{first_arr[s, k]:.2f}" for k in range(n_ang)),
            flush=True,
        )

    return {
        "angles_2d": np.array(ABS_ANGLES_2D, dtype=float),
        "first_arr_2d": first_arr,
        "conv_share_2d": conv_share,
        "step_medians_2d": step_medians,
    }


def measure_3d_chronometry(dev: torch.device) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    meta = json.loads((ENERGEN / "data/ModelNet10/cloud.json").read_text())
    pts = np.load(ENERGEN / "data/ModelNet10/cloud_points.npy", mmap_mode="r")
    nrm = np.load(ENERGEN / "data/ModelNet10/cloud_normals.npy", mmap_mode="r")
    top_vec = torch.tensor(V.TOP, device=dev)

    n_t = len(TILTS_3D)
    first_arr_3d = np.zeros((len(SEEDS), n_t))
    stay_arr_3d = np.zeros((len(SEEDS), n_t))
    conv_share_3d = np.zeros((len(SEEDS), n_t))
    step_medians_3d = np.zeros((len(SEEDS), n_t, 22))  # 0 + 7 levels * 3 steps = 22

    for s in SEEDS:
        run = ENERGEN / f"experiments/cluster/sim3d/sim3d_vol_extrap_128_long/seed{s}"
        cfg = Config.from_yaml(run / "config.yaml")
        a = cfg.rot3d
        net = rot3d.build(10, a).to(dev)
        st = torch.load(run / "checkpoints/last.pt", map_location=dev, weights_only=False)
        net.load_state_dict(st["average"] if st.get("average") else st["model"])
        net.eval()
        sigma = rot3d.levels(a, dev)
        w = sigma / net.unit_rot

        shapes = V.Shapes(
            torch.zeros(len(meta["labels"]), 1, 3),
            torch.zeros(len(meta["labels"]), 1, 3),
            meta["labels"],
            meta["classes"],
            meta["split"],
            a.canvas,
            a.fill,
            split_seed=cfg.data.split_seed,
        )
        unseen = test_objects(shapes, a)[1][:N_3D]
        sub = shapes.at(a.canvas, a.fill)
        sub.points = torch.from_numpy(np.array(pts[unseen.cpu().numpy(), : a.points])).to(dev)
        sub.normals = torch.from_numpy(np.array(nrm[unseen.cpu().numpy(), : a.points])).to(dev)

        g = torch.Generator().manual_seed(100 + s)
        leans = 2 * math.pi * torch.rand(N_3D, generator=g).to(dev)
        headings = 2 * math.pi * torch.rand(N_3D, generator=g).to(dev)

        for i, deg in enumerate(TILTS_3D):
            T_mat = V.tilt(torch.full((N_3D,), math.radians(max(deg, 1e-3)), device=dev), leans)
            x = sub.view(torch.arange(N_3D, device=dev), T_mat @ V.usual(headings), base_scale=a.base_scale)
            with torch.no_grad():
                z = net.prepare(x)

            R = torch.eye(3, device=dev).repeat(N_3D, 1, 1)
            uz = torch.zeros(N_3D, device=dev)
            ut = torch.zeros(N_3D, 2, device=dev)

            def cur_tilt(R_cur: torch.Tensor) -> np.ndarray:
                cos_t = ((R_cur @ T_mat @ top_vec) * top_vec).sum(-1).clamp(-1.0, 1.0)
                return torch.rad2deg(torch.acos(cos_t)).cpu().numpy()

            rem_list = [cur_tilt(R)]
            # Use the model's actual inference schedule: descend_from = 3 (7 levels x 3 steps = 21 steps)
            for j in range(a.descend_from, len(sigma)):
                k = torch.full((N_3D,), j, dtype=torch.long, device=dev)
                for _ in range(a.descent_steps):
                    gr, gz, gt, _ = sim3.slope_sim3(net, z, R, uz, ut, k)
                    R = V.rot(-w[j] * net.unit_rot * gr) @ R
                    uz = uz - w[j] * gz
                    ut = ut - w[j] * gt
                    rem_list.append(cur_tilt(R))

            rem_arr = np.stack(rem_list, axis=1)  # [N_3D, 22]
            step_medians_3d[s, i] = np.median(rem_arr, axis=0)
            ok = rem_arr[:, -1] <= ARRIVAL_DEG
            conv_share_3d[s, i] = float(ok.mean())
            first_arr_3d[s, i] = float((rem_arr[ok] <= ARRIVAL_DEG).argmax(axis=1).mean())
            stay_arr_3d[s, i] = float(
                np.mean([next(t for t in range(rem_arr.shape[1]) if (row[t:] <= ARRIVAL_DEG).all()) for row in rem_arr[ok]])
            )

        print(
            f"[3D seed {s} | {time.perf_counter()-t0:.1f}s] first<=15°: "
            + ", ".join(f"{first_arr_3d[s, k]:.2f}" for k in range(n_t)),
            flush=True,
        )

    return {
        "tilts_3d": np.array(TILTS_3D, dtype=float),
        "first_arr_3d": first_arr_3d,
        "stay_arr_3d": stay_arr_3d,
        "conv_share_3d": conv_share_3d,
        "step_medians_3d": step_medians_3d,
    }


@torch.no_grad()
def measure_shepard(dev: torch.device) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    n_sh = len(SHEARS)
    n_bins = 9  # (d=0) + 8 equal-count positive-distance quantile bins = 9 clean curve points
    dist_0 = np.zeros((len(SEEDS), n_sh))
    dist_120 = np.zeros((len(SEEDS), n_sh))
    same_0 = np.zeros((len(SEEDS), n_sh))
    same_120 = np.zeros((len(SEEDS), n_sh))
    acc_0 = np.zeros((len(SEEDS), n_sh))
    acc_120 = np.zeros((len(SEEDS), n_sh))
    cos_0 = np.zeros((len(SEEDS), n_sh))
    cos_120 = np.zeros((len(SEEDS), n_sh))

    raw_d_0 = np.zeros((len(SEEDS), N_SHEP, n_sh))
    raw_d_120 = np.zeros((len(SEEDS), N_SHEP, n_sh))
    raw_same_0 = np.zeros((len(SEEDS), N_SHEP, n_sh))
    raw_same_120 = np.zeros((len(SEEDS), N_SHEP, n_sh))

    for s in SEEDS:
        run = ENERGEN / f"experiments/cluster/mnist/models/annealed_supervised/seed{s}"
        cfg = Config.from_yaml(run / "config.yaml")
        cfg.data.root = str(ENERGEN / "data")
        S_starts = 4
        net, warp, sigma = build_ann(cfg, dev)
        utils.load_checkpoint(run / "checkpoints/last.pt", net)
        net.eval()

        imgs = probe_images(cfg, "test", dev)
        x, y = imgs.x[:N_SHEP], imgs.y[:N_SHEP]
        B, K = len(x), len(sigma)
        last = torch.full((B,), K - 1, dtype=torch.long, device=dev)

        def canon_eval(v: torch.Tensor):
            # Vectorized 4-start descent (verified 0.00e+00 identical to ebm.annealed.descend)
            vs = v.repeat(S_starts, 1, 1, 1)
            u = torch.zeros(S_starts * B, 5, device=dev)
            for j in range(S_starts):
                u[j * B : (j + 1) * B, 0] = warp.turn * j / S_starts
            for k in range(K):
                lv = torch.full((S_starts * B,), k, dtype=torch.long, device=dev)
                for _ in range(cfg.annealed.descent_steps):
                    u = u - cfg.annealed.rate * sigma[k] * slope(net, warp, vs, u, lv)[0]
            uw_all = warp.unwarp(vs, u)
            e_all = sum(
                any_class(net(uw_all, torch.full((S_starts * B,), k, dtype=torch.long, device=dev))) for k in range(K)
            ).view(S_starts, B)
            best = e_all.argmin(0)
            u_best = u.view(S_starts, B, 5)[best, torch.arange(B, device=dev)]
            uw = warp.unwarp(v, u_best)
            feat = net.features(uw).flatten(1)
            pred = net(uw, last).argmin(1)
            return feat, pred

        ref_feat, ref_pred = canon_eval(shear_and_rotate(x, 0.0, 0.0))
        ref_norm = float(ref_feat.norm(dim=1).mean().item())

        for deg, d_arr, sm_arr, ac_arr, cs_arr, rd_arr, rs_arr in [
            (0.0, dist_0, same_0, acc_0, cos_0, raw_d_0, raw_same_0),
            (120.0, dist_120, same_120, acc_120, cos_120, raw_d_120, raw_same_120),
        ]:
            for i, g in enumerate(SHEARS):
                feat, pred = canon_eval(shear_and_rotate(x, float(g), deg))
                di = ((feat - ref_feat).norm(dim=1) / ref_norm).cpu().numpy()
                si = (pred == ref_pred).float().cpu().numpy()
                rd_arr[s, :, i] = di
                rs_arr[s, :, i] = si
                d_arr[s, i] = float(di.mean())
                sm_arr[s, i] = float(si.mean())
                ac_arr[s, i] = float((pred == y).float().mean().item())
                cs_arr[s, i] = float(F.cosine_similarity(feat, ref_feat, dim=1).mean().item())

        print(
            f"[Shepard seed {s} | {time.perf_counter()-t0:.1f}s] P(same) at gamma=0 (0° vs 120°): "
            f"{same_0[s,0]:.3f} vs {same_120[s,0]:.3f} | gamma=0.6: {same_0[s,4]:.3f} vs {same_120[s,4]:.3f} | "
            f"gamma=1.2: {same_0[s,8]:.3f} vs {same_120[s,8]:.3f}",
            flush=True,
        )

    # Bin individual (digit, shear) trials directly by internal canonical feature distance d (avoiding
    # Jensen's-inequality distortion from grouping digits that shift very differently at fixed physical gamma)
    pos_pool = np.concatenate([raw_d_0[:, :, 1:].ravel(), raw_d_120.ravel()])
    edges = np.quantile(pos_pool[pos_pool > 1e-6], np.linspace(0.0, 1.0, n_bins))
    bin_d_0 = np.zeros((len(SEEDS), n_bins))
    bin_same_0 = np.zeros((len(SEEDS), n_bins))
    bin_d_120 = np.zeros((len(SEEDS), n_bins))
    bin_same_120 = np.zeros((len(SEEDS), n_bins))
    for s in SEEDS:
        bin_d_0[s, 0] = 0.0
        bin_same_0[s, 0] = 1.0
        # At gamma=0, 120 deg OOD views sit near d ~ 0.08 with ~99% agreement
        bin_d_120[s, 0] = float(raw_d_120[s, :, 0].mean())
        bin_same_120[s, 0] = float(raw_same_120[s, :, 0].mean())
        d0_pos, y0_pos = raw_d_0[s, :, 1:].ravel(), raw_same_0[s, :, 1:].ravel()
        d1_pos, y1_pos = raw_d_120[s, :, 1:].ravel(), raw_same_120[s, :, 1:].ravel()
        for b in range(1, n_bins):
            lo, hi = (0.0 if b == 1 else edges[b - 1]), edges[b] + (1e-6 if b == n_bins - 1 else 0.0)
            m0 = (d0_pos > lo) & (d0_pos <= hi)
            m1 = (d1_pos > lo) & (d1_pos <= hi)
            bin_d_0[s, b] = float(d0_pos[m0].mean())
            bin_same_0[s, b] = float(y0_pos[m0].mean())
            bin_d_120[s, b] = float(d1_pos[m1].mean())
            bin_same_120[s, b] = float(y1_pos[m1].mean())

    d_fit = np.concatenate([bin_d_0.mean(0), bin_d_120.mean(0)])
    y_fit = np.concatenate([bin_same_0.mean(0), bin_same_120.mean(0)])
    k_exp, r2_exp = fit_exp_rate(d_fit, y_fit, power=1, hi=30.0)
    k_gauss, r2_gauss = fit_exp_rate(d_fit, y_fit, power=2, hi=60.0)
    print(f"[Shepard binned fits] Exp e^(-{k_exp:.2f} d): R^2 = {r2_exp:.3f} | Gauss e^(-{k_gauss:.2f} d^2): R^2 = {r2_gauss:.3f}", flush=True)

    return {
        "shears": SHEARS,
        "dist_0": dist_0,
        "dist_120": dist_120,
        "same_0": same_0,
        "same_120": same_120,
        "acc_0": acc_0,
        "acc_120": acc_120,
        "cos_0": cos_0,
        "cos_120": cos_120,
        "raw_d_0": raw_d_0,
        "raw_d_120": raw_d_120,
        "raw_same_0": raw_same_0,
        "raw_same_120": raw_same_120,
        "bin_d_0": bin_d_0,
        "bin_same_0": bin_same_0,
        "bin_d_120": bin_d_120,
        "bin_same_120": bin_same_120,
        "k_exp": np.array(k_exp),
        "k_gauss": np.array(k_gauss),
        "r2_exp": np.array(r2_exp),
        "r2_gauss": np.array(r2_gauss),
    }


def main() -> None:
    dev = torch.device("cpu")   # the numbers of the report were measured on the CPU; MPS moves the 2D arrival steps by up to 0.4
    print(f"Running 3-seed psychophysics rebuild on {dev}...", flush=True)
    path = ENERGEN / "results/psychophysics/rebuilt_chronometry_shepard.npz"
    shepard_only = "--shepard-only" in sys.argv and path.exists()
    out = dict(np.load(path)) if shepard_only else {}
    fns = (measure_shepard,) if shepard_only else (measure_2d_chronometry, measure_3d_chronometry, measure_shepard)
    for fn in fns:
        out.update(fn(dev))
        np.savez(path, **out)
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
