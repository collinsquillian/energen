"""The geometry measurements of fig_geometry (panels a and b) and of the separability numbers, on the 3D runs.

    PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python -m analysis.measure.geometry

Writes analysis/inputs/measurements/geometry.npz; runs on MPS where there is one. The views, seeds and settings are
those of the first measurement (2026-12-05 to 2026-12-07), so that the file can be written again from the final
checkpoints. Only what the report and its slides read is measured. What was measured besides until 2026-12-13
(one blind start, the features in two dimensions, the usual CNN, the features on MNIST and STL-10, the circularity
of the heading, renders of a chair) took no random number from the generator of the views below (seed 2026): its
draws came from generators of its own (seeds 123 and 99), so the numbers are as they were.

  1. sphere   six-start Sim(3) descent of the volumetric model on 480 held-out views (80 objects, 8 per class, each at
              six tilts of 60 to 175 degrees, with zoom and shift inside the training spans): where the upright axis of
              each object ends and whether the view is read (sph_rank_{left_deg,around_deg,hit}: sim3d_vol_extrap_128_long
              seed 0; sph_norank_{left_deg,hit}: sim3d_vol_nce_only_128 seed 0), with the paths of the first 120 views
              of the first run (sph_rank_pole_traj). The descent goes through every level; the run's own test starts
              at level `descend_from`
  2. clouds   Fisher ratio, cosine silhouette and nearest-centroid accuracy of the features of those views, three
              seeds each [seeds, 3]: of the volumetric model before (u = 0, sep3d_raw) and after its descent
              (sep3d_can), and of the CNN trained on every pose (sep3d_cnn_oracle); nearest-centroid accuracy leaves
              the point out of its own centroid
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)

from ebm.config import Config
from ebm.rot3d.model import build as build3d, starts as rot3d_starts
from ebm.rot3d.train import levels as levels3d
from ebm.rot3d.sim3 import descents_sim3, lowest_sim3, slope_sim3
from ebm.rot3d.views import TOP, Shapes, rot, tilt, usual

from .. import paths

SIM3D = paths.CLUSTER / "sim3d"


def load_ckpt(model: torch.nn.Module, ckpt_path: Path, device: torch.device) -> None:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    for k in ("average", "ema", "model"):
        if k in ckpt:
            model.load_state_dict(ckpt[k])
            break
    model.eval()


def separability_metrics(X: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(Fisher Tr(S_B)/Tr(S_W), mean cosine silhouette, leave-one-out nearest-centroid accuracy %) of L2-normalised
    features. Nearest-centroid leaves the point out of its own centroid: with it inside, few points per class score 100%."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    classes = np.unique(y)
    mu_all = Xn.mean(0, keepdims=True)
    sb, sw = 0.0, 0.0
    sums, cnts = {}, {}
    for c in classes:
        Xc = Xn[y == c]
        muc = Xc.mean(0, keepdims=True)
        sums[c] = Xc.sum(0)
        cnts[c] = len(Xc)
        sb += len(Xc) * float(np.sum((muc - mu_all) ** 2))
        sw += float(np.sum((Xc - muc) ** 2))
    fisher = sb / max(sw, 1e-8)
    correct = 0
    for i in range(len(y)):
        best_c, best_d = None, 1e9
        for c in classes:
            cent = (sums[c] - Xn[i]) / max(cnts[c] - 1, 1) if c == y[i] else sums[c] / cnts[c]
            cent = cent / (np.linalg.norm(cent) + 1e-8)
            d = float(np.sum((Xn[i] - cent) ** 2))
            if d < best_d:
                best_d, best_c = d, c
        correct += int(best_c == y[i])
    ncc = 100.0 * correct / len(y)
    sim = Xn @ Xn.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    sil = np.zeros(len(y))
    for i in range(len(y)):
        same = (y == y[i])
        same[i] = False
        a_i = float(dist[i, same].mean()) if same.any() else 0.0
        b_i = min(float(dist[i, y == c].mean()) for c in classes if c != y[i])
        sil[i] = (b_i - a_i) / max(a_i, b_i, 1e-8)
    return fisher, float(sil.mean()), ncc


def sphere(saved: dict, device: torch.device):
    """Part 1. Returns the held-out objects' shapes and the 480 views with their classes, for part 2."""
    run_long = SIM3D / "sim3d_vol_extrap_128_long/seed0"
    run_norank = SIM3D / "sim3d_vol_nce_only_128/seed0"
    cfg3 = Config.from_yaml(run_long / "config.yaml")
    a3 = cfg3.rot3d
    shapes = Shapes.load(cfg3, device)
    top_vec = torch.tensor(TOP, device=device, dtype=torch.float32)

    # 8 held-out objects of each of the 10 classes, each at the 6 tilts and directions of ood_specs: 480 views
    g = torch.Generator().manual_seed(2026)
    per_cls = 8
    val_sub = []
    for c in range(len(shapes.classes)):
        cand = shapes.val[shapes.y[shapes.val] == c]
        val_sub.append(cand[: min(per_cls, len(cand))])
    val_sub = torch.cat(val_sub)

    ood_specs = [(60, 0.0), (90, 0.0), (90, 2.094), (120, 4.189), (150, 1.047), (175, 3.142)]
    VIEWS, Y_SPHERE, R_GIVEN = [], [], []
    for deg, dir_rad in ood_specs:
        M = len(val_sub)
        hdg = 2 * math.pi * torch.rand(M, generator=g).to(device)
        T = tilt(torch.full((M,), math.radians(deg), device=device), torch.full((M,), dir_rad, device=device))
        R = T @ usual(hdg)
        # Mild in-span zoom/shift so it tests full Sim(3)
        zeta = ((2 * torch.rand(M, generator=g) - 1) * math.log(1.2)).to(device)
        shf = ((2 * torch.rand(M, 2, generator=g) - 1) * (2.0 / 16.0)).to(device)
        VIEWS.append(shapes.view(val_sub, R, zoom=zeta, shift=shf, base_scale=a3.base_scale))
        Y_SPHERE.append(shapes.y[val_sub])
        R_GIVEN.append(R)

    VIEWS = torch.cat(VIEWS)
    Y_SPHERE = torch.cat(Y_SPHERE)
    R_GIVEN = torch.cat(R_GIVEN)
    N_SPH = len(VIEWS)
    sigma3 = levels3d(a3, device)

    for tag, rpath in [("rank", run_long), ("norank", run_norank)]:
        traced = tag == "rank"                   # the paths and the direction of the ends are kept of this run only
        c_cur = Config.from_yaml(rpath / "config.yaml")
        m3 = build3d(len(shapes.classes), c_cur.rot3d).to(device)
        load_ckpt(m3, rpath / "checkpoints/last.pt", device)
        with torch.no_grad():
            Z3 = m3.prepare(VIEWS)

        # All 6 starts, step by step: the ends on all N_SPH views and, if traced, the paths of the first 120
        w = sigma3 / m3.unit_rot
        S_cnt = c_cur.rot3d.starts
        R0_all = rot3d_starts(S_cnt, device)
        best_e = None
        best_R_end = None
        best_uz_end = None
        best_ut_end = None
        best_traj = None  # [N_trace, 31, 3, 3]
        N_trace = 120

        for s_idx in range(S_cnt):
            R_c = R0_all[s_idx].expand(N_SPH, 3, 3).clone()
            uz_c = torch.zeros(N_SPH, device=device)
            ut_c = torch.zeros(N_SPH, 2, device=device)
            tr_list = [R_c[:N_trace].clone()] if traced else []
            for j in range(c_cur.rot3d.levels):
                kj = torch.full((N_SPH,), j, dtype=torch.long, device=device)
                for _ in range(c_cur.rot3d.descent_steps):
                    gr, gz, gt, _ = slope_sim3(m3, Z3, R_c, uz_c, ut_c, kj, train=False)
                    R_c = rot(-w[j] * m3.unit_rot * gr) @ R_c
                    uz_c = uz_c - w[j] * gz
                    ut_c = ut_c - w[j] * gt
                    if traced:
                        tr_list.append(R_c[:N_trace].clone())
            tr_stack = torch.stack(tr_list, dim=1) if traced else None  # [N_trace, 31, 3, 3]
            with torch.no_grad():
                last_k = torch.full((N_SPH,), len(sigma3) - 1, dtype=torch.long, device=device)
                e_end = m3.pose_energies(Z3, R_c, uz_c, ut_c, last_k)
            if best_e is None:
                best_e, best_R_end, best_uz_end, best_ut_end, best_traj = e_end, R_c, uz_c, ut_c, tr_stack
            else:
                low = e_end < best_e
                best_e = torch.where(low, e_end, best_e)
                best_R_end = torch.where(low[:, None, None], R_c, best_R_end)
                best_uz_end = torch.where(low, uz_c, best_uz_end)
                best_ut_end = torch.where(low[:, None], ut_c, best_ut_end)
                if traced:
                    low_tr = low[:N_trace, None, None, None]
                    best_traj = torch.where(low_tr, tr_stack, best_traj)

        with torch.no_grad():
            last_k = torch.full((N_SPH,), len(sigma3) - 1, dtype=torch.long, device=device)
            pred_y = m3.energies(Z3, best_R_end, best_uz_end, best_ut_end, last_k).argmin(1)
            hit = (pred_y == Y_SPHERE).cpu().numpy().astype(int)

            # Object pole in object's own frame that ended up pointing along TOP: (END^T @ TOP) where END = R_hyp @ R_given
            END_pose = best_R_end @ R_GIVEN
            pole_end = (END_pose.transpose(1, 2) @ top_vec).cpu().numpy()    # [N_SPH, 3]
            left_deg = np.rad2deg(np.arccos(np.clip(pole_end[:, 1], -1.0, 1.0)))
            if traced:
                # Trajectory poles for traced subset: note start of trajectory from given view -> winning start -> steps
                traj_poses = best_traj @ R_GIVEN[:N_trace, None]                 # [N_trace, 31, 3, 3]
                pole_traj = (traj_poses.transpose(2, 3) @ top_vec).cpu().numpy() # [N_trace, 31, 3]
                around_deg = np.rad2deg(np.arctan2(pole_end[:, 0], pole_end[:, 2]))

        if traced:
            saved[f"sph_{tag}_pole_traj"] = pole_traj
            saved[f"sph_{tag}_around_deg"] = around_deg
        saved[f"sph_{tag}_left_deg"] = left_deg
        saved[f"sph_{tag}_hit"] = hit

        stand = np.mean(left_deg < 10.0) * 100
        up30 = np.mean(left_deg <= 30.0) * 100
        side = np.mean((left_deg >= 60.0) & (left_deg < 120.0)) * 100
        down = np.mean(left_deg >= 150.0) * 100
        print(
            f"  [{tag}] stand(<10°)={stand:.1f}%, upright(<=30°)={up30:.1f}%, side(60-120°)={side:.1f}%, "
            f"down(>=150°)={down:.1f}%, OOD acc={hit.mean()*100:.1f}%",
            flush=True,
        )
    return shapes, VIEWS, Y_SPHERE


def separability_3d(saved: dict, device: torch.device, shapes: Shapes, VIEWS: torch.Tensor, Y_SPHERE: torch.Tensor) -> None:
    """Part 2 on the 3D views of part 1: the volumetric model before and after its descent, and the CNN trained on every pose."""
    N_SPH = len(VIEWS)
    y_np = Y_SPHERE.cpu().numpy()

    sep3d_raw, sep3d_can, sep3d_cnn_oracle = [], [], []
    for s in range(3):
        rp = SIM3D / f"sim3d_vol_extrap_128_long/seed{s}"
        cs = Config.from_yaml(rp / "config.yaml")
        ms = build3d(len(shapes.classes), cs.rot3d).to(device)
        load_ckpt(ms, rp / "checkpoints/last.pt", device)
        sig_s = levels3d(cs.rot3d, device)
        with torch.no_grad():
            Zs = ms.prepare(VIEWS)
            R_eye = torch.eye(3, device=device).unsqueeze(0).expand(N_SPH, 3, 3)
            z0 = torch.zeros(N_SPH, device=device)
            t0_v = torch.zeros(N_SPH, 2, device=device)
            emb_raw = ms._trunk_features(Zs, R_eye, z0, t0_v).cpu().numpy()

        ends = descents_sim3(ms, Zs, sig_s, cs.rot3d.descent_steps, cs.rot3d.starts)
        R_hat, uz_hat, ut_hat = lowest_sim3(ms, Zs, ends, sig_s)
        with torch.no_grad():
            emb_can = ms._trunk_features(Zs, R_hat, uz_hat, ut_hat).cpu().numpy()

        sep3d_raw.append(separability_metrics(emb_raw, y_np))
        sep3d_can.append(separability_metrics(emb_can, y_np))

        # CNN all-pose oracle
        cp = SIM3D / f"sim3d_cnn_every_pose_128/seed{s}"
        cc = Config.from_yaml(cp / "config.yaml")
        mc = build3d(len(shapes.classes), cc.rot3d).to(device)
        load_ckpt(mc, cp / "checkpoints/last.pt", device)
        with torch.no_grad():
            emb_c = mc.encode(VIEWS)[0].cpu().numpy()
        sep3d_cnn_oracle.append(separability_metrics(emb_c, y_np))

    for lbl, arr in [
        ("3D EBM raw (u=0)", sep3d_raw),
        ("3D EBM canonical (u_hat)", sep3d_can),
        ("3D CNN all-pose oracle", sep3d_cnn_oracle),
    ]:
        a_np = np.array(arr)
        print(
            f"  {lbl:26s}: Fisher={a_np[:,0].mean():.3f}±{a_np[:,0].std():.3f}, "
            f"Sil={a_np[:,1].mean():.3f}±{a_np[:,1].std():.3f}, NCC={a_np[:,2].mean():.1f}%±{a_np[:,2].std():.1f}%",
            flush=True,
        )
    saved["sep3d_raw"] = np.array(sep3d_raw)
    saved["sep3d_can"] = np.array(sep3d_can)
    saved["sep3d_cnn_oracle"] = np.array(sep3d_cnn_oracle)


def main() -> None:
    t0 = time.time()
    path = paths.MEASUREMENTS / "geometry.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    saved: dict[str, np.ndarray] = {}

    print("[1/2] Sphere: where the descents end, and their paths...", flush=True)
    shapes, VIEWS, Y_SPHERE = sphere(saved, device)
    print("[2/2] Separability of the features, three seeds...", flush=True)
    separability_3d(saved, device, shapes, VIEWS, Y_SPHERE)

    np.savez(path, **saved)
    print(f"Done in {time.time() - t0:.1f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
