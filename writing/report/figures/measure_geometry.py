"""The geometry measurements of the final report (Figure 9 and Table 3c), from the runs under experiments/cluster.

    MPLCONFIGDIR=/tmp/mplcache uv run --no-sync python writing/report/figures/measure_geometry.py [out.npz]

Writes results/geometry/measurements.npz (or out.npz), read by make_report_assets.py. Gathered on 2026-12-07 from the
scratch scripts that wrote the file first (the Antigravity agent's measure_geometry.py and finish_geometry.py of
2026-12-05, and three inline steps of that session: the leave-one-out STL-10 separability, the stratified sphere
paths and the chair renders), with the same
views, seeds and settings, so that the measurement can be repeated on the final checkpoints:

  1. sphere   6-start Sim(3) descent of the volumetric model on 480 held-out views tilted 60-175 degrees: where the
              upright axis of each object ends (sph_rank_*: sim3d_vol_extrap_128_long seed 0; sph_norank_*:
              sim3d_vol_nce_only_128 seed 0), one blind start (sph_blind_pole_traj), 50 stratified paths for drawing
              (sph_strat_pole_traj)
  2. clouds   Fisher ratio, cosine silhouette and nearest-centroid accuracy of the features of those views before
              (u = 0) and after descent, three seeds (sep3d_*; CNN usual and every-pose at the same views); the same
              for 200 MNIST test digits (annealed_supervised) and 200 STL-10 test photos (annealed_supervised_resnet32_stl10)
              under rotations of 110-160 degrees with zoom and shift (sep2d_*); nearest-centroid accuracy leaves the
              point out of its own centroid; 2D embedding of seed 0 (cloud3d_*: t-SNE if scikit-learn is installed,
              otherwise PCA of the normalised features, which is what the report shows: scikit-learn is not a dependency)
  3. loops    heading circularity: 6 held-out objects per class spun about the vertical (36 headings; 72 for the
              drawn loops), Fourier share of the first harmonic in the latent (C1) against that of the pixels (circ3d_*);
              8 MNIST digits per class turned in the plane (circ2d_*)
  4. chair    six renders of one held-out chair at the resting poses of panel b (chair_pose_*)
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

from ebm import utils
from ebm.annealed.energy import any_class
from ebm.annealed.inference import descend as descend2d_multi
from ebm.annealed.train import build as build2d, probe_images
from ebm.config import Config
from ebm.results import find_runs
from ebm.rot3d.model import build as build3d, starts as rot3d_starts
from ebm.rot3d.train import levels as levels3d
from ebm.rot3d.sim3 import descents_sim3, lowest_sim3, slope_sim3
from ebm.rot3d.views import DIRECTIONS, TILTS, TOP, Shapes, rot, tilt, usual

t0 = time.time()
OUT_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/geometry/measurements.npz")
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

saved: dict[str, np.ndarray] = {}


def load_ckpt(model: torch.nn.Module, ckpt_path: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    for k in ("average", "ema", "model"):
        if k in ckpt:
            model.load_state_dict(ckpt[k])
            break
    model.eval()


def separability_metrics(X: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(Fisher Tr(S_B)/Tr(S_W), mean cosine silhouette, leave-one-out nearest-centroid accuracy %) of L2-normalised
    features. The scratch work first scored nearest-centroid with each point inside its own centroid, then (for STL-10,
    3 photos per class, where that gave 100%) left the point out; the report's caption says leave-one-out, so every
    domain is scored that way here."""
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


def pca_2d(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var_frac = (S ** 2) / max(float(np.sum(S ** 2)), 1e-12)
    return Xc @ Vt[:2].T, var_frac


def tsne_or_pca(X: np.ndarray, seed: int = 0) -> np.ndarray:
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    try:
        from sklearn.manifold import TSNE
        return TSNE(n_components=2, perplexity=28, init="pca", learning_rate="auto", random_state=seed).fit_transform(Xn)
    except Exception:
        return pca_2d(Xn)[0]



def circularity_metrics(Z_loop: np.ndarray) -> dict[str, float]:
    """Z_loop: [M, D] embeddings at M=72 uniform angles around [0, 2*pi).
    Computes:
      - c1_power: fraction of non-DC Fourier power in the fundamental m=1 circular harmonic!
      - c2_power: fraction of non-DC Fourier power in m=2 (180-deg symmetric folding)
      - pca2_var: fraction of total variance explained by top-2 PCA plane
      - circle_r2: 1 - Var(r) / Mean(r^2) after standardizing or raw in top-2 PCA plane
      - aspect: sqrt(lambda_2 / lambda_1) in [0, 1] (1 = isotropic circle, 0 = collapsed line)
      - winding: topological winding number around origin in top-2 PCA plane
    """
    Zc = Z_loop - Z_loop.mean(axis=0, keepdims=True)
    # Discrete Fourier transform along angle axis (M=72)
    fft = np.fft.rfft(Zc, axis=0)  # [M//2 + 1, D]
    pwr = np.sum(np.abs(fft) ** 2, axis=1)  # [37]
    # Account for conjugate symmetry on interior modes 1..M//2-1
    weights = np.ones_like(pwr) * 2.0
    weights[0] = 0.0
    if len(Z_loop) % 2 == 0:
        weights[-1] = 1.0
    harm_pwr = pwr * weights
    tot_pwr = max(float(np.sum(harm_pwr[1:])), 1e-12)
    c1 = float(harm_pwr[1] / tot_pwr)
    c2 = float(harm_pwr[2] / tot_pwr)
    c4 = float(harm_pwr[4] / tot_pwr)

    pts2, vfrac = pca_2d(Zc)
    pca2 = float(vfrac[0] + vfrac[1])
    aspect = float(np.sqrt(max(vfrac[1], 0.0) / max(vfrac[0], 1e-12)))
    radii = np.linalg.norm(pts2, axis=1)
    circle_ness = float(1.0 - np.var(radii) / max(float(np.mean(radii ** 2)), 1e-12)) * aspect

    ang = np.arctan2(pts2[:, 1], pts2[:, 0])
    d_ang = (np.diff(np.append(ang, ang[0])) + np.pi) % (2 * np.pi) - np.pi
    winding = abs(float(np.sum(d_ang) / (2 * np.pi)))
    return {
        "c1": c1,
        "c2": c2,
        "c4": c4,
        "pca2": pca2,
        "aspect": aspect,
        "circle_score": circle_ness,
        "winding": winding,
    }



# =========================================================================
# 1. 3D Orientation Sphere (S^2) Start/End Points & Geodesic Trajectories
# =========================================================================
print("[1/4] Computing 3D S^2 sphere start/end points & trajectories...", flush=True)
run_long = Path("experiments/cluster/sim3d/sim3d_vol_extrap_128_long/seed0")
run_norank = Path("experiments/cluster/sim3d/sim3d_vol_nce_only_128/seed0")
cfg3 = Config.from_yaml(run_long / "config.yaml")
a3 = cfg3.rot3d
shapes = Shapes.load(cfg3, device)
top_vec = torch.tensor(TOP, device=device, dtype=torch.float32)

# Stratified sample of 60 held-out objects across all 10 classes * 6 OOD tilts (60, 90, 120, 150, 180 + directions) = 360 OOD views
g = torch.Generator().manual_seed(2026)
per_cls = 8  # 80 held-out objects
val_sub = []
for c in range(len(shapes.classes)):
    cand = shapes.val[shapes.y[shapes.val] == c]
    val_sub.append(cand[: min(per_cls, len(cand))])
val_sub = torch.cat(val_sub)  # ~80 objects

ood_specs = [(60, 0.0), (90, 0.0), (90, 2.094), (120, 4.189), (150, 1.047), (175, 3.142)]
VIEWS, Y_SPHERE, R_GIVEN, DEG_INIT = [], [], [], []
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
    DEG_INIT.append(torch.full((M,), float(deg)))

VIEWS = torch.cat(VIEWS)
Y_SPHERE = torch.cat(Y_SPHERE)
R_GIVEN = torch.cat(R_GIVEN)
DEG_INIT = torch.cat(DEG_INIT)
N_SPH = len(VIEWS)
sigma3 = levels3d(a3, device)

for tag, rpath in [("rank", run_long), ("norank", run_norank)]:
    c_cur = Config.from_yaml(rpath / "config.yaml")
    m3 = build3d(len(shapes.classes), c_cur.rot3d).to(device)
    load_ckpt(m3, rpath / "checkpoints/last.pt")
    with torch.no_grad():
        Z3 = m3.prepare(VIEWS)

    # Trace all 6 starts step-by-step on the first 120 views (and endpoints on all N_SPH views)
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
        tr_list = [R_c[:N_trace].clone()]
        for j in range(c_cur.rot3d.levels):
            kj = torch.full((N_SPH,), j, dtype=torch.long, device=device)
            for _ in range(c_cur.rot3d.descent_steps):
                gr, gz, gt, _ = slope_sim3(m3, Z3, R_c, uz_c, ut_c, kj, train=False)
                R_c = rot(-w[j] * m3.unit_rot * gr) @ R_c
                uz_c = uz_c - w[j] * gz
                ut_c = ut_c - w[j] * gt
                tr_list.append(R_c[:N_trace].clone())
        tr_stack = torch.stack(tr_list, dim=1)  # [N_trace, 31, 3, 3]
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
            low_tr = low[:N_trace, None, None, None]
            best_traj = torch.where(low_tr, tr_stack, best_traj)

    with torch.no_grad():
        last_k = torch.full((N_SPH,), len(sigma3) - 1, dtype=torch.long, device=device)
        pred_y = m3.energies(Z3, best_R_end, best_uz_end, best_ut_end, last_k).argmin(1)
        hit = (pred_y == Y_SPHERE).cpu().numpy().astype(int)

        # Object pole in object's own frame that ended up pointing along TOP: (END^T @ TOP) where END = R_hyp @ R_given
        # Note: at R_hyp = I (initial given view), pole_start = R_given^T @ TOP
        pole_start = (R_GIVEN.transpose(1, 2) @ top_vec).cpu().numpy()  # [N_SPH, 3]
        END_pose = best_R_end @ R_GIVEN
        pole_end = (END_pose.transpose(1, 2) @ top_vec).cpu().numpy()    # [N_SPH, 3]
        # Trajectory poles for traced subset: note start of trajectory from given view -> winning start -> steps
        traj_poses = best_traj @ R_GIVEN[:N_trace, None]                 # [N_trace, 31, 3, 3]
        pole_traj = (traj_poses.transpose(2, 3) @ top_vec).cpu().numpy() # [N_trace, 31, 3]

        left_deg = np.rad2deg(np.arccos(np.clip(pole_end[:, 1], -1.0, 1.0)))
        around_deg = np.rad2deg(np.arctan2(pole_end[:, 0], pole_end[:, 2]))

    saved[f"sph_{tag}_pole_start"] = pole_start
    saved[f"sph_{tag}_pole_end"] = pole_end
    saved[f"sph_{tag}_pole_traj"] = pole_traj
    saved[f"sph_{tag}_left_deg"] = left_deg
    saved[f"sph_{tag}_around_deg"] = around_deg
    saved[f"sph_{tag}_hit"] = hit
    saved[f"sph_{tag}_y"] = Y_SPHERE.cpu().numpy()

    stand = np.mean(left_deg < 10.0) * 100
    up30 = np.mean(left_deg <= 30.0) * 100
    side = np.mean((left_deg >= 60.0) & (left_deg < 120.0)) * 100
    down = np.mean(left_deg >= 150.0) * 100
    print(
        f"  [{tag}] stand(<10°)={stand:.1f}%, upright(<=30°)={up30:.1f}%, side(60-120°)={side:.1f}%, "
        f"down(>=150°)={down:.1f}%, OOD acc={hit.mean()*100:.1f}%",
        flush=True,
    )

    # Also run single blind start (R0 = I_3) on the rank model so continuous path from given view -> North Pole is 100% smooth on S^2!
    if tag == "rank":
        R_b = torch.eye(3, device=device).unsqueeze(0).expand(N_trace, 3, 3).clone()
        uz_b = torch.zeros(N_trace, device=device)
        ut_b = torch.zeros(N_trace, 2, device=device)
        Z_sub = Z3[:N_trace]
        tr_b = [R_b.clone()]
        for j in range(c_cur.rot3d.levels):
            kj = torch.full((N_trace,), j, dtype=torch.long, device=device)
            for _ in range(c_cur.rot3d.descent_steps):
                gr, gz, gt, _ = slope_sim3(m3, Z_sub, R_b, uz_b, ut_b, kj, train=False)
                R_b = rot(-w[j] * m3.unit_rot * gr) @ R_b
                uz_b = uz_b - w[j] * gz
                ut_b = ut_b - w[j] * gt
                tr_b.append(R_b.clone())
        tr_b_stack = torch.stack(tr_b, dim=1) @ R_GIVEN[:N_trace, None]
        pole_traj_blind = (tr_b_stack.transpose(2, 3) @ top_vec).cpu().numpy()
        saved["sph_blind_pole_traj"] = pole_traj_blind
        left_b = np.rad2deg(np.arccos(np.clip(pole_traj_blind[:, -1, 1], -1.0, 1.0)))
        print(f"  [blind 1-start] stand(<10°)={np.mean(left_b<10)*100:.1f}%, upright(<=30°)={np.mean(left_b<=30)*100:.1f}%", flush=True)

np.savez(OUT_FILE, **saved)


# =========================================================================
# 2. Embedding Point Clouds & Concept Separability (3D Sim(3) & 2D Annealed, 3 seeds)
# =========================================================================
print("[2/4] Measuring embedding point clouds & concept separability across 3 seeds...", flush=True)
y_np = Y_SPHERE.cpu().numpy()
saved["cloud3d_classes"] = np.array([c.replace("_", " ") for c in shapes.classes])
saved["cloud3d_y"] = y_np

sep3d_raw, sep3d_can, sep3d_cnn_usual, sep3d_cnn_oracle = [], [], [], []
for s in range(3):
    # Volumetric EBM (extrap 24k has all 3 seeds at 20k-24k; extrap_128_long has all 3 seeds too!)
    rp = Path(f"experiments/cluster/sim3d/sim3d_vol_extrap_128_long/seed{s}")
    cs = Config.from_yaml(rp / "config.yaml")
    ms = build3d(len(shapes.classes), cs.rot3d).to(device)
    load_ckpt(ms, rp / "checkpoints/last.pt")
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
    if s == 0:
        saved["cloud3d_emb_raw_2d"] = tsne_or_pca(emb_raw, seed=42)
        saved["cloud3d_emb_can_2d"] = tsne_or_pca(emb_can, seed=42)
        saved["cloud3d_pca_raw_2d"] = pca_2d(emb_raw)[0]
        saved["cloud3d_pca_can_2d"] = pca_2d(emb_can)[0]

    # Matched CNN usual & CNN all-pose oracle
    for cname, bucket in [("sim3d_cnn_usual_128", sep3d_cnn_usual), ("sim3d_cnn_every_pose_128", sep3d_cnn_oracle)]:
        cp = Path(f"experiments/cluster/sim3d/{cname}/seed{s}")
        cc = Config.from_yaml(cp / "config.yaml")
        mc = build3d(len(shapes.classes), cc.rot3d).to(device)
        load_ckpt(mc, cp / "checkpoints/last.pt")
        with torch.no_grad():
            emb_c = mc.encode(VIEWS)[0].cpu().numpy()
        bucket.append(separability_metrics(emb_c, y_np))
        if s == 0 and cname == "sim3d_cnn_usual_128":
            saved["cloud3d_emb_cnn_2d"] = tsne_or_pca(emb_c, seed=42)

for lbl, arr in [
    ("3D EBM raw (u=0)", sep3d_raw),
    ("3D EBM canonical (u_hat)", sep3d_can),
    ("3D CNN usual", sep3d_cnn_usual),
    ("3D CNN all-pose oracle", sep3d_cnn_oracle),
]:
    a_np = np.array(arr)
    saved[f"sep_{lbl[:10].strip().replace(' ', '_')}"] = a_np
    print(
        f"  {lbl:26s}: Fisher={a_np[:,0].mean():.3f}±{a_np[:,0].std():.3f}, "
        f"Sil={a_np[:,1].mean():.3f}±{a_np[:,1].std():.3f}, NCC={a_np[:,2].mean():.1f}%±{a_np[:,2].std():.1f}%",
        flush=True,
    )
saved["sep3d_raw"] = np.array(sep3d_raw)
saved["sep3d_can"] = np.array(sep3d_can)
saved["sep3d_cnn_usual"] = np.array(sep3d_cnn_usual)
saved["sep3d_cnn_oracle"] = np.array(sep3d_cnn_oracle)
np.savez(OUT_FILE, **saved)

for ds_name, run_tag in [("mnist", "annealed_supervised")]:   # STL-10: the faster variant in stage 2B below
    runs_2d = sorted(find_runs("experiments/cluster", [run_tag]), key=lambda r: r.seed)
    c2 = Config.from_yaml(runs_2d[0].config_path)
    imgs2 = probe_images(c2, "test", device)
    # Stratified 200 test images distorted by OOD rotation (110..160 deg) + zoom + shift
    g2 = torch.Generator().manual_seed(123)
    idx2 = torch.cat([torch.nonzero(imgs2.y.cpu() == c).flatten()[:20] for c in range(10)]).to(device)
    x_clean, y2_t = imgs2.x[idx2], imgs2.y[idx2].cpu().numpy()
    B2 = len(x_clean)
    net0, warp0, sig0 = build2d(c2, device)
    ang2 = ((110.0 + 50.0 * torch.rand(B2, generator=g2)) * (torch.randint(0, 2, (B2,), generator=g2) * 2 - 1)).deg2rad().to(device)
    zm2 = ((2 * torch.rand(B2, generator=g2) - 1) * math.log(1.25)).to(device)
    sh2 = ((2 * torch.rand(B2, 2, generator=g2) - 1) * (2.5 / warp0.half)).to(device)
    q_pose = torch.stack([ang2, zm2, sh2[:, 0], sh2[:, 1], torch.zeros_like(ang2)], dim=1)
    x_ood = warp0.view(x_clean, q_pose)

    cfg_4s = replace(c2.annealed, starts=4, pick="sum")
    s_raw_2d, s_can_2d = [], []
    for r in runs_2d:
        net2, warp2, sig2 = build2d(c2, device)
        load_ckpt(net2, r.path / "checkpoints/last.pt")
        with torch.no_grad():
            v_in = (x_ood - 0.5) / 0.25 if c2.annealed.net == "resnet" else x_ood
            f_raw = net2.features(v_in).cpu().numpy()
        u_best, _ = descend2d_multi(net2, warp2, x_ood, sig2, cfg_4s)
        with torch.no_grad():
            x_can = warp2.unwarp(x_ood, u_best)
            v_can = (x_can - 0.5) / 0.25 if c2.annealed.net == "resnet" else x_can
            f_can = net2.features(v_can).cpu().numpy()
        s_raw_2d.append(separability_metrics(f_raw, y2_t))
        s_can_2d.append(separability_metrics(f_can, y2_t))
        if ds_name == "mnist" and r.seed == 0:
            saved["cloud2d_mnist_raw"] = tsne_or_pca(f_raw, seed=7)
            saved["cloud2d_mnist_can"] = tsne_or_pca(f_can, seed=7)
            saved["cloud2d_mnist_y"] = y2_t
    sr, sc = np.array(s_raw_2d), np.array(s_can_2d)
    saved[f"sep2d_{ds_name}_raw"] = sr
    saved[f"sep2d_{ds_name}_can"] = sc
    np.savez(OUT_FILE, **saved)
    print(
        f"  [2D {ds_name}] raw: Fisher={sr[:,0].mean():.3f}, Sil={sr[:,1].mean():.3f}, NCC={sr[:,2].mean():.1f}% -> "
        f"can: Fisher={sc[:,0].mean():.3f}, Sil={sc[:,1].mean():.3f}, NCC={sc[:,2].mean():.1f}%",
        flush=True,
    )


device = torch.device("cpu")   # the continuation ran on the CPU, as in finish_geometry.py
# 2B. STL-10 separability: annealed_supervised_resnet32_stl10 (the same 5.19M ResNet at 32 px), 20 test photos per class
print("[2B] Computing STL-10 ResNet OOD concept separability...", flush=True)
runs_stl = sorted(find_runs("experiments/cluster", ["annealed_supervised_resnet32_stl10"]), key=lambda r: r.seed)
c2 = Config.from_yaml(runs_stl[0].config_path)
imgs2 = probe_images(c2, "test", device)
g2 = torch.Generator().manual_seed(123)
idx2 = torch.cat([torch.nonzero(imgs2.y.cpu() == c).flatten()[:20] for c in range(10)])
x_clean, y2_t = imgs2.x[idx2], imgs2.y[idx2].cpu().numpy()
B2 = len(x_clean)
_, warp0, _ = build2d(c2, device)
ang2 = ((110.0 + 50.0 * torch.rand(B2, generator=g2)) * (torch.randint(0, 2, (B2,), generator=g2) * 2 - 1)).deg2rad()
zm2 = (2 * torch.rand(B2, generator=g2) - 1) * math.log(1.25)
sh2 = (2 * torch.rand(B2, 2, generator=g2) - 1) * (2.5 / warp0.half)
q_pose = torch.stack([ang2, zm2, sh2[:, 0], sh2[:, 1], torch.zeros_like(ang2)], dim=1)
x_ood = warp0.view(x_clean, q_pose)
cfg_4s = replace(c2.annealed, starts=4, pick="sum")
s_raw_stl, s_can_stl = [], []
for r in runs_stl:
    net2, warp2, sig2 = build2d(c2, device)
    load_ckpt(net2, r.path / "checkpoints/last.pt")
    with torch.no_grad():
        f_raw = net2.features((x_ood - 0.5) / 0.25).numpy()
    u_best, _ = descend2d_multi(net2, warp2, x_ood, sig2, cfg_4s)
    with torch.no_grad():
        f_can = net2.features((warp2.unwarp(x_ood, u_best) - 0.5) / 0.25).numpy()
    s_raw_stl.append(separability_metrics(f_raw, y2_t))
    s_can_stl.append(separability_metrics(f_can, y2_t))
sr, sc = np.array(s_raw_stl), np.array(s_can_stl)
saved["sep2d_stl10_raw"] = sr
saved["sep2d_stl10_can"] = sc
np.savez(OUT_FILE, **saved)
print(
    f"  [2D stl10] raw: Fisher={sr[:,0].mean():.3f}, Sil={sr[:,1].mean():.3f}, NCC={sr[:,2].mean():.1f}% -> "
    f"can: Fisher={sc[:,0].mean():.3f}, Sil={sc[:,1].mean():.3f}, NCC={sc[:,2].mean():.1f}%",
    flush=True,
)

# 3. 3D Annealed Volumetric Model circularity vs heading prominence (M=36 -> every 10 deg, 60 held-out objects)
print("[3/4] Measuring 3D Annealed Volumetric embedding circularity vs heading prominence...", flush=True)
run_long = Path("experiments/cluster/sim3d/sim3d_vol_extrap_128_long/seed0")
cfg3 = Config.from_yaml(run_long / "config.yaml")
a3 = cfg3.rot3d
shapes = Shapes.load(cfg3, device)

M_ANG = 36
psis = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / M_ANG), M_ANG)
R_headings = usual(psis)
z_z = torch.zeros(M_ANG)
t_z = torch.zeros(M_ANG, 2)

m3_seeds, cnn3_seeds = [], []
for s in range(3):
    rp = Path(f"experiments/cluster/sim3d/sim3d_vol_extrap_128_long/seed{s}")
    cs = Config.from_yaml(rp / "config.yaml")
    ms = build3d(len(shapes.classes), cs.rot3d)
    load_ckpt(ms, rp / "checkpoints/last.pt")
    m3_seeds.append(ms)

    cp = Path(f"experiments/cluster/sim3d/sim3d_cnn_usual_128/seed{s}")
    cc = Config.from_yaml(cp / "config.yaml")
    mc = build3d(len(shapes.classes), cc.rot3d)
    load_ckpt(mc, cp / "checkpoints/last.pt")
    cnn3_seeds.append(mc)

cls_names = [c.replace("_", " ") for c in shapes.classes]
obj_prom_m1, obj_prom_fb, obj_circ_c1, obj_circ_c2, obj_circ_score, obj_pca2, obj_cnn_c1, obj_cnn_cs, obj_cls = (
    [], [], [], [], [], [], [], [], []
)

for c_id, cname in enumerate(cls_names):
    c_objs = shapes.val[shapes.y[shapes.val] == c_id][:6]
    for j_o, oid in enumerate(c_objs):
        with torch.no_grad():
            imgs_loop = shapes.view(oid.expand(M_ANG), R_headings, zoom=z_z, shift=t_z, base_scale=a3.base_scale)
            img_flat = imgs_loop.flatten(1).numpy()
            img_m = circularity_metrics(img_flat)
            half = M_ANG // 2
            fb_diff = float(np.mean(np.linalg.norm(img_flat[:half] - img_flat[half:], axis=1)))
            all_std = float(np.mean(np.linalg.norm(img_flat - img_flat.mean(0, keepdims=True), axis=1))) + 1e-8
            fb_prom = fb_diff / (math.sqrt(2.0) * all_std)

            c1_s, c2_s, cs_s, p2_s, cnn_c1_s, cnn_cs_s = [], [], [], [], [], []
            for s_i, (ms, mc) in enumerate(zip(m3_seeds, cnn3_seeds)):
                z_loop = ms.prepare(imgs_loop).numpy()
                cm = circularity_metrics(z_loop)
                c1_s.append(cm["c1"])
                c2_s.append(cm["c2"])
                cs_s.append(cm["circle_score"])
                p2_s.append(cm["pca2"])
                z_cnn_loop = mc.encode(imgs_loop)[0].numpy()
                cm_cnn = circularity_metrics(z_cnn_loop)
                cnn_c1_s.append(cm_cnn["c1"])
                cnn_cs_s.append(cm_cnn["circle_score"])
                if s_i == 0 and j_o == 0:
                    # Denser 72-angle loop for plotted class examples so curves look silky-smooth!
                    psis72 = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / 72), 72)
                    im72 = shapes.view(oid.expand(72), usual(psis72), zoom=torch.zeros(72), shift=torch.zeros(72, 2), base_scale=a3.base_scale)
                    saved[f"loop3d_{cname.replace(' ', '_')}"] = pca_2d(ms.prepare(im72).numpy())[0]
                    saved[f"loop3d_cnn_{cname.replace(' ', '_')}"] = pca_2d(mc.encode(im72)[0].numpy())[0]

        obj_prom_m1.append(img_m["c1"])
        obj_prom_fb.append(fb_prom)
        obj_circ_c1.append(float(np.mean(c1_s)))
        obj_circ_c2.append(float(np.mean(c2_s)))
        obj_circ_score.append(float(np.mean(cs_s)))
        obj_pca2.append(float(np.mean(p2_s)))
        obj_cnn_c1.append(float(np.mean(cnn_c1_s)))
        obj_cnn_cs.append(float(np.mean(cnn_cs_s)))
        obj_cls.append(c_id)

obj_prom_m1 = np.array(obj_prom_m1)
obj_prom_fb = np.array(obj_prom_fb)
obj_circ_c1 = np.array(obj_circ_c1)
obj_circ_c2 = np.array(obj_circ_c2)
obj_circ_score = np.array(obj_circ_score)
obj_pca2 = np.array(obj_pca2)
obj_cnn_c1 = np.array(obj_cnn_c1)
obj_cnn_cs = np.array(obj_cnn_cs)
obj_cls = np.array(obj_cls)

r_corr_m1 = float(np.corrcoef(obj_prom_m1, obj_circ_c1)[0, 1])
r_corr_cs = float(np.corrcoef(obj_prom_fb, obj_circ_score)[0, 1])
print(f"  [3D Annealed Vol.] r(prom_m1, emb_c1)={r_corr_m1:.3f}, r(fb_prom, circle_score)={r_corr_cs:.3f}", flush=True)
print(f"  [Mean CircleScore] Annealed EBM={obj_circ_score.mean():.3f} (C1={obj_circ_c1.mean():.3f}) vs CNN={obj_cnn_cs.mean():.3f} (C1={obj_cnn_c1.mean():.3f})", flush=True)
for c_id, cname in enumerate(cls_names):
    m = obj_cls == c_id
    print(
        f"    {cname:12s}: prom_m1={obj_prom_m1[m].mean():.2f}, fb={obj_prom_fb[m].mean():.2f} -> "
        f"EBM C1={obj_circ_c1[m].mean():.2f}, C2={obj_circ_c2[m].mean():.2f}, Circ={obj_circ_score[m].mean():.2f} | CNN Circ={obj_cnn_cs[m].mean():.2f}",
        flush=True,
    )

saved["circ3d_prom_m1"] = obj_prom_m1
saved["circ3d_prom_fb"] = obj_prom_fb
saved["circ3d_emb_c1"] = obj_circ_c1
saved["circ3d_emb_c2"] = obj_circ_c2
saved["circ3d_circle_score"] = obj_circ_score
saved["circ3d_pca2"] = obj_pca2
saved["circ3d_cnn_c1"] = obj_cnn_c1
saved["circ3d_cnn_circle_score"] = obj_cnn_cs
saved["circ3d_cls"] = obj_cls
np.savez(OUT_FILE, **saved)

# 4. 2D Annealed Model (`ebm/annealed`) circularity under 360° rotation
print("[4/4] Measuring 2D Annealed (`ebm/annealed`) embedding circularity under 360° rotation...", flush=True)
runs_ann_m = sorted(find_runs("experiments/cluster", ["annealed_supervised"]), key=lambda r: r.seed)
c2m = Config.from_yaml(runs_ann_m[0].config_path)
imgs_m = probe_images(c2m, "test", device)
nets_2m = []
for r in runs_ann_m:
    nm, wm, _ = build2d(c2m, device)
    load_ckpt(nm, r.path / "checkpoints/last.pt")
    nets_2m.append((nm, wm))

thetas_72 = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / 72), 72)
q_rot72 = torch.zeros(72, 5)
q_rot72[:, 0] = thetas_72

m2d_prom, m2d_c1, m2d_c2, m2d_cs, m2d_cls = [], [], [], [], []
for d_cls in range(10):
    d_ids = torch.nonzero(imgs_m.y == d_cls).flatten()[:8]
    for j_d, did in enumerate(d_ids):
        with torch.no_grad():
            x_rep = imgs_m.x[did : did + 1].expand(72, -1, -1, -1)
            x_rot = nets_2m[0][1].view(x_rep, q_rot72)
            im_cm = circularity_metrics(x_rot.flatten(1).numpy())
            c1_l, c2_l, cs_l = [], [], []
            for s_i, (nm, _) in enumerate(nets_2m):
                feat_loop = nm.features(x_rot).numpy()
                fcm = circularity_metrics(feat_loop)
                c1_l.append(fcm["c1"])
                c2_l.append(fcm["c2"])
                cs_l.append(fcm["circle_score"])
                if s_i == 0 and j_d == 0:
                    saved[f"loop2d_digit_{d_cls}"] = pca_2d(feat_loop)[0]
        m2d_prom.append(im_cm["c1"])
        m2d_c1.append(float(np.mean(c1_l)))
        m2d_c2.append(float(np.mean(c2_l)))
        m2d_cs.append(float(np.mean(cs_l)))
        m2d_cls.append(d_cls)

m2d_prom, m2d_c1, m2d_c2, m2d_cs, m2d_cls = map(np.array, (m2d_prom, m2d_c1, m2d_c2, m2d_cs, m2d_cls))
print(f"  [2D Annealed MNIST] r(prom_m1, emb_c1)={float(np.corrcoef(m2d_prom, m2d_c1)[0, 1]):.3f}", flush=True)
for d_cls in range(10):
    m = m2d_cls == d_cls
    print(f"    digit {d_cls}: prom_m1={m2d_prom[m].mean():.2f} -> emb C1={m2d_c1[m].mean():.2f}, C2={m2d_c2[m].mean():.2f}, CircScore={m2d_cs[m].mean():.2f}", flush=True)

saved["circ2d_prom_m1"] = m2d_prom
saved["circ2d_emb_c1"] = m2d_c1
saved["circ2d_emb_c2"] = m2d_c2
saved["circ2d_circle_score"] = m2d_cs
saved["circ2d_cls"] = m2d_cls

np.savez(OUT_FILE, **saved)

# =========================================================================
# 5. Stratified sphere paths for drawing (one blind start; 10 objects at each of 60, 90, 120, 145, 165 degrees)
# =========================================================================
print("[5] Stratified pole paths for panel a...", flush=True)
rp = Path("experiments/cluster/sim3d/sim3d_vol_extrap_128_long/seed0")
cfg = Config.from_yaml(rp / "config.yaml")
a3 = cfg.rot3d
shapes = Shapes.load(cfg, device)
m3 = build3d(len(shapes.classes), a3)
load_ckpt(m3, rp / "checkpoints/last.pt")
sig = levels3d(a3, device); w = sig / m3.unit_rot
top_v = torch.tensor(TOP, dtype=torch.float32)
g = torch.Generator().manual_seed(99)
objs10 = torch.stack([shapes.val[shapes.y[shapes.val] == c][0] for c in range(10)])
vs, rs = [], []
for deg in (60, 90, 120, 145, 165):
    hdg = 2 * math.pi * torch.rand(10, generator=g)
    dr = 2 * math.pi * torch.rand(10, generator=g)
    R = tilt(torch.full((10,), math.radians(deg)), dr) @ usual(hdg)
    vs.append(shapes.view(objs10, R, base_scale=a3.base_scale))
    rs.append(R)
V = torch.cat(vs); Rg = torch.cat(rs); B = len(V)
with torch.no_grad():
    Z = m3.prepare(V)
Rc = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
uz = torch.zeros(B); ut = torch.zeros(B, 2)
tr = [Rc.clone()]
for j in range(a3.levels):
    kj = torch.full((B,), j, dtype=torch.long)
    for _ in range(a3.descent_steps):
        gr, gz, gt, _ = slope_sim3(m3, Z, Rc, uz, ut, kj, train=False)
        Rc = rot(-w[j] * m3.unit_rot * gr) @ Rc
        uz = uz - w[j] * gz; ut = ut - w[j] * gt
        tr.append(Rc.clone())
poses = torch.stack(tr, 1) @ Rg[:, None]
poles = (poses.transpose(2, 3) @ top_v).detach().numpy()
saved["sph_strat_pole_traj"] = poles
end_t = np.rad2deg(np.arccos(np.clip(poles[:, -1, 1], -1, 1)))
init_t = np.rad2deg(np.arccos(np.clip(poles[:, 0, 1], -1, 1)))
for deg in (60, 90, 120, 145, 165):
    m = np.abs(init_t - deg) < 3
    print(f"  init {deg}°: {np.sum(end_t[m] <= 25)}/10 upright, {np.sum((end_t[m] >= 65) & (end_t[m] <= 115))}/10 side, {np.sum(end_t[m] >= 145)}/10 inv", flush=True)

# =========================================================================
# 6. Chair renders at the resting poses of panel b (no model involved)
# =========================================================================
print("[6] Chair pose renders...", flush=True)
chair_cls = shapes.classes.index("chair")
cid = shapes.val[shapes.y[shapes.val] == chair_cls][0]
hdg = torch.tensor([0.35])
for name, deg, dir_deg in [("upright", 0.0, 0.0), ("front_up", 90.0, 0.0), ("back_up", 90.0, 180.0),
                           ("left_flank", 90.0, 90.0), ("right_flank", 90.0, 270.0), ("upside_down", 180.0, 0.0)]:
    for d_try in np.linspace(0, 2 * math.pi, 360, endpoint=False):
        R_try = tilt(torch.tensor([math.radians(deg)]), torch.tensor([float(d_try)])) @ usual(torch.tensor([0.0]))
        p = (R_try[0].T @ top_v).numpy()
        a_got = math.degrees(math.atan2(p[0], p[2]))
        if deg == 0.0 or deg == 180.0 or abs(((a_got - dir_deg + 180) % 360) - 180) < 1.5:
            R_use = tilt(torch.tensor([math.radians(deg)]), torch.tensor([float(d_try)])) @ usual(hdg if deg in (0.0, 180.0) else torch.tensor([0.25]))
            saved[f"chair_pose_{name}"] = shapes.view(cid.expand(1), R_use, base_scale=0.82)[0, 0].numpy()
            break

np.savez(OUT_FILE, **saved)
print(f"Done in {time.time() - t0:.1f}s -> {OUT_FILE}", flush=True)
