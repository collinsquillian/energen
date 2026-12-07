"""Mirror-image test and decoded unturning paths of the final report (Figure 10c, e, f), from experiments/cluster.

    MPLCONFIGDIR=/tmp/mplcache uv run --no-sync python writing/report/figures/measure_mental.py [out.npz]

Writes results/psychophysics/measurements.npz (or out.npz), read by make_report_assets.py (keys chiral_*, dec2d_*,
dec3d*_*). Gathered on 2026-12-07 from the scratch work that wrote the file first (the Antigravity agent's
measure_psychophysics.py of 2026-12-05, part 2, and its later inline revision of the decoded paths), with the same
images, seeds and settings, so that it can be repeated on the final checkpoints:

  chiral   linear_less_supervised (MNIST, its chiral digits 2 3 4 5 6 7 9) and linear_less_supervised_kmnist
           (every class), three seeds, best checkpoint, 300 test images: the lowest energy over references and turns
           of each image and of its mirror image, at turns of -180..180 degrees, and the AUROC of the two
  dec2d    linear_supervised (MNIST, seed 0, best checkpoint): the first test '4' turned by 150 degrees, descent on
           the turn against the class prototype with the smoothing halved from 90 degrees in six levels (12 steps
           each); the decoder's picture at six points spaced evenly in turn
  dec3d    sim3d_vol_extrap_128 seed 0: 16 held-out objects tilted by 120 degrees, single-start Sim(3) descent from
           upright over every level; for the first four read right and left within 10 degrees of upright, the
           decoder's picture at six steps spaced evenly in remaining tilt (the report shows dec3d_alt1)

Only these keys are written; the halting and Shepard measurements that the first file also held are no longer in the
report (measure_halting.py and measure_psychophysics.py write theirs).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)

from ebm import utils
from ebm.config import Config
from ebm.data import build_data
from ebm.model import build_model
from ebm.results import find_runs
from ebm.rot3d.model import build as build3d, levels as levels3d
from ebm.rot3d.sim3 import slope_sim3
from ebm.rot3d.views import Shapes, rot, tilt, top_tilt, usual
from ebm.train import references

t_start = time.time()
OUT_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/psychophysics/measurements.npz")
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
device = torch.device("cpu")
d: dict[str, np.ndarray] = {}

# --- Mirror images (chirality) on the linear model, MNIST and KMNIST, three seeds ---
print("[1/3] Mirror-image energies (MNIST, KMNIST)...", flush=True)
chiral_angles = np.arange(-180, 181, 30, dtype=float)
for ds_tag, rname, chiral_classes in [
    ("mnist", "linear_less_supervised", [2, 3, 4, 5, 6, 7, 9]),
    ("kmnist", "linear_less_supervised_kmnist", list(range(10))),
]:
    runs_lin = sorted(find_runs("experiments/cluster", [rname]), key=lambda r: r.seed)
    assert len(runs_lin) == 3, (rname, runs_lin)
    e_norm_s, e_mirr_s, auroc_s = [], [], []
    for r in runs_lin:
        cfg_l = Config.from_yaml(r.config_path)
        cfg_l.data.eval_images = 300
        built = build_data(cfg_l, device)
        m_lin = build_model(cfg_l, 10).to(device)
        utils.load_checkpoint(r.checkpoint("best"), m_lin)
        m_lin.eval()
        refs = references(cfg_l, m_lin, built)
        unit = float(m_lin.units[0])
        x_all = built.probes["test"].images.x[built.probes["test"].idx[:300]]
        y_all = built.probes["test"].images.y[built.probes["test"].idx[:300]]
        xc = x_all[torch.isin(y_all, torch.tensor(chiral_classes))]
        rend = built.probes["test"].renderer
        en_row, em_row, au_row = [], [], []
        for deg in chiral_angles:
            phi = torch.full((len(xc), 1), float(deg) * unit)
            with torch.no_grad():
                zn = m_lin.encode(rend(xc, phi))
                zm = m_lin.encode(rend(torch.flip(xc, dims=[-1]), phi))
                en = m_lin.grid_energy(zn, refs.r).min(1).values.min(1).values
                em = m_lin.grid_energy(zm, refs.r).min(1).values.min(1).values
                au = (em[:, None] > en[None, :]).float().mean().item() * 100.0
            en_row.append(en.mean().item())
            em_row.append(em.mean().item())
            au_row.append(au)
        e_norm_s.append(en_row)
        e_mirr_s.append(em_row)
        auroc_s.append(au_row)
    d["chiral_angles"] = chiral_angles
    d[f"chiral_enorm_{ds_tag}"] = np.array(e_norm_s)
    d[f"chiral_emirr_{ds_tag}"] = np.array(e_mirr_s)
    d[f"chiral_auroc_{ds_tag}"] = np.array(auroc_s)
    print(f"  {ds_tag}: E_norm={np.mean(e_norm_s):.3f}, E_mirr={np.mean(e_mirr_s):.3f}, mean AUROC={np.mean(auroc_s):.1f}%", flush=True)
np.savez(OUT_FILE, **d)

# --- 2D decoded path: supervised linear model, MNIST, seed 0 ---
print("[2/3] 2D decoded path...", flush=True)
r0 = sorted(find_runs("experiments/cluster", ["linear_supervised"]), key=lambda r: r.seed)[0]
cfg_l = Config.from_yaml(r0.config_path)
cfg_l.data.eval_images = 100
built = build_data(cfg_l, device)
m_lin = build_model(cfg_l, 10).to(device)
utils.load_checkpoint(r0.checkpoint("best"), m_lin)
m_lin.eval()
unit = float(m_lin.units[0])
rend = built.probes["test"].renderer
x_raw = built.probes["test"].images.x[built.probes["test"].idx[:100]]
y_raw = built.probes["test"].images.y[built.probes["test"].idx[:100]]
pick_idx = int((y_raw == 4).nonzero()[0].item())
x_up_gt = rend(x_raw[pick_idx:pick_idx + 1], torch.zeros(1, 1))
x_ex = rend(x_raw[pick_idx:pick_idx + 1], torch.tensor([[150.0 * unit]], dtype=torch.float32))
with torch.no_grad():
    z_ex = m_lin.encode(x_ex)
    r_star = m_lin.prototypes[4:5]
sigmas_deg = [90.0, 45.0, 22.5, 11.25, 5.6, 0.0]
t_cur = torch.zeros(1, 1, 1)
traj_deg = [0.0]
for sd in sigmas_deg:
    b_t = torch.tensor([sd * unit], dtype=torch.float32) if sd > 0 else None
    ts_p = torch.linspace(-math.pi, math.pi, 72).view(72, 1, 1).requires_grad_(True)
    ep = m_lin.energy(z_ex.expand(72, -1)[:, None], ts_p, r_star, b_t)
    (gp,) = torch.autograd.grad(ep.sum(), ts_p)
    lr_l = float(0.35 / gp.abs().max().clamp_min(1e-4).item())
    for _ in range(12):
        t_req = t_cur.detach().requires_grad_(True)
        ec = m_lin.energy(z_ex[:, None], t_req, r_star, b_t)
        (gc,) = torch.autograd.grad(ec.sum(), t_req)
        t_cur = (t_cur - lr_l * gc).detach()
        traj_deg.append(float(t_cur.item() / unit))
targets = np.linspace(0.0, traj_deg[-1], 6)
snap_ids = [0]
for tg in targets[1:-1]:
    cands = [s for s in range(snap_ids[-1] + 1, len(traj_deg) - 1)] or [len(traj_deg) - 1]
    snap_ids.append(min(cands, key=lambda s: abs(traj_deg[s] - tg)))
snap_ids.append(len(traj_deg) - 1)
snap_degs = np.array([traj_deg[i] for i in snap_ids], dtype=np.float32)
with torch.no_grad():
    dec_2d = [m_lin.decode(m_lin.action(z_ex, torch.tensor([[float(dg) * unit]], dtype=torch.float32)))[0, 0].numpy() for dg in snap_degs]
d["dec2d_input"] = x_ex[0, 0].numpy()
d["dec2d_upright_gt"] = x_up_gt[0, 0].numpy()
d["dec2d_frames"] = np.stack(dec_2d)
d["dec2d_degs"] = snap_degs
print(f"  2D final turn {traj_deg[-1]:.1f}°, snapshots {np.round(snap_degs, 1)}", flush=True)
np.savez(OUT_FILE, **d)

# --- 3D decoded path: volumetric Sim(3) model, seed 0 ---
print("[3/3] 3D decoded paths...", flush=True)
p3 = Path("experiments/cluster/sim3d/sim3d_vol_extrap_128/seed0")
cfg3 = Config.from_yaml(p3 / "config.yaml")
a3 = cfg3.rot3d
shapes = Shapes.load(cfg3, device)
perm = torch.randperm(len(shapes.val), generator=utils.generator(0, 77, 0))[:16]
t_idx = shapes.val[perm]
y3 = shapes.y[t_idx]
m3 = build3d(len(shapes.classes), a3).to(device)
ck3 = torch.load(p3 / "checkpoints/last.pt", map_location=device, weights_only=False)
m3.load_state_dict(ck3["average"])
m3.eval()
sig3 = levels3d(a3, device)
w3 = sig3 / m3.unit_rot
g_gen = utils.generator(0, 99, 0)
h0 = 2 * math.pi * torch.rand(64, generator=g_gen)[:16]
dirs = 2 * math.pi * torch.rand(64, generator=g_gen)[:16]
T_tr = tilt(torch.full((16,), math.radians(120.0)), dirs)
z0, t0 = torch.zeros(16), torch.zeros(16, 2)
with torch.no_grad():
    v_up = shapes.view(t_idx, usual(h0), zoom=z0, shift=t0, base_scale=a3.base_scale)
    vw = shapes.view(t_idx, T_tr @ usual(h0), zoom=z0, shift=t0, base_scale=a3.base_scale)
    zl = m3.prepare(vw)
Rc = torch.eye(3).unsqueeze(0).expand(16, 3, 3).clone()
uzc, utc = z0.clone(), t0.clone()
all_R = [Rc.clone()]
for j in range(a3.levels):
    kj = torch.full((16,), j, dtype=torch.long)
    for _ in range(a3.descent_steps):
        gr, gz, gt, _ = slope_sim3(m3, zl, Rc, uzc, utc, kj, train=False)
        Rc = rot(-w3[j] * m3.unit_rot * gr) @ Rc
        uzc = uzc - w3[j] * gz
        utc = utc - w3[j] * gt
        all_R.append(Rc.clone())
with torch.no_grad():
    pred = m3.energies(zl, Rc, uzc, utc, torch.full((16,), a3.levels - 1, dtype=torch.long)).argmin(1)
    res_deg = top_tilt(Rc @ T_tr)
    good = ((pred == y3) & (res_deg < 10.0)).nonzero(as_tuple=False).squeeze(1)
    for rank, oi in enumerate([int(i.item()) for i in good[:4]]):
        r_curve = [float(top_tilt((all_R[s][oi] @ T_tr[oi]).unsqueeze(0)).item()) for s in range(len(all_R))]
        t_targets = np.linspace(r_curve[0], r_curve[-1], 6)
        s_ids = [0]
        for tg in t_targets[1:-1]:
            cands = [s for s in range(s_ids[-1] + 1, len(r_curve) - 1)] or [len(r_curve) - 1]
            s_ids.append(min(cands, key=lambda s: abs(r_curve[s] - tg)))
        s_ids.append(len(r_curve) - 1)
        frs = [m3.decode(m3.warp_vol(zl[oi:oi + 1], all_R[s][oi:oi + 1], torch.zeros(1), torch.zeros(1, 3)))[0, 0].numpy() for s in s_ids]
        rems = np.array([r_curve[s] for s in s_ids], dtype=np.float32)
        pref = "dec3d" if rank == 0 else f"dec3d_alt{rank}"
        d[f"{pref}_input"] = vw[oi, 0].numpy()
        d[f"{pref}_upright_gt"] = v_up[oi, 0].numpy()
        d[f"{pref}_frames"] = np.stack(frs)
        d[f"{pref}_rem_tilts"] = rems
        d[f"{pref}_steps"] = np.array(s_ids)
        d[f"{pref}_class"] = np.array([shapes.classes[int(y3[oi].item())]])
        print(f"  3D #{rank} ({shapes.classes[int(y3[oi].item())]}): steps={s_ids}, rem_tilts={np.round(rems, 1)}", flush=True)

np.savez(OUT_FILE, **d)
print(f"Done in {time.time() - t_start:.1f}s -> {OUT_FILE}", flush=True)
