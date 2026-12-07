"""Every number the final report's text states by hand, recomputed from the data, and compared with the text.

    MPLCONFIGDIR=/tmp/mplcache uv run --no-sync python writing/report/figures/check_numbers.py

Tables, figures and the macros of numbers_2d.tex are written by scripts; the numbers typed into the sections and
captions are not. Each check reads one of them from its .tex file (a regular expression around it) and recomputes it
from experiments/cluster (through make_report_assets.py's summaries) or from the measurement files that
measure_*.py wrote under results/. It prints every check and exits with 1 if a number in the text differs from the
data. Set RESULTS_DIR to read the measurement files from somewhere else (to test the checks on older files).
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
spec = importlib.util.spec_from_file_location("assets", HERE / "make_report_assets.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
RES = Path(os.environ.get("RESULTS_DIR", "results"))
SEC = REPORT / "sections"


def npz(path: str) -> dict:
    return dict(np.load(RES / path, allow_pickle=True))


# --- values from the runs ---------------------------------------------------------------------------------------
def linear(run, file="eval_test.csv"):
    return A.summarize_linear(run, "descent", file)


def ann(run, file="eval_test.csv", col="correct"):
    return A.summarize_annealed(run, file, col)


def s3(run):
    return A.summarize_sim3d_config(run, final_only=True)


VLMS = ["vlm_haiku_sim3d_128", "vlm_haiku_sim3d_128_examples", "vlm_opus_sim3d_128", "vlm_opus_sim3d_128_examples"]


def best_foundation_tilt() -> float:
    return max(s3(r)["tilt"][0] for r in VLMS + ["clip_b32_sim3d_128_probe", "clip_l14_sim3d_128_probe"])


# --- values from the measurement files --------------------------------------------------------------------------
def chrono():
    rb = npz("psychophysics/rebuilt_chronometry_shepard.npz")
    a2, m2 = rb["angles_2d"], rb["first_arr_2d"].mean(0)
    sel = a2 >= 30
    slope, icpt = np.polyfit(a2[sel], m2[sel], 1)
    pred = slope * a2[sel] + icpt
    r2 = 1 - np.sum((m2[sel] - pred) ** 2) / np.sum((m2[sel] - m2[sel].mean()) ** 2)
    t3, m3 = rb["tilts_3d"], rb["first_arr_3d"].mean(0)
    plateau = m3[(t3 >= 90) & (t3 <= 150)]
    same0 = rb["bin_same_0"].mean(0)
    same120 = rb["bin_same_120"].mean(0)
    return dict(a30=m2[a2 == 30][0], a180=m2[a2 == 180][0], per30=30 * slope, r2=r2,
                t90=m3[t3 == 90][0], plat_lo=plateau.min(), plat_hi=plateau.max(), t180=m3[t3 == 180][0],
                r2_gauss=float(rb["r2_gauss"]), r2_exp=float(rb["r2_exp"]),
                match120=100 * same120[0], match0=100 * same0[0])


def halting():
    h = npz("psychophysics/halting_zoom_shift.npz")
    z, s = h["zoom_vals"], h["shift_vals"]
    zh, sh = h["zoom_steps_halted"].mean(0), h["shift_steps_halted"].mean(0)
    i1, i55 = np.argmin(abs(z - 1.0)), np.argmin(abs(z - 0.55))
    s0, s6 = np.argmin(abs(s)), [np.argmin(abs(s - 6)), np.argmin(abs(s + 6))]
    return dict(shift0=sh[s0], shift2=float(np.max(sh[s6])), zoom1=zh[i1], zoom55=zh[i55],
                acc55=100 * h["zoom_acc"].mean(0)[i55] if h["zoom_acc"].max() <= 1 else h["zoom_acc"].mean(0)[i55])


def chiral():
    d = npz("psychophysics/measurements.npz")
    return dict(auroc=d["chiral_auroc_mnist"].mean())


def decoded():
    d = npz("psychophysics/measurements.npz")
    rem2 = 150.0 + d["dec2d_degs"]
    rem3 = d["dec3d_alt1_rem_tilts"]
    return dict(start2=abs(rem2[0]), end2=abs(rem2[-1]), start3=rem3[0], edge3=rem3[1], end3=rem3[-1])


def geometry():
    g = npz("geometry/measurements.npz")
    raw, can = g["sep3d_raw"].mean(0), g["sep3d_can"].mean(0)
    ora = g["sep3d_cnn_oracle"].mean(0)
    m_raw, m_can = g["sep2d_mnist_raw"].mean(0), g["sep2d_mnist_can"].mean(0)
    s_raw, s_can = g["sep2d_stl10_raw"].mean(0), g["sep2d_stl10_can"].mean(0)
    r3 = float(np.corrcoef(g["circ3d_prom_m1"], g["circ3d_emb_c1"])[0, 1])
    r2 = float(np.corrcoef(g["circ2d_prom_m1"], g["circ2d_emb_c1"])[0, 1])
    return dict(ncc_raw=raw[2], ncc_can=can[2], ncc_vs_oracle=can[2] - ora[2], sil_ratio=can[1] / ora[1],
                fisher_x=[can[0] / raw[0], m_can[0] / m_raw[0], s_can[0] / s_raw[0]], r3=r3, r2=r2)


# --- the checks: (file, regex with one group around the number, value, decimals) -------------------------------
def checks():
    c = chrono()
    h = halting()
    g = geometry()
    dec = decoded()
    ebm = s3("sim3d_vol_extrap_128_long")
    usual, oracle = s3("sim3d_cnn_usual_128"), s3("sim3d_cnn_every_pose_128")
    reach1, reach2 = ann("annealed_supervised_reach1x")["out"][0], ann("annealed_supervised_reach2x")["out"][0]
    stl_ebm = ann("annealed_supervised_resnet96_stl10", "eval_test_starts4sum.csv")["out"][0]
    stl_ora = ann("cnn_annealed_views_every_pose_resnet96_stl10")["out"][0]
    R = "05_results.tex"
    return [
        (R, r"with \$([\d.]+)\^\\circ\$ rotation-undoing error", linear("linear_less_supervised")["rel_out"][0], 1),
        (R, r"KMNIST OOD accuracy to \$([\d.]+)\\%\$", linear("linear_less_supervised_kmnist")["out"][0], 1),   # the 1,000-exemplar model
        (R, r"\(\$([\d.]+)\\%\$ OOD on MNIST", ann("annealed_supervised", "eval_test_starts4sum.csv")["out"][0], 1),
        (R, r"\$([\d.]+)\\%\$ on CIFAR-10\)", ann("annealed_supervised_resnet_cifar", "eval_test_starts4sum.csv")["out"][0], 1),
        (R, r"single-start OOD accuracy from \$([\d.]+)\\%\$", reach1, 1),
        (R, r"single-start OOD accuracy from \$[\d.]+\\%\$ to \$([\d.]+)\\%\$", reach2, 1),
        (R, r"at \$96\\text\{ px\}\$ \(\$([\d.]+)\\%\$ vs", stl_ebm, 1),
        (R, r"at \$96\\text\{ px\}\$ \(\$[\d.]+\\%\$ vs\.\\ \$([\d.]+)\\%\$", stl_ora, 1),
        (R, r"achieves \$([\d.]+)\\%\$ inside the shaded", usual["in"][0], 1),
        (R, r"reaching \\textbf\{\$([\d.]+)\\%\$ OOD tilt accuracy\}", ebm["tilt"][0], 1),
        (R, r"while preserving \$([\d.]+)\\%\$ upright accuracy", ebm["in"][0], 1),
        (R, r"centers \$([\d.]+)\\%\$ of unseen OOD views", ebm["close_tilt"][0], 1),
        (R, r"\(within \$\\sim([\d.]+)\^\\circ\$ residual tilt\)", ebm["left_deg"][0], 0),
        (R, r"reaching \\textbf\{\$-([\d.]+)\$ percentage points in 3D", usual["in"][0] - oracle["in"][0], 1),
        (R, r"falling near \$([\d.]+)\\%\$--", s3("vlm_opus_sim3d_128_examples")["tilt"][0], 0),
        (R, r"falling near \$[\d.]+\\%\$--\$([\d.]+)\\%\$", best_foundation_tilt(), 0),
        (R, r"nearest-centroid accuracy from \$([\d.]+)\\%\$", g["ncc_raw"], 1),
        (R, r"nearest-centroid accuracy from \$[\d.]+\\%\$ to \$([\d.]+)\\%\$", g["ncc_can"], 1),
        (R, r"\$\+([\d.]+)\$ percentage points higher nearest-centroid", g["ncc_vs_oracle"], 1),
        (R, r"in 3D \(\$r=([\d.]+)\$\) and 2D", g["r3"], 2),
        (R, r"and 2D \(\$r=([\d.]+)\$\)\.\}", g["r2"], 2),
        (R, r"both 3D \(\$r=([\d.]+)\$\)", g["r3"], 2),
        (R, r"and 2D \(\$r=([\d.]+)\$, \\Cref", g["r2"], 2),
        (R, r"\(\$([\d.]+)\\to[\d.]+\$ steps across \$30\^\\circ\$", c["a30"], 1),
        (R, r"\(\$[\d.]+\\to([\d.]+)\$ steps across \$30\^\\circ\$", c["a180"], 1),
        (R, r"\(\$([\d.]+)\\to[\d.]+\$ steps, \$\+", c["a30"], 1),
        (R, r"\(\$[\d.]+\\to([\d.]+)\$ steps, \$\+", c["a180"], 1),
        (R, r"\$\+([\d.]+)\$ steps per \$30", c["per30"], 2),
        (R, r"steps per \$30\^\\circ\$, \$R\^2=([\d.]+)\$", c["r2"], 2),
        (R, r"\(\$0\\to([\d.]+)\$ steps\) and plateaus", c["t90"], 1),
        (R, r"arrival rises from \$0\$ to \$([\d.]+)\$ steps", c["t90"], 1),
        (R, r"plateaus \(\$([\d.]+)\$--", c["plat_lo"], 1),
        (R, r"plateaus \(\$[\d.]+\$--\$([\d.]+)\$ steps", c["plat_hi"], 1),
        (R, r"\$([\d.]+)\$ at \$180\^\\circ\$\) once", c["t180"], 1),
        (R, r"symmetric V \(\$([\d.]+)\\to", h["shift0"], 1),
        (R, r"symmetric V \(\$[\d.]+\\to([\d.]+)\$ steps", h["shift2"], 1),
        (R, r"triples latency \(\$([\d.]+)\\to", h["zoom1"], 1),
        (R, r"triples latency \(\$[\d.]+\\to([\d.]+)\$ steps", h["zoom55"], 1),
        (R, r"steps, \$([\d.]+)\\%\$ accuracy\)", h["acc55"], 0),
        (R, r"\(\$([\d.]+)\\%\$ AUROC on MNIST\)", chiral()["auroc"], 1),
        (R, r"\(\$([\d.]+)\\%\$ zero-shot AUROC", chiral()["auroc"], 1),
        (R, r"Gaussian-like curve \(\$R\^2=([\d.]+)\$", c["r2_gauss"], 2),
        (R, r"vs\.\\ exponential \$R\^2=([\d.]+)\$", c["r2_exp"], 2),
        (R, r"as a Gaussian \(\$R\^2=([\d.]+)\$\)", c["r2_gauss"], 2),
        (R, r"an exponential \(\$R\^2=([\d.]+)\$\)", c["r2_exp"], 2),
        (R, r"\(\$([\d.]+)\\%\$ match at", c["match120"], 1),
        (R, r"continuous 2D unturning \(\$([\d.]+)\^\\circ\\to", dec["start2"], 0),
        (R, r"2D unturning \(\$[\d.]+\^\\circ\\to([\d.]+)\^\\circ\$\)", dec["end2"], 0),
        (R, r"3D depth unturning \(\$([\d.]+)\^\\circ", dec["start3"], 0),
        (R, r"3D depth unturning \(\$[\d.]+\^\\circ\\to([\d.]+)\^\\circ", dec["edge3"], 0),
        (R, r"edge-on\}\\to([\d.]+)\^\\circ\$\)", dec["end3"], 0),
    ]


def main() -> int:
    bad = 0
    for fname, rx, value, dec in checks():
        text = (SEC / fname).read_text()
        found = re.findall(rx, text)
        want = f"{value:.{dec}f}"
        if len(found) != 1:
            print(f"  ??  {fname}: /{rx}/ found {len(found)} times (data {want})")
            bad += 1
            continue
        ok = abs(float(found[0]) - float(want)) < 0.5 * 10 ** -dec + 1e-9
        bad += not ok
        print(f"  {'ok' if ok else 'XX'}  {fname}: text {found[0]:>6}  data {want:>6}   /{rx[:70]}/")
    g = geometry()
    print(f"\n  info  3D silhouette canonical / CNN oracle: {g['sil_ratio']:.2f}x (text: 'twice')")
    print("  info  Fisher ratio canonical / u=0 (3D, MNIST, STL-10): " + ", ".join(f"{x:.1f}x" for x in g["fisher_x"])
          + " (text: 'roughly fivefold across both 2D and 3D')")
    ebm = s3("sim3d_vol_extrap_128_long")
    best_vlm = max(s3(r)["tilt"][0] for r in VLMS)
    print(f"  info  3D EBM tilt minus best Claude model tilt: {ebm['tilt'][0] - best_vlm:.1f} points; minus best CLIP probe: "
          f"{ebm['tilt'][0] - best_foundation_tilt():.1f} (abstract: 'outperforms frontier vision-language models by over thirty-five')")
    for px in (32, 64, 96):
        e = ann(f"annealed_supervised_resnet{px}_stl10", "eval_test_starts4sum.csv")["out"][0]
        w = ann(f"annealed_less_supervised_resnet{px}_stl10", "eval_test_starts4sum.csv")["out"][0]
        o = ann(f"cnn_annealed_views_every_pose_resnet{px}_stl10")["out"][0]
        print(f"  info  STL-10 {px} px out: EBM {e:.1f}, pose withheld {w:.1f}, all-pose oracle {o:.1f} (text: EBM above the oracle at every resolution)")
    ratios = []
    for px in (32, 64, 96):
        dp = ann(f"annealed_supervised_plain{px}_stl10", "eval_test_starts4sum.csv")["deg_out"][0]
        dr = ann(f"annealed_supervised_resnet{px}_stl10", "eval_test_starts4sum.csv")["deg_out"][0]
        ratios.append(f"{px} px {dp:.1f} -> {dr:.1f} deg ({dp / dr:.1f}x)")
    print("  info  STL-10 rotation error out, unpooled -> ResNet: " + ", ".join(ratios) + " (text: 'more than threefold')")
    pose_cnn = [ann(r)["out"][0] for r in ("cnn_annealed_inputs_pose_reach1x", "cnn_annealed_inputs_pose_reach2x_beyond50", "cnn_annealed_inputs_pose")]
    print("  info  pose-regressing CNN out (reach 1x, 2x + 50%, no limit): " + ", ".join(f"{v:.1f}" for v in pose_cnn) + " (text: 'below 70%')")
    rel = linear("linear_less_supervised")
    print(f"  info  MNIST rotation-undoing error in / out: {rel['rel_in'][0]:.1f} / {rel['rel_out'][0]:.1f} deg (caption: near 1 deg in-span, below 10 OOD)")
    print(f"\n{'all numbers agree' if not bad else f'{bad} number(s) differ from the data'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
