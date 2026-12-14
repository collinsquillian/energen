"""numbers_results.tex: every number the results text states, as a macro (analysis/check_numbers.py checks that none
is typed by hand), except the macros of numbers.tex (numbers.py).

    uv run python -m analysis.build.numbers_results

In the order of the report's Section 4: the linear model, the annealed model, the volumetric model, the cost inside
the training range, geometry, the comparison with humans; then the largest spread over seeds in each table
(\\TABSPREAD..., quoted in the captions). Reads the records and the measurements image_runs/cnn_exemplars,
geometry.npz, loops.npz and psychophysics.npz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import paths
from . import tab_annealed, tab_linear, tab_sim3d
from .records import FOUR_STARTS as F4
from .records import inside_cost, summarize_annealed, summarize_cnn_exemplars, summarize_linear, summarize_sim3d_config


HEADER = "% written by analysis/build/numbers_results.py: the numbers of the results text; regenerate rather than edit"


def build(report: Path = paths.REPORT) -> None:
    N: dict[str, str] = {}

    def put(name: str, value: float, nd: int = 1) -> None:
        N[name] = f"{value:.{nd}f}"

    def signed(name: str, value: float) -> None:
        N[name] = f"{abs(value):.1f}"

    # 4.1 linear model
    lin, link = summarize_linear("linear_less_supervised"), summarize_linear("linear_less_supervised_kmnist")
    put("LINERRMNIST", lin["rel_out"][0]); put("LINERRKMNIST", link["rel_out"][0])
    put("KPROTOOUT", summarize_linear("linear_supervised_kmnist")["out"][0]); put("KEXOUT", link["out"][0])
    put("FPROTOOUT", summarize_linear("linear_supervised_fashion")["out"][0]); put("FEXOUT", summarize_linear("linear_less_supervised_fashion")["out"][0])
    put("CNNEXOUT", summarize_cnn_exemplars("cnn_linear_views")["out"][0])
    put("LINCIFARIN", summarize_linear("linear_less_supervised_cifar")["in"][0]); put("CNNCIFARIN", summarize_linear("cnn_linear_views_cifar", "direct")["in"][0])
    # 4.2 annealed model
    put("LESSMNIST", summarize_annealed("annealed_less_supervised", F4)["out"][0])
    put("LESSCIFAR", summarize_annealed("annealed_less_supervised_resnet_cifar", F4)["out"][0])
    put("ANNERRMNIST", summarize_annealed("annealed_supervised", F4)["deg_out"][0])
    put("REACHONE", summarize_annealed("annealed_supervised_reach1x")["out"][0]); put("REACHTWO", summarize_annealed("annealed_supervised_reach2x")["out"][0])
    put("REACHONEFOUR", summarize_annealed("annealed_supervised_reach1x", F4)["out"][0])
    nd = [summarize_annealed(r, "eval_test.csv", "first_look")["out"][0] for r in ("annealed_supervised_reach1x", "annealed_supervised_reach2x")]
    put("REACHNODESCENT", float(np.mean(nd)), 0)
    for px, tag in ((32, "LOW"), (96, "HIGH")):
        put(f"STLEBM{tag}", summarize_annealed(f"annealed_supervised_resnet{px}_stl10", F4)["out"][0])
        put(f"STLEVERY{tag}", summarize_annealed(f"cnn_annealed_views_every_pose_resnet{px}_stl10")["out"][0])
        put(f"STLPLAIN{tag}", summarize_annealed(f"annealed_supervised_plain{px}_stl10", F4)["out"][0])
    put("STLLESSHIGH", summarize_annealed("annealed_less_supervised_resnet96_stl10", F4)["out"][0])
    put("STLSAMEHIGH", summarize_annealed("cnn_annealed_views_resnet96_stl10")["out"][0])
    put("STLERRRES", summarize_annealed("annealed_supervised_resnet96_stl10", F4)["deg_out"][0], 0)
    put("STLERRPLAIN", summarize_annealed("annealed_supervised_plain96_stl10", F4)["deg_out"][0], 0)
    # 4.3 volumetric model
    S = {k: summarize_sim3d_config(r) for k, r in {
        "ebm": "sim3d_vol_extrap_128_long", "base": "sim3d_vol_extrap_128", "norank": "sim3d_vol_nce_only_128", "nodistill": "sim3d_vol_nodistill_128",
        "full": "sim3d_vol_fullpose_128", "pairs": "sim3d_cnn_spans_128", "usual": "sim3d_cnn_usual_128", "every": "sim3d_cnn_every_pose_128", "cnnfull": "sim3d_cnn_fullpose_128",
        "clip": "clip_l14_sim3d_128_probe", "opus": "vlm_opus_sim3d_128_examples"}.items()}
    put("VOLIN", S["ebm"]["in"][0]); put("VOLOUT", S["ebm"]["out"][0]); put("VOLTILT", S["ebm"]["tilt"][0]); put("VOLJOINT", S["ebm"]["joint"][0])
    put("VOLNODESCENT", S["ebm"]["first"][0]); put("VOLTOLD", S["ebm"]["exact"][0])
    put("VOLUNDONE", S["ebm"]["close_tilt"][0]); put("VOLSIX", S["ebm"]["close"][0]); put("VOLLEFT", S["ebm"]["left_deg"][0])
    put("BASEOUT", S["base"]["out"][0]); put("BASEUNDONE", S["base"]["close_tilt"][0])
    put("NORANKOUT", S["norank"]["out"][0]); put("NORANKUNDONE", S["norank"]["close_tilt"][0]); put("NODISTILLOUT", S["nodistill"]["out"][0])
    put("FULLOUT", S["full"]["out"][0]); put("FULLJOINT", S["full"]["joint"][0])
    put("USUALIN", S["usual"]["in"][0]); put("USUALOUT", S["usual"]["out"][0]); put("USUALTILT", S["usual"]["tilt"][0])
    put("EVERYTDIN", S["every"]["in"][0]); put("EVERYTDOUT", S["every"]["out"][0])
    put("CNNFULLIN", S["cnnfull"]["in"][0]); put("CNNFULLOUT", S["cnnfull"]["out"][0]); put("CNNFULLJOINT", S["cnnfull"]["joint"][0]); put("CNNFULLTILT", S["cnnfull"]["tilt"][0])
    put("CNNPAIRSIN", S["pairs"]["in"][0]); put("CNNPAIRSOUT", S["pairs"]["out"][0]); put("CNNPAIRSTILT", S["pairs"]["tilt"][0]); put("CNNPAIRSJOINT", S["pairs"]["joint"][0])
    put("CLIPIN", S["clip"]["in"][0]); put("OPUSIN", S["opus"]["in"][0])
    put("CLIPOUT", S["clip"]["out"][0]); put("CLIPTILT", S["clip"]["tilt"][0]); put("OPUSOUT", S["opus"]["out"][0]); put("OPUSTILT", S["opus"]["tilt"][0])
    # the cost inside the training range
    cost = {r["name"]: r for r in inside_cost()}
    signed("TAXMIN", min(-r["d_every"] for r in cost.values())); signed("TAXMAX", max(-r["d_every"] for r in cost.values()))
    small = [cost[k]["d_ebm"] for k in ("MNIST", "Fashion", "KMNIST", "CIFAR")]
    signed("TAXEBMSMALLLOW", max(small)); signed("TAXEBMSMALLHIGH", min(small))
    stl = [cost[f"STL {px}"]["d_ebm"] for px in (32, 64, 96)]
    signed("TAXEBMSTLLOW", min(stl)); signed("TAXEBMSTLHIGH", max(stl)); signed("TAXEBMTD", cost["3D"]["d_ebm"])
    signed("TAXSTLHIGH", cost["STL 96"]["d_every"]); put("TAXSTLHIGHSPREAD", cost["STL 96"]["s_every"])
    signed("TAXCNNPAIRS", S["pairs"]["in"][0] - S["usual"]["in"][0])
    # 4.4 geometry
    g = np.load(paths.measurement("geometry.npz"))
    for tag, key in (("", "rank"), ("NORANK", "norank")):
        left, hit = g[f"sph_{key}_left_deg"], g[f"sph_{key}_hit"].astype(bool)
        up, inv = left <= 30, left >= 150
        put(f"ENDUP{tag}", 100 * up.mean()); put(f"HITUP{tag}", 100 * hit[up].mean()); put(f"HITSIDE{tag}", 100 * hit[~up & ~inv].mean())
        if not tag:
            put("ENDSIDE", 100 * (~up & ~inv).mean()); put("ENDINV", 100 * inv.mean()); N["NENDS"] = str(len(left))
    put("NCCRAW", g["sep3d_raw"].mean(0)[2]); put("NCCCAN", g["sep3d_can"].mean(0)[2]); put("NCCEVERY", g["sep3d_cnn_oracle"].mean(0)[2])
    lp = np.load(paths.measurement("loops.npz"))
    half = lp["half_turn"]
    N["NOBJ"], N["NHALF"] = str(len(half)), str(int(half.sum()))
    med = lambda a: float(np.median(a, axis=-1).mean())
    for key, tag in (("ebm", "EBM"), ("pairs", "PAIRS"), ("every", "EVERY"), ("usual", "USUAL")):
        put(f"ROUND{tag}", med(lp[f"round_{key}"]), 2); put(f"TWICE{tag}", med(lp[f"twice_{key}"][:, half]), 2); put(f"FOLD{tag}", med(lp[f"fold_{key}"]), 2)
    put("ROUNDVIEWS", float(np.median(lp["round_views"])), 2)
    # 4.5 comparison with humans
    rb = np.load(paths.measurement("psychophysics.npz"))
    a2, m2 = rb["angles_2d"], rb["first_arr_2d"].mean(0)
    sel = a2 >= 30
    slope, icpt = np.polyfit(a2[sel], m2[sel], 1)
    r2 = 1 - np.sum((m2[sel] - slope * a2[sel] - icpt) ** 2) / np.sum((m2[sel] - m2[sel].mean()) ** 2)
    t3, m3 = rb["tilts_3d"], rb["first_arr_3d"].mean(0)
    plateau = m3[(t3 >= 90) & (t3 <= 150)]
    put("ARRLOW", m2[a2 == 30][0]); put("ARRHIGH", m2[a2 == 180][0]); put("ARRSLOPE", 30 * slope, 2); put("ARRRSQ", r2, 2)
    put("ARRTDNINETY", m3[t3 == 90][0]); put("ARRTDLOW", plateau.min()); put("ARRTDHIGH", plateau.max()); put("ARRTDEND", m3[t3 == 180][0])
    put("SHEPGAUSS", float(rb["r2_gauss"]), 2); put("SHEPEXP", float(rb["r2_exp"]), 2); put("SHEPMATCH", 100 * rb["bin_same_120"].mean(0)[0])
    for table in (tab_linear, tab_annealed, tab_sim3d):
        for k, v in table.table()[1].items():
            N[f"TABSPREAD{k}"] = f"{v:.1f}"
    lines = [HEADER] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()]
    (report / "figures").mkdir(parents=True, exist_ok=True)
    (report / "figures" / "numbers_results.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote numbers_results.tex ({len(N)} numbers)")


if __name__ == "__main__":
    build()
