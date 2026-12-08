"""Figure 2b of the report: each resistive condition against Standard + BP, setting by setting.

    python scripts/fig_ratios.py ~/runs/resistive_ablation_01

Reads the stage-2 (evaluation) results of the synthetic sweep, gates on, and writes the
plotted numbers (data/fig_ratios_data.csv) and the figure (fig_ratios.pdf), typeset by
pdflatex in Computer Modern at the report's \\linewidth.

Each point is the geometric mean, over the 16 seeds, of the score ratio between the
resistive condition and Standard + BP on the same seed (same teacher, data and initial
weights); bars are 95% intervals from 10,000 bootstrap resamples of the seeds.
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["teacher", "hidden", "depth", "opt", "gates", "seed"]
BOOT = np.random.default_rng(20261208).integers(0, 16, size=(10000, 16))
CONDS = [("res_bp", "Resistive + BP", "0.2", "o"),          # backprop: dark grey, as in Fig. 3a
         ("res_ep_limit", "Resistive + EP", "#8c4a2f", "s")]  # brown: EP with broadcast, as in Fig. 3


def load(run_dir):
    rows = []
    for f in sorted(glob.glob(str(Path(run_dir).expanduser() / "results_stage2_task*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            r.pop("curve", None)
            rows.append(r)
    return pd.DataFrame(rows)


def compute(abl):
    ref = abl[(abl.cond == "std_bp") & (abl.gates == "on")]
    rows = []
    for cond, *_ in CONDS:
        m = abl[(abl.cond == cond) & (abl.gates == "on")].merge(ref, on=KEYS, suffixes=("", "_s"))
        m["lr"] = np.log(m.score / m.score_s)
        for (t, d, h, o), g in m.groupby(["teacher", "depth", "hidden", "opt"]):
            v = g.sort_values("seed").lr.values
            bs = v[BOOT].mean(1)
            rows.append(dict(cond=cond, teacher=t, depth=d, hidden=h, opt=o, ratio=np.exp(v.mean()),
                             lo=np.exp(np.percentile(bs, 2.5)), hi=np.exp(np.percentile(bs, 97.5)),
                             wins=int((v < 0).sum()), n=len(v),
                             seed_min=np.exp(v.min()), seed_max=np.exp(v.max())))
    return pd.DataFrame(rows)


def draw(d, out):
    plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
                         "pgf.preamble": r"\usepackage{amsmath}",
                         "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.direction": "out", "ytick.direction": "out",
                         "savefig.bbox": "standard"})
    fig = plt.figure(figsize=(6.5, 3.9))
    L, R, B, T, gap_x, gap_y = 0.13, 0.985, 0.155, 0.80, 0.035, 0.07
    pw, ph = (R - L - gap_x) / 2, (T - B - gap_y) / 2
    xpos = {(dep, h): (0 if dep == 2 else 4.7) + h for dep in (2, 4) for h in range(4)}
    offs = {"res_bp": -0.16, "res_ep_limit": 0.16}
    axes = {}
    for i, (opt, optname) in enumerate([("adam", "Adam"), ("nsgd", "normalised SGD")]):
        for j, (teach, tname) in enumerate([("one_way", "standard teacher"), ("two_way", "resistive teacher")]):
            ax = fig.add_axes([L + j * (pw + gap_x), T - (i + 1) * ph - i * gap_y, pw, ph])
            axes[i, j] = ax
            ax.axhline(1, color="0.55", lw=0.8, zorder=1)
            ax.axvline(3.85, color="0.85", lw=0.6, zorder=0)
            for cond, _, col, mk in CONDS:
                s = d[(d.cond == cond) & (d.teacher == teach) & (d.opt == opt)]
                for _, r in s.iterrows():
                    x = xpos[r.depth, r.hidden] + offs[cond]
                    ax.plot([x, x], [r.lo, r.hi], color=col, lw=1.1, zorder=2)
                    ax.plot(x, r.ratio, mk, color=col, ms=4, zorder=3)
            ax.set_yscale("log"); ax.set_ylim(0.15, 2.5)
            ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
            ax.set_xlim(-0.5, 8.2)
            ax.set_xticks(sorted(xpos.values()))
            if i == 1:
                ax.set_xticklabels(["0", "1", "2", "3"] * 2)
                for x0, lab in [(1.5, "tree depth 2"), (6.2, "tree depth 4")]:
                    ax.text(x0, -0.2, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
            else:
                ax.set_xticklabels([])
                ax.set_title(tname, fontsize=9, loc="center")
            if j == 0:
                ax.set_ylabel(optname)
            else:
                ax.set_yticklabels([])
    fig.text(0.015, (B + T) / 2, "error ratio, resistive model / Standard + BP", rotation=90,
             ha="center", va="center", fontsize=9)
    fig.text((L + R) / 2, 0.01, "hidden layers", ha="center", va="bottom", fontsize=9)
    axes[0, 0].text(0.02, 0.04, r"$\downarrow$ below 1: resistive model has lower error",
                    transform=axes[0, 0].transAxes, fontsize=8, color="0.35", va="bottom")
    leg = [Line2D([], [], marker=mk, ls="-", color=col, ms=4, label=lab) for _, lab, col, mk in CONDS]
    fig.legend(handles=leg, loc="upper right", bbox_to_anchor=(R, 0.995), ncol=1, handlelength=1.5)
    fig.text(0.005, 0.995, r"\textbf{b}\vphantom{Ih}", fontsize=10, va="top")
    fig.text(0.03, 0.995, "Two-way coupling helps single neurons and shallow trees, but deep trees\n"
             "with hidden layers train worse with it under normalised SGD",
             fontsize=9.5, va="top", linespacing=1.25)
    fig.savefig(out, backend="pgf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ablation_dir")
    ap.add_argument("--csv", default=ROOT / "data" / "fig_ratios_data.csv")
    ap.add_argument("--output", default=ROOT / "fig_ratios.pdf")
    args = ap.parse_args()
    d = compute(load(args.ablation_dir))
    d.to_csv(args.csv, index=False, float_format="%.6g")
    draw(d, args.output)
    print(f"wrote {args.csv} and {args.output}")


if __name__ == "__main__":
    main()
