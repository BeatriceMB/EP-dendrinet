"""Figure 3 of the report: where EP's gap to backpropagation comes from, and how it closes.

Reads the stage-2 (evaluation) results of three cluster sweeps and writes the plotted
numbers (data/fig_ladder_data.csv) and the figure (fig_ladder.pdf).

    python scripts/fig_ladder.py ~/runs/resistive_ablation_01 ~/runs/resistive_bp_vs_ep_01 \
        ~/runs/resistive_genergy_01

Each value is the geometric mean of paired score ratios (same teacher, tree depth, hidden
layers, optimiser, gate setting and seed); 95% intervals come from 10,000 bootstrap
resamples of the 16 seeds, drawn jointly across settings. The p-values are two-sided
Wilcoxon signed-rank tests on the paired scores (as in Table 5).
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["teacher", "hidden", "depth", "opt", "gates", "seed"]
SEEDS = np.arange(1, 17)
BOOT = np.random.default_rng(20261208).integers(0, 16, size=(10000, 16))

BLUE, ORANGE = "#2c6bb3", "#d27a24"  # dendritic gates on / off, as in Figure 5
SER = {"exact": ("#9a9a9a", "o", ":"), "broadcast": ("#8c4a2f", "s", "-"),
       "sym": ("#6f4ea1", "D", "-"), "genergy": ("#1a8a4a", "^", "-")}


def load(run_dir):
    rows = []
    for f in sorted(glob.glob(str(Path(run_dir).expanduser() / "results_stage2_task*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            r.pop("curve", None)
            rows.append(r)
    return pd.DataFrame(rows)


def pairs(da, a, db, b, filt):
    A, B = da[da.cond == a], db[db.cond == b]
    m = A[filt(A)].merge(B[filt(B)], on=KEYS, suffixes=("_a", "_b"))
    m["lr_"] = np.log(m.score_a / m.score_b)
    return m


def summ(m):
    g = m.groupby("seed").lr_.agg(["sum", "count"]).reindex(SEEDS, fill_value=0)
    s, c = g["sum"].values, g["count"].values
    lo, hi = np.percentile(s[BOOT].sum(1) / c[BOOT].sum(1), [2.5, 97.5])
    return dict(ratio=np.exp(m.lr_.mean()), lo=np.exp(lo), hi=np.exp(hi),
                wins=int((m.lr_ < 0).sum()), n=len(m), p=wilcoxon(m.score_a, m.score_b).pvalue)


def compute(abl, net, gen):
    rows = []
    H = lambda lo, hi: (lambda d: (d.hidden >= lo) & (d.hidden <= hi))
    steps = [("trees_net", "res_ep_exact", "res_bp", H(1, 3)),
             ("trees_single", "res_ep_limit", "res_bp", H(0, 0)),
             ("broadcast", "res_ep_limit", "res_ep_exact", H(1, 3)),
             ("nudge", "res_ep", "res_ep_limit", H(0, 3)),
             ("total_closed", "res_ep_limit", "res_bp", H(0, 3)),
             ("total_nudge", "res_ep", "res_bp", H(0, 3))]
    for key, a, b, f in steps:
        for gt in ["on", "off"]:
            r = summ(pairs(abl, a, abl, b, lambda d, f=f, gt=gt: f(d) & (d.gates == gt)))
            rows.append(dict(panel="B", key=key, gates=gt, a=a, b=b, hidden="all", **r))
    net1, gen1 = net[net.outputs == 1], gen[gen.outputs == 1]
    series = [("exact", abl, "res_ep_exact", abl), ("broadcast", abl, "res_ep_limit", abl),
              ("sym", net1, "res_ep_sym", net1), ("genergy", gen1, "res_genergy", net1)]
    for key, da, a, db in series:
        for h in range(4):
            m = pairs(da, a, db, "res_bp", lambda d, h=h: (d.hidden == h) & (d.gates == "on"))
            if len(m):
                rows.append(dict(panel="C", key=key, gates="on", a=a, b="res_bp", hidden=h, **summ(m)))
    return pd.DataFrame(rows)


def draw(d, out):
    # Typeset by pdflatex (pgf backend) in Computer Modern, like the report itself. The figure
    # is saved at exactly 6.5 in, the report's \linewidth, so its text sizes are as set here.
    plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
                         "pgf.preamble": r"\usepackage{amsmath}\usepackage{pifont}",
                         "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.direction": "out", "ytick.direction": "out",
                         "savefig.bbox": "standard"})
    n1, n2, n3 = r"\ding{172}", r"\ding{173}", r"\ding{174}"
    fig = plt.figure(figsize=(6.5, 5.15))
    axB = fig.add_axes([0.305, 0.11, 0.335, 0.43])
    axC = fig.add_axes([0.735, 0.11, 0.15, 0.43])
    axA = fig.add_axes([0.005, 0.665, 0.99, 0.265])
    axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.axis("off")

    def head(x, y, letter, title):
        fig.text(x, y, r"\textbf{%s}\vphantom{Ih}" % letter, fontsize=10, va="top", ha="left")
        fig.text(x + 0.025, y, title, fontsize=9.5, va="top", ha="left", linespacing=1.25)

    # a: the ladder of training methods. Lines starting with "*" are bold: what the arrow into
    # the box changes.
    def box(x, y, w, h, lines, ec, fc="white", lw=1.0):
        axA.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                     ec=ec, fc=fc, lw=lw))
        txt = "\n".join(r"\textbf{%s}" % l[1:] if l.startswith("*") else l for l in lines)
        axA.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8, linespacing=1.2)

    def arr(p0, p1, **k):
        axA.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, color="0.3",
                                      lw=0.9, shrinkA=0, shrinkB=0, **k))

    bw, bh, y1, y2 = 0.20, 0.44, 0.55, 0.0
    xs = [0.0, 0.265, 0.53, 0.795]
    box(xs[0], y1, bw, bh, ["backpropagation", "(exact gradient)"], "0.35", fc="0.94")
    box(xs[1], y1, bw, bh, ["*EP inside each tree;", "exact errors between", "neurons (by backprop)"],
        SER["exact"][0], lw=1.3)
    box(xs[2], y1, bw, bh, ["EP inside each tree;", "*one scalar error,", "*broadcast to every", "*hidden neuron"],
        SER["broadcast"][0], lw=1.3)
    box(xs[3], y1, bw, bh, ["EP inside each tree;", "scalar broadcast;", "*update by finite", "*nudge, float32"], "0.35")
    for i, lab in enumerate([n1, n2, n3]):
        arr((xs[i] + bw, y1 + bh / 2), (xs[i + 1], y1 + bh / 2))
        axA.text((xs[i] + bw + xs[i + 1]) / 2, y1 + bh / 2 + 0.04, lab, ha="center", va="bottom", fontsize=10)
    box(xs[2], y2, bw, bh, ["EP inside each tree;", "*own error for each", "*neuron, by EP", "(symmetric weights)"],
        SER["sym"][0], lw=1.3)
    box(xs[3], y2, bw, bh, ["EP in trees and", "between neurons;", "*gates inside the", "*energy (EP exact)"],
        SER["genergy"][0], lw=1.3)
    xv = xs[1] + 0.025
    arr((xv, y1), (xs[2], y2 + bh / 2), connectionstyle="angle,angleA=-90,angleB=0,rad=0")
    arr((xs[2] + bw, y2 + bh / 2), (xs[3], y2 + bh / 2))
    axA.text(xv - 0.012, y2 + bh / 2,
             r"Problem with %s: every hidden" % n2 + "\nneuron gets the same error.\n"
             r"Fix: replace %s, so each hidden" % n2 + "\nneuron gets its own error by EP.",
             ha="right", va="center", fontsize=8, linespacing=1.2)
    head(0.005, 0.99, "a", "The ladder: each box trains the same network a different way; "
         "bold is what the arrow into it changes")

    # b: cost of each step
    B = d[d.panel == "B"]
    order = [("trees_net", n1 + " EP inside trees,\nnetworks ($h = 1$--$3$)"),
             ("trees_single", n1 + " EP inside trees,\nsingle neurons ($h = 0$)"),
             ("broadcast", n2 + " scalar broadcast"), ("nudge", n3 + " finite nudge"),
             ("total_closed", n1 + " + " + n2 + ": closed-form EP"),
             ("total_nudge", n1 + " + " + n2 + " + " + n3 + ": finite-nudge EP")]
    ypos = [0, 1, 2, 3, 4.75, 5.75]
    for (k, _), y in zip(order, ypos):
        for gt, col, off in [("on", BLUE, -0.16), ("off", ORANGE, 0.16)]:
            r = B[(B.key == k) & (B.gates == gt)].iloc[0]
            sig = (r.lo > 1) or (r.hi < 1)
            axB.plot([r.lo, r.hi], [y + off] * 2, color=col, lw=1.2, solid_capstyle="butt", zorder=2)
            axB.plot(r.ratio, y + off, "o", ms=4.5, mfc=col if sig else "white", mec=col, mew=1.1, zorder=3)
    axB.axvline(1, color="0.55", lw=0.8, zorder=1)
    axB.axhline(3.85, color="0.75", lw=0.6, ls="--")
    axB.set_yticks(ypos); axB.set_yticklabels([o[1] for o in order]); axB.tick_params(axis="y", length=0)
    for y, t in [(-1.1, "single steps:\nafter / before the arrow"), (4.1, "all steps:\nEP / backpropagation")]:
        axB.text(-0.03, y, "\n".join(r"\textit{%s}" % l for l in t.split("\n")), transform=axB.get_yaxis_transform(),
                 fontsize=8, color="0.3", va="center", ha="right", linespacing=1.15)
    axB.set_ylim(6.2, -1.75); axB.spines["left"].set_visible(False)
    axB.set_xscale("log"); axB.set_xlim(0.93, 1.42)
    axB.xaxis.set_major_locator(FixedLocator([0.95, 1, 1.1, 1.2, 1.3, 1.4]))
    axB.xaxis.set_minor_locator(NullLocator())
    axB.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    axB.set_xlabel("error ratio (1: no cost; 1.2: 20\\% more error)")
    leg = [Line2D([], [], marker="o", ls="-", color=BLUE, mfc=BLUE, ms=4.5, label="dendritic gates on"),
           Line2D([], [], marker="o", ls="-", color=ORANGE, mfc=ORANGE, ms=4.5, label="gates off"),
           Line2D([], [], marker="o", ls="none", color="0.4", mfc="white", ms=4.5, label="interval includes 1")]
    axB.legend(handles=leg, loc="upper right", handlelength=1.5, borderaxespad=0.1, bbox_to_anchor=(1.03, 1.03))
    head(0.005, 0.625, "b", "In networks, EP inside trees costs nothing;\nthe gap opens between neurons")

    # c: by hidden layers
    C = d[d.panel == "C"]
    offs = {"exact": -0.09, "broadcast": -0.03, "sym": 0.03, "genergy": 0.09}
    labs = {"exact": "exact\nerrors", "broadcast": "scalar\nbroadcast",
            "sym": "EP across\nnetwork", "genergy": "gates in\nenergy"}
    for k, (col, mk, ls) in SER.items():
        s = C[C.key == k].sort_values("hidden")
        x = s.hidden.astype(int).values + offs[k]
        for xi, (lo, hi) in zip(x, s[["lo", "hi"]].values):
            axC.plot([xi, xi], [lo, hi], color=col, lw=1.0, zorder=2)
        axC.plot(x, s.ratio, ls=ls, color=col, lw=1.2, zorder=3)
        axC.plot(x, s.ratio, mk, color=col, ms=4, zorder=4)
        axC.text(3.25, s.ratio.values[-1], labs[k], color=col, fontsize=8, va="center", ha="left",
                 linespacing=1.05)
    axC.axhline(1, color="0.55", lw=0.8, zorder=1)
    axC.set_yscale("log"); axC.set_ylim(0.87, 1.33)
    axC.yaxis.set_major_locator(FixedLocator([0.9, 1, 1.1, 1.2, 1.3]))
    axC.yaxis.set_minor_locator(NullLocator())
    axC.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    axC.set_xlim(-0.2, 3.15); axC.set_xticks([0, 1, 2, 3])
    axC.set_xlabel("hidden layers $h$"); axC.set_ylabel("error ratio, EP / backpropagation")
    head(0.665, 0.625, "c", "Broadcast cost grows with depth;\nEP between neurons stops it")
    fig.savefig(out, backend="pgf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ablation_dir")
    ap.add_argument("network_dir")
    ap.add_argument("genergy_dir")
    ap.add_argument("--csv", default=ROOT / "data" / "fig_ladder_data.csv")
    ap.add_argument("--output", default=ROOT / "fig_ladder.pdf")
    args = ap.parse_args()
    d = compute(load(args.ablation_dir), load(args.network_dir), load(args.genergy_dir))
    d.to_csv(args.csv, index=False, float_format="%.6g")
    draw(d, args.output)
    print(f"wrote {args.csv} and {args.output}")


if __name__ == "__main__":
    main()
