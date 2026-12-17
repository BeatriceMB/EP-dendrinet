"""Figure: where approximate EP's coupling updates go wrong on PCC (fig_approx_ep_couplings.pdf).

    python scripts/fig_approx_ep_couplings.py SAMPLES_DIR [--output fig_approx_ep_couplings.pdf]
        [--table data/approx_ep_coupling_by_regime_seed.csv]

SAMPLES_DIR holds the per-sample tables (*_samples.csv.gz) that scripts/approx_ep_couplings.py
writes. For the backpropagation-trained matched-start networks (10 seeds, best checkpoint, 8
training batches of 256), each sample's contribution to each coupling update is summed within
the gate regime of the coupling's child (below threshold, amplifying, saturating), per seed;
the figure shows, per seed, the cosine with backpropagation's of three updates: approximate
EP's (energy form, passive error), the energy form with the gate slopes put back, and the
gated form with EP's passive error. Text is typeset by LaTeX to match the report.
"""

import argparse
import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ESTIMATES = [  # (column, label, colour, marker)
    ("A_passive", "approximate EP", "#C44E2B", "o"),
    ("A_exact", "energy form, slopes put back", "#E1A07D", "s"),
    ("B_passive", "gated form, EP's error", "#2B6CB0", "D"),
]
REGIMES = {0: "below threshold", 1: "amplifying", 2: "saturating"}
LEVELS = {0: "tips $\\to$ middle", 1: "middle $\\to$ soma"}


def per_seed_cosines(samples):
    rows = []
    for (seed, level, regime), d in samples.groupby(["seed", "level", "regime"]):
        agg = d.groupby(["batch", "coupling"])[[c for c, *_ in ESTIMATES] + ["B_exact"]].sum()
        bp = agg["B_exact"].to_numpy()
        share = float(np.abs(d.B_exact).sum())
        for col, *_ in ESTIMATES:
            ev = agg[col].to_numpy()
            cos = float(ev @ bp / np.sqrt((ev @ ev) * (bp @ bp)))
            rows.append(dict(seed=seed, level=level, regime=regime, estimate=col, cos=cos,
                             abs_bp=share, n=len(d)))
    out = pd.DataFrame(rows)
    out["share_of_bp"] = out.abs_bp / out.groupby(["seed", "level", "estimate"]).abs_bp.transform("sum")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples_dir")
    ap.add_argument("--output", default="fig_approx_ep_couplings.pdf")
    ap.add_argument("--table", default="data/approx_ep_coupling_by_regime_seed.csv")
    args = ap.parse_args()
    files = glob.glob(f"{args.samples_dir}/pcc_two_way_matched_s*_samples.csv.gz")
    samples = pd.concat([pd.read_csv(f) for f in files])
    samples = samples[(samples.condition == "pcc_two_way_matched") & (samples.state == "best")]
    cos = per_seed_cosines(samples)
    cos.drop(columns="abs_bp").to_csv(args.table, index=False, float_format="%.5g")

    # Text is typeset by pdflatex through the PGF backend (the report's Computer Modern);
    # mathtext's Computer Modern is used only for the working PNG that checks the layout.
    plt.rcParams.update({
        "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "mathtext.fontset": "cm",
        "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "axes.formatter.use_mathtext": True, "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.bbox": "tight", "savefig.dpi": 400,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    rng = np.random.default_rng(0)
    width = 0.26
    for ax, (level, level_name) in zip(axes, LEVELS.items()):
        ax.axhline(0, color="#6B6B6B", lw=0.6, zorder=0)
        for r_i, (regime, regime_name) in enumerate(REGIMES.items()):
            for e_i, (col, label, colour, marker) in enumerate(ESTIMATES):
                d = cos[(cos.level == level) & (cos.regime == regime) & (cos.estimate == col)]
                if d.empty:
                    continue
                x = r_i + (e_i - 1) * width
                ax.scatter(x + rng.uniform(-0.05, 0.05, len(d)), d.cos, s=9, color=colour,
                           marker=marker, alpha=0.55, linewidths=0, zorder=2,
                           label=label if (level == 0 and r_i == 0) else None)
                ax.plot([x - 0.1, x + 0.1], [d.cos.median()] * 2, color=colour, lw=2, zorder=3)
        ticks = []
        for regime, regime_name in REGIMES.items():
            share = cos[(cos.level == level) & (cos.regime == regime)
                        & (cos.estimate == "A_passive")].share_of_bp.median()
            ticks.append(f"{regime_name}\n({100 * share:.0f}%)")
        ax.set_xticks(range(len(REGIMES)), ticks)
        ax.set_xlim(-0.55, len(REGIMES) - 0.45)
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(f"Couplings {level_name}", loc="left")
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("cosine with backpropagation")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               frameon=False, handletextpad=0.3, columnspacing=1.5)
    fig.subplots_adjust(wspace=0.06)
    # Methods: fig_approx_ep_couplings.pdf
    # 1. Backpropagation-trained matched-start PCC networks, 10 seeds, best checkpoint; 8 training batches of 256.
    # 2. Each sample's contribution to each coupling update, from scripts/approx_ep_couplings.py (float64).
    # 3. Contributions summed per seed within the gate regime of the coupling's child, per tree level.
    # 4. Cosine of each update with backpropagation's; dots are seeds, ticks medians.
    # 5. Percent under each regime: median share of backpropagation's coupling gradient that it carries.
    fig.savefig(args.output, backend="pgf" if args.output.endswith(".pdf") else None)
    return fig, cos


if __name__ == "__main__":
    main()
