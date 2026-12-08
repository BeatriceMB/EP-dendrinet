"""Figure 2a of the report: the teacher-student task of Section 3.1 (a schematic, no data).

    python scripts/fig_teacher_student.py            # writes fig_teacher_student.pdf

Typeset by pdflatex (pgf backend) in Computer Modern, at the report's \\linewidth (6.5 in).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
TEACH, STUD = "0.35", "#2c6bb3"


def tree(ax, xs, ys, size, col, lw=0.9):
    """A neuron drawn as a small binary tree, soma on the right, branches to the left.
    Returns the soma position and the tip positions."""
    tips = []
    ax.add_patch(Circle((xs, ys), size * 0.16, fc=col, ec=col, zorder=4))
    for dy1 in (-1, 1):
        x1, y1 = xs - size * 0.55, ys + dy1 * size * 0.38
        ax.plot([xs, x1], [ys, y1], color=col, lw=lw, solid_capstyle="round", zorder=3)
        for dy2 in (-1, 1):
            x2, y2 = x1 - size * 0.45, y1 + dy2 * size * 0.17
            ax.plot([x1, x2], [y1, y2], color=col, lw=lw * 0.8, solid_capstyle="round", zorder=3)
            tips.append((x2, y2))
    return (xs, ys), tips


def network(ax, x0, y0, w, h, col, label, label_above):
    """A box holding one hidden population (3 of its 8 neurons drawn) and the output neuron.
    Coordinates are inches."""
    s = 0.22
    yc = y0 + h / 2
    hid = [tree(ax, x0 + 0.42, yc + dy, s, col) for dy in (0.2, 0.0, -0.2)]
    out = tree(ax, x0 + w - 0.17, yc, s * 1.15, col)
    for (sx, sy), _ in hid:
        for tx, ty in out[1]:
            ax.plot([sx, tx], [sy, ty], color=col, lw=0.35, alpha=0.5, zorder=2)
    for _, tips in hid:
        for tx, ty in tips:
            ax.plot([x0, tx], [yc + (ty - yc) * 0.5, ty], color=col, lw=0.35, alpha=0.5, zorder=2)
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                ec=col, fc="none", lw=1.1))
    ax.text(x0 + w / 2, y0 + h + 0.04 if label_above else y0 - 0.04, label, ha="center",
            va="bottom" if label_above else "top", fontsize=9, color=col)
    return out[0]


def arrow(ax, p0, p1, col="0.3", ls="-", **k):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, color=col, lw=0.9,
                                 linestyle=ls, shrinkA=0, shrinkB=0, **k))


def draw(out):
    plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
                         "pgf.preamble": r"\usepackage{amsmath}", "font.size": 9,
                         "savefig.bbox": "standard"})
    W, H, AH = 6.5, 2.3, 2.05
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, AH / H])
    ax.set_xlim(0, W); ax.set_ylim(0, AH); ax.axis("off")   # data units are inches
    fig.text(0.005, 0.995, r"\textbf{a}\vphantom{Ih}", fontsize=10, va="top")
    fig.text(0.03, 0.995, "Teacher--student task: a student learns to reproduce a fixed teacher of the same "
             "architecture", fontsize=9.5, va="top")

    # inputs
    ax.add_patch(Rectangle((0.32, 0.62), 0.22, 0.80, fc="0.94", ec="0.5", lw=0.8))
    ax.text(0.43, 1.02, r"$x$", ha="center", va="center", fontsize=10)
    ax.text(0.43, 0.58, "32 inputs,\nuniform\non $[0,1]$", ha="center", va="top", fontsize=8, linespacing=1.15)
    # teacher and student, same architecture
    bx, bw, bh = 0.85, 1.15, 0.72
    sT = network(ax, bx, 1.12, bw, bh, TEACH, "teacher (fixed)", True)
    sS = network(ax, bx, 0.20, bw, bh, STUD, "student (trained)", False)
    for y0, y1 in [(1.12, 1.48), (0.92, 0.56)]:
        ax.plot([0.54, 0.68, 0.68], [y0, y0, y1], color="0.3", lw=0.9)
        arrow(ax, (0.68, y1), (bx, y1))
    # outputs and error
    ex, ey, r = 2.45, 1.02, 0.11
    ax.add_patch(Circle((ex, ey), r, fc="white", ec="0.3", lw=0.9, zorder=3))
    ax.text(ex, ey, r"$-$", ha="center", va="center", fontsize=10)
    arrow(ax, (sT[0] + 0.05, sT[1]), (ex, ey + r), connectionstyle="angle,angleA=0,angleB=90,rad=0")
    arrow(ax, (sS[0] + 0.05, sS[1]), (ex, ey - r), connectionstyle="angle,angleA=0,angleB=-90,rad=0")
    ax.text(2.12, sT[1] + 0.03, r"$y_{\mathrm{T}}$", fontsize=9, va="bottom", ha="left")
    ax.text(2.12, sS[1] + 0.03, r"$y_{\mathrm{S}}$", fontsize=9, va="bottom", ha="left")
    ax.text(ex + 0.18, ey + 0.02, "error: validation NMSE\nof $y_{\\mathrm{S}}$ against $y_{\\mathrm{T}}$",
            ha="left", va="center", fontsize=8, linespacing=1.2)
    # learning signal back to the student
    ax.plot([2.75, 2.75], [0.90, 0.30], color=STUD, lw=0.9, ls="--")
    arrow(ax, (2.75, 0.30), (bx + bw, 0.30), col=STUD, ls="--")
    ax.text(2.78, 0.33, "update by\nbackprop or EP", color=STUD, fontsize=8, ha="left", va="center",
            linespacing=1.15)

    # teacher x student crossing
    gx, gy, cw, ch = 4.65, 0.80, 0.80, 0.33
    kinds = ["standard\n(one-way)", "resistive\n(two-way)"]
    ax.text(gx + cw, gy + 2 * ch + 0.38, "student", ha="center", va="bottom", fontsize=9, color=STUD)
    for j, t in enumerate(kinds):
        ax.text(gx + cw * (j + 0.5), gy + 2 * ch + 0.04, t, ha="center", va="bottom", fontsize=8,
                color=STUD, linespacing=1.1)
    ax.text(gx - 0.72, gy + ch, "teacher", ha="center", va="center", fontsize=9, color=TEACH, rotation=90)
    for i, t in enumerate(kinds[::-1]):
        ax.text(gx - 0.05, gy + ch * (i + 0.5), t, ha="right", va="center", fontsize=8, color=TEACH,
                linespacing=1.1)
    for i in range(2):          # i = 0: resistive teacher (bottom row), 1: standard (top)
        for j in range(2):
            own = (i == 1 and j == 0) or (i == 0 and j == 1)
            ax.add_patch(Rectangle((gx + cw * j, gy + ch * i), cw, ch, fc="0.92" if own else "white",
                                   ec="0.5", lw=0.7))
            ax.text(gx + cw * (j + 0.5), gy + ch * (i + 0.5), "own kind" if own else "other kind",
                    ha="center", va="center", fontsize=8)
    ax.text(gx + cw, gy - 0.07, "teacher couplings perturbed,\n$\\log g \\mathrel{+}= 0.5\\,\\mathcal{N}(0,1)$;"
            "\nsame depth, layers and gates\nas the student",
            ha="center", va="top", fontsize=8, linespacing=1.2, color="0.3")
    fig.savefig(out, backend="pgf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", default=ROOT / "fig_teacher_student.pdf")
    draw(ap.parse_args().output)
