"""Variance explained, 100 (1 - NMSE), per learning rule of Table 3, and the paired change of
each step in percentage points with 95% seed-bootstrap intervals.

Usage: python scripts/table3_variance_explained.py ~/runs > data/table3_variance_explained.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import fig_ladder as fl  # noqa: E402  (loader, pairing and bootstrap of the earlier figure)

fl.KEYS = ["teacher", "hidden", "depth", "opt", "gates", "seed", "outputs"]
R = Path(sys.argv[1]).expanduser()
abl = fl.load(R / "resistive_ablation_01")
net = fl.load(R / "resistive_bp_vs_ep_01")
gen = fl.load(R / "resistive_genergy_01")
abl["outputs"] = 1


def dpts(m):
    d = (m.score_b - m.score_a) * 100
    g = d.groupby(m.seed).agg(["sum", "count"]).reindex(fl.SEEDS, fill_value=0)
    s, c = g["sum"].values, g["count"].values
    lo, hi = np.percentile(s[fl.BOOT].sum(1) / c[fl.BOOT].sum(1), [2.5, 97.5])
    return dict(r2_a=100 * (1 - m.score_a.mean()), diff=d.mean(), lo=lo, hi=hi, n=len(m))


out = []
for gt in ["on", "off"]:
    f = lambda d, gt=gt: (d.hidden >= 1) & (d.hidden <= 3) & (d.gates == gt)
    prev = "res_bp"
    for row, a in [("bp", "res_bp"), ("1", "res_ep_exact"), ("2", "res_ep_limit"), ("3", "res_ep")]:
        st = dpts(fl.pairs(abl, a, abl, prev, f))
        tot = dpts(fl.pairs(abl, a, abl, "res_bp", f))
        out.append(dict(row=row, gates=gt, r2=st["r2_a"], step=st["diff"], lo=st["lo"],
                        hi=st["hi"], vs_bp=tot["diff"], n=st["n"]))
        prev = a
on = lambda d: d.gates == "on"
for row, da, a, db, b in [("sym", net, "res_ep_sym", net, "res_ep_exact"),
                          ("genergy", gen, "res_genergy", net, "res_ep_sym"),
                          ("bp_sweep", net, "res_bp", net, "res_bp")]:
    st = dpts(fl.pairs(da, a, db, b, on))
    tot = dpts(fl.pairs(da, a, net, "res_bp", on))
    out.append(dict(row=row, gates="on", r2=st["r2_a"], step=st["diff"], lo=st["lo"],
                    hi=st["hi"], vs_bp=tot["diff"], n=st["n"]))
pd.DataFrame(out).to_csv(sys.stdout, index=False)
