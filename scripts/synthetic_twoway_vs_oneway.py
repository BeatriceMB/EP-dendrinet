"""Two-way against one-way students on the teacher-student task, both trained by
backpropagation: variance explained, 100 (1 - NMSE), and the paired difference in percentage
points with 95% seed-bootstrap intervals, by teacher kind (and by optimiser), pooled over
depth, hidden layers (0-3) and gate setting; the geometric-mean error ratio for reference.

Usage: python scripts/synthetic_twoway_vs_oneway.py ~/runs > data/synthetic_twoway_vs_oneway.csv

Same loader, pairing and bootstrap (seeds 1-16, generator seed 20261208) as fig_ladder.py
and table3_variance_explained.py, reproduced here so the script needs only numpy and pandas.
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["teacher", "hidden", "depth", "opt", "gates", "seed"]
SEEDS = np.arange(1, 17)
BOOT = np.random.default_rng(20261208).integers(0, 16, size=(10000, 16))


def load(run_dir):
    rows = []
    for f in sorted(glob.glob(str(Path(run_dir).expanduser() / "results_stage2_task*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            r.pop("curve", None)
            rows.append(r)
    return pd.DataFrame(rows)


def boot(per_run, seed):
    g = per_run.groupby(seed).agg(["sum", "count"]).reindex(SEEDS, fill_value=0)
    s, c = g["sum"].values, g["count"].values
    return np.percentile(s[BOOT].sum(1) / c[BOOT].sum(1), [2.5, 97.5])


abl = load(Path(sys.argv[1]).expanduser() / "resistive_ablation_01")
A, B = abl[abl.cond == "res_bp"], abl[abl.cond == "std_bp"]
m = A.merge(B, on=KEYS, suffixes=("_two", "_one"))
m["d"] = (m.score_one - m.score_two) * 100  # variance explained, two-way minus one-way
m["lr"] = np.log(m.score_two / m.score_one)
out = []
for teacher in ["one_way", "two_way"]:
    for opt in ["all", "adam", "nsgd"]:
        x = m[(m.teacher == teacher) & ((m.opt == opt) if opt != "all" else True)]
        lo, hi = boot(x.d, x.seed)
        rlo, rhi = np.exp(boot(x.lr, x.seed))
        out.append(dict(teacher=teacher, opt=opt, n=len(x),
                        ve_two=100 * (1 - x.score_two.mean()), ve_one=100 * (1 - x.score_one.mean()),
                        diff=x.d.mean(), lo=lo, hi=hi,
                        ratio=np.exp(x.lr.mean()), ratio_lo=rlo, ratio_hi=rhi))
pd.DataFrame(out).round(4).to_csv(sys.stdout, index=False)
