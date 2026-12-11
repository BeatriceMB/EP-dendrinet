"""Contextual EMNIST: the strong membrane-channel runs against stage 1 on the same seeds.

Usage: python scripts/context_membrane_strong_collect.py ~/runs > data/context_membrane_strong.csv

Reads performance/final.json (test accuracy, corrupted test images, one fixed draw) and
main_network/metrics.jsonl (epochs, median seconds per epoch) of every run in
~/runs/context_stage1_01 and ~/runs/context_membrane_strong_01, and writes one row per run
for seeds 62000-62002, the seeds of the strong-channel runs.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

R = os.path.expanduser(sys.argv[1])
rows = []


def add(pattern, arm_fn):
    for d in glob.glob(pattern):
        f = d + "/performance/final.json"
        m = re.search(r"_s(\d{5})_", os.path.basename(d))
        if not (m and os.path.exists(f)):
            continue
        met = [json.loads(line) for line in open(d + "/main_network/metrics.jsonl")]
        rows.append(dict(arm=arm_fn(d), seed=int(m.group(1)),
                         test=100 * json.load(open(f))["accuracy"]["test"], epochs=len(met),
                         sec=np.median([x.get("seconds", np.nan) for x in met])))


add(f"{R}/context_stage1_01/context_shunting_*_s6200*",
    lambda d: re.match(r"context_shunting_(.+)_s\d+_", os.path.basename(d)).group(1))
add(f"{R}/context_membrane_strong_01/context_shunting_membrane_g*/context_shunting_membrane_g*_s6200*",
    lambda d: "membrane_" + re.search(r"(g\d+_m\d+)", os.path.basename(d)).group(1))
df = pd.DataFrame(rows)
out = df[df.seed.isin([62000, 62001, 62002])].sort_values(["arm", "seed"])[["arm", "seed", "test", "epochs", "sec"]]
out["test"] = out.test.round(2)
out["sec"] = out.sec.round(2)
out.to_csv(sys.stdout, index=False)
