"""PCC, Proposal B (regenerative membrane channel, convexity cap rho): one row per run.

Usage: python scripts/pcc_regenerative_collect.py ~/runs > data/pcc_regenerative_runs.csv

Reads performance/final.json (test accuracy of the best-validation checkpoint) and
training_summary.json (best epoch, epochs run) of every pcc_two_way_regen_rho*_m*_s* run in
~/runs/pcc_twoway_01.
"""
import glob
import json
import os
import re
import sys

import pandas as pd

R = os.path.expanduser(sys.argv[1]) + "/pcc_twoway_01"
rows = []
for d in sorted(glob.glob(f"{R}/pcc_two_way_regen_*_s*_2026*")):
    m = re.match(r"pcc_two_way_regen_(.+)_s(\d+)_", os.path.basename(d))
    fin = json.load(open(d + "/performance/final.json"))
    summ = json.load(open(d + "/training_summary.json"))
    rows.append(dict(setting=m.group(1), seed=int(m.group(2)), test=round(100 * fin["accuracy"]["test"], 2),
                     best_epoch=summ.get("best_epoch"), epochs=len(summ.get("valid_losses", []))))
pd.DataFrame(rows).sort_values(["setting", "seed"]).to_csv(sys.stdout, index=False)
