"""Calibrated thresholds and knee sharpness of the membrane channels (Proposal A).

Usage: python scripts/membrane_knee_sharpness.py ~/runs > data/membrane_knee_sharpness.txt

Reads the threshold medians that the library's calibration
(gated_energy.calibrate_membrane_channels: solves a*theta + I_c(theta) = c at the median
own conductance a and drive c) wrote for the PCC sweep (pcc_twoway_01), the CIFAR-10 pilot
(cifar_primary_01, seed 0) and the contextual EMNIST stage 1 (context_stage1_01). Prints
theta and m*theta (the knee's sharpness relative to the band below it) per setting, and
checks that a single compartment (a = 15, one median drive) reproduces the PCC thresholds.
"""
import glob
import json
import sys

import numpy as np
from scipy.optimize import brentq

R = sys.argv[1]


def levels(f):
    d = json.load(open(f))
    t = d.get("trees") or d.get("membrane_channels")
    return {(tree, r["level"]): r["threshold_median"] for tree, rows in t.items() for r in rows}


def Ic(V, g, m, th):
    s = lambda v: np.sqrt(1 + m**2 * (v - th) ** 2)
    return g / 2 * (V - (s(V) - s(0)) / m)


def calib(a, c, g, m):
    return brentq(lambda t: a * t + Ic(t, g, m, t) - c, 1e-6, 1.0)


pcc = {}
for g in [3, 10, 30, 100]:
    for m in [3, 10, 30]:
        files = glob.glob(f"{R}/pcc_twoway_01/pcc_mem_g{g}_m{m}_*_s*/membrane_channel_init.json")
        pcc[(g, m)] = np.array([v for f in files for v in levels(f).values()])
thc = np.array(list(levels(glob.glob(f"{R}/cifar_primary_01/*membrane_s0_*/membrane_channel_init.json")[0]).values()))
cx = {}
for f in glob.glob(f"{R}/context_stage1_01/calibration/*membrane*/calibration.json"):
    for k, v in levels(f).items():
        cx.setdefault(k, []).append(v)

print("# Membrane channels (Proposal A): calibrated thresholds theta and knee sharpness m*theta")
print("# PCC: theta = median per tree level, pooled over 3 seeds x 2 levels x fixed/learned starts (n=12).")
print("task g_c m theta_min theta_max mtheta_min mtheta_max")
for (g, m), t in pcc.items():
    print(f"PCC {g} {m} {t.min():.3f} {t.max():.3f} {m*t.min():.2f} {m*t.max():.2f}")
print(f"CIFAR10 30 10 {thc.min():.3f} {thc.max():.3f} {10*thc.min():.2f} {10*thc.max():.2f}")
for k in sorted(cx):
    v = np.median(cx[k])
    name = k[0].replace("core_network.layers.", "L")
    print(f"contextEMNIST:{name}:level{k[1]} 30 10 {v:.3f} {v:.3f} {10*v:.2f} {10*v:.2f}")

a = 15.0  # PCC's own conductance (main document, Section 5.4)
c = brentq(lambda c: calib(a, c, 3, 30) - np.median(pcc[(3, 30)]), 0.1, 14.9)
print(f"# One-compartment check (a={a:g}, median drive c={c:.2f} fitted to g_c=3, m=30): predicted vs measured theta")
print("g_c m theta_pred theta_measured_median")
for (g, m), t in pcc.items():
    print(f"{g} {m} {calib(a, c, g, m):.3f} {np.median(t):.3f}")
