"""EP runs (paper's gate) on PCC: unsettled samples and EP against backpropagation per batch.

Usage (DendriNet study branch study/pcc-two-way on PYTHONPATH):

    PYTHONPATH=<dendrinet-exp>/src python scripts/pcc_ep_runs_check.py ~/runs/pcc_twoway_01 \
        > data/pcc_genergy_ep_runs_batches.txt

For each EP run of the gates-inside model with the paper's gate (pcc_two_way_genergy_ep,
seeds 0-3), loads its best-validation checkpoint (equilibrium_propagation_best_model.pt; these
were taken at about epoch 100-150, while the runs were going), reports its test accuracy, and,
on every full batch of 256 training samples in order (31 batches), in float64: counts the
samples whose free relaxation does not settle, and compares the backpropagation gradient with
EP's update (beta = 0.001, nudged phases in float64) per parameter tensor, with all samples and
with the settled samples only. Writes pcc_genergy_ep_runs_batches.csv beside the script's
working directory and prints a per-seed summary.
"""
import glob
import logging
import re
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dendritic_modeling.config.config import load_config
from dendritic_modeling.networks.architectures.excitation_inhibition.dendritic import (
    gated_energy as ge,
)
from dendritic_modeling.scripts.script_utils.setup_utils import setup_environment

logging.disable(logging.WARNING)
torch.set_num_threads(4)
RUNS = sys.argv[1]
_relax = ge.relax
CAP = []


def relax(levels, V0, **kw):
    V, steps, conv = _relax(levels, V0, **kw)
    CAP.append(conv.detach().clone())
    return V, steps, conv


ge.relax = relax


def grads(model, x, y, beta=None):
    model.train()
    model.zero_grad(set_to_none=True)
    if beta is not None:
        ge.set_equilibrium_propagation(model, beta, phase_dtype="float64")
    try:
        F.cross_entropy(model(x), y).backward()
    finally:
        if beta is not None:
            ge.set_equilibrium_propagation(model, None)
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def compare(g_bp, g_ep):
    c = np.array([
        (float(torch.dot(a, b) / (a.norm() * b.norm())), float((a - b).norm() / a.norm()))
        for a, b in ((g_bp[n].flatten(), g_ep[n].flatten()) for n in g_bp)
        if a.norm() > 0
    ])
    return c[:, 0].min(), np.median(c[:, 1])


rows = []
for run in sorted(glob.glob(f"{RUNS}/pcc_two_way_genergy_ep_s[0-3]_2026*")):
    seed = int(re.search(r"_s(\d)_", run).group(1))
    cfg = load_config(f"{run}/config.json")
    cfg.outputs.results_dir = tempfile.mkdtemp(prefix="gc_")
    torch.manual_seed(0)
    _, tr, _, te, model, _ = setup_environment(cfg.model, cfg.training, cfg.data, cfg.outputs, cfg.experiment)
    sd = torch.load(f"{run}/main_network/equilibrium_propagation_best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(sd.get("model_state_dict", sd), strict=False)
    model.eval()
    xt = torch.stack([te[i][0] for i in range(len(te))])
    yt = torch.tensor([int(te[i][1]) for i in range(len(te))])
    with torch.no_grad():
        acc = (model(xt).argmax(1) == yt).double().mean().item()
    model = model.double()
    X = torch.stack([tr[i][0] for i in range(len(tr))]).double()
    Y = torch.tensor([int(tr[i][1]) for i in range(len(tr))])
    for b0 in range(0, len(Y) - 255, 256):
        x, y = X[b0:b0 + 256], Y[b0:b0 + 256]
        CAP.clear()
        g_bp = grads(model, x, y)
        conv = CAP[0]
        cmin, emed = compare(g_bp, grads(model, x, y, 1e-3))
        if (~conv).any():
            cmin_s, emed_s = compare(grads(model, x[conv], y[conv]), grads(model, x[conv], y[conv], 1e-3))
        else:
            cmin_s, emed_s = cmin, emed
        rows.append(dict(seed=seed, test_acc=acc, batch=b0 // 256, unsettled=int((~conv).sum()),
                         cos_min=cmin, relerr_median=emed, cos_min_settled=cmin_s, relerr_median_settled=emed_s))
d = pd.DataFrame(rows)
d.to_csv("pcc_genergy_ep_runs_batches.csv", index=False)
print(d.groupby("seed").agg(
    test_acc=("test_acc", "first"), batches=("batch", "size"),
    batches_with_unsettled=("unsettled", lambda u: int((u > 0).sum())),
    unsettled_share=("unsettled", lambda u: u.sum() / (256 * len(u))),
    relerr_median_all=("relerr_median", "median"),
    relerr_median_settled_max=("relerr_median_settled", "max"),
    cos_min_settled_min=("cos_min_settled", "min"),
).to_string())
