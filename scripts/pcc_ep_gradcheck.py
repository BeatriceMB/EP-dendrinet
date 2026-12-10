"""EP against backpropagation on trained PCC gates-inside models, and which samples settle.

Usage (DendriNet study branch study/pcc-two-way on PYTHONPATH, checkpoints of
~/runs/pcc_twoway_01):

    PYTHONPATH=<dendrinet-exp>/src python scripts/pcc_ep_gradcheck.py ~/runs/pcc_twoway_01 data

For each backpropagation run of the gates-inside model with the paper's gate
(pcc_two_way_genergy, seeds 0-4) and with the smoothed gate (pcc_two_way_genergy_smooth,
seeds 2-4), loads the best-validation checkpoint, checks its test accuracy, and on the first
256 training samples, in float64:
  - records which samples' free relaxation settles (Newton converged) and how far each
    sample's closest compartment is from the gate threshold b = 0.25;
  - computes the backpropagation gradient and EP's update (beta = 0.001, nudged phases in
    float64) of the cross-entropy, with all samples and with the settled samples only;
  - compares them per parameter tensor: cosine and relative error |g_EP - g_BP| / |g_BP|.
For the paper's gate it also repeats the full-batch comparison with beta = 0.01 and 1e-4 and
with a 500-step Newton cap. Writes the tables named below into the output folder.
"""
import glob
import json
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
RUNS, OUT = sys.argv[1], sys.argv[2]
B, N = 0.25, 256
_relax = ge.relax
STATE = {"cap": None, "captured": []}


def relax(levels, V0, **kw):
    if STATE["cap"] is not None:
        kw["max_steps"] = STATE["cap"]
    V, steps, conv = _relax(levels, V0, **kw)
    STATE["captured"].append(([v.detach().clone() for v in V], conv.detach().clone()))
    return V, steps, conv


ge.relax = relax


def load(run):
    cfg = load_config(f"{run}/config.json")
    cfg.outputs.results_dir = tempfile.mkdtemp(prefix="gc_")
    _, tr, _, te, model, _ = setup_environment(
        cfg.model, cfg.training, cfg.data, cfg.outputs, cfg.experiment
    )
    sd = torch.load(f"{run}/main_network/standard_best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(sd.get("model_state_dict", sd))
    model.eval()
    x = torch.stack([te[i][0] for i in range(len(te))])
    y = torch.tensor([int(te[i][1]) for i in range(len(te))])
    with torch.no_grad():
        acc = (model(x).argmax(1) == y).double().mean().item()
    model = model.double()
    x = torch.stack([tr[i][0] for i in range(N)]).double()
    y = torch.tensor([int(tr[i][1]) for i in range(N)])
    return model, x, y, acc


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
    return dict(cos_min=c[:, 0].min(), relerr_median=np.median(c[:, 1]), relerr_max=c[:, 1].max())


runs = [(r, "paper") for r in sorted(glob.glob(f"{RUNS}/pcc_two_way_genergy_s[0-4]_20261209_*"))]
runs += [(r, "smoothed") for r in sorted(glob.glob(f"{RUNS}/pcc_two_way_genergy_smooth_s[2-4]_20261210_02*"))]
settle, check, diag = [], [], []
for run, gate in runs:
    seed = int(re.search(r"_s(\d)_", run).group(1))
    model, x, y, acc = load(run)
    final = glob.glob(f"{run}/performance/final.json")
    reported = json.load(open(final[0]))["accuracy"]["test"] if final else None
    STATE["captured"].clear()
    with torch.no_grad():
        model.eval()
        model(x)
    V, conv = STATE["captured"][0]
    d = torch.stack([(v - B).abs().reshape(N, -1).min(1).values for v in V], 1).min(1).values
    settle.append(dict(gate=gate, seed=seed, test_acc=acc, reported_test_acc=reported,
                       unsettled=float((~conv).double().mean()),
                       unsettled_within_1e6_of_b=float((~conv & (d < 1e-6)).sum() / max(1, int((~conv).sum()))),
                       settled_within_1e6_of_b=float((conv & (d < 1e-6)).sum() / max(1, int(conv.sum()))),
                       within_1e2_of_b=float((d < 1e-2).double().mean())))
    for subset, (xx, yy) in {"all": (x, y), "settled": (x[conv], y[conv])}.items():
        check.append(dict(gate=gate, seed=seed, subset=subset, n=len(yy),
                          **compare(grads(model, xx, yy), grads(model, xx, yy, 1e-3))))
    if gate == "paper":
        for cap in (None, 500):
            STATE["cap"] = cap
            g_bp = grads(model, x, y)
            for beta in (1e-2, 1e-3, 1e-4):
                diag.append(dict(seed=seed, step_cap=cap or 50, beta=beta, **compare(g_bp, grads(model, x, y, beta))))
        STATE["cap"] = None
    print(f"{gate} seed {seed}: test {acc:.4f} (reported {reported}), unsettled {settle[-1]['unsettled']:.3f}", flush=True)

pd.DataFrame(settle).to_csv(f"{OUT}/pcc_genergy_settling.csv", index=False)
pd.DataFrame(check).to_csv(f"{OUT}/pcc_genergy_ep_vs_bp.csv", index=False)
pd.DataFrame(diag).to_csv(f"{OUT}/pcc_genergy_ep_vs_bp_beta_steps.csv", index=False)
