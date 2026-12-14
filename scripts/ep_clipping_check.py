"""How much does gradient clipping at 5 change the updates of trained models?

Usage (the DendriNet source each run was trained with on PYTHONPATH):

    PYTHONPATH=<dendrinet-exp@commit>/src python scripts/ep_clipping_check.py \
        OUT.csv RUN_DIR [RUN_DIR ...] [--batches 8] [--clip 5] [--device cuda]

PCC: data/pcc_clipping_check_raw.csv and _summary.csv (50 runs of ~/runs/pcc_twoway_01,
see README). CIFAR-10: scripts/ep_clipping_check_cifar.sbatch.

The PCC and CIFAR-10 runs train with Adam after ``clip_grad_value_(params, 5)``, which clamps
each gradient entry to [-5, 5] on its own. For each run folder (config.json and
main_network/*best_model.pt) and for two states of its network,

  - ``init``: the network rebuilt from the run's configuration and seeds, with the
    start-of-training calibrations (matched couplings, membrane channels,
    data-driven gates) that train_experiments applies;
  - ``best``: the best-validation checkpoint,

on K fixed training batches of the run's batch size (float32, as in training),
it computes the backpropagation gradient and EP's update of the cross-entropy
(beta, nudged-phase dtype and outside_gates of the EP twin of the run; trees whose
gates sit outside the energy use outside_gates=approximate), and records, per rule
and per parameter group: the share of entries with |g| > clip, the largest |g|, the
norm, and the share of the norm that clipping removes; and, for the whole network
and per group, the cosine between EP and backpropagation before and after
clipping, and of each clipped update with the unclipped backpropagation gradient.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dendritic_modeling.config.config import load_config
from dendritic_modeling.scripts.script_utils.setup_utils import setup_environment
from dendritic_modeling.scripts.training import train_experiments as te
try:  # library revisions from mid-December 2026 on
    from dendritic_modeling.training.strategies.equilibrium_propagation import (
        equilibrium_propagation,
    )
except ImportError:
    equilibrium_propagation = None
try:  # earlier revisions: gates-inside-the-energy trees only, no outside_gates
    from dendritic_modeling.networks.architectures.excitation_inhibition.dendritic.gated_energy import (
        set_equilibrium_propagation,
    )
except ImportError:
    set_equilibrium_propagation = None
EP_AVAILABLE = equilibrium_propagation is not None or set_equilibrium_propagation is not None

logging.disable(logging.WARNING)


def group_of(name: str) -> str:
    n = name.lower()
    if "decoder" in n or "readout" in n:
        return "decoder"
    if "axial" in n or "coupling" in n or "branches_to_output" in n:
        return "coupling"
    if "branch_excitation" in n:
        return "synapse_E"
    if "branch_inhibition" in n:
        return "synapse_I"
    if "membrane" in n or "channel" in n:
        return "membrane"
    if "reactivation" in n or "gate" in n:
        return "gate"
    return "synapse"


def build(run: str):
    cfg = load_config(f"{run}/config.json")
    cfg.outputs.results_dir = tempfile.mkdtemp(prefix="clip_")
    _, tr, _, _, model, _ = setup_environment(
        cfg.model, cfg.training, cfg.data, cfg.outputs, cfg.experiment
    )
    return cfg, tr, model


def initialise(cfg, model, tr):
    """The start-of-training calibrations of train_experiments, in its order."""
    if hasattr(te, "_maybe_match_axial_couplings"):
        te._maybe_match_axial_couplings(config=cfg, model=model, train_dataset=tr)
    if hasattr(te, "_maybe_calibrate_membrane_channels"):
        te._maybe_calibrate_membrane_channels(config=cfg, model=model, train_dataset=tr)
    te._maybe_calibrate_data_driven_reactivation(config=cfg, model=model, train_dataset=tr)


def ep_options(run: str, cfg):
    raw = getattr(getattr(cfg.training.main, "strategies", None), "equilibrium_propagation", None)
    if raw is None:
        ep = {}
    elif isinstance(raw, dict):
        ep = dict(raw)
    else:
        ep = dict(getattr(raw, "__dict__", {}))
    return float(ep.get("beta", 0.01)), str(ep.get("phase_dtype", "float64")), str(
        ep.get("outside_gates", "reject")
    )


def gradients(model, x, y, ep=None):
    model.train()
    model.zero_grad(set_to_none=True)
    if ep is None:
        F.cross_entropy(model(x), y).backward()
    else:
        beta, dtype, outside = ep
        if equilibrium_propagation is not None:
            with equilibrium_propagation(
                model, beta, dtype, strategy="check", outside_gates=outside
            ):
                F.cross_entropy(model(x), y).backward()
        else:
            if outside != "reject":
                raise ValueError("outside_gates: this library revision has no approximate EP")
            if set_equilibrium_propagation(model, beta, phase_dtype=dtype) == 0:
                raise ValueError("outside_gates: no gated-energy tree for EP in this model")
            try:
                F.cross_entropy(model(x), y).backward()
            finally:
                set_equilibrium_propagation(model, None)
    return {
        n: p.grad.detach().double().flatten().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }


def cos(a, b):
    na, nb = float(a.norm()), float(b.norm())
    return float(torch.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else float("nan")


def summarise(g_bp, g_ep, clip, groups):
    rows = []
    for grp in sorted(set(groups.values())) + ["all"]:
        names = [n for n in g_bp if grp == "all" or groups[n] == grp]
        if not names:
            continue
        bp = torch.cat([g_bp[n] for n in names])
        ep = torch.cat([g_ep[n] for n in names]) if g_ep is not None else torch.zeros_like(bp)
        # Masked-out contacts (sparse connectivity, DeepST) get zero gradient
        # from both rules; shares are taken over the entries either rule moves.
        active = (bp != 0) | (ep != 0)
        bp, ep = bp[active], ep[active]
        if bp.numel() == 0:
            continue
        bpc, epc = bp.clamp(-clip, clip), ep.clamp(-clip, clip)
        row = dict(group=grp, n_entries=int(active.numel()), n_active=int(active.sum()),
                   cos_ep_bp=cos(ep, bp), cos_ep_bp_clipped=cos(epc, bpc),
                   cos_epclipped_bp=cos(epc, bp), cos_bpclipped_bp=cos(bpc, bp))
        if g_ep is None:
            for k in ("cos_ep_bp", "cos_ep_bp_clipped", "cos_epclipped_bp"):
                row[k] = float("nan")
        for rule, g, gc in (("bp", bp, bpc), ("ep", ep, epc)) if g_ep is not None else (("bp", bp, bpc),):
            norm = float(g.norm())
            row.update({
                f"{rule}_frac_clipped": float((g.abs() > clip).double().mean()),
                f"{rule}_n_clipped": int((g.abs() > clip).sum()),
                f"{rule}_max_abs": float(g.abs().max()),
                f"{rule}_norm": norm,
                f"{rule}_norm_removed": float((g - gc).norm()) / norm if norm > 0 else 0.0,
            })
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    rows = []
    for run in args.runs:
        name = os.path.basename(run.rstrip("/"))
        condition =name[: name.rfind("_s", 0, name.rfind("_2026"))]
        seed = int(name[len(condition) + 2:].split("_")[0])
        trained_by = "ep" if condition.endswith("_ep") else "bp"
        cfg, tr, model = build(run)
        beta, dtype, outside = ep_options(run, cfg)
        bs = int(cfg.training.main.common.batch_size)
        gen = torch.Generator().manual_seed(1234)
        idx = torch.randperm(len(tr), generator=gen)[: args.batches * bs]
        xs = torch.stack([tr[int(i)][0] for i in idx]).float()
        ys = torch.tensor([int(tr[int(i)][1]) for i in idx])
        initialise(cfg, model, tr)
        model.to(dev)
        xs, ys = xs.to(dev), ys.to(dev)
        init_state = {k: v.clone() for k, v in model.state_dict().items()}
        ckpt = glob.glob(f"{run}/main_network/*best_model.pt")[0]
        sd = torch.load(ckpt, map_location=dev, weights_only=False)
        best_state = sd.get("model_state_dict", sd)
        groups = {n: group_of(n) for n, _ in model.named_parameters()}
        for state_name, state in (("init", init_state), ("best", best_state)):
            model.load_state_dict(state)
            # EP as the run's configuration sets it; trees with their gates outside
            # the energy need outside_gates=approximate; a library revision without
            # EP for this model gives backpropagation alone (EP columns empty).
            for opt_outside in ((outside, "approximate") if EP_AVAILABLE else ()) + (None,):
                try:
                    batch_rows = []
                    for b in range(args.batches):
                        x, y = xs[b * bs:(b + 1) * bs], ys[b * bs:(b + 1) * bs]
                        g_bp = gradients(model, x, y)
                        g_ep = (None if opt_outside is None
                                else gradients(model, x, y, (beta, dtype, opt_outside)))
                        for r in summarise(g_bp, g_ep, args.clip, groups):
                            batch_rows.append(dict(condition=condition, seed=seed,
                                                   trained_by=trained_by, state=state_name,
                                                   batch=b, beta=beta,
                                                   outside_gates=opt_outside or "no_ep", **r))
                    rows.extend(batch_rows)
                    break
                except ValueError as err:
                    if opt_outside is None or "outside_gates" not in str(err):
                        raise
        print(f"{name}: done", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(json.dumps({"rows": len(rows), "groups": sorted(set(groups.values()))}))


if __name__ == "__main__":
    main()
