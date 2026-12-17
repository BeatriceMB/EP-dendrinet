"""Approximate EP's coupling updates on the PCC matched-start networks: what goes wrong, where.

Usage (the DendriNet source each run was trained with on PYTHONPATH):

    PYTHONPATH=<dendrinet-exp@commit>/src python scripts/approx_ep_couplings.py \
        OUT_PREFIX RUN_DIR [RUN_DIR ...] [--batches 8]

For each run folder (config.json, main_network/*best_model.pt) and two states of its network
(``init``: rebuilt from the run's configuration and seeds with the start-of-training
calibrations; ``best``: the best-validation checkpoint), in float64, on K fixed training
batches of 256 and on the validation set:

1. Validation. The folded two-way pass of a tree whose gates sit outside the energy is
   re-implemented from the library's ``tree_levels`` (as ``outside_steady_state`` does), with
   autograd, and substituted into the model's forward. Checked: its output equals the
   library's; backpropagation through it equals the library's backpropagation; the closed
   forms below for approximate EP and for the backpropagation coupling gradient equal the
   library's EP update and autograd's gradient; with every gate replaced by the identity,
   approximate EP equals backpropagation.

2. The coupling gradient as a 2 x 2: form x error. With folded voltages v, gated outputs
   u = r(v), total conductances h, couplings g, effective couplings
   g_eff = g h_k / (g + h_k), compartment voltages V and the error at each folded voltage
   eps_n = dL/dv_n, the gradient of coupling g_k from child k to parent p is

       form B (exact):  (eps_p u_k / h_p + dL/dh_p) * h_k^2 / (g_k + h_k)^2,
       dL/dh_p = -eps_p v_p / h_p + dL/dgeff_p * g_p^2 / (g_p + h_p)^2  (recursion from the soma),

   and approximate EP's update is

       form A (energy): (V_k - V_p) (dV_k - dV_p),

   with the passive nudge dV_soma = -delta / h_soma, dV_k = g dV_p / (h_k + g). Putting the
   gate slopes back in the nudge, dV_k = r'(v_k) g dV_p / (h_k + g), gives dV_n = -eps_n / h_n
   exactly. So: A x passive = approximate EP; A x exact error; B x passive error
   (eps replaced by -h dV everywhere); B x exact = backpropagation. Synapse updates are reported for
   the two errors too (form A is the only one they have).

3. Per sample and coupling: each estimate's contribution, the child's gate regime
   (below threshold, amplifying r' >= 1, saturating r' < 1 above threshold), the product of
   gate slopes from the parent to the soma, level, and whether the sample's class is the
   neuron's own.

4. On the validation set: first-order loss change of one Adam-like step
   (-lr_group * sign(update)) for each estimate, split by parameter group, and of spliced
   updates; the actual loss change of that step as a check.

Writes OUT_PREFIX_validation.csv, _decomposition.csv, _samples.csv.gz, _loss.csv.
"""

from __future__ import annotations

import argparse
import copy
import glob
import logging
import os
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from dendritic_modeling.config.config import load_config
from dendritic_modeling.networks.architectures.excitation_inhibition.dendritic import (
    gated_energy as ge,
)
from dendritic_modeling.networks.architectures.recurrent import stateful_dendrinet as sd
from dendritic_modeling.scripts.script_utils.setup_utils import setup_environment
from dendritic_modeling.scripts.training import train_experiments as te

logging.disable(logging.WARNING)


_library_forward = sd.outside_two_way_forward
MODE = {"mine": False, "trees": []}


def my_tree_forward(layers, x, inhibitory_input=None):
    """The library's folded two-way pass, re-implemented with every quantity kept."""
    levels = ge.tree_levels(layers, x, inhibitory_input)
    n = len(levels)
    v, h, geff, u, r1, r2 = ([None] * n for _ in range(6))
    current = conductance = None
    for i, level in enumerate(levels):
        h[i] = level.a if conductance is None else level.a + conductance
        num = level.c if current is None else level.c + current
        v[i] = num / h[i]
        if v[i].requires_grad:
            v[i].retain_grad()
        # the gate applied directly keeps the graph (level.gate differentiates a
        # detached copy for non-tanh gates); its slopes are needed as values only
        u[i] = level.gate(v[i])[0] if level.tanh is not None else level.layer.reactivation(v[i])
        _, r1[i], r2[i] = level.gate(v[i].detach())
        r1[i], r2[i] = r1[i].detach(), r2[i].detach()
        if level.g is not None:
            geff[i] = level.g * h[i] / (level.g + h[i])
            current = ge._up(geff[i] * u[i], level.block)
            conductance = ge._up(geff[i], level.block)
    out = u[-1]
    if out.requires_grad:
        out.retain_grad()
    MODE["trees"].append(dict(levels=levels, v=v, h=h, geff=geff, u=u, r1=r1, r2=r2, out=out))
    return out


def patched_forward(layers, x, inhibitory_input=None):
    if MODE["mine"]:
        return my_tree_forward(layers, x, inhibitory_input)
    return _library_forward(layers, x, inhibitory_input)


sd.outside_two_way_forward = patched_forward


def group_of(name):
    if "branches_to_output" in name:
        return "coupling"
    if "branch_excitation" in name:
        return "synapse_E"
    if "branch_inhibition" in name:
        return "synapse_I"
    return "other"


def grads_of(model):
    return {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for n, p in model.named_parameters()}


def flat(d, names):
    return torch.cat([d[n].reshape(-1) for n in names])


def cos(a, b):
    na, nb = float(a.norm()), float(b.norm())
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def relerr(a, b):
    nb = float(b.norm())
    return float((a - b).norm() / nb) if nb > 0 else float(a.norm())


def library_grads(model, x, y, ep):
    MODE["mine"] = False
    model.zero_grad(set_to_none=True)
    if ep:
        ge.set_equilibrium_propagation(model, 0.01, phase_dtype="float64",
                                       outside_gates="approximate")
    try:
        F.cross_entropy(model(x), y).backward()
    finally:
        if ep:
            ge.set_equilibrium_propagation(model, None)
    return grads_of(model)


def my_pass(model, x, y):
    """Forward and backward through the re-implemented pass: BP grads and the tree's state."""
    MODE["mine"], MODE["trees"] = True, []
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    loss.backward(retain_graph=True)  # the closed forms reuse the levels' graph
    MODE["mine"] = False
    assert len(MODE["trees"]) == 1, "expected one two-way tree"
    return grads_of(model), MODE["trees"][0]


def estimates(model, tree):
    """Closed-form updates per parameter (summed over the batch) and per sample for couplings.

    Returns dict estimate -> {param name: tensor} and dict estimate -> per-sample coupling
    contributions [(level, tensor B x n_children)], in log-weight units.
    """
    levels = tree["levels"]
    n = len(levels)
    with torch.no_grad():
        v = [t.detach() for t in tree["v"]]
        h = [t.detach() for t in tree["h"]]
        u = [t.detach() for t in tree["u"]]
        r1 = [t.detach() for t in tree["r1"]]
        g = [None if lv.g is None else lv.g.detach() for lv in levels]
        eps = [t.grad.detach() for t in tree["v"]]
        go = tree["out"].grad.detach()
        V = [None] * n
        V[-1] = v[-1]
        for i in range(n - 2, -1, -1):
            V[i] = (v[i] * h[i] + g[i] * ge._down(V[i + 1], levels[i].block)) / (h[i] + g[i])
        delta = go * r1[-1]
        dV = {}
        for kind in ("passive", "exact"):
            d = [None] * n
            d[-1] = -delta / h[-1]
            for i in range(n - 2, -1, -1):
                step = g[i] * ge._down(d[i + 1], levels[i].block) / (h[i] + g[i])
                d[i] = step if kind == "passive" else r1[i] * step
            dV[kind] = d
    params = dict(model.named_parameters())
    out, per_sample = {}, {}
    for kind in ("passive", "exact"):
        # form A through autograd: synapses and couplings, as the library's objective
        model.zero_grad(set_to_none=True)
        objective = 0.0
        for i, lv in enumerate(levels):
            objective = objective + ((lv.a * V[i] - lv.c) * dV[kind][i]).sum()
            if lv.g is not None:
                Vp = ge._down(V[i + 1], lv.block)
                dVp = ge._down(dV[kind][i + 1], lv.block)
                objective = objective + (lv.g * (V[i] - Vp) * (dV[kind][i] - dVp)).sum()
        names = list(params)
        gr = torch.autograd.grad(objective, [params[nm] for nm in names], allow_unused=True,
                                 retain_graph=True)
        out[f"A_{kind}"] = {nm: (t if t is not None else torch.zeros_like(params[nm]))
                            for nm, t in zip(names, gr)}
    # per-sample coupling contributions, in g units, then chained to log-weight units.
    # Form B, the exact chain rule, is a recursion from the soma: with eps_n = dL/dv_n,
    #   dL/dh_n      = -eps_n v_n / h_n + dL/dgeff_n * g_n^2 / (g_n + h_n)^2
    #   dL/dgeff_k   = eps_p u_k / h_p + dL/dh_p            (k a child of p)
    #   dL/dg_k      = dL/dgeff_k * h_k^2 / (g_k + h_k)^2
    # (h_p loads the parent's own coupling to its parent: the two-way term). With the exact
    # eps it is backpropagation; with eps replaced by -h dV (passive nudge) it is form B with
    # the passive error.
    def form_b(err):
        H = [None] * n
        H[-1] = -err[-1] * v[-1] / h[-1]
        dgeff = [None] * n
        for i in range(n - 2, -1, -1):
            b = levels[i].block
            psi = ge._down(err[i + 1] / h[i + 1], b) * u[i] + ge._down(H[i + 1], b)
            dgeff[i] = psi
            H[i] = -err[i] * v[i] / h[i] + psi * g[i] ** 2 / (g[i] + h[i]) ** 2
        return {i: dgeff[i] * h[i] ** 2 / (g[i] + h[i]) ** 2 for i in range(n - 1)}
    Bp = form_b([-h[i] * dV["passive"][i] for i in range(n)])
    Be = form_b(eps)
    rows = {}
    for i, lv in enumerate(levels):
        if lv.g is None:
            continue
        b = lv.block
        Vp = ge._down(V[i + 1], b)
        A = {k: (V[i] - Vp) * (dV[k][i] - ge._down(dV[k][i + 1], b)) for k in dV}
        rows[i] = {"A_passive": A["passive"], "A_exact": A["exact"],
                   "B_passive": Bp[i], "B_exact": Be[i]}
    # the coupling parameter of level i is the parent layer's branches_to_output.log_weight
    by_id = {id(p): nm for nm, p in params.items()}
    cpl = {i: levels[i + 1].layer.branches_to_output.log_weight
           for i, lv in enumerate(levels) if lv.g is not None}
    chain = {}
    for i, p in cpl.items():
        (jac,) = torch.autograd.grad(levels[i].g.sum(), [p], retain_graph=True)
        chain[i] = jac.reshape(-1)  # dg/dlogw, elementwise
    for est in ("A_passive", "A_exact", "B_passive", "B_exact"):
        per_sample[est] = [(i, rows[i][est] * chain[i]) for i in sorted(rows)]
    # form B summed over the batch, as parameter tensors (synapses: none)
    for est in ("B_passive", "B_exact"):
        d = {nm: torch.zeros_like(p) for nm, p in params.items()}
        for i in sorted(rows):
            d[by_id[id(cpl[i])]] = (rows[i][est].sum(0) * chain[i]).reshape(cpl[i].shape)
        out[est] = d
    state = dict(v=v, r1=r1, r2=[t.detach() for t in tree["r2"]], levels=levels)
    return out, per_sample, state


def regimes(state):
    """Per level: the child's regime and the product of gate slopes from the parent to the soma.

    Below threshold = the gate's linear part (r' = 1, r'' = 0); amplifying = above it with
    r' >= 1; saturating = above it with r' < 1."""
    v, r1, r2, levels = state["v"], state["r1"], state["r2"], state["levels"]
    n = len(levels)
    path = [None] * n
    path[-1] = torch.ones_like(v[-1])
    for i in range(n - 2, -1, -1):
        path[i] = r1[i] * ge._down(path[i + 1], levels[i].block)
    out = {}
    for i, lv in enumerate(levels):
        if lv.g is None:
            continue
        linear = (r2[i] == 0) & ((r1[i] - 1).abs() < 1e-12)
        reg = torch.where(linear, 0, torch.where(r1[i] >= 1, 1, 2))
        out[i] = dict(regime=reg, parent_path=ge._down(path[i + 1], lv.block),
                      child_slope=r1[i], child_v=v[i])
    return out


REGIME_NAMES = {0: "below", 1: "amplifying", 2: "saturating"}


def neuron_of(levels, i):
    """Index of the soma each child at level i belongs to."""
    width = levels[i].a.shape[-1]
    per_soma = width // levels[-1].a.shape[-1]
    return torch.arange(width) // per_soma


def build(run):
    cfg = load_config(f"{run}/config.json")
    cfg.outputs.results_dir = tempfile.mkdtemp(prefix="cpl_")
    _, tr, va, _, model, _ = setup_environment(
        cfg.model, cfg.training, cfg.data, cfg.outputs, cfg.experiment
    )
    return cfg, tr, va, model


def initialise(cfg, model, tr):
    if hasattr(te, "_maybe_match_axial_couplings"):
        te._maybe_match_axial_couplings(config=cfg, model=model, train_dataset=tr)
    if hasattr(te, "_maybe_calibrate_membrane_channels"):
        te._maybe_calibrate_membrane_channels(config=cfg, model=model, train_dataset=tr)
    te._maybe_calibrate_data_driven_reactivation(config=cfg, model=model, train_dataset=tr)


def lr_of(cfg, name):
    pg = cfg.training.main.common.param_groups
    return float(pg.blocklinear_lr) if "branches_to_output" in name else float(pg.topk_lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_prefix")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--batches", type=int, default=8)
    args = ap.parse_args()
    val_rows, dec_rows, loss_rows, sample_frames = [], [], [], []
    for run in args.runs:
        name = os.path.basename(run.rstrip("/"))
        condition = name[: name.rfind("_s", 0, name.rfind("_2026"))]
        seed = int(name[len(condition) + 2:].split("_")[0])
        cfg, tr, va, model = build(run)
        bs = int(cfg.training.main.common.batch_size)
        gen = torch.Generator().manual_seed(1234)
        idx = torch.randperm(len(tr), generator=gen)[: args.batches * bs]
        xs = torch.stack([tr[int(i)][0] for i in idx]).double()
        ys = torch.tensor([int(tr[int(i)][1]) for i in idx])
        xv = torch.stack([va[i][0] for i in range(len(va))]).double()
        yv = torch.tensor([int(va[i][1]) for i in range(len(va))])
        initialise(cfg, model, tr)
        model = model.double()
        init_state = {k: v.clone() for k, v in model.state_dict().items()}
        ckpt = glob.glob(f"{run}/main_network/*best_model.pt")[0]
        sdict = torch.load(ckpt, map_location="cpu", weights_only=False)
        best_state = {k: (v.double() if torch.is_floating_point(v) else v)
                      for k, v in sdict.get("model_state_dict", sdict).items()}
        params = dict(model.named_parameters())
        names = [nm for nm in params if group_of(nm) != "other" and params[nm].requires_grad]
        groups = {nm: group_of(nm) for nm in names}
        lrs = {nm: lr_of(cfg, nm) for nm in names}
        for state_name, state in (("init", init_state), ("best", best_state)):
            model.load_state_dict(state)
            model.train()
            for b in range(args.batches):
                x, y = xs[b * bs:(b + 1) * bs], ys[b * bs:(b + 1) * bs]
                g_bp_lib = library_grads(model, x, y, ep=False)
                g_ep_lib = library_grads(model, x, y, ep=True)
                g_bp_mine, tree = my_pass(model, x, y)
                est, per_sample, tstate = estimates(model, tree)
                with torch.no_grad():
                    MODE["mine"] = False
                    out_lib = model(x)
                    MODE["mine"], MODE["trees"] = True, []
                    out_mine = model(x)
                    MODE["mine"] = False
                common = dict(condition=condition, seed=seed, state=state_name, batch=b)
                if b == 0:
                    passive_err = None
                    if state_name == "init":
                        pm = copy.deepcopy(model)
                        for layer in [m for m in pm.modules() if hasattr(m, "reactivation")]:
                            layer.reactivation = nn.Identity()
                        pe = library_grads(pm, x, y, ep=True)
                        pb = library_grads(pm, x, y, ep=False)
                        passive_err = relerr(flat(pe, names), flat(pb, names))
                    val_rows.append(dict(
                        **common,
                        output_max_abs_diff=float((out_lib - out_mine).abs().max()),
                        bp_mine_vs_library=relerr(flat(g_bp_mine, names), flat(g_bp_lib, names)),
                        ep_closed_form_vs_library=relerr(flat(est["A_passive"], names),
                                                         flat(g_ep_lib, names)),
                        bp_closed_form_coupling_vs_autograd=relerr(
                            flat(est["B_exact"], [n for n in names if groups[n] == "coupling"]),
                            flat(g_bp_lib, [n for n in names if groups[n] == "coupling"])),
                        passive_ep_vs_bp=passive_err,
                    ))
                # 2 x 2 per group and per coupling level
                for grp in ("coupling", "synapse_E", "synapse_I"):
                    gn = [n for n in names if groups[n] == grp]
                    bp = flat(g_bp_lib, gn)
                    for e in ("A_passive", "A_exact", "B_passive", "B_exact"):
                        if grp != "coupling" and e.startswith("B"):
                            continue
                        ev = flat(est[e], gn)
                        dec_rows.append(dict(**common, group=grp, level="all", estimate=e,
                                             cos=cos(ev, bp),
                                             size_ratio=float(ev.norm() / bp.norm()),
                                             sign_agree=float(((ev * bp) > 0).double().mean())))
                for e, parts in per_sample.items():
                    bp_parts = dict(per_sample["B_exact"])
                    for i, contrib in parts:
                        ev, bpv = contrib.sum(0), bp_parts[i].sum(0)
                        dec_rows.append(dict(**common, group="coupling", level=f"{i}->{i + 1}",
                                             estimate=e, cos=cos(ev, bpv),
                                             size_ratio=float(ev.norm() / bpv.norm()),
                                             sign_agree=float(((ev * bpv) > 0).double().mean())))
                # per-sample, per-coupling table
                reg = regimes(tstate)
                levels = tstate["levels"]
                for i, contrib in per_sample["A_passive"]:
                    B = contrib.shape[0]
                    nidx = neuron_of(levels, i)
                    frame = pd.DataFrame({
                        "condition": condition, "seed": seed, "state": state_name, "batch": b,
                        "level": i,
                        "sample": np.repeat(np.arange(B), contrib.shape[1]),
                        "coupling": np.tile(np.arange(contrib.shape[1]), B),
                        "preferred": (ys[b * bs:(b + 1) * bs][:, None] == nidx[None, :]).reshape(-1).numpy(),
                        "regime": reg[i]["regime"].reshape(-1).numpy(),
                        "child_slope": reg[i]["child_slope"].reshape(-1).numpy(),
                        "parent_path": reg[i]["parent_path"].reshape(-1).numpy(),
                        "child_v": reg[i]["child_v"].reshape(-1).numpy(),
                    })
                    for e in per_sample:
                        frame[e] = dict(per_sample[e])[i].reshape(-1).numpy()
                    sample_frames.append(frame)
                # 4. Adam-like step on the validation set, first order and actual
                if b == 0:
                    model.zero_grad(set_to_none=True)
                    MODE["mine"] = False
                    lv0 = F.cross_entropy(model(xv), yv)
                    lv0.backward()
                    G = grads_of(model)
                    base = float(lv0)
                    splices = {
                        "bp": {n: g_bp_lib[n] for n in names},
                        "ep": {n: g_ep_lib[n] for n in names},
                        "A_exact": {n: est["A_exact"][n] for n in names},
                        "ep_syn+bp_cpl": {n: (g_bp_lib[n] if groups[n] == "coupling"
                                              else g_ep_lib[n]) for n in names},
                        "bp_syn+ep_cpl": {n: (g_ep_lib[n] if groups[n] == "coupling"
                                              else g_bp_lib[n]) for n in names},
                    }
                    for sname, upd in splices.items():
                        step = {n: -lrs[n] * torch.sign(upd[n]) for n in names}
                        first = {grp: float(sum((G[n] * step[n]).sum() for n in names
                                                if groups[n] == grp))
                                 for grp in ("coupling", "synapse_E", "synapse_I")}
                        saved = {n: params[n].detach().clone() for n in names}
                        with torch.no_grad():
                            for n in names:
                                params[n].add_(step[n])
                            actual = float(F.cross_entropy(model(xv), yv)) - base
                            for n in names:
                                params[n].copy_(saved[n])
                        loss_rows.append(dict(condition=condition, seed=seed, state=state_name,
                                              update=sname, val_loss=base,
                                              first_order_total=sum(first.values()),
                                              **{f"first_order_{k}": v for k, v in first.items()},
                                              actual_change=actual))
        print(f"{name}: done", flush=True)
    pd.DataFrame(val_rows).to_csv(f"{args.out_prefix}_validation.csv", index=False)
    pd.DataFrame(dec_rows).to_csv(f"{args.out_prefix}_decomposition.csv", index=False)
    pd.DataFrame(loss_rows).to_csv(f"{args.out_prefix}_loss.csv", index=False)
    pd.concat(sample_frames).to_csv(f"{args.out_prefix}_samples.csv.gz", index=False,
                                    float_format="%.6g")


if __name__ == "__main__":
    main()
