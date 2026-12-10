"""Gradient alignment of the learning rules of Table 3 with backpropagation.

For each setting, a resistive (two-way) student is trained by backpropagation exactly as in the
ablation sweep (Adam, cosine schedule, 20 epochs, batch 128, the sweep's learning rate for
res_bp). At epochs 0, 2, 10 and 20, on one fixed probe batch of 1,024 training samples, each
rule's update is compared with the backpropagation gradient of the same network in the same
state: cosine, and norm ratio |rule| / |backprop|. Float32, beta = 1e-3, as in training.

Rules: exact (row 1: EP inside trees, exact somatic errors), scalar_limit (row 2: + scalar
broadcast), scalar_centred (row 3: + finite nudge), reciprocal (EP across the network).

Usage: python align.py <study_dir> <src_dir> <ablation_run_dir> <out.jsonl> [workers]
"""

import glob
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

STUDY, SRC, RUNS, OUT = sys.argv[1:5]
WORKERS = int(sys.argv[5]) if len(sys.argv) > 5 else 2
CHECKPOINTS = (0, 2, 10, 20)
RULES = {
    "exact": ("exact", "limit"),
    "scalar_limit": ("scalar", "limit"),
    "scalar_centred": ("scalar", "centred"),
    "reciprocal": ("reciprocal", "limit"),
}


def flat(gs):
    import torch

    return torch.cat([g.flatten() for g in gs])


def one(job):
    sys.path[:0] = [SRC, STUDY]
    import torch

    import resistive_ep as R

    torch.set_num_threads(1)
    teacher, depth, hidden, gates, seed, lr = job
    torch.manual_seed(seed)
    net, (xt, yt), _ = R.make_task(
        hidden, depth, "two_way", teacher, seed, 10000, 2000, reactivate=gates == "on"
    )
    R.setup_between_neuron_feedback(
        net, "res_bp", seed, hidden, depth, 8, gates == "on"
    )
    gen = torch.Generator().manual_seed(4242 + seed)
    probe = torch.randperm(xt.shape[0], generator=gen)[:1024]
    xp, yp = xt[probe], yt[probe]
    params = net.params()
    names = [n for n, p in net.named_parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    n, batch, epochs = xt.shape[0], 128, 20
    total = epochs * math.ceil(n / batch)
    rows, step = [], 0

    def measure(epoch):
        bp, _ = R.bp_grads(net, xp, yp)
        b = flat(bp)
        for name, (mode, est) in RULES.items():
            g, _ = R.ep_grads(net, xp, yp, soma_mode=mode, beta=1e-3, estimator=est)
            g = [gi if gi is not None else torch.zeros_like(p) for gi, p in zip(g, params)]
            a = flat(g)
            per_pop = {}
            for i in range(hidden + 1):
                idx = [k for k, nm in enumerate(names) if nm.startswith(f"mods.{i}.")]
                ai, bi = flat([g[k] for k in idx]), flat([bp[k] for k in idx])
                per_pop[f"cos_pop{i}"] = float(ai @ bi / (ai.norm() * bi.norm()))
                per_pop[f"ratio_pop{i}"] = float(ai.norm() / bi.norm())
            rows.append(
                dict(
                    teacher=teacher, depth=depth, hidden=hidden, gates=gates, seed=seed,
                    lr=lr, epoch=epoch, rule=name,
                    cosine=float(a @ b / (a.norm() * b.norm())),
                    norm_ratio=float(a.norm() / b.norm()),
                    **per_pop,
                )
            )

    measure(0)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            g, _ = R.bp_grads(net, xt[idx], yt[idx])
            for group in opt.param_groups:
                group["lr"] = lr * R.lr_factor("cosine", step, total)
            step += 1
            for p, gi in zip(params, g):
                p.grad = gi
            opt.step()
        if ep in CHECKPOINTS:
            measure(ep)
    return rows


def main():
    recs = [
        json.loads(l)
        for f in glob.glob(RUNS + "/results_stage2_task*.jsonl")
        for l in open(f)
    ]
    lr = {}
    for r in recs:
        if r["cond"] == "res_bp" and r["opt"] == "adam":
            lr[(r["teacher"], r["depth"], r["hidden"], r["gates"])] = r["lr"]
    jobs = [
        (t, d, h, g, s, lr[(t, d, h, g)])
        for t in ("one_way", "two_way")
        for d in (2, 4)
        for h in (0, 1, 2, 3)
        for g in ("on", "off")
        for s in (0, 1)
    ]
    with open(OUT, "w") as f, ProcessPoolExecutor(WORKERS) as ex:
        for k, rows in enumerate(ex.map(one, jobs)):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{k + 1}/{len(jobs)} done", flush=True)


if __name__ == "__main__":
    main()
