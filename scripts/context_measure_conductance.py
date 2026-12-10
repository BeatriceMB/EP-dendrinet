"""Own conductance a and drive c of the contextual EMNIST dendrites, and the membrane-channel
slope m that keeps the knee sharp for a stronger channel g_c.

Run from a dendrinet-exp worktree at study/resistive-context (PYTHONPATH=src):

    python context_measure_conductance.py \
        --config ~/runs/context_stage1_01/calibration/context_shunting_membrane_s62000/effective_config.yaml \
        --seed 62000 --output measure.json [--gc_over_a 3 10] [--target 10]

Builds stage 1's calibrated membrane model (seed 62000, from its effective config and
initial checkpoint) and draws the same calibration batches as calibrate.py (seed + 7300 for
indices, + 7301 for corruption). For every dendritic level of every membrane tree it records
a = L + E + I and c = E (links ignored, as in calibrate_membrane_channels): percentiles over
samples and compartments, and each compartment's median. For g_c = k * median(a), k in
--gc_over_a, it then finds the slope m at which the median over compartments of m * theta is
--target, theta being what the library's calibration (_threshold_at_drive) would set at each
compartment's median a and c. Layer-1 inputs are those of the stage-1 model (layer-0 channels
at g_c = 30), so its values are a guide for the stronger channel, not exact.
"""

import argparse
import json
from pathlib import Path

import torch

from dendritic_modeling.config import load_config
from dendritic_modeling.networks.architectures.excitation_inhibition.dendritic.axial_coupling_init import (
    _capture_tree_inputs,
)
from dendritic_modeling.networks.architectures.excitation_inhibition.dendritic.gated_energy import (
    _threshold_at_drive,
    membrane_trees,
    tree_levels,
)
from dendritic_modeling.scripts.script_utils.setup_utils import setup_environment


def pct(t, q):
    return float(torch.quantile(t.flatten().double()[: 2**24], q))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=62000)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gc_over_a", type=float, nargs="+", default=[3.0, 10.0])
    p.add_argument("--target", type=float, default=10.0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    config = load_config(args.config)
    config.experiment.seed = args.seed
    config.outputs.results_dir = str(args.output.parent / "measure_setup")
    config.outputs.run_name = "measure"
    _, training, valid, test, model, _ = setup_environment(
        config.model, config.training, config.data, config.outputs, config.experiment
    )
    del valid, test
    model.to(device).eval()
    stream = training.stream.to(device)
    index_rng = torch.Generator(device=device).manual_seed(args.seed + 7300)
    noise_rng = torch.Generator(device=device).manual_seed(args.seed + 7301)
    common = config.training.main.common
    batches = [
        stream.sample(
            common.reactivation_initialization_batch_size,
            index_generator=index_rng,
            noise_generator=noise_rng,
        )[0]
        for _ in range(common.reactivation_initialization_num_batches)
    ]

    report, a_med, c_med = {"levels": []}, [], []
    for name, tree in membrane_trees(model, calibrated_only=False):
        inputs = _capture_tree_inputs(model, tree, batches)
        per_batch = [tree_levels(tree.branch_layers, x, inh) for x, inh in inputs]
        for index in range(len(tree.branch_layers) - 1):
            a = torch.cat([lv[index].a for lv in per_batch])
            c = torch.cat([lv[index].c for lv in per_batch])
            am, cm = a.median(0).values, c.median(0).values
            a_med.append(am)
            c_med.append(cm)
            report["levels"].append(
                {
                    "tree": name,
                    "level": index,
                    "compartments": int(am.numel()),
                    "a_p5": pct(a, 0.05),
                    "a_p50": pct(a, 0.5),
                    "a_p95": pct(a, 0.95),
                    "a_min": float(a.min()),
                    "c_over_a_p50": pct(c / a, 0.5),
                }
            )
    a_med, c_med = torch.cat(a_med).double(), torch.cat(c_med).double()
    a_typ = float(a_med.median())
    report["a_median"] = a_typ

    def mtheta(g, m):
        theta = _threshold_at_drive(
            a_med, c_med, torch.full_like(a_med, g), torch.full_like(a_med, m)
        )
        return m * theta, theta

    report["sweep"] = []
    for k in args.gc_over_a:
        g = float(round(k * a_typ))
        lo, hi = 0.0, 5.0  # log10 m
        for _ in range(60):
            mid = (lo + hi) / 2
            if float(mtheta(g, 10**mid)[0].median()) < args.target:
                lo = mid
            else:
                hi = mid
        m = float(round(10 ** ((lo + hi) / 2)))
        mt, theta = mtheta(g, m)
        report["sweep"].append(
            {
                "gc_over_a": k,
                "g_c": g,
                "m": m,
                "theta_median": float(theta.median()),
                "mtheta_median": float(mt.median()),
                "mtheta_p5": float(torch.quantile(mt, 0.05)),
                "share_mtheta_below_3": float((mt < 3).double().mean()),
            }
        )
    mt30, th30 = mtheta(30.0, 10.0)
    report["stage1_check"] = {
        "g_c": 30.0,
        "m": 10.0,
        "theta_median": float(th30.median()),
        "mtheta_median": float(mt30.median()),
    }
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    for row in report["levels"]:
        print(
            f"{row['tree']:45s} level {row['level']}: a p5/p50/p95 "
            f"{row['a_p5']:.1f}/{row['a_p50']:.1f}/{row['a_p95']:.1f} (min {row['a_min']:.2f}), "
            f"median c/a {row['c_over_a_p50']:.3f}"
        )
    print(f"median a over compartments: {a_typ:.2f}")
    print(f"check against stage 1 (g_c=30, m=10): {report['stage1_check']}")
    for s in report["sweep"]:
        print(s)


if __name__ == "__main__":
    main()
