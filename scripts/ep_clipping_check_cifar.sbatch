#!/bin/bash
# Gradient clipping check (scripts/ep_clipping_check.py) on the CIFAR-10 runs of
# ~/runs/cifar_primary_01: two-way and soma-gate-only models, each trained by
# backpropagation and by EP, seeds 0-9. One array task per condition, each on the
# worktree its runs were trained with (a3325453 has no EP: task 0 records
# backpropagation only; task 4 reruns those checkpoints on the two-way EP worktree
# for EP's update). Writes ~/runs/cifar_primary_01/clipping_check/<output>.csv.
#SBATCH --job-name=cifar-clip
#SBATCH --account=kempner_ai_fellows
#SBATCH --partition=kempner
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-4

conds=(two_way two_way_ep two_way_somagate two_way_somagate_ep two_way)
trees=(dendrinet-cifar dendrinet-cifar-twoway-ep dendrinet-cifar-somagate dendrinet-cifar-somagate-ep dendrinet-cifar-twoway-ep)
outs=(two_way two_way_ep two_way_somagate two_way_somagate_ep two_way_on_ep_code)
c=${conds[$SLURM_ARRAY_TASK_ID]}
w=${trees[$SLURM_ARRAY_TASK_ID]}
o=${outs[$SLURM_ARRAY_TASK_ID]}
runs=$(for s in $(seq 0 9); do ls -d "$HOME"/runs/cifar_primary_01/cifar_primary_shunting_${c}_s${s}_2026* | tail -1; done)
out="$HOME/runs/cifar_primary_01/clipping_check"
mkdir -p "$out"
echo "node $(hostname), GPU $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,compute_mode,memory.used --format=csv,noheader
echo "condition $c, worktree $w ($(git -C "$HOME/code/$w" rev-parse --short HEAD))"
PYTHONPATH="$HOME/code/$w/src" python "$HOME/jobs/ep_clipping_check.py" \
    "$out/$o.csv" $runs --batches 8 --device cuda
