# EP-dendrinet: resistive (two-way) dendrites and equilibrium propagation in DendriNet

Documents only; the code is in https://github.com/BeatriceMB/dendrinet-exp (library and study
branches, listed in the technical notes).

- `resistive_dendrites_ep.tex` / `.pdf`: the document for the research group (pdflatex).
  1 Overview: the questions, where they stand, the experiment grid (Table 1) and what decides
  the next step. 2 The model: one-way and two-way coupling, EP on the resistive tree, where the
  dendritic nonlinearity can sit. 3 Synthetic teacher-student benchmark. 4 CIFAR-10.
  5 Permuted covariance classification (PCC, the lab's task that needs dendritic gates).
  6 Contextual EMNIST. 7 Limitations and next steps. 8 Computational cost. Appendices: earlier
  sweeps, coupling sweep, approximate EP. It includes the `tab_*.tex` tables and `fig_*.pdf` figures in this
  folder.
- `technical_notes/technical_notes.tex` / `.pdf`: code, usage and provenance: where everything
  is (branches, commits, configurations, run folders), how to turn the options on, what was
  changed in the library, and how it was checked.
- `data/`: analysis output of every sweep (below). Raw results stay on the cluster, in the run
  folders.

## Provenance of the results (section numbers of the main document)

- Synthetic benchmark (3): cluster sweep ~/runs/resistive_ablation_01 (9,424 runs,
  commit 3ba1133, torch 2.9.1), branch study/resistive-ep (commit c08b386);
  studies/dendritic_depth/resistive_analyze.py summarises a run folder.
- Two-way against one-way students by teacher kind (3, In short): variance explained and paired
  differences with seed-bootstrap intervals, 512 pairs per teacher kind;
  `python scripts/synthetic_twoway_vs_oneway.py ~/runs > data/synthetic_twoway_vs_oneway.csv`.
- Section 5.4 (Interpretability: diagnosing where failures/differences come from; approximate EP on
  PCC). Diagnosis: `scripts/approx_ep_couplings.py` on ~/runs/pcc_twoway_01 (pcc_two_way_matched
  on 580d6b4e, pcc_two_way_matched_ep on 17292764; seeds 0-9; initial state and best checkpoint;
  8 training batches of 256; float64) -> data/approx_ep_coupling_decomposition.csv (form x error,
  per run, state, group and level), approx_ep_coupling_by_regime.csv (pooled by gate regime and
  preferred class), approx_ep_coupling_loss.csv (one Adam-like step on the validation set). Figure
  fig_approx_ep_couplings.pdf and data/approx_ep_coupling_by_regime_seed.csv:
  `python scripts/fig_approx_ep_couplings.py <dir of *_samples.csv.gz>` (PGF backend, pdflatex).
  Training: dendrinet-exp branch study/approx-ep-couplings, commit 7cd4d10
  (studies/pcc/configs/coupling_rule, made by studies/pcc/make_coupling_rule_sweep.py), seeds 0-9
  (checkpointed references 0-2), ~/runs/pcc_coupling_rule_01 -> data/approx_ep_coupling_runs.csv
  (per run: accuracy, best epoch, DeepST contacts), approx_ep_coupling_training.csv (Table 7: means
  and paired seed-bootstrap differences, 10,000 resamples), approx_ep_coupling_trajectories.csv
  (contacts and mean |change in log coupling| every 100 epochs).
- Figure 2 (fig_teacher_student.pdf, Section 3.1): schematic of the teacher-student task, no data;
  `python scripts/fig_teacher_student.py`.
- Table 3 (3.2-3.4): paired ratios with 95% seed-bootstrap intervals from the stage-2 results of
  resistive_ablation_01, resistive_bp_vs_ep_01 and resistive_genergy_01.
  `python scripts/fig_ladder.py ~/runs/resistive_ablation_01 ~/runs/resistive_bp_vs_ep_01 ~/runs/resistive_genergy_01`
  writes data/fig_ladder_data.csv (error ratios; a figure of them, fig_ladder.pdf, is no longer
  in the report). data/table3_by_teacher.csv splits those ratios by teacher kind.
  Table 3 now reports two measures instead of error ratios:
  - Variance explained and the paired change of each step:
    `python scripts/table3_variance_explained.py ~/runs > data/table3_variance_explained.csv`.
  - Alignment (cosine of each rule's update with the backprop gradient, and norm ratio) at epochs
    0, 2, 10 and 20 of backprop training, 64 networks:
    `python scripts/table3_alignment.py <studies/dendritic_depth> <src> ~/runs/resistive_ablation_01 data/table3_alignment_raw.jsonl 2`,
    run with the dendrinet-genergy worktree of dendrinet-exp (commit 9da51fb), torch 2.9.1, CPU,
    about 5 minutes on 2 cores; data/table3_alignment_by_epoch.csv summarises it (1-3 hidden
    layers).
- EP across the whole network (3.3): ~/runs/resistive_bp_vs_ep_01 (3,456 runs, commit
  5af5ab6); data/analysis_ep_network.txt.
- Gates inside the energy (3.4): ~/runs/resistive_genergy_01 (1,152 runs, commit e74a213),
  analysed together with the previous sweep; data/analysis_gates_in_energy.txt.
- Tree shape and the learning rule (removed from the report; one sentence in Limitations):
  sweeps ~/runs/shape_sweep_01, shape_sweep_02_matched, shape_sweep_03_genergy_matched on
  branches study/tree-shape-rules and study/genergy-shapes; data/analysis_shape_*.txt,
  data/shape_*.txt, data/selected_lr_shape_*.json; studies/dendritic_depth/shape_analyze.py.
- CIFAR-10 (4.1, 4.4-4.6): ~/runs/cifar_primary_01 (one-way, two-way, matched start, soma gate
  only, soma gate only with EP, two-way with approximate EP: 20 seeds each; membrane
  channels: 3; branch study/resistive-cifar); data/cifar10_runs.csv (one row per run) and data/cifar10_collect.txt
  (summary and paired differences). Figure fig_cifar_accuracy.pdf:
  `python studies/resistive_cifar/plot_accuracy.py ~/runs/cifar_primary_01/runs.csv --output fig_cifar_accuracy.pdf`
  (commit 9b7ac14).
- Gates inside the energy on CIFAR-10 (4.2): ~/runs/cifar_timing_02 (2 runs, 10 epochs,
  commit c88583c); data/cifar10_ep_first_runs.txt (losses, timing, diagnostics).
- PCC (5): ~/runs/pcc_twoway_01 on branch study/pcc-two-way (studies/pcc/; README.md there
  has every result and command). 40 seeds per model: one-way, two-way, matched start, the
  coupling-strength control (commits 580d6b4, 1729276); soma gate only, with and without EP;
  approximate EP on the matched gated network (1729276). Membrane-channel sweep, 24 settings x
  3 seeds (700cb4f; studies/pcc/make_membrane_sweep.py, channels.py). Gates inside the energy,
  backpropagation, 5 seeds (a0ad70a; final); EP on it, 5 seeds (88f2b5c, running); smoothed
  gate, backpropagation, 5 seeds (88f2b5c, running). EP against backpropagation and which
  samples settle, on their checkpoints: scripts/pcc_ep_gradcheck.py -> data/pcc_genergy_*.csv
  (needs study/pcc-two-way on PYTHONPATH). The EP runs' own checkpoints, per batch:
  scripts/pcc_ep_runs_check.py -> data/pcc_genergy_ep_runs_batches.csv (the table was produced
  by the same code run as a notebook cell). Gradient clipping (Adam after clipping each entry at
  5): scripts/ep_clipping_check.py on 50 runs (matched start, soma gate only and gates inside the
  energy, each by backpropagation and by EP; seeds 0-9, 0-4 for gates inside the energy), rebuilt
  initial state and best checkpoint, 8 training batches of 256, each run on the commit it was
  trained with, torch 2.15 CPU -> data/pcc_clipping_check_raw.csv (per run, state, batch and
  parameter group; 4 significant digits) and data/pcc_clipping_check_summary.csv. No entry ever
  reaches 5 (largest 0.011). CIFAR-10 (~/runs/cifar_primary_01, seeds 0-9, 8 batches of 256, A100,
  each on its run's worktree; scripts/ep_clipping_check_cifar.sbatch, job 2422758 task 1, 2425020
  task 2, 2426229 tasks 0, 3, 4) -> data/cifar_clipping_check_<table>.csv for two_way (a3325453,
  backpropagation only: that commit has no EP), two_way_on_ep_code (the same checkpoints on f41620ac,
  with approximate EP), two_way_ep, two_way_somagate, two_way_somagate_ep: one entry clipped in all
  (a soma-gate parameter at 5.02, two_way_somagate seed 1, best checkpoint). Table 9 lists
  every PCC variation. Summaries:
  `python studies/pcc/collect.py ~/runs/pcc_twoway_01`. Reproduction on the paper's code:
  ~/runs/pcc_oneway_02, branch study/pcc-reproduction (on KempnerInstitute/DendriNet
  iss335_integrate_deepst_MR at 2fea4c4).
- PCC, Proposal B (5): runs pcc_two_way_regen_rho*_m*_s* in ~/runs/pcc_twoway_01 (configs
  studies/pcc/configs/regenerative/, branch study/pcc-two-way);
  `python scripts/pcc_regenerative_collect.py ~/runs > data/pcc_regenerative_runs.csv`.
- Contextual EMNIST (6): ~/runs/context_timing_01 (timing runs) and ~/runs/context_stage1_01
  (stages 1 and 2, 60 runs; backpropagation runs at commit 754826f, EP runs at 6011171);
  branch study/resistive-context. data/context_stage1_collect.txt is the output of
  `python studies/resistive_context/collect.py ~/runs/context_stage1_01` (at 6011171).
  scripts/context_measure_conductance.py measures the dendrites' own conductance and drive
  on the calibration batches and the membrane-channel slope for a stronger channel (run from
  a worktree of that branch with PYTHONPATH=src); its output for seed 62000 is
  data/context_measure_conductance.json (~/runs/context_membrane_strong_01/measure.json).
  The strong-channel runs are in ~/runs/context_membrane_strong_01 (commit 6011171);
  `python scripts/context_membrane_strong_collect.py ~/runs > data/context_membrane_strong.csv`
  lists them with stage 1's runs on the same seeds.
- Membrane-channel thresholds and knee sharpness m*theta (4.4, 5.4, 6, 7): calibrated
  thresholds read from the membrane runs of cifar_primary_01, pcc_twoway_01 and
  context_stage1_01, with a one-compartment check of the calibration;
  `python scripts/membrane_knee_sharpness.py ~/runs > data/membrane_knee_sharpness.txt`
  (numpy, scipy; seconds).
- Appendix A (the matched start): ~/runs/resistive_coupling_01 (5,952 runs, commit 23f7f6b,
  torch 2.9.1); data/analysis_appendix_coupling.txt.
