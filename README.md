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

- Synthetic benchmark (3.1-3.2): cluster sweep ~/runs/resistive_ablation_01 (9,424 runs,
  commit 3ba1133, torch 2.9.1). Figures fig_curves.pdf (resistive_report.py) and fig_ratios.pdf
  (matched vs default start, from ~/runs/resistive_coupling_01) with its appendix counterpart
  fig_ratios_default.pdf (default start, with EP):
  `python scripts/fig_ratios.py ~/runs/resistive_ablation_01 ~/runs/resistive_coupling_01`
  (data/fig_ratios_data.csv, data/fig_ratios_default_data.csv); tables
  tab_main.tex, tab_ladder.tex, tab_cells.tex. Regenerate with
  studies/dendritic_depth/resistive_analyze.py and resistive_report.py on branch
  study/resistive-ep (commit c08b386).
- Figure 2 (fig_teacher_student.pdf, Section 3.1): schematic of the teacher-student task, no data;
  `python scripts/fig_teacher_student.py`.
- Figure 3 (fig_ladder.pdf; 3.2-3.4): paired ratios with 95% seed-bootstrap intervals from the
  stage-2 results of resistive_ablation_01, resistive_bp_vs_ep_01 and resistive_genergy_01.
  `python scripts/fig_ladder.py ~/runs/resistive_ablation_01 ~/runs/resistive_bp_vs_ep_01 ~/runs/resistive_genergy_01`
  writes fig_ladder.pdf and data/fig_ladder_data.csv (the plotted numbers).
- EP across the whole network (3.3): ~/runs/resistive_bp_vs_ep_01 (3,456 runs, commit
  5af5ab6); data/analysis_ep_network.txt.
- Gates inside the energy (3.4): ~/runs/resistive_genergy_01 (1,152 runs, commit e74a213),
  analysed together with the previous sweep; data/analysis_gates_in_energy.txt.
- Tree shape and the learning rule (3.5): three sweeps on branches study/tree-shape-rules and
  study/genergy-shapes (paper Fig. 2G/H shapes, 4x4 crossed teachers and students).
  - Default start: ~/runs/shape_sweep_01 (9,920 runs plus 1,984 matched-start two-way runs,
    commit 86c752d); data/analysis_shape_default_start.txt, data/analysis_shape_coupling.txt,
    data/selected_lr_shape_default_start.json.
  - Matched start: ~/runs/shape_sweep_02_matched (7,936 runs, commit 73c8ffd);
    data/analysis_shape_matched_start.txt, data/shape_best_student_matched_start.txt,
    data/shape_gradient_alignment.txt, data/selected_lr_shape_matched_start.json.
  - Gates inside the energy, matched start: ~/runs/shape_sweep_03_genergy_matched (3,968 runs,
    commit 1788930; tasks 13-15 rerun at 611544c, same code for the runs); analysed together
    with the matched-start runs of the previous sweep; data/analysis_shape_gates_in_energy.txt,
    data/selected_lr_shape_gates_in_energy.json.
  - Regenerate with studies/dendritic_depth/shape_analyze.py <run folder> [--reference ...].
    data/shape_attenuation.txt (effective coupling per level) and data/shape_runtime.txt (time
    per run) were computed from the code at 73c8ffd and the run records.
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
  backpropagation pilot, 5 seeds (a0ad70a; interim numbers read from best-validation
  checkpoints at about epoch 1,500); smoothed-gate runs (88f2b5c). Summaries:
  `python studies/pcc/collect.py ~/runs/pcc_twoway_01`. Reproduction on the paper's code:
  ~/runs/pcc_oneway_02, branch study/pcc-reproduction (on KempnerInstitute/DendriNet
  iss335_integrate_deepst_MR at 2fea4c4).
- Contextual EMNIST (6): ~/runs/context_timing_01 (timing runs) and ~/runs/context_stage1_01
  (stages 1 and 2); branch study/resistive-context.
- Appendix A (earlier sweeps): tab_main_local.tex (local run), tab_main_cluster1.tex
  (~/runs/resistive_sweep_01).
- Appendix B (coupling sweep): ~/runs/resistive_coupling_01 (5,952 runs, commit 23f7f6b,
  torch 2.9.1); table tab_coupling.tex.
