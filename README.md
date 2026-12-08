# Resistive DendriNet: results section (main run + appendix)

- section_resistive.tex: the results section; \input{section_resistive.tex}
  (needs amsmath, array, booktabs, graphicx). preview.tex / preview.pdf: compiled on its own.
- Main run: cluster sweep ~/runs/resistive_ablation_01 (9,424 runs, commit 7f472fe,
  torch 2.9.1). Figures fig_ratios.pdf, fig_curves.pdf, fig_ladder.pdf; tables tab_main.tex,
  tab_ladder.tex, tab_cells.tex.
- Appendix: earlier sweeps, older protocol. tab_main_local.tex (local run),
  tab_main_cluster1.tex (~/runs/resistive_sweep_01).
- Appendix B (coupling sweep): ~/runs/resistive_coupling_01 (5,952 runs, commit 6e3b186,
  torch 2.9.1); table tab_coupling.tex.
- data/: full analysis output of all four runs, selected learning rates and manifests of
  the main run. Raw results stay on the cluster, in the run folders above.
- Regenerate: studies/dendritic_depth/resistive_analyze.py and resistive_report.py on
  branch study/resistive-ep (commit df5ce8f).

- EP across the whole network (Section 1.6): ~/runs/resistive_bp_vs_ep_01 (3,456 runs, commit
  bd72998); data/analysis_ep_network.txt.
- Gates inside the energy (Section 1.7): ~/runs/resistive_genergy_01 (1,152 runs, commit
  9da51fb), analysed together with the previous sweep; data/analysis_gates_in_energy.txt.
- CIFAR-10 (Section 1.8): ~/runs/cifar_primary_01 (80 runs: one-way, two-way, matched start,
  no gates; branch study/resistive-cifar); data/cifar10_runs.csv (one row per run) and
  data/cifar10_collect.txt (summary and paired differences).
- EP on CIFAR-10, first runs and multistability (Section 1.9): ~/runs/cifar_timing_02 (2 runs,
  10 epochs, commit f9ad31b); data/cifar10_ep_first_runs.txt (losses, timing, diagnostics).
