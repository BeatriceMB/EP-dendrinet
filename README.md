# EP-dendrinet: write-ups on resistive (two-way) dendrites and equilibrium propagation

Code lives in https://github.com/BeatriceMB/dendrinet-exp (library and study branches);
this repository holds the documents only.

- Top level: the results section for the group report (section_resistive.tex; compile
  preview.tex with pdflatex) and the group research note
  dendritic_gates_biophysical_plausibility_and_energy_derived_nonlinearities_in_equilibrium_propagation.tex
  (needs XeLaTeX or LuaLaTeX, since it uses fontspec).
- technical_notes/: the full technical record, resistive_dendrites.tex (pdflatex): how two-way
  coupling was built into the library, how to use it, what changed in the code and how it was
  checked, every experiment in full detail, and where each config, commit and run folder is.
  The report section is the short version of its results. Its figures are copies of the
  top-level ones, so the folder compiles on its own.

## Report section: files and provenance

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
- CIFAR-10 (Sections 1.8 and 1.10): ~/runs/cifar_primary_01 (one-way, two-way, matched start,
  soma gate only: 20 seeds each; membrane channels: 3; soma gate only with EP: 10 of
  20 so far; branch study/resistive-cifar); data/cifar10_runs.csv (one row per run) and
  data/cifar10_collect.txt (summary and paired differences), refreshed 8 Dec.
- EP on CIFAR-10, first runs and multistability (Section 1.9): ~/runs/cifar_timing_02 (2 runs,
  10 epochs, commit f9ad31b); data/cifar10_ep_first_runs.txt (losses, timing, diagnostics).
- Membrane channels, soma-gate control, EP on the passive model (Section 1.10): same run folder;
  library commits 557c008 (membrane channels) and d8035c2 (conductance 0 = soma gate only).
  Figure fig_cifar_accuracy.pdf from studies/resistive_cifar/plot_accuracy.py (commit d5b0a65):
  python studies/resistive_cifar/plot_accuracy.py ~/runs/cifar_primary_01/runs.csv --output fig_cifar_accuracy.pdf
