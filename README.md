# EP-dendrinet: write-ups on resistive (two-way) dendrites and equilibrium propagation

Code lives in https://github.com/BeatriceMB/dendrinet-exp (library and study branches);
this repository holds the documents only.

- Top level: the results section for the group report (section_resistive.tex; compile
  preview.tex with pdflatex). It opens with an overview: the chain of questions, where each
  stands, and the experiment grid (Table 1) to fill in as results arrive. Section 1.11 covers the dendritic gates: where the
  nonlinearity can sit, and what each placement means for EP.
- technical_notes/: the full technical record, resistive_dendrites.tex (pdflatex): how two-way
  coupling was built into the library, how to use it, what changed in the code and how it was
  checked, every experiment in full detail, and where each config, commit and run folder is.
  The report section is the short version of its results. Its figures are copies of the
  top-level ones, so the folder compiles on its own.

## Report section: files and provenance

- section_resistive.tex: the results section; \input{section_resistive.tex}
  (needs amsmath, array, booktabs, graphicx). preview.tex / preview.pdf: compiled on its own.
- Main run: cluster sweep ~/runs/resistive_ablation_01 (9,424 runs, commit 3ba1133,
  torch 2.9.1). Figures fig_ratios.pdf, fig_curves.pdf, fig_ladder.pdf; tables tab_main.tex,
  tab_ladder.tex, tab_cells.tex.
- Appendix: earlier sweeps, older protocol. tab_main_local.tex (local run),
  tab_main_cluster1.tex (~/runs/resistive_sweep_01).
- Appendix B (coupling sweep): ~/runs/resistive_coupling_01 (5,952 runs, commit 23f7f6b,
  torch 2.9.1); table tab_coupling.tex.
- data/: full analysis output of all four runs, selected learning rates and manifests of
  the main run. Raw results stay on the cluster, in the run folders above.
- Regenerate: studies/dendritic_depth/resistive_analyze.py and resistive_report.py on
  branch study/resistive-ep (commit c08b386).

- EP across the whole network (Section 1.6): ~/runs/resistive_bp_vs_ep_01 (3,456 runs, commit
  5af5ab6); data/analysis_ep_network.txt.
- Gates inside the energy (Section 1.7): ~/runs/resistive_genergy_01 (1,152 runs, commit
  e74a213), analysed together with the previous sweep; data/analysis_gates_in_energy.txt.
- CIFAR-10 (Sections 1.8 and 1.10): ~/runs/cifar_primary_01 (one-way, two-way, matched start,
  soma gate only: 20 seeds each; membrane channels: 3; soma gate only with EP: 20; branch study/resistive-cifar); data/cifar10_runs.csv (one row per run) and
  data/cifar10_collect.txt (summary and paired differences), refreshed 8 Dec. (20 EP seeds).
- EP on CIFAR-10, first runs and multistability (Section 1.9): ~/runs/cifar_timing_02 (2 runs,
  10 epochs, commit c88583c); data/cifar10_ep_first_runs.txt (losses, timing, diagnostics).
- Membrane channels, soma-gate control, EP on the passive model (Section 1.10): same run folder;
  library commits ec43220 (membrane channels) and 6509b3c (conductance 0 = soma gate only).
  Figure fig_cifar_accuracy.pdf from studies/resistive_cifar/plot_accuracy.py (commit c5d3689):
  python studies/resistive_cifar/plot_accuracy.py ~/runs/cifar_primary_01/runs.csv --output fig_cifar_accuracy.pdf
