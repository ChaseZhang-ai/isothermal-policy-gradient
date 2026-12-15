# Evidence guide for the Isothermal Policy Gradients experiments

[Home](../README.md) · [Paper](../paper/isothermal-policy-gradient-v01.pdf) · [GPU experiments](experiments.md)

## From measurements to figures

| Manuscript | Input | Output under `build/` |
|---|---|---|
| Table 1 and Figure 1 | Four `data/exp1_*.json` files with pairwise domain cosines, layer measurements and derivative residuals | `tables/table1_alignment.csv`, `figures/fig1_depth_cone.pdf` |
| Table 2 and Figures 2–3 | [Three-task evaluations](../data/) at base and after each task | `tables/table2_main.csv` and the trajectory and model comparison plots |
| Table 3 and Figure 4a | Eight Qwen2.5-1.5B forward configurations | `tables/table3_ablations.csv` |
| Table 4 and Figure 4b | Two reverse runs and four high-rate Llama runs | `tables/table4_stress.csv` and the ablation plot |
| Table 5 | Per-prompt counts for paired methods | `tables/table5_bootstrap.csv` and `formal_results.json` |
| Appendix B | [Batch counts by run and task](../data/update_counts.csv) | [Consistency checks](../analysis/updates.py) and the console summary |

The [analysis](../analysis/analyze.py) reconstructs the [reference file](../reference/formal_results.json). The [table exporter](../analysis/tables.py) independently checks all 40,960 counts (20 runs × 4 evaluation stages × 4 datasets × 128 prompts). The [paper comparison](../analysis/printed.py) checks 379 numeric entries at printed precision. All four plots matched their archived renderings in the tested environment.

## Metric definitions

- Each `per_prompt_correct` entry is an integer from zero to eight. Pass@1 is the mean fraction correct. Pass@8 is the fraction of prompts with at least one correct response.
- ACC is the unweighted mean across the three trained tasks at the last checkpoint. MBPP is excluded. BWT averages final accuracy minus accuracy immediately after learning each of the first two tasks.
- The evaluator saved task rates to five decimals. The release keeps the original aggregation and two-decimal percentage fields. Additional display rounding uses half-up. Base per-task cells use the saved task rates directly.
- For each of 14 comparisons, resample paired prompt differences within each task 10,000 times. Use NumPy's default generator initialized once with seed 20261212 and keep the original comparison order. Report the 2.5th and 97.5th percentiles. BWT comparisons use paired changes. The unit of uncertainty is the prompt.
- Each global alignment is the mean over the six unordered domain pairs. Early and late halves average transformer layers separately. The final normalization group is separate.

## Checks and rebuilding

The reproduction entry point checks [SHA-256 hashes](../SHA256SUMS) for every file under `paper/`, `data/` and `reference/`. A checksum establishes file integrity. Numerical tests check agreement with the archive. Neither establishes the provenance of a training run independently of the supplied measurements.

The tested CPU environment used Python 3.14.4 on Linux, NumPy 2.5.3 and Matplotlib 3.11.2. [requirements.lock](../requirements.lock) pins the analysis environment. [requirements.txt](../requirements.txt) lists direct dependencies. A Python 3.12.14 CPU environment with PyTorch 2.9.1, Transformers 5.3.0 and Datasets 4.8.4 was used for the small training test.

Run these commands after `python reproduce.py`.

```bash
python analysis/check_plots.py
python analysis/build_paper.py
python analysis/build_paper.py --regenerated
```

The optional plot check uses Poppler's `pdftoppm` at a 1,100-pixel long edge. Font and renderer differences may affect pixels. The build scripts require pdfLaTeX, BibTeX, Latin Modern, natbib and standard LaTeX packages. TeX Live 2026 was used for verification. The original and regenerated builds go to `build/paper/` and `build/paper-replay/`. Both use the supplied manuscript text, including its typeset tables. The table checks compare separately computed CSV values against that text.

## Interpretation

Only one training seed was used per condition. The CPU path checks recorded cosines, entropy and KL summaries, evaluation counts and their aggregation. It cannot reconstruct full gradients, model weights or generated answers from these summaries. Recomputing them requires the [experiment code](experiments.md). Training diagnostics, host information and step logs are omitted from this release.

The [paper](../paper/isothermal-policy-gradient-v01.pdf) and the reference measurements use the same 24 experiments. The public evaluator adds bounded arithmetic parsing and isolated execution of MBPP answers. These changes can affect exact agreement on new rollouts.

## What changed in paper-v01.1

This release supplies the named byline, affiliations and correspondence address, corrects citations, and distinguishes empirical layer averages from a monotonic trend. It clarifies token weighting, the use of a frozen base model during evaluation, and the scope of the first-order projection result. The numerical table cells and all 24 JSON inputs are unchanged from the [earlier release](https://github.com/ChaseZhang-ai/isothermal-policy-gradient/tree/paper-v01). The plots use the same measurements. Legends were moved off the data, the entropy axis includes the full spike, and bar labels use half-up rounding.

The new CSV is a summary of the original step records. For each run and task it counts the sampled batches and the batches marked as skipped, with the remainder reported as optimizer updates. Of 3,000 batches across 20 runs, 250 were skipped. The public files support checking the row arithmetic, task order and totals. The original step logs are excluded. A fresh sweep reconstructs its own counts from its logs in `build/reanalysis/update_counts.csv`.
