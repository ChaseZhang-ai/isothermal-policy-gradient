# Isothermal Policy Gradients

**Zixin Jia** (Peking University), **Huixuan Liang** (Tongji University), and **Chengzhu Zhang** (Independent Researcher)

[**Read the paper**](paper/isothermal-policy-gradient-v01.pdf) · [CPU reproduction](#cpu-reproduction) · [Results](#results) · [Figures](#figures) · [Training](docs/experiments.md) · [Evidence guide](docs/evidence.md) · [Citation](#citation)

**Can a model learn a new task without losing its earlier skills?** Layerwise Isothermal Policy Gradients (L-IPG) remove the part of each layer’s policy gradient that points along its entropy gradient. In the main task order, final mean Pass@1 rose by **5.24 to 9.77 percentage points** over GRPO across three models.

<picture>
  <source media="(max-width: 740px)" srcset="docs/highlights/overview-mobile.svg">
  <img width="100%" src="docs/highlights/overview.svg" alt="L-IPG gains over GRPO in percentage points. Qwen2.5-1.5B +9.44, Qwen2.5-3B +9.77, Llama-3.2-3B +5.24.">
</picture>

[Paired bootstrap results](reference/formal_results.json) · Each interval covers evaluation prompts for a single training seed. The sequence was Countdown-3 → GSM8K → ARC-Challenge.

## Results

The model sees three tasks in sequence. The score is the mean final Pass@1 across those tasks. Each prompt has eight sampled answers. The final column uses a paired, task-stratified bootstrap over prompts.

| Model | GRPO | GRPO + KL | L-IPG | L-IPG minus GRPO, pp [95% CI] |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B | 49.84% | 53.19% | **59.28%** | +9.44 [7.19, 11.75] |
| Qwen2.5-3B | 45.18% | 46.48% | **54.95%** | +9.77 [7.03, 12.50] |
| Llama-3.2-3B | 55.99% | 55.05% | **61.23%** | +5.24 [3.29, 7.26] |

Each configuration has **one training seed**. The intervals measure uncertainty across evaluation prompts. They do not estimate variation across training seeds. On the reverse sequence, GRPO reached 62.73% and L-IPG 58.24%. At the higher Llama learning rate, L-IPG fell to 35.25%. Both cases are included in the [archived statistics](reference/formal_results.json).

[![On Qwen2.5-1.5B, L-IPG leads by 9.44 points in the main order and trails by 4.49 points in reverse.](docs/highlights/comparison.svg)](paper/figures/fig4_ablations_reverse.pdf)

In reverse order, L-IPG preserved earlier skills better than GRPO (backward transfer of +3.03 versus −3.47 points), yet its final mean Pass@1 was 4.49 points lower. The trajectories below show how the earlier tasks change during training.

[![Countdown retention, MBPP entropy, and the accuracy versus retention tradeoff on Qwen2.5-1.5B.](docs/fig2_continual_trajectories.png)](paper/figures/fig2_continual_trajectories.pdf)

*Figure 2.* Each line follows a model through Countdown-3, GSM8K and ARC-Challenge. The middle panel tracks entropy on MBPP, which was held out of training.

## How it works

At fixed sampled prefixes, compute an entropy gradient and a policy-loss gradient. Within each layer, subtract the component of the latter along the former. The training loop then clips the gradient and applies AdamW. This constrains the raw gradient at the sampled prefixes. The optimizer's actual parameter displacement can still change entropy.

[Projection implementation](experiments/projection.py) · [Training loop](experiments/exp2_continual_rl.py) · [Probe](experiments/exp1_mechanistic_law.py) · [Configurations](experiments/runs.json)

## CPU reproduction

Use Linux and Python 3.14. The default path needs neither a GPU nor a model download. After the dependencies are installed it runs offline.

```bash
git clone --branch paper-v01.2 --depth 1 https://github.com/ChaseZhang-ai/isothermal-policy-gradient.git
cd isothermal-policy-gradient
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.lock
python reproduce.py
```

A successful run ends with **CPU replay passed**. It verifies file hashes, evaluates four gradient probes and 20 continual-learning runs, recomputes 14 paired bootstrap intervals, and compares **379 numeric entries** against the manuscript. Find the five CSV tables in `build/tables/` and four vector plots in `build/figures/`. The archived inputs remain unchanged.

| Goal | Command |
|---|---|
| Check the inputs with standard Python alone | `python reproduce.py --check` |
| Run regression and error-detection tests | `python -m unittest discover -s tests -v` |
| Compare regenerated plots with the originals using Poppler | `python analysis/check_plots.py` |
| Compile the paper using the supplied figures and TeX Live | `python analysis/build_paper.py` |
| Print the main L-IPG training command | `python experiments/run.py exp2_q15b_lipg` |

For the training loop, a small offline PyTorch test, model IDs, and the complete sweep, see [GPU experiments](docs/experiments.md). The [evidence guide](docs/evidence.md) maps each table and figure to its inputs and explains exactly which quantities are recomputed.

The [24 result files](data/) contain four gradient probes and 20 continual runs. The [update counts](data/update_counts.csv) distinguish 3,000 sampled batches from 2,750 optimizer updates. Batches with zero advantages were skipped. The CPU run checks these totals and rebuilds the statistics from archived measurements. It does not retrain the models.

## Figures

Click a preview for the vector original. Figure 2 is shown above.

[![Figure 1. Alignment by normalized depth and cross-domain cosine matrix.](docs/fig1_depth_cone.png)](paper/figures/fig1_depth_cone.pdf)

*Figure 1.* The layerwise analysis includes Qwen2.5-7B. The 7B model was used for the probe only.

[![Figure 3. Final mean Pass@1 and Pass@8 for the three trained models.](docs/fig3_multimodel_bars.png)](paper/figures/fig3_multimodel_bars.pdf)

*Figure 3.* The multi-sample metric shows a different ranking for some baselines.

[![Figure 4. The eight ablations and reversed task order.](docs/fig4_ablations_reverse.png)](paper/figures/fig4_ablations_reverse.pdf)

*Figure 4.* Removing parts of the projection or reversing the curriculum changes the result.

## Citation

**Corresponding author** · Chengzhu Zhang ([chase.z.zhang@gmail.com](mailto:chase.z.zhang@gmail.com))

Chengzhu Zhang is a graduate of Central University of Finance and Economics.

**Zixin Jia, Huixuan Liang, and Chengzhu Zhang.** *Isothermal Policy Gradients: Eliminating Cross-Task Mode-Sharpening Collapse in Continual LLM Self-Improvement*. 2026. Reproduction package `paper-v01.2`.

[GitHub citation metadata](CITATION.cff) · [BibTeX](CITATION.bib) · [LaTeX](paper/isothermal-policy-gradient-v01.tex) · [Checksums](SHA256SUMS)

The [reuse notice](NOTICE.md) describes the scope of this release and third-party resources.

[Reproduction package](https://github.com/ChaseZhang-ai/isothermal-policy-gradient/releases/tag/paper-v01.2) · [CPU checks](https://github.com/ChaseZhang-ai/isothermal-policy-gradient/actions/workflows/reproduce.yml)
