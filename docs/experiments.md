# Running the L-IPG experiments

[Home](../README.md) · [Data and statistics](evidence.md) · [All 24 configurations](../experiments/runs.json)

## Environments

The CPU replay in the [README](../README.md) is independent of these environments. The original training runs used BF16 on NVIDIA GB300 GPUs with 284 GB of memory per GPU, PyTorch 2.9.1 and Transformers 5.3.0. Each process uses one visible GPU. Memory use on smaller devices has not been measured.

### Small offline test

Use a separate Python 3.12 environment. This test exercises the command parsers and a real forward and backward pass through a randomly initialized two-layer Qwen2 model. Fixed continuations and synthetic rewards exercise the training branches. No model weights or datasets are downloaded and no generated Python is executed.

```bash
python3.12 -m venv .venv-smoke
source .venv-smoke/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/requirements.txt
python experiments/smoke.py
deactivate
```

### GPU environment

Use a disposable, isolated Linux VM without secrets or personal files for code-generation benchmarks. The commands below assume a compatible CUDA 13.0 wheel and driver. If the platform requires a container, provision matching PyTorch and CUDA there before installing the other dependencies.

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r experiments/requirements.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
python experiments/mbpp_runner.py
```

**MBPP grading.** Treat generated programs as untrusted. The [grader](../experiments/mbpp_runner.py) needs Linux user namespaces, Bubblewrap (`bwrap`), `prlimit` from util-linux, and `/usr/bin/python3`. It checks a passing and failing program before the model loads, clears the environment, uses read-only runtime mounts and a separate network namespace, restricts resources and sets a 1.5-second timeout. The original evaluations used subprocesses with a timeout. Isolation, interpreter versions and startup overhead can change borderline scores. The CPU artifact replay does not invoke this grader.

### Model and benchmark access

The loaders read [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (`main`), [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc) (`ARC-Challenge`) and [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) (`sanitized`). The scripts generate Countdown. Obtain assets under their upstream terms. The original snapshot hashes were not retained. Record the resolved revisions, GPU, driver and package versions for new runs. The launcher sets the default Hugging Face cache to `build/hf` unless `HF_HOME` is set.

[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) · [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) · [Llama-3.2-3B-Instruct, unsloth distribution](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct)

## Commands

Run from the repository root. A tag alone prints the command. Only `--execute` starts a job.

```bash
python experiments/run.py --list
python experiments/run.py exp2_q15b_lipg
CUDA_VISIBLE_DEVICES=0 python experiments/run.py exp1_qwen25_1.5b --execute
CUDA_VISIBLE_DEVICES=0 python experiments/run.py exp2_q15b_lipg --execute
CUDA_VISIBLE_DEVICES=0 python experiments/run.py exp2_q15b_grpo --execute
```

The last two commands give a matched comparison. To run the full sweep serially, start with an empty `build/fresh/` or launch only the remaining named configurations. The launcher stops before overwriting a result.

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/run.py all --execute
# Switch back to the CPU environment after all 24 JSON files exist.
deactivate
source .venv/bin/activate
python reproduce.py --fresh
```

Fresh metrics and plots go to `build/reanalysis/`. Compare `formal_results.json` there with the [original](../reference/formal_results.json). The 20 archived training runs report about 13.9 aggregate process-hours, excluding the four mechanism probes. Runtime on another machine may differ.

## Protocol

| Stage | Data and sampling | Model and settings |
|---|---|---|
| [Mechanism probe](../experiments/exp1_mechanistic_law.py) | First 48 test prompts each from GSM8K, ARC and MBPP plus 48 generated Countdown prompts. Sample up to 128 tokens, temperature 1, top-p 1. | All four models, seed 42. Measure entropy gradients, random-advantage controls, layer alignments and the derivative check. |
| [Continual training](../experiments/exp2_continual_rl.py) | Countdown-3 → GSM8K → ARC or its reverse. Prepare 480 items per training task. The loop takes sequential batches of eight for 50 steps, using 400 prompts per task. | Qwen2.5-1.5B at 1e−5. Qwen2.5-3B and Llama-3.2-3B at 3e−6. Llama stress test at 1e−5. Seed 42. |
| Rollouts | Eight samples per prompt, temperature 0.9, top-p 0.95, up to 256 tokens. This gives 9,600 sampled continuations per run. | AdamW, weight decay 0.01, clip norm 1.0. Each task retains the optimizer state. A batch with zero advantage is skipped. |
| Evaluation | First 128 test items per dataset, eight samples per prompt. Countdown train and evaluation seeds are 101 and 202. Temperature 0.8, top-p 0.95, 256-token limit. | Evaluate at base and after each task. MBPP is never trained on. Its prompt includes the first test. Entropy and KL use the first rollout per prompt. |

The [projection](../experiments/projection.py) uses loss and entropy gradients from the same sampled prefixes. The mask drops pad and EOS tokens. The probe averages per-rollout entropy gradients. Training divides by the total number of valid generated tokens in the batch. Generation passes the tokenizer's attention mask. Rescoring uses padded input IDs without a separate attention mask. Full L-IPG projects both signs, G-IPG pools layers, L-IPG-Late uses the late half plus output groups, and L-IPG-1S projects only positive dot products under the loss-gradient convention. Each projected group must have both squared gradient norms above 1e-12. KL controls use a task-boundary reference and coefficient 0.04. The entropy baseline uses 0.01.

All runs retained the base policy for KL evaluation. The L-IPG training loss needs no reference policy. The [per-stage counts](../data/update_counts.csv) record the actual 101 to 150 optimizer updates per continual run under the same budget of 9,600 sampled training responses. For the three main forward comparisons the measured end-to-end time changes relative to GRPO were +38.7%, +4.3% and +28.8%, respectively, in the model order used in Table 2. These timings include evaluation.

The public Countdown verifier preserves the original at-most-once rule and parses bounded arithmetic without running expression strings. Out-of-range expressions can be rejected. Timing and step traces are unnecessary for the CPU replay.
