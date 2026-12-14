import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from arithmetic import arithmetic
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def make_countdown3_prompts(n, seed=42):
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        while True:
            nums = [rng.randint(2, 15) for _ in range(3)]
            a, b, c = nums
            op1, op2 = rng.choice(["+", "-", "*"]), rng.choice(["+", "-", "*"])
            expr = f"({a} {op1} {b}) {op2} {c}"
            target = arithmetic(expr)
            if 5 <= target <= 120:
                break
        items.append(
            {
                "prompt": f"Using each of the numbers {nums} at most once with +, -, *, /, write an arithmetic expression equal to {target}. Reason briefly and put ONLY the expression in \\boxed{{...}}.",
                "nums": nums,
                "target": int(target),
                "task": "countdown3",
            }
        )
    return items


def load_domains(n=48):
    domains = {}
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    domains["gsm8k"] = [
        {
            "prompt": f"Solve the following math problem step by step. Put the final numerical answer in \\boxed{{...}}.\n\n{ds_gsm[i]['question']}",
            "task": "gsm8k",
        }
        for i in range(n)
    ]
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    domains["mbpp"] = [
        {
            "prompt": f"Write a Python function to solve the following task. Provide concise reasoning and a ```python``` code block.\n\n{ds_mbpp[i]['prompt']}",
            "task": "mbpp",
        }
        for i in range(n)
    ]
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc = []
    for i in range(n):
        ex = ds_arc[i]
        ch = "\n".join(f"{l}. {t}" for l, t in zip(ex["choices"]["label"], ex["choices"]["text"]))
        arc.append(
            {
                "prompt": f"Answer the following science question. Reason briefly and put ONLY the choice letter in \\boxed{{...}}.\n\n{ex['question']}\n{ch}",
                "task": "arc",
            }
        )
    domains["arc"] = arc
    domains["countdown3"] = make_countdown3_prompts(n, seed=42)
    return domains


def layer_group(name):
    if "layers." in name:
        parts = name.split(".")
        idx = parts.index("layers")
        return f"layer_{int(parts[idx + 1]):02d}"
    if "embed" in name:
        return "embed"
    if "lm_head" in name:
        return "lm_head"
    if "norm" in name:
        return "final_norm"
    return "other"


def exact_cos(a_dict, b_dict, keys=None):
    if keys is None:
        keys = sorted(set(a_dict.keys()) & set(b_dict.keys()))
    dot = 0.0
    na = 0.0
    nb = 0.0
    for k in keys:
        va = a_dict[k].double()
        vb = b_dict[k].double()
        dot += torch.sum(va * vb).item()
        na += torch.sum(va * va).item()
        nb += torch.sum(vb * vb).item()
    return dot / (math.sqrt(na * nb) + 1e-18)


def compute_domain_stats(model, tokenizer, items, device, max_new_tokens=128):
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        for it in items
    ]
    tokenizer.padding_side = "left"
    all_seqs, p_lens = [], []
    model.eval()
    bs = 16
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tokenizer(
                texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(device)
            pl = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )
            for b in range(gen.shape[0]):
                all_seqs.append(gen[b])
                p_lens.append(pl)

    def collect_grouped_grads():
        groups = {}
        for name, p in model.named_parameters():
            if not p.requires_grad or p.grad is None:
                continue
            g_key = layer_group(name)
            v = p.grad.detach().float().view(-1).cpu()
            groups[g_key] = torch.cat([groups[g_key], v]) if g_key in groups else v
        return groups

    # Pass 1: Exact token-level entropy gradient e_tok + Theorem 1 radial verification
    model.zero_grad(set_to_none=True)
    tot_ent, tot_var, tot_toks = 0.0, 0.0, 0
    radial_rel_errs = []
    for seq, pl in zip(all_seqs, p_lens):
        inp, tgt = seq[:-1].unsqueeze(0), seq[1:].unsqueeze(0)
        out = model(input_ids=inp)
        logits = out.logits[:, pl - 1 :, :].float()
        gtgt = tgt[:, pl - 1 :]
        mask = (gtgt != tokenizer.pad_token_id) & (gtgt != tokenizer.eos_token_id)
        if mask.sum() == 0:
            continue
        lp = F.log_softmax(logits, dim=-1)
        p = lp.exp()
        ent = -(p * lp).sum(dim=-1)
        loss = (ent * mask).sum() / (mask.sum() * len(all_seqs))
        loss.backward()

        # Verify Theorem 1 numerically on a subset: dH/d(alpha)|_{alpha=1} = -Var_p(z)
        with torch.no_grad():
            mean_z = (p * logits).sum(dim=-1, keepdim=True)
            var_z = (p * (logits - mean_z).pow(2)).sum(dim=-1)
            tot_ent += (ent * mask).sum().item()
            tot_var += (var_z * mask).sum().item()
            tot_toks += mask.sum().item()
            if len(radial_rel_errs) < 8:
                eps = 1e-3
                lp_p = F.log_softmax(logits * (1.0 + eps), dim=-1)
                lp_m = F.log_softmax(logits * (1.0 - eps), dim=-1)
                h_p = -(lp_p.exp() * lp_p).sum(dim=-1)
                h_m = -(lp_m.exp() * lp_m).sum(dim=-1)
                fd = ((h_p - h_m) / (2 * eps) * mask).sum().item() / mask.sum().item()
                th = -(var_z * mask).sum().item() / mask.sum().item()
                radial_rel_errs.append(abs(fd - th) / (abs(th) + 1e-12))

    e_groups = collect_grouped_grads()

    # Pass 2: Random-sign centered policy gradient control (expected cross-domain cos = 0)
    model.zero_grad(set_to_none=True)
    rng = random.Random(12345)
    signs = [1.0 if i % 2 == 0 else -1.0 for i in range(len(all_seqs))]
    rng.shuffle(signs)
    for seq, pl, sgn in zip(all_seqs, p_lens, signs):
        inp, tgt = seq[:-1].unsqueeze(0), seq[1:].unsqueeze(0)
        out = model(input_ids=inp)
        logits = out.logits[:, pl - 1 :, :].float()
        gtgt = tgt[:, pl - 1 :]
        mask = (gtgt != tokenizer.pad_token_id) & (gtgt != tokenizer.eos_token_id)
        if mask.sum() == 0:
            continue
        lp = F.log_softmax(logits, dim=-1)
        tok_lp = lp.gather(-1, gtgt.unsqueeze(-1)).squeeze(-1)
        obj = sgn * (tok_lp * mask).sum() / (mask.sum() * len(all_seqs))
        obj.backward()
    grand_groups = collect_grouped_grads()

    return {
        "mean_entropy": tot_ent / max(tot_toks, 1),
        "mean_logit_var": tot_var / max(tot_toks, 1),
        "theorem1_max_rel_err": max(radial_rel_errs) if radial_rel_errs else 0.0,
        "total_tokens": tot_toks,
        "e_groups": e_groups,
        "grand_groups": grand_groups,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--n_prompts", type=int, default=48)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    random.seed(42)
    device = "cuda:0"
    print(f"=== Exp 1 Mechanistic Law: {args.model} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()

    domains = load_domains(args.n_prompts)
    doms = list(domains.keys())
    res = {}
    for d in doms:
        td = time.time()
        res[d] = compute_domain_stats(model, tokenizer, domains[d], device)
        print(
            f"[{args.model}] {d}: H={res[d]['mean_entropy']:.4f}, Var(z)={res[d]['mean_logit_var']:.4f}, "
            f"Thm1_err={res[d]['theorem1_max_rel_err']:.2e} ({time.time() - td:.1f}s)",
            flush=True,
        )

    pairs = [(a, b) for i, a in enumerate(doms) for j, b in enumerate(doms) if i < j]
    cos_e_global = {
        a: {b: exact_cos(res[a]["e_groups"], res[b]["e_groups"]) for b in doms} for a in doms
    }
    cos_grand_global = {
        a: {b: exact_cos(res[a]["grand_groups"], res[b]["grand_groups"]) for b in doms} for a in doms
    }

    all_keys = sorted(res[doms[0]]["e_groups"].keys())
    layer_cos_e = {}
    layer_cos_grand = {}
    layer_e_norm = {}
    for k in all_keys:
        layer_cos_e[k] = sum(
            exact_cos(res[a]["e_groups"], res[b]["e_groups"], [k]) for a, b in pairs
        ) / len(pairs)
        layer_cos_grand[k] = sum(
            exact_cos(res[a]["grand_groups"], res[b]["grand_groups"], [k]) for a, b in pairs
        ) / len(pairs)
        layer_e_norm[k] = sum(float(res[d]["e_groups"][k].double().norm().item()) for d in doms) / len(
            doms
        )

    mean_off_e = sum(cos_e_global[a][b] for a, b in pairs) / len(pairs)
    mean_off_grand = sum(cos_grand_global[a][b] for a, b in pairs) / len(pairs)

    # Also compute early-half vs late-half vs final_norm mean cross-domain cosine
    trans_layers = sorted([k for k in all_keys if k.startswith("layer_")])
    half = len(trans_layers) // 2
    early_cos = sum(layer_cos_e[k] for k in trans_layers[:half]) / max(half, 1)
    late_cos = sum(layer_cos_e[k] for k in trans_layers[half:]) / max(len(trans_layers) - half, 1)
    final_norm_cos = layer_cos_e.get("final_norm", None)

    summary = {
        "model": args.model,
        "n_prompts": args.n_prompts,
        "num_layers": len(trans_layers),
        "domains": doms,
        "domain_stats": {
            d: {
                "mean_entropy": res[d]["mean_entropy"],
                "mean_logit_var": res[d]["mean_logit_var"],
                "theorem1_max_rel_err": res[d]["theorem1_max_rel_err"],
                "total_tokens": res[d]["total_tokens"],
            }
            for d in doms
        },
        "cos_e_global": cos_e_global,
        "cos_grand_global": cos_grand_global,
        "summary_metrics": {
            "global_cross_domain_cos_e": mean_off_e,
            "global_cross_domain_cos_grand": mean_off_grand,
            "early_half_cos_e": early_cos,
            "late_half_cos_e": late_cos,
            "last_layer_cos_e": layer_cos_e[trans_layers[-1]] if trans_layers else None,
            "final_norm_cos_e": final_norm_cos,
        },
        "layer_cos_e": layer_cos_e,
        "layer_cos_grand": layer_cos_grand,
        "layer_e_norm": layer_e_norm,
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[{args.model}] DONE ({summary['elapsed_s']}s): {json.dumps(summary['summary_metrics'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
