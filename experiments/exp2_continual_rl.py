import argparse
import json
import math
import os
import random
import re
import time

import torch
import torch.nn.functional as F
from arithmetic import arithmetic
from datasets import load_dataset
from projection import project_gradients
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------- Verifiers & Datasets ---------------- #


def make_countdown3_dataset(n, seed=42):
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        while True:
            nums = [rng.randint(2, 15) for _ in range(3)]
            a, b, c = nums
            op1, op2 = rng.choice(["+", "-", "*"]), rng.choice(["+", "-", "*"])
            if rng.random() < 0.5:
                expr = f"({a} {op1} {b}) {op2} {c}"
            else:
                expr = f"{a} {op1} ({b} {op2} {c})"
            target = arithmetic(expr)
            if 5 <= target <= 120:
                break
        prompt = (
            f"Using each of the numbers {nums} at most once with +, -, *, / and parentheses, "
            f"write an arithmetic expression that evaluates to {target}. "
            f"Show your reasoning briefly and put ONLY the final arithmetic expression inside \\boxed{{...}}."
        )
        items.append({"prompt": prompt, "nums": nums, "target": int(target), "task": "countdown3"})
    return items


def extract_boxed(text):
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def verify_countdown3(text, item):
    ans = extract_boxed(text)
    if not ans:
        return 0.0
    ans = ans.split("=")[0].strip()
    ans = ans.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
    if not re.fullmatch(r"[0-9+\-*/()\s]+", ans):
        return 0.0
    used = [int(x) for x in re.findall(r"\d+", ans)]
    if not used:
        return 0.0
    avail = list(item["nums"])
    for u in used:
        if u in avail:
            avail.remove(u)
        else:
            return 0.0
    try:
        val = arithmetic(ans)
        if abs(val - item["target"]) < 1e-6:
            return 1.0
    except Exception:
        return 0.0
    return 0.0


def parse_gsm8k_gold(answer_str):
    m = re.search(r"####\s*([-+]?[0-9,]*\.?[0-9]+)", answer_str)
    return m.group(1).replace(",", "").strip() if m else None


def verify_gsm8k(text, item):
    ans = extract_boxed(text)
    if ans is None:
        m = re.findall(r"[-+]?[0-9,]*\.?[0-9]+", text)
        ans = m[-1] if m else None
    if ans is None:
        return 0.0
    ans = ans.replace(",", "").replace("$", "").strip()
    try:
        return 1.0 if abs(float(ans) - float(item["gold"])) < 1e-4 else 0.0
    except Exception:
        return 0.0


def verify_arc(text, item):
    ans = extract_boxed(text)
    if ans is None:
        m = re.findall(r"\b([A-E])\b", text[-40:])
        ans = m[-1] if m else None
    if ans is None:
        return 0.0
    ans = ans.strip().upper()
    if len(ans) > 1:
        m = re.search(r"[A-E]", ans)
        ans = m.group(0) if m else ""
    return 1.0 if ans == item["gold"].upper() else 0.0


def extract_code(text):
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m[-1]
    return text


def verify_mbpp(text, item):
    code = extract_code(text)
    tests = "\n".join(item["tests"])
    full_code = code + "\n\n" + tests + "\n"
    from mbpp_runner import grade

    return grade(full_code)


def verify_item(text, item):
    t = item["task"]
    if t == "countdown3":
        return verify_countdown3(text, item)
    if t == "gsm8k":
        return verify_gsm8k(text, item)
    if t == "arc":
        return verify_arc(text, item)
    if t == "mbpp":
        return verify_mbpp(text, item)
    return 0.0


def load_all_tasks(n_train=480, n_eval=128):
    cd_tr = make_countdown3_dataset(n_train, seed=101)
    cd_te = make_countdown3_dataset(n_eval, seed=202)

    ds_gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    ds_gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    gsm_tr = [
        {
            "prompt": f"Solve the following math problem step by step. Put the final numerical answer inside \\boxed{{...}}.\n\n{ds_gsm_tr[i]['question']}",
            "gold": parse_gsm8k_gold(ds_gsm_tr[i]["answer"]),
            "task": "gsm8k",
        }
        for i in range(n_train)
    ]
    gsm_te = [
        {
            "prompt": f"Solve the following math problem step by step. Put the final numerical answer inside \\boxed{{...}}.\n\n{ds_gsm_te[i]['question']}",
            "gold": parse_gsm8k_gold(ds_gsm_te[i]["answer"]),
            "task": "gsm8k",
        }
        for i in range(n_eval)
    ]

    ds_arc_tr = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    ds_arc_te = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")

    def fmt_arc(ds, n):
        out = []
        for i in range(min(n, len(ds))):
            ex = ds[i]
            ch = "\n".join(f"{l}. {t}" for l, t in zip(ex["choices"]["label"], ex["choices"]["text"]))
            out.append(
                {
                    "prompt": f"Answer the following science question. Reason briefly and put ONLY the final choice letter inside \\boxed{{...}}.\n\n{ex['question']}\n{ch}",
                    "gold": ex["answerKey"],
                    "task": "arc",
                }
            )
        return out

    arc_tr = fmt_arc(ds_arc_tr, n_train)
    arc_te = fmt_arc(ds_arc_te, n_eval)

    ds_mbpp_te = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    mbpp_te = []
    for i in range(min(n_eval, len(ds_mbpp_te))):
        ex = ds_mbpp_te[i]
        first_test = ex["test_list"][0] if ex["test_list"] else ""
        mbpp_te.append(
            {
                "prompt": f"Write a Python function to solve the following task. Example test: `{first_test}`. Put your solution in a ```python``` code block.\n\n{ex['prompt']}",
                "tests": ex["test_list"],
                "task": "mbpp",
            }
        )

    return {
        "countdown3": (cd_tr, cd_te),
        "gsm8k": (gsm_tr, gsm_te),
        "arc": (arc_tr, arc_te),
        "mbpp": ([], mbpp_te),
    }


def format_prompts(tokenizer, items):
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        for it in items
    ]


def layer_group_name(name):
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


# ---------------- Evaluation ---------------- #


@torch.no_grad()
def evaluate_task(
    model, base_model, tokenizer, items, device, k=8, max_new_tokens=256, temp=0.8, batch_prompts=16
):
    model.eval()
    tokenizer.padding_side = "left"
    texts = format_prompts(tokenizer, items)
    per_prompt_correct = []
    ent_sum = 0.0
    kl_sum = 0.0
    tok_sum = 0

    for start in range(0, len(items), batch_prompts):
        b_items = items[start : start + batch_prompts]
        b_texts = texts[start : start + batch_prompts]
        rep_texts = []
        for t in b_texts:
            rep_texts.extend([t] * k)
        enc = tokenizer(
            rep_texts, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(device)
        p_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temp,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )

        # Entropy & KL vs base on first rollout per prompt
        sub_gen = gen[0::k]
        inp, tgt = sub_gen[:, :-1], sub_gen[:, 1:]
        logits = model(input_ids=inp).logits[:, p_len - 1 :, :].float()
        gtgt = tgt[:, p_len - 1 :]
        mask = (gtgt != tokenizer.pad_token_id) & (gtgt != tokenizer.eos_token_id)
        lp = F.log_softmax(logits, dim=-1)
        p = lp.exp()
        ent = -(p * lp).sum(dim=-1)
        ent_sum += (ent * mask).sum().item()
        tok_sum += mask.sum().item()

        if base_model is not None:
            base_logits = base_model(input_ids=inp).logits[:, p_len - 1 :, :].float()
            base_lp = F.log_softmax(base_logits, dim=-1)
            # Forward KL(pi_theta || pi_base) averaged over generated tokens
            kl_tok = (p * (lp - base_lp)).sum(dim=-1)
            kl_sum += (kl_tok * mask).sum().item()

        gen_texts = tokenizer.batch_decode(gen[:, p_len:], skip_special_tokens=True)
        for idx, it in enumerate(b_items):
            c = int(sum(verify_item(gen_texts[idx * k + j], it) for j in range(k)))
            per_prompt_correct.append(c)

    n = len(per_prompt_correct)
    pass1 = sum(c / k for c in per_prompt_correct) / n
    pass8 = sum(1.0 if c >= 1 else 0.0 for c in per_prompt_correct) / n
    return {
        "pass1": round(pass1, 5),
        "pass8": round(pass8, 5),
        "entropy": round(ent_sum / max(tok_sum, 1), 5),
        "kl_from_base": round(kl_sum / max(tok_sum, 1), 5) if base_model is not None else 0.0,
        "n": n,
        "k": k,
        "per_prompt_correct": per_prompt_correct,
    }


# ---------------- Training ---------------- #


def build_layer_groups(model):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = layer_group_name(name)
        groups.setdefault(g, []).append(p)
    return groups


def train_task(
    model,
    ref_model,
    tokenizer,
    train_items,
    optimizer,
    device,
    method,
    steps=50,
    batch_prompts=8,
    group_size=8,
    max_new_tokens=256,
    kl_beta=0.04,
    ent_alpha=0.01,
    seed=42,
):
    tokenizer.padding_side = "left"
    params = [p for p in model.parameters() if p.requires_grad]
    layer_groups = build_layer_groups(model)
    trans_layers = sorted([k for k in layer_groups.keys() if k.startswith("layer_")])
    late_set = set(trans_layers[len(trans_layers) // 2 :]) | {"final_norm", "lm_head"}
    use_ipg = method in ("lipg", "gipg", "lipg_1s", "lipg_late", "lipg_kl")
    use_kl = method in ("grpo_kl", "lipg_kl")
    step_logs = []

    for step in range(steps):
        t_s = time.time()
        batch_items = [
            train_items[(step * batch_prompts + j) % len(train_items)] for j in range(batch_prompts)
        ]
        b_texts = format_prompts(tokenizer, batch_items)
        rep_texts = []
        for t in b_texts:
            rep_texts.extend([t] * group_size)

        model.eval()
        with torch.no_grad():
            enc = tokenizer(
                rep_texts, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(device)
            p_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )
            gen_texts = tokenizer.batch_decode(gen[:, p_len:], skip_special_tokens=True)

        advs, rewards = [], []
        for idx, it in enumerate(batch_items):
            g_rews = [verify_item(gen_texts[idx * group_size + j], it) for j in range(group_size)]
            rewards.extend(g_rews)
            mean_r = sum(g_rews) / group_size
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in g_rews) / group_size)
            for r in g_rews:
                advs.append((r - mean_r) / (std_r + 1e-6) if std_r > 1e-6 else 0.0)
        advs_t = torch.tensor(advs, device=device, dtype=torch.float32)

        if advs_t.abs().max().item() < 1e-6:
            step_logs.append({"step": step, "reward": sum(rewards) / len(rewards), "skipped": True})
            continue

        model.train()
        total_seqs = gen.shape[0]
        mb = 16
        inp_all, tgt_all = gen[:, :-1], gen[:, 1:]
        gen_tgt_all = tgt_all[:, p_len - 1 :]
        mask_all = (gen_tgt_all != tokenizer.pad_token_id) & (gen_tgt_all != tokenizer.eos_token_id)
        valid_tok_total = mask_all.float().sum().clamp(min=1.0)

        mean_ent = 0.0
        mean_cos_de = 0.0
        mean_proj_energy = 0.0

        if use_ipg:
            # Pass A: Exact token-level entropy gradient e = grad_theta(mean_H)
            optimizer.zero_grad(set_to_none=True)
            ent_acc = 0.0
            for s in range(0, total_seqs, mb):
                inp, mask = inp_all[s : s + mb], mask_all[s : s + mb]
                logits = model(input_ids=inp).logits[:, p_len - 1 :, :].float()
                lp = F.log_softmax(logits, dim=-1)
                ent = -(lp.exp() * lp).sum(dim=-1)
                ((ent * mask).sum() / valid_tok_total).backward()
                ent_acc += (ent * mask).sum().item()
            mean_ent = ent_acc / valid_tok_total.item()
            e_map = {
                id(p): (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
                for p in params
            }

            # Pass B: Policy gradient (+ optional KL)
            optimizer.zero_grad(set_to_none=True)
            for s in range(0, total_seqs, mb):
                inp, gtgt, mask = inp_all[s : s + mb], gen_tgt_all[s : s + mb], mask_all[s : s + mb]
                b_adv = advs_t[s : s + mb].unsqueeze(1)
                logits = model(input_ids=inp).logits[:, p_len - 1 :, :].float()
                lp = F.log_softmax(logits, dim=-1)
                tok_lp = lp.gather(-1, gtgt.unsqueeze(-1)).squeeze(-1)
                loss = -(b_adv * tok_lp * mask).sum() / valid_tok_total
                if use_kl and ref_model is not None:
                    with torch.no_grad():
                        ref_lp = F.log_softmax(
                            ref_model(input_ids=inp).logits[:, p_len - 1 :, :].float(), dim=-1
                        )
                        ref_tok_lp = ref_lp.gather(-1, gtgt.unsqueeze(-1)).squeeze(-1)
                    log_r = ref_tok_lp - tok_lp
                    kl = torch.exp(log_r.clamp(-10, 10)) - log_r - 1.0
                    loss = loss + kl_beta * (kl * mask).sum() / valid_tok_total
                loss.backward()

            if method == "gipg":
                proj_groups = {"global": params}
            elif method == "lipg_late":
                proj_groups = {k: v for k, v in layer_groups.items() if k in late_set}
            else:
                proj_groups = layer_groups

            mean_cos_de, mean_proj_energy = project_gradients(proj_groups, e_map, method)
            del e_map
        else:
            optimizer.zero_grad(set_to_none=True)
            ent_acc = 0.0
            for s in range(0, total_seqs, mb):
                inp, gtgt, mask = inp_all[s : s + mb], gen_tgt_all[s : s + mb], mask_all[s : s + mb]
                b_adv = advs_t[s : s + mb].unsqueeze(1)
                logits = model(input_ids=inp).logits[:, p_len - 1 :, :].float()
                lp = F.log_softmax(logits, dim=-1)
                tok_lp = lp.gather(-1, gtgt.unsqueeze(-1)).squeeze(-1)
                ent = -(lp.exp() * lp).sum(dim=-1)
                ent_acc += (ent * mask).sum().item()
                loss = -(b_adv * tok_lp * mask).sum() / valid_tok_total
                if method == "grpo_ent":
                    loss = loss - ent_alpha * (ent * mask).sum() / valid_tok_total
                elif use_kl and ref_model is not None:
                    with torch.no_grad():
                        ref_lp = F.log_softmax(
                            ref_model(input_ids=inp).logits[:, p_len - 1 :, :].float(), dim=-1
                        )
                        ref_tok_lp = ref_lp.gather(-1, gtgt.unsqueeze(-1)).squeeze(-1)
                    log_r = ref_tok_lp - tok_lp
                    kl = torch.exp(log_r.clamp(-10, 10)) - log_r - 1.0
                    loss = loss + kl_beta * (kl * mask).sum() / valid_tok_total
                loss.backward()
            mean_ent = ent_acc / valid_tok_total.item()

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        rec = {
            "step": step,
            "reward": round(sum(rewards) / len(rewards), 4),
            "entropy": round(mean_ent, 4),
            "cos_de": round(mean_cos_de, 4),
            "proj_energy": round(mean_proj_energy, 4),
            "dt_s": round(time.time() - t_s, 2),
        }
        step_logs.append(rec)
        if step % 15 == 0 or step == steps - 1:
            print(
                f"[{method}] step {step:02d}/{steps}: r={rec['reward']:.3f}, H={rec['entropy']:.3f}, "
                f"cos={rec['cos_de']:+.3f}, pe={rec['proj_energy']:.3f}, dt={rec['dt_s']}s",
                flush=True,
            )

    return step_logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["grpo", "grpo_kl", "grpo_ent", "lipg", "gipg", "lipg_1s", "lipg_late", "lipg_kl"],
    )
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--order", type=str, default="forward", choices=["forward", "reverse"])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    from mbpp_runner import preflight

    preflight()

    t0 = time.time()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda:0"

    task_seq = (
        ["countdown3", "gsm8k", "arc"] if args.order == "forward" else ["arc", "gsm8k", "countdown3"]
    )
    eval_tasks = ["countdown3", "gsm8k", "arc", "mbpp"]

    print(
        f"=== Exp 2 Continual RL: method={args.method}, model={args.model}, order={args.order}, steps={args.steps}, lr={args.lr} ===",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()

    # Keep frozen base model on GPU (plenty of 284GB HBM!) for exact KL drift measurement
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    ref_model = None
    if args.method in ("grpo_kl", "lipg_kl"):
        ref_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    tasks = load_all_tasks(n_train=480, n_eval=128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    results = {
        "method": args.method,
        "model": args.model,
        "order": args.order,
        "task_seq": task_seq,
        "steps": args.steps,
        "lr": args.lr,
        "seed": args.seed,
        "evals": {},
        "logs": {},
    }

    # Base evaluation
    results["evals"]["base"] = {
        t: evaluate_task(model, base_model, tokenizer, tasks[t][1], device) for t in eval_tasks
    }
    print(
        f"[{args.method}] Base: "
        + " | ".join(
            f"{t} p1={results['evals']['base'][t]['pass1']:.3f}/p8={results['evals']['base'][t]['pass8']:.3f}/H={results['evals']['base'][t]['entropy']:.3f}"
            for t in eval_tasks
        ),
        flush=True,
    )

    # Sequential continual self-improvement across 3 tasks
    for idx, tname in enumerate(task_seq, 1):
        if ref_model is not None and idx > 1:
            ref_model.load_state_dict(model.state_dict())
        print(f"[{args.method}] === Task {idx}/3: {tname} ({args.steps} steps) ===", flush=True)
        results["logs"][f"t{idx}_{tname}"] = train_task(
            model,
            ref_model,
            tokenizer,
            tasks[tname][0],
            optimizer,
            device,
            method=args.method,
            steps=args.steps,
            seed=args.seed + 100 * idx,
        )
        ck = f"after_t{idx}"
        results["evals"][ck] = {
            t: evaluate_task(model, base_model, tokenizer, tasks[t][1], device) for t in eval_tasks
        }
        print(
            f"[{args.method}] {ck}: "
            + " | ".join(
                f"{t} p1={results['evals'][ck][t]['pass1']:.3f}/p8={results['evals'][ck][t]['pass8']:.3f}/H={results['evals'][ck][t]['entropy']:.3f}/KL={results['evals'][ck][t]['kl_from_base']:.3f}"
                for t in eval_tasks
            ),
            flush=True,
        )

    results["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[{args.method}] FINISHED in {results['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
