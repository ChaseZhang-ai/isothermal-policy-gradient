"""Verify measured quantities independently and export the numerical tables in v01."""

from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations
from statistics import fmean

from common import ROOT, close, emit, read, require

DOMAINS = ("countdown3", "gsm8k", "arc", "mbpp")


def check_alignment(d):
    pairs = list(combinations(d["domains"], 2))
    require(len(pairs) == 6 and set(d["domains"]) == set(DOMAINS), d["model"])
    layers = d["layer_cos_e"]
    names = sorted(k for k in layers if k.startswith("layer_"))
    require(len(names) == d["num_layers"] and d["n_prompts"] == 48, d["model"])
    half = len(names) // 2
    result = {
        "global_cross_domain_cos_e": fmean(d["cos_e_global"][a][b] for a, b in pairs),
        "global_cross_domain_cos_grand": fmean(d["cos_grand_global"][a][b] for a, b in pairs),
        "early_half_cos_e": fmean(layers[n] for n in names[:half]),
        "late_half_cos_e": fmean(layers[n] for n in names[half:]),
        "last_layer_cos_e": layers[names[-1]],
        "final_norm_cos_e": layers["final_norm"],
    }
    close(result, d["summary_metrics"], d["model"] + " summary")
    return result


def check_run(d):
    order = ["countdown3", "gsm8k", "arc"]
    if d["order"] == "reverse":
        order.reverse()
    require(d["task_seq"] == order and d["steps"] == 50 and d["seed"] == 42, d["model"])
    stages = d["evals"]
    require(set(stages) == {"base", "after_t1", "after_t2", "after_t3"}, "Missing stage")
    for stage, tasks in stages.items():
        require(set(tasks) == set(DOMAINS), stage)
        for task, row in tasks.items():
            hits = row["per_prompt_correct"]
            require(
                row["k"] == 8
                and len(hits) == 128
                and all(type(i) is int and 0 <= i <= 8 for i in hits),
                f"{task} counts",
            )
            close(round(fmean(hits) / 8, 5), row["pass1"], f"{stage} {task} Pass@1")
            close(round(fmean(h > 0 for h in hits), 5), row["pass8"], f"{stage} {task} Pass@8")
    last = stages["after_t3"]
    return {f"acc{k}": round(sum(last[t][f"pass{k}"] for t in order) / 3 * 100, 2) for k in (1, 8)}


def human(x, digits):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def tabulate(data, out, *, archive):
    results = read(out / "formal_results.json")
    target = out / "tables"
    mechanisms, training = sorted(data.glob("exp1_*.json")), sorted(data.glob("exp2_*.json"))
    require(len(mechanisms) == 4 and len(training) == 20, "Expected 4 probes and 20 continual runs")
    rows = []
    for p in mechanisms:
        d = read(p)
        key = d["model"].split("/")[1].removesuffix("-Instruct")
        values = check_alignment(d)
        close(values, results["exp1_summary"][key], key)
        rows.append(dict(model=key, **{k: human(v, 4) for k, v in values.items()}))
    emit(target / "table1_alignment.csv", rows)
    summaries = results["exp2_metrics"]
    by_id = {}
    for f in training:
        d = read(f)
        observed = check_run(d)
        tag = f.stem.removeprefix("exp2_").replace("_lr3e6", "")
        if tag.startswith("llama3b_") and d["lr"] == 1e-5:
            tag = tag.replace("llama3b_", "llama3b_hi_", 1)
        require(tag not in by_id and tag in summaries, f.name)
        by_id[tag] = d
        close(observed, {k: summaries[tag][k] for k in observed}, f.name)
        require(d["method"] == summaries[tag]["method"], f.name)
    print("Verified 40,960 prompt counts across the four evaluation stages.")

    def row(tag, base=False):
        d, m = by_id[tag], summaries[tag]
        cells = d["evals"]["base" if base else "after_t3"]
        label = tag.split("_")[0] + "_base" if base else tag
        result = {
            "configuration": label,
            "model": d["model"],
            "order": d["order"],
            "method": "base" if base else d["method"],
            "lr": "" if base else d["lr"],
        }
        for t in d["task_seq"] + ["mbpp"]:
            for k in (1, 8):
                v = cells[t][f"pass{k}"] * 100 if base else m[f"final_p{k}"][t]
                result[f"{t}_pass{k}_pct"] = human(v, 1)
        for k in (1, 8):
            result[f"acc{k}_pct"] = human(m[("base_" if base else "") + f"acc{k}"], 2)
        result["bwt1_pp"] = "" if base else human(m["bwt1"], 2)
        result["mbpp_entropy"] = human(m["base_H" if base else "final_H"]["mbpp"], 2)
        result["mbpp_kl"] = human(0 if base else m["final_KL"]["mbpp"], 3)
        return result

    rows = []
    for model in ("q15b", "q3b", "llama3b"):
        rows.append(row(model + "_grpo", base=True))
        for method in ("grpo", "grpo_ent", "grpo_kl", "lipg", "lipg_kl"):
            if model + "_" + method in by_id:
                rows.append(row(model + "_" + method))
    emit(target / "table2_main.csv", rows)
    emit(
        target / "table3_ablations.csv",
        [
            row("q15b_" + k)
            for k in ("lipg", "lipg_kl", "gipg", "lipg_late", "lipg_1s", "grpo_kl", "grpo", "grpo_ent")
        ],
    )
    emit(
        target / "table4_stress.csv",
        [
            row(k)
            for k in (
                "q15b_rev_grpo",
                "q15b_rev_lipg",
                "llama3b_hi_grpo",
                "llama3b_hi_grpo_kl",
                "llama3b_hi_lipg",
                "llama3b_hi_lipg_kl",
            )
        ],
    )
    tests = results["bootstrap_cis_B10000"]
    require(len(tests) == 14, "Expected 14 bootstrap comparisons")
    emit(
        target / "table5_bootstrap.csv",
        [
            dict(comparison=k, **{v: stats[v] for v in ("diff_pp", "ci_lo", "ci_hi")})
            for k, stats in tests.items()
        ],
    )
    if archive:
        close(results, read(ROOT / "reference/formal_results.json"), "v01 reference")
        close(
            [summaries[k]["acc1"] for k in ("q15b_grpo", "q15b_lipg")],
            [49.84, 59.28],
            "Table 2, Qwen2.5-1.5B",
        )
        close(
            [tests["q15b_lipg_vs_grpo_acc1"][k] for k in ("diff_pp", "ci_lo", "ci_hi")],
            [9.44, 7.19, 11.75],
            "Table 5, Qwen2.5-1.5B",
        )
