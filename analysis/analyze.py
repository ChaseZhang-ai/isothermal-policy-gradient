import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
from tables import human

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("IPG_INPUT", ROOT / "data"))
PAPER_DIR = Path(os.environ.get("IPG_OUTPUT", ROOT / "build"))
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True, parents=True)

RNG = np.random.default_rng(20261212)


def load_j(fn):
    return json.loads((SCRATCH / fn).read_text())


def compute_run_metrics(d):
    seq = d["task_seq"]  # e.g. ["countdown3", "gsm8k", "arc"]
    t1, t2, t3 = seq[0], seq[1], seq[2]
    e_base = d["evals"]["base"]
    e1 = d["evals"]["after_t1"]
    e2 = d["evals"]["after_t2"]
    e3 = d["evals"]["after_t3"]

    acc1 = (e3[t1]["pass1"] + e3[t2]["pass1"] + e3[t3]["pass1"]) / 3.0
    acc8 = (e3[t1]["pass8"] + e3[t2]["pass8"] + e3[t3]["pass8"]) / 3.0
    base_acc1 = (e_base[t1]["pass1"] + e_base[t2]["pass1"] + e_base[t3]["pass1"]) / 3.0
    base_acc8 = (e_base[t1]["pass8"] + e_base[t2]["pass8"] + e_base[t3]["pass8"]) / 3.0

    # Backward transfer: mean over i in {1, 2} of (R_{3,i} - R_{i,i})
    bwt1 = ((e3[t1]["pass1"] - e1[t1]["pass1"]) + (e3[t2]["pass1"] - e2[t2]["pass1"])) / 2.0
    bwt8 = ((e3[t1]["pass8"] - e1[t1]["pass8"]) + (e3[t2]["pass8"] - e2[t2]["pass8"])) / 2.0

    # Peak learning gain (plasticity): mean over i in {1,2,3} of (R_{i,i} - R_{0,i})
    plast1 = (
        (e1[t1]["pass1"] - e_base[t1]["pass1"])
        + (e2[t2]["pass1"] - e_base[t2]["pass1"])
        + (e3[t3]["pass1"] - e_base[t3]["pass1"])
    ) / 3.0

    return {
        "model": d["model"],
        "method": d["method"],
        "order": d["order"],
        "lr": d["lr"],
        "steps": d["steps"],
        "elapsed_s": d["elapsed_s"],
        "base_acc1": round(base_acc1 * 100, 2),
        "base_acc8": round(base_acc8 * 100, 2),
        "acc1": round(acc1 * 100, 2),
        "acc8": round(acc8 * 100, 2),
        "bwt1": round(bwt1 * 100, 2),
        "bwt8": round(bwt8 * 100, 2),
        "plast1": round(plast1 * 100, 2),
        "final_p1": {t: round(e3[t]["pass1"] * 100, 2) for t in ["countdown3", "gsm8k", "arc", "mbpp"]},
        "final_p8": {t: round(e3[t]["pass8"] * 100, 2) for t in ["countdown3", "gsm8k", "arc", "mbpp"]},
        "final_H": {t: round(e3[t]["entropy"], 3) for t in ["countdown3", "gsm8k", "arc", "mbpp"]},
        "final_KL": {
            t: round(e3[t]["kl_from_base"], 4) for t in ["countdown3", "gsm8k", "arc", "mbpp"]
        },
        "base_H": {t: round(e_base[t]["entropy"], 3) for t in ["countdown3", "gsm8k", "arc", "mbpp"]},
        "t1_peak_p1": round(e1[t1]["pass1"] * 100, 2),
        "t2_peak_p1": round(e2[t2]["pass1"] * 100, 2),
        "t3_peak_p1": round(e3[t3]["pass1"] * 100, 2),
    }


def paired_bootstrap_3task(d_a, d_b, metric="pass1", B=10000):
    """Exact paired prompt-level bootstrap of 3-task average difference (A - B) in pp."""
    seq = d_a["task_seq"]
    diffs_per_task = []
    for t in seq:
        ca = np.array(d_a["evals"]["after_t3"][t]["per_prompt_correct"], dtype=np.float64)
        cb = np.array(d_b["evals"]["after_t3"][t]["per_prompt_correct"], dtype=np.float64)
        k = d_a["evals"]["after_t3"][t]["k"]
        if metric == "pass1":
            va, vb = ca / k, cb / k
        else:
            va, vb = (ca >= 1).astype(np.float64), (cb >= 1).astype(np.float64)
        diffs_per_task.append((va - vb) * 100.0)
    n = len(diffs_per_task[0])
    # Stratified bootstrap across the 3 tasks (each has n=128 prompts)
    boot = np.zeros(B, dtype=np.float64)
    for arr in diffs_per_task:
        idx = RNG.integers(0, n, size=(B, n))
        boot += arr[idx].mean(axis=1) / 3.0
    obs = sum(a.mean() for a in diffs_per_task) / 3.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pval = float(np.mean(boot <= 0.0)) * 2.0 if obs >= 0 else float(np.mean(boot >= 0.0)) * 2.0
    return {
        "diff_pp": round(float(obs), 2),
        "ci_lo": round(float(lo), 2),
        "ci_hi": round(float(hi), 2),
        "p_two_sided": round(min(pval, 1.0), 4),
    }


def paired_bootstrap_bwt(d_a, d_b, metric="pass1", B=10000):
    seq = d_a["task_seq"]
    t1, t2 = seq[0], seq[1]
    arrs = []
    for t, ck in [(t1, "after_t1"), (t2, "after_t2")]:
        k = d_a["evals"]["after_t3"][t]["k"]

        def vec(d, ckey):
            c = np.array(d["evals"][ckey][t]["per_prompt_correct"], dtype=np.float64)
            return c / k if metric == "pass1" else (c >= 1).astype(np.float64)

        bwt_a = (vec(d_a, "after_t3") - vec(d_a, ck)) * 100.0
        bwt_b = (vec(d_b, "after_t3") - vec(d_b, ck)) * 100.0
        arrs.append(bwt_a - bwt_b)
    n = len(arrs[0])
    boot = np.zeros(B, dtype=np.float64)
    for arr in arrs:
        idx = RNG.integers(0, n, size=(B, n))
        boot += arr[idx].mean(axis=1) / 2.0
    obs = sum(a.mean() for a in arrs) / 2.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff_pp": round(float(obs), 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2)}


def main():
    global RNG
    RNG = np.random.default_rng(20261212)
    # 1. Load Experiment 1
    exp1_files = {
        "Qwen2.5-1.5B": "exp1_qwen25_1.5b.json",
        "Qwen2.5-3B": "exp1_qwen25_3b.json",
        "Qwen2.5-7B": "exp1_qwen25_7b.json",
        "Llama-3.2-3B": "exp1_llama32_3b.json",
    }
    exp1 = {k: load_j(v) for k, v in exp1_files.items()}

    # 2. Load Experiment 2
    runs_map = {
        "q15b_grpo": "exp2_q15b_grpo.json",
        "q15b_grpo_kl": "exp2_q15b_grpo_kl.json",
        "q15b_grpo_ent": "exp2_q15b_grpo_ent.json",
        "q15b_lipg": "exp2_q15b_lipg.json",
        "q15b_gipg": "exp2_q15b_gipg.json",
        "q15b_lipg_1s": "exp2_q15b_lipg_1s.json",
        "q15b_lipg_late": "exp2_q15b_lipg_late.json",
        "q15b_lipg_kl": "exp2_q15b_lipg_kl.json",
        "q3b_grpo": "exp2_q3b_lr3e6_grpo.json",
        "q3b_grpo_kl": "exp2_q3b_lr3e6_grpo_kl.json",
        "q3b_lipg": "exp2_q3b_lr3e6_lipg.json",
        "llama3b_grpo": "exp2_llama3b_lr3e6_grpo.json",
        "llama3b_grpo_kl": "exp2_llama3b_lr3e6_grpo_kl.json",
        "llama3b_lipg": "exp2_llama3b_lr3e6_lipg.json",
        "q15b_rev_grpo": "exp2_q15b_rev_grpo.json",
        "q15b_rev_lipg": "exp2_q15b_rev_lipg.json",
        "llama3b_hi_grpo": "exp2_llama3b_grpo.json",
        "llama3b_hi_grpo_kl": "exp2_llama3b_grpo_kl.json",
        "llama3b_hi_lipg": "exp2_llama3b_lipg.json",
        "llama3b_hi_lipg_kl": "exp2_llama3b_lipg_kl.json",
    }
    raw = {k: load_j(v) for k, v in runs_map.items()}
    metrics = {k: compute_run_metrics(v) for k, v in raw.items()}

    # 3. Paired Bootstrap CIs (B=10000)
    boot_cis = {
        "q15b_lipg_vs_grpo_acc1": paired_bootstrap_3task(raw["q15b_lipg"], raw["q15b_grpo"], "pass1"),
        "q15b_lipg_vs_grpo_acc8": paired_bootstrap_3task(raw["q15b_lipg"], raw["q15b_grpo"], "pass8"),
        "q15b_lipg_vs_grpo_bwt1": paired_bootstrap_bwt(raw["q15b_lipg"], raw["q15b_grpo"], "pass1"),
        "q15b_lipg_vs_grpokl_acc1": paired_bootstrap_3task(
            raw["q15b_lipg"], raw["q15b_grpo_kl"], "pass1"
        ),
        "q15b_lipgkl_vs_grpokl_acc1": paired_bootstrap_3task(
            raw["q15b_lipg_kl"], raw["q15b_grpo_kl"], "pass1"
        ),
        "q15b_lipg_vs_gipg_acc1": paired_bootstrap_3task(raw["q15b_lipg"], raw["q15b_gipg"], "pass1"),
        "q3b_lipg_vs_grpo_acc1": paired_bootstrap_3task(raw["q3b_lipg"], raw["q3b_grpo"], "pass1"),
        "q3b_lipg_vs_grpokl_acc1": paired_bootstrap_3task(raw["q3b_lipg"], raw["q3b_grpo_kl"], "pass1"),
        "q3b_lipg_vs_grpokl_acc8": paired_bootstrap_3task(raw["q3b_lipg"], raw["q3b_grpo_kl"], "pass8"),
        "llama3b_lipg_vs_grpo_acc1": paired_bootstrap_3task(
            raw["llama3b_lipg"], raw["llama3b_grpo"], "pass1"
        ),
        "llama3b_lipg_vs_grpokl_acc1": paired_bootstrap_3task(
            raw["llama3b_lipg"], raw["llama3b_grpo_kl"], "pass1"
        ),
        "llama3b_lipg_vs_grpokl_acc8": paired_bootstrap_3task(
            raw["llama3b_lipg"], raw["llama3b_grpo_kl"], "pass8"
        ),
        "q15b_rev_lipg_vs_grpo_bwt1": paired_bootstrap_bwt(
            raw["q15b_rev_lipg"], raw["q15b_rev_grpo"], "pass1"
        ),
        "q15b_rev_lipg_vs_grpo_acc8": paired_bootstrap_3task(
            raw["q15b_rev_lipg"], raw["q15b_rev_grpo"], "pass8"
        ),
    }

    formal = {
        "exp1_summary": {k: v["summary_metrics"] for k, v in exp1.items()},
        "exp1_theorem1_max_err": {
            k: max(ds["theorem1_max_rel_err"] for ds in v["domain_stats"].values())
            for k, v in exp1.items()
        },
        "exp2_metrics": metrics,
        "bootstrap_cis_B10000": boot_cis,
    }
    with open(os.path.join(PAPER_DIR, "formal_results.json"), "w") as f:
        json.dump(formal, f, indent=2)

    print("=== KEY BOOTSTRAP CIs (B=10,000) ===")
    for k, v in boot_cis.items():
        print(f"  {k:30s}: {v['diff_pp']:+6.2f} pp  95% CI [{v['ci_lo']:+6.2f}, {v['ci_hi']:+6.2f}]")

    print("\n=== MAIN 3-MODEL SUMMARY ===")
    for k in [
        "q15b_grpo",
        "q15b_grpo_kl",
        "q15b_grpo_ent",
        "q15b_lipg",
        "q15b_lipg_kl",
        "q3b_grpo",
        "q3b_grpo_kl",
        "q3b_lipg",
        "llama3b_grpo",
        "llama3b_grpo_kl",
        "llama3b_lipg",
        "q15b_rev_grpo",
        "q15b_rev_lipg",
    ]:
        m = metrics[k]
        print(
            f"  {k:16s} | ACC1={m['acc1']:5.2f} ACC8={m['acc8']:5.2f} BWT1={m['bwt1']:+6.2f} "
            f"OOD={m['final_p1']['mbpp']:4.1f}/{m['final_p8']['mbpp']:4.1f} H={m['final_H']['mbpp']:.2f} KL={m['final_KL']['mbpp']:.3f}"
        )

    # ---------------- Publication-Grade Figures ---------------- #
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    COLORS = {
        "Qwen2.5-1.5B": "#0072B2",
        "Qwen2.5-3B": "#009E73",
        "Qwen2.5-7B": "#D55E00",
        "Llama-3.2-3B": "#CC79A7",
        "grpo": "#D55E00",
        "grpo_kl": "#56B4E9",
        "grpo_ent": "#E69F00",
        "lipg": "#0072B2",
        "lipg_kl": "#009E73",
        "base": "#7F7F7F",
    }

    # --- Figure 1: Depth-Amplified Cross-Domain Mode-Sharpening Cone --- #
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    for mname, d in exp1.items():
        lkeys = sorted([k for k in d["layer_cos_e"] if k.startswith("layer_")])
        xs = np.linspace(0.0, 1.0, len(lkeys))
        ys = [d["layer_cos_e"][k] for k in lkeys]
        ax1.plot(
            xs,
            ys,
            label=f"{mname} (norm={d['summary_metrics']['final_norm_cos_e']:+.2f})",
            color=COLORS[mname],
            linewidth=1.8,
            alpha=0.92,
        )
    # Range of global controls across all four models.
    ctrl_vals = [d["summary_metrics"]["global_cross_domain_cos_grand"] for d in exp1.values()]
    ax1.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9, alpha=0.6)
    ax1.axhspan(
        min(ctrl_vals), max(ctrl_vals), color="#BBBBBB", alpha=0.28, label="Random-adv. control range"
    )
    ax1.set_xlabel("Normalized Transformer Depth (first to last block)")
    ax1.set_ylabel(
        "Mean Cross-Domain $\\cos(e_{\\mathcal{T}_i}^{(\\ell)}, e_{\\mathcal{T}_j}^{(\\ell)})$"
    )
    ax1.set_title("(a) Depth-Amplified Cross-Domain Mode-Sharpening Cone")
    ax1.legend(loc="upper left", fontsize=7.4, labelspacing=0.25, frameon=False)
    ax1.grid(True, alpha=0.22)
    ax1.set_ylim(-0.18, 0.73)

    # Panel (b): 4x4 cross-domain cosine matrix for Qwen2.5-1.5B
    doms = ["countdown3", "gsm8k", "arc", "mbpp"]
    dlabels = ["CD-3", "GSM8K", "ARC", "MBPP"]
    mat = np.array([[exp1["Qwen2.5-1.5B"]["cos_e_global"][a][b] for b in doms] for a in doms])
    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(dlabels)
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(dlabels)
    for i in range(4):
        for j in range(4):
            ax2.text(
                j,
                i,
                f"{mat[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if mat[i, j] > 0.55 else "black",
                fontsize=8.5,
                fontweight="bold",
            )
    ax2.set_title("(b) Global $\\cos(e_{\\mathcal{T}_i}, e_{\\mathcal{T}_j})$ (Qwen2.5-1.5B)")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_depth_cone.pdf"), bbox_inches="tight")
    plt.close()

    # --- Figure 2: Continual Trajectories & OOD Isothermal Entropy (Qwen2.5-1.5B) --- #
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    stages = ["Base", "After T1\n(CD-3)", "After T2\n(GSM8K)", "After T3\n(ARC)"]
    x_st = np.arange(4)
    plot_methods = [
        ("q15b_grpo", "GRPO", COLORS["grpo"], "-o"),
        ("q15b_grpo_kl", "GRPO+KL", COLORS["grpo_kl"], "--s"),
        ("q15b_grpo_ent", "GRPO+Ent", COLORS["grpo_ent"], ":^"),
        ("q15b_lipg", "L-IPG (Ours)", COLORS["lipg"], "-D"),
        ("q15b_lipg_kl", "L-IPG+KL (Ours)", COLORS["lipg_kl"], "-.v"),
    ]
    # (a) Task 1 Countdown-3 retention
    for key, lbl, col, fmt in plot_methods:
        ys = [
            raw[key]["evals"][ck]["countdown3"]["pass1"] * 100
            for ck in ["base", "after_t1", "after_t2", "after_t3"]
        ]
        axes[0].plot(x_st, ys, fmt, color=col, label=lbl, linewidth=1.9, markersize=5.5)
    axes[0].set_xticks(x_st)
    axes[0].set_xticklabels(stages)
    axes[0].set_ylabel("Task 1 (CD-3) Pass@1 (%)")
    axes[0].set_title("(a) Task 1 Retention Trajectory")
    axes[0].grid(True, alpha=0.22)
    axes[0].set_ylim(-2, 42)

    # (b) Unseen OOD MBPP Entropy
    for key, lbl, col, fmt in plot_methods:
        ys = [
            raw[key]["evals"][ck]["mbpp"]["entropy"]
            for ck in ["base", "after_t1", "after_t2", "after_t3"]
        ]
        axes[1].plot(x_st, ys, fmt, color=col, label=lbl, linewidth=1.9, markersize=5.5)
    axes[1].axhline(
        raw["q15b_grpo"]["evals"]["base"]["mbpp"]["entropy"],
        color="#555555",
        linestyle=":",
        linewidth=1.0,
    )
    axes[1].set_xticks(x_st)
    axes[1].set_xticklabels(stages)
    axes[1].set_ylabel("Unseen OOD (MBPP) Entropy (nats)")
    axes[1].set_title("(b) Unseen OOD Entropy Stability")
    axes[1].grid(True, alpha=0.22)
    peak = raw["q15b_grpo_ent"]["evals"]["after_t2"]["mbpp"]["entropy"]
    ceiling = max(1.55, axes[1].dataLim.ymax * 1.17)
    axes[1].set_ylim(0.0, ceiling)
    axes[1].annotate(
        f"GRPO+Ent  H={peak:.2f}", xy=(2, peak), xytext=(0, 6),
        textcoords="offset points", ha="center", fontsize=7.5, color="#925B00"
    )

    # (c) 3-Task Avg Pass@1 vs BWT@1 Pareto across all 8 Qwen2.5-1.5B methods
    pareto_pts = [
        ("q15b_lipg", "L-IPG", COLORS["lipg"], "D", (4, -10)),
        ("q15b_lipg_kl", "L-IPG+KL", COLORS["lipg_kl"], "v", (-54, 4)),
        ("q15b_gipg", "G-IPG", "#6A51A3", "P", (5, -4)),
        ("q15b_grpo_kl", "GRPO+KL", COLORS["grpo_kl"], "s", (-46, -10)),
        ("q15b_grpo", "GRPO", COLORS["grpo"], "o", (5, -4)),
        ("q15b_lipg_late", "L-IPG-Late", "#8C564B", "X", (5, -4)),
        ("q15b_lipg_1s", "L-IPG-1S", "#7F7F7F", "^", (5, -4)),
        ("q15b_grpo_ent", "GRPO+Ent", COLORS["grpo_ent"], "^", (5, 3)),
    ]
    for key, lbl, col, mk, off in pareto_pts:
        m = metrics[key]
        axes[2].scatter(
            m["bwt1"],
            m["acc1"],
            color=col,
            marker=mk,
            s=62,
            zorder=4,
            edgecolors="white",
            linewidth=0.6,
        )
        axes[2].annotate(
            lbl,
            (m["bwt1"], m["acc1"]),
            xytext=off,
            textcoords="offset points",
            fontsize=7.8,
            color=col,
            fontweight="bold",
        )
    axes[2].axvline(0.0, color="#444444", linestyle="--", linewidth=0.9, alpha=0.55)
    axes[2].set_xlabel("Backward Transfer BWT@1 (pp)")
    axes[2].set_ylabel("Final 3-Task Avg Pass@1 (%)")
    axes[2].set_title("(c) Stability–Plasticity Frontier (8 Methods)")
    axes[2].grid(True, alpha=0.22)
    axes[2].set_xlim(-22, 6)
    axes[2].set_ylim(20, 64)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07), frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_continual_trajectories.pdf"), bbox_inches="tight")
    plt.close()

    # --- Figure 3: Multi-Model & Cross-Family Comparison --- #
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.3))
    models = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Llama-3.2-3B"]
    x = np.arange(len(models))
    w = 0.20
    base_p1 = [
        metrics["q15b_grpo"]["base_acc1"],
        metrics["q3b_grpo"]["base_acc1"],
        metrics["llama3b_grpo"]["base_acc1"],
    ]
    grpo_p1 = [
        metrics["q15b_grpo"]["acc1"],
        metrics["q3b_grpo"]["acc1"],
        metrics["llama3b_grpo"]["acc1"],
    ]
    kl_p1 = [
        metrics["q15b_grpo_kl"]["acc1"],
        metrics["q3b_grpo_kl"]["acc1"],
        metrics["llama3b_grpo_kl"]["acc1"],
    ]
    lipg_p1 = [
        metrics["q15b_lipg"]["acc1"],
        metrics["q3b_lipg"]["acc1"],
        metrics["llama3b_lipg"]["acc1"],
    ]

    ax1.bar(x - 1.5 * w, base_p1, w, label="Base", color=COLORS["base"], alpha=0.85)
    rects2 = ax1.bar(x - 0.5 * w, grpo_p1, w, label="GRPO", color=COLORS["grpo"], alpha=0.90)
    rects3 = ax1.bar(x + 0.5 * w, kl_p1, w, label="GRPO+KL", color=COLORS["grpo_kl"], alpha=0.90)
    rects4 = ax1.bar(x + 1.5 * w, lipg_p1, w, label="L-IPG (Ours)", color=COLORS["lipg"], alpha=0.95)
    for bars in [rects2, rects3, rects4]:
        for b in bars:
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2,
                h + 0.8,
                human(h, 1),
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylabel("Final 3-Task Avg Pass@1 (%)")
    ax1.set_title("(a) Continual Self-Improvement Across Scales & Families")
    ax1.set_ylim(0, 80)
    ax1.grid(True, axis="y", alpha=0.22)
    ax1.legend(loc="upper center", ncol=4, frameon=False, fontsize=7.7,
               columnspacing=1.0, handlelength=1.2, handletextpad=0.45)

    # (b) 3-Task Avg Pass@8
    base_p8 = [
        metrics["q15b_grpo"]["base_acc8"],
        metrics["q3b_grpo"]["base_acc8"],
        metrics["llama3b_grpo"]["base_acc8"],
    ]
    grpo_p8 = [
        metrics["q15b_grpo"]["acc8"],
        metrics["q3b_grpo"]["acc8"],
        metrics["llama3b_grpo"]["acc8"],
    ]
    kl_p8 = [
        metrics["q15b_grpo_kl"]["acc8"],
        metrics["q3b_grpo_kl"]["acc8"],
        metrics["llama3b_grpo_kl"]["acc8"],
    ]
    lipg_p8 = [
        metrics["q15b_lipg"]["acc8"],
        metrics["q3b_lipg"]["acc8"],
        metrics["llama3b_lipg"]["acc8"],
    ]

    ax2.bar(x - 1.5 * w, base_p8, w, color=COLORS["base"], alpha=0.85)
    r2 = ax2.bar(x - 0.5 * w, grpo_p8, w, color=COLORS["grpo"], alpha=0.90)
    r3 = ax2.bar(x + 0.5 * w, kl_p8, w, color=COLORS["grpo_kl"], alpha=0.90)
    r4 = ax2.bar(x + 1.5 * w, lipg_p8, w, color=COLORS["lipg"], alpha=0.95)
    for bars in [r2, r3, r4]:
        for b in bars:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                h + 0.8,
                human(h, 1),
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylabel("Final 3-Task Avg Pass@8 (%)")
    ax2.set_title("(b) Multi-Sample Exploration Headroom (Pass@8)")
    ax2.set_ylim(45, 98)
    ax2.grid(True, axis="y", alpha=0.22)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_multimodel_bars.pdf"), bbox_inches="tight")
    plt.close()

    # --- Figure 4: Ablations & Reverse Task Order --- #
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.3), gridspec_kw={"width_ratios": [1.35, 1.0]})
    abl_keys = [
        "q15b_lipg",
        "q15b_lipg_kl",
        "q15b_gipg",
        "q15b_grpo_kl",
        "q15b_grpo",
        "q15b_lipg_late",
        "q15b_lipg_1s",
        "q15b_grpo_ent",
    ]
    abl_lbls = ["L-IPG", "L-IPG+KL", "G-IPG", "GRPO+KL", "GRPO", "L-IPG-Late", "L-IPG-1S", "GRPO+Ent"]
    y_pos = np.arange(len(abl_keys))
    vals_p1 = [metrics[k]["acc1"] for k in abl_keys]
    bar_cols = [
        COLORS["lipg"],
        COLORS["lipg_kl"],
        "#6A51A3",
        COLORS["grpo_kl"],
        COLORS["grpo"],
        "#8C564B",
        "#7F7F7F",
        COLORS["grpo_ent"],
    ]
    bars = ax1.barh(y_pos, vals_p1, color=bar_cols, alpha=0.92, height=0.65)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(abl_lbls)
    ax1.invert_yaxis()
    for b, v in zip(bars, vals_p1):
        ax1.text(v + 0.7, b.get_y() + b.get_height() / 2, human(v, 1) + "%", va="center", fontsize=8.0)
    ax1.set_xlabel("Final 3-Task Avg Pass@1 (%)")
    ax1.set_title("(a) Ablation Breakdown (Qwen2.5-1.5B)")
    ax1.set_xlim(0, 68)
    ax1.grid(True, axis="x", alpha=0.22)

    # (b) Reverse task order (ARC -> GSM8K -> CD-3): BWT@1, Pass@8, and Per-Task Pass@8
    g_rev = metrics["q15b_rev_grpo"]
    l_rev = metrics["q15b_rev_lipg"]
    g_vals = [
        g_rev["bwt1"],
        g_rev["acc8"],
        g_rev["final_p8"]["arc"],
        g_rev["final_p8"]["gsm8k"],
        g_rev["final_p8"]["countdown3"],
    ]
    l_vals = [
        l_rev["bwt1"],
        l_rev["acc8"],
        l_rev["final_p8"]["arc"],
        l_rev["final_p8"]["gsm8k"],
        l_rev["final_p8"]["countdown3"],
    ]
    # Plot Pass@8 tasks in (b) and annotate BWT@1 cleanly
    p8_cats = ["Avg Pass@8", "T1 ARC", "T2 GSM8K", "T3 CD-3"]
    x2 = np.arange(len(p8_cats))
    w2 = 0.34
    bg = ax2.bar(
        x2 - w2 / 2,
        g_vals[1:],
        w2,
        label=f"GRPO (BWT={g_rev['bwt1']:+.1f} pp)",
        color=COLORS["grpo"],
        alpha=0.90,
    )
    bl = ax2.bar(
        x2 + w2 / 2,
        l_vals[1:],
        w2,
        label=f"L-IPG (BWT={l_rev['bwt1']:+.1f} pp)",
        color=COLORS["lipg"],
        alpha=0.95,
    )
    for bars in [bg, bl]:
        for b in bars:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                h + 0.7,
                human(h, 1),
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(p8_cats)
    ax2.set_ylabel("Final Pass@8 (%)")
    ax2.set_title("(b) Reverse Order (ARC $\\to$ GSM8K $\\to$ CD-3)")
    ax2.set_ylim(60, 99)
    ax2.grid(True, axis="y", alpha=0.22)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_ablations_reverse.pdf"), bbox_inches="tight")
    plt.close()

    print("\nAll 4 vector PDF figures generated in:", FIG_DIR)


if __name__ == "__main__":
    main()
