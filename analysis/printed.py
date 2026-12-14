"""Compare numeric cells with the archived LaTeX tables, including their printed precision."""

import csv
import re

from common import ROOT, require


def records(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8") as src:
        return list(csv.DictReader(src))


def printed(label, offset):
    (tex,) = (ROOT / "paper").glob("*.tex")
    text = tex.read_text(encoding="utf-8").split(r"\label{tab:" + label + "}", 1)[1]
    body = text.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    for line in body.splitlines():
        if "&" in line:
            values = " & ".join(line.split("&")[offset:]).replace("$-$", "-")
            values = re.sub(r"\\times\s*10\^\{(-?\d+)\}", r"e\1", values)
            yield re.findall(r"[+-]?\d+\.\d+(?:e-?\d+)?", values)


def compare(label, skip, computed):
    count = 0
    for (tag, row), printed_row in zip(computed, printed(label, skip), strict=True):
        for x, token in zip(row, printed_row, strict=True):
            number, _, exponent = token.partition("e")
            places = len(number.split(".")[1])
            tolerance = 0.500001 * 10 ** (int(exponent or 0) - places)
            require(
                abs(float(x) - float(token)) <= tolerance,
                f"{label} {tag}: computed {x}, printed {token}",
            )
            count += 1
    require(count > 0, label + " missing")
    return count


def check_tables(folder):
    align = {r["model"]: list(r.values())[1:] for r in records(folder, "table1_alignment")}
    total = compare(
        "exp1", 1, [(m, align[m]) for m in ("Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Llama-3.2-3B")]
    )
    for key, table, skip in (
        ("main", "table2_main", 2),
        ("ablations", "table3_ablations", 3),
        ("reverse", "table4_stress", 2),
    ):
        rows = []
        for r in records(folder, table):
            tasks = ["countdown3", "gsm8k", "arc"]
            if r["order"] == "reverse":
                tasks.reverse()
            cells = [] if key == "ablations" else [r[f"{t}_pass{k}_pct"] for t in tasks for k in (1, 8)]
            cells.extend(
                r[k]
                for k in (
                    "acc1_pct",
                    "acc8_pct",
                    "bwt1_pp",
                    "mbpp_pass1_pct",
                    "mbpp_pass8_pct",
                    "mbpp_entropy",
                    "mbpp_kl",
                )
                if r[k]
            )
            rows.append((r["configuration"], cells))
        total += compare(key, skip, rows)
    total += compare(
        "boot",
        2,
        [(r["comparison"], list(r.values())[1:]) for r in records(folder, "table5_bootstrap")],
    )
    print(f"Matched {total} numeric entries across Tables 1–5 at manuscript precision.")
