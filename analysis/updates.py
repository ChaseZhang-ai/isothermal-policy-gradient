"""Account for rollout batches separately from actual optimizer steps."""

import csv
from collections import defaultdict

from common import read, require


def from_logs(run, record):
    for stage, task in enumerate(record["task_seq"], 1):
        logs = record["logs"][f"t{stage}_{task}"]
        require([r["step"] for r in logs] == list(range(record["steps"])), run)
        require(all(type(r.get("skipped", False)) is bool for r in logs), run)
        skipped = sum(r.get("skipped", False) for r in logs)
        yield dict(run=run, stage=stage, task=task, rollout_batches=len(logs),
                   zero_advantage_batches=skipped, optimizer_updates=len(logs) - skipped)


def validate(rows, records):
    expected = {
        (tag, stage): (task, record["steps"])
        for tag, record in records.items()
        for stage, task in enumerate(record["task_seq"], 1)
    }
    totals = defaultdict(int)
    n_batches, skipped = 0, 0
    for row in rows:
        tag = row["run"]
        key = tag, int(row["stage"])
        task, batches = row["task"], int(row["rollout_batches"])
        require(expected.pop(key, None) == (task, batches), f"Duplicate or incorrect stage {key}")
        missing, updates = int(row["zero_advantage_batches"]), int(row["optimizer_updates"])
        require(missing >= 0 and updates >= 0 and updates + missing == batches, str(key))
        n_batches += batches
        skipped += missing
        totals[tag] += updates
    require(not expected and totals, "Incomplete update counts")
    return n_batches, skipped, min(totals.values()), max(totals.values())


def check_updates(data, *, archive):
    records = {p.stem: read(p) for p in sorted(data.glob("exp2_*.json"))}
    if archive:
        with (data / "update_counts.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = [r for tag, d in records.items() for r in from_logs(tag, d)]
    summary = validate(rows, records)
    if archive:
        require(summary == (3000, 250, 101, 150), "Archived update counts disagree with Appendix B")
    batches, skipped, lo, hi = summary
    print(f"{batches:,} rollout batches, {skipped} skipped. Optimizer updates per run: {lo}–{hi}.")
    return rows
