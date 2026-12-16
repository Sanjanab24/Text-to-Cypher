"""Summarize the one-shot financial holdout comparison from saved JSON reports."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def wilson(correct, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = correct / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (center - half), 100 * (center + half))


def metric(rows, key):
    correct = sum(bool(row[key]["exec_guided"]) for row in rows)
    lo, hi = wilson(correct, len(rows))
    return f"{correct}/{len(rows)} = {100*correct/len(rows):.1f}% (95% Wilson {lo:.1f}–{hi:.1f}%)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="aml_holdout_v1_raw")
    parser.add_argument("--repaired", default="aml_holdout_v1_repaired")
    args = parser.parse_args()
    raw = json.loads((ROOT / "results" / f"{args.raw}.json").read_text(encoding="utf-8"))
    repaired = json.loads((ROOT / "results" / f"{args.repaired}.json").read_text(encoding="utf-8"))
    if len(raw) != len(repaired) or [r["question"] for r in raw] != [r["question"] for r in repaired]:
        raise ValueError("Raw and repaired reports cover different questions")
    print(f"Financial holdout: {len(raw)} questions")
    print("Text-only baseline + execution:", metric(raw, "baseline"))
    print("Raw GAT + execution:         ", metric(raw, "gat"))
    print("GAT + repair + execution:    ", metric(repaired, "gat"))
    for label in ("category", "template_family"):
        print(f"\nBy {label}:")
        groups = defaultdict(list)
        for item in raw:
            groups[item[label]].append(item)
        for group, items in sorted(groups.items()):
            b = sum(i["baseline"]["exec_guided"] for i in items)
            g = sum(i["gat"]["exec_guided"] for i in items)
            print(f"  {group}: baseline {b}/{len(items)}, GAT {g}/{len(items)}")
    wins = sum(r["gat"]["exec_guided"] and not r["baseline"]["exec_guided"] for r in raw)
    losses = sum(r["baseline"]["exec_guided"] and not r["gat"]["exec_guided"] for r in raw)
    print(f"\nPaired raw GAT-only correct: {wins}; baseline-only correct: {losses}")
    print("Five questions share each template family; question-level intervals may be too narrow.")


if __name__ == "__main__":
    main()
