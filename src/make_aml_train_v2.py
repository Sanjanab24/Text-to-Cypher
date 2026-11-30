"""Create a class-balanced AML adaptation set without modifying the original data.

The original data/processed/aml_train.jsonl remains the baseline. This script performs
deterministic category-balanced resampling into data/processed/aml_train_v2.jsonl so
the GAT sees complex retrieval and aggregation patterns as often as simpler queries.
It never reads or writes the locked AML test set.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data/processed/aml_train.jsonl"
DEFAULT_OUT = ROOT / "data/processed/aml_train_v2.jsonl"
CATEGORIES = ["Simple_Retrieval", "Simple_Aggregation", "Evaluation_query",
              "Complex_Retrieval", "Complex_Aggregation"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_category", type=int, default=400)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if args.per_category < 1:
        ap.error("--per_category must be positive")

    groups = defaultdict(list)
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pair = json.loads(line)
            groups[pair["category"]].append(pair)
    missing = [category for category in CATEGORIES if not groups[category]]
    if missing:
        raise ValueError(f"source data has no examples for: {', '.join(missing)}")

    rng = random.Random(args.seed)
    output = []
    for category in CATEGORIES:
        rows = groups[category]
        selected = (rng.sample(rows, args.per_category) if len(rows) >= args.per_category
                    else [rng.choice(rows) for _ in range(args.per_category)])
        for ordinal, pair in enumerate(selected):
            item = dict(pair)
            item["id"] = f"aml_v2_{category.lower()}_{ordinal:04d}"
            item["split"] = "aml_train_v2"
            output.append(item)
    rng.shuffle(output)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for item in output:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {len(output)} examples to {args.out}")
    for category in CATEGORIES:
        print(f"{category}: {args.per_category}")


if __name__ == "__main__":
    main()
