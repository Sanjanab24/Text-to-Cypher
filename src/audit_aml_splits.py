"""Check the frozen AML holdout for train/development overlap without model output."""

import argparse
import json
import hashlib
import re
from pathlib import Path

from aml_questions import AML_QUESTIONS
from make_aml_train import norm

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_HOLDOUT_SHA256 = "055AB0669180EE74586470A5DBB96A81ADB788912F3ACD56A83664CE68FF9925"


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def shape(cypher):
    text = norm(cypher)
    text = re.sub(r"'[^']*'", "'<value>'", text)
    return re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/processed/aml_train_v3.jsonl")
    args = parser.parse_args()
    train = read(ROOT / args.train)
    holdout_path = ROOT / "benchmarks/aml_holdout_v1.jsonl"
    holdout = read(holdout_path)
    digest = hashlib.sha256(holdout_path.read_bytes()).hexdigest().upper()
    dev = AML_QUESTIONS
    questions = {norm(row["question"]) for row in train + dev}
    queries = {norm(row["cypher"]) for row in train + dev}
    shapes = {shape(row["cypher"]) for row in train + dev}
    exact_q = [row["id"] for row in holdout if norm(row["question"]) in questions]
    exact_c = [row["id"] for row in holdout if norm(row["cypher"]) in queries]
    shared_shape = [row["id"] for row in holdout if shape(row["cypher"]) in shapes]
    duplicate_q = len(holdout) - len({norm(row["question"]) for row in holdout})
    duplicate_train = len(train) - len({(norm(row["question"]), norm(row["cypher"])) for row in train})
    print(f"train={len(train)} dev={len(dev)} holdout={len(holdout)} ({args.train})")
    print(f"exact question overlap: {len(exact_q)} {exact_q[:10]}")
    print(f"exact Cypher overlap: {len(exact_c)} {exact_c[:10]}")
    print(f"shared Cypher shapes with training/development: {len(shared_shape)} {shared_shape[:10]}")
    print(f"duplicate holdout questions: {duplicate_q}")
    print(f"duplicate training pairs: {duplicate_train}")
    print(f"frozen benchmark SHA-256 matches: {digest == EXPECTED_HOLDOUT_SHA256}")
    if exact_q or exact_c or shared_shape or duplicate_q or duplicate_train or digest != EXPECTED_HOLDOUT_SHA256:
        raise SystemExit("AML holdout split audit failed")


if __name__ == "__main__":
    main()
