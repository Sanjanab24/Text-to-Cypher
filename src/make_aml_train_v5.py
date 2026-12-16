"""Build focused financial examples for a v6 GAT continuation.

The previously scored 100-question benchmark is development evidence now.
This generator uses its *failure types* (direction, filters, aggregates, and
ordering), but excludes its exact questions and gold queries. Any v6 result
needs a newly frozen benchmark for a final held-out claim.
"""

import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path

from aml_questions import AML_QUESTIONS
from make_aml_train import norm
from make_aml_train_v3 import values

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data/processed/aml_train_v4_focus.jsonl"
VALUES_SOURCE = ROOT / "data/processed/aml_train_v3.jsonl"
OLD_HOLDOUT = ROOT / "benchmarks/aml_holdout_v1.jsonl"
OUTPUT = ROOT / "data/processed/aml_train_v5_focus.jsonl"
T = "MATCH ()-[t:TRANSFERRED_TO]->()"


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def definitions(v):
    currencies = v["currencies"]
    formats = v["formats"]
    patterns = v["patterns"]
    amounts = (1000, 10000, 100000)
    return [
        ("changed_currency_formats", "Simple_Retrieval",
         ["Which transfer formats were used when {cur} payments arrived in another currency?",
          "List distinct payment methods for {cur} transfers converted into a different currency."],
         T + " WHERE t.payment_currency = '{cur}' AND t.payment_currency <> t.receiving_currency "
         "RETURN DISTINCT t.payment_format", [dict(cur=c) for c in currencies]),
        ("recent_transfer_ids", "Simple_Retrieval",
         ["Show the {n} latest transfer IDs made by {fmt}.",
          "For {fmt} payments, return {n} transaction IDs in reverse time order."],
         T + " WHERE t.payment_format = '{fmt}' WITH t ORDER BY t.timestamp DESC, "
         "t.transaction_id DESC LIMIT {n} RETURN t.transaction_id",
         [dict(fmt=f, n=n) for f, n in itertools.product(formats, (3, 7, 10))]),
        ("recipient_bank_count", "Simple_Aggregation",
         ["Count distinct recipient banks for transfers paid using {cur}.",
          "How many unique banks held receiving accounts for {cur} payments?"],
         "MATCH ()-[t:TRANSFERRED_TO]->(:Account)-[:HELD_AT]->(b:Bank) "
         "WHERE t.payment_currency = '{cur}' RETURN count(DISTINCT b)",
         [dict(cur=c) for c in currencies]),
        ("received_sum_pattern_format", "Simple_Aggregation",
         ["Total the amount received through {fmt} transfers following {pattern}.",
          "For {pattern} payments via {fmt}, give the sum received."],
         T + " WHERE t.laundering_pattern = '{pattern}' AND t.payment_format = '{fmt}' "
         "RETURN sum(t.amount_received)",
         [dict(pattern=p, fmt=f) for p, f in itertools.product(patterns, formats)]),
        ("converted_paid_average", "Simple_Aggregation",
         ["What is the average paid amount for {fmt} payments converted into another currency?",
          "Find the mean amount paid by {fmt} transfers where payment and receipt currencies differ."],
         T + " WHERE t.payment_format = '{fmt}' AND t.payment_currency <> t.receiving_currency "
         "RETURN avg(t.amount_paid)", [dict(fmt=f) for f in formats]),
        ("flagged_sender_entities", "Complex_Retrieval",
         ["Show the first {n} sending entity names for flagged {fmt} transfers, alphabetically.",
          "List {n} distinct entities whose accounts sent laundering transfers by {fmt}."],
         "MATCH (e:Entity)-[:OWNS]->(:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.is_laundering AND t.payment_format = '{fmt}' "
         "RETURN DISTINCT e.name ORDER BY e.name LIMIT {n}",
         [dict(fmt=f, n=n) for f, n in itertools.product(formats, (5, 10, 25))]),
        ("recipient_banks_pattern_currency", "Complex_Retrieval",
         ["Alphabetically list up to {n} receiving banks for {pattern} transfers paid in {cur}.",
          "For {pattern} payments using {cur}, which {n} recipient bank names come first?"],
         "MATCH ()-[t:TRANSFERRED_TO]->(:Account)-[:HELD_AT]->(b:Bank) "
         "WHERE t.laundering_pattern = '{pattern}' AND t.payment_currency = '{cur}' "
         "RETURN DISTINCT b.name ORDER BY b.name LIMIT {n}",
         [dict(pattern=p, cur=c, n=n) for p, c, n in
          itertools.product(patterns, currencies, (5, 10))]),
        ("international_format_ids", "Complex_Retrieval",
         ["List the first {n} transaction IDs for {fmt} transfers between banks in different countries.",
          "For cross-border {fmt} payments, return {n} IDs sorted ascending."],
         "MATCH (b1:Bank)<-[:HELD_AT]-(:Account)-[t:TRANSFERRED_TO]->"
         "(:Account)-[:HELD_AT]->(b2:Bank) "
         "WHERE t.payment_format = '{fmt}' AND b1.country <> b2.country "
         "RETURN t.transaction_id ORDER BY t.transaction_id LIMIT {n}",
         [dict(fmt=f, n=n) for f, n in itertools.product(formats, (5, 15, 25))]),
        ("large_sender_accounts", "Complex_Retrieval",
         ["Give up to {n} distinct sender account numbers for {fmt} transfers above {amount} paid.",
          "List the first {n} sending accounts with {fmt} payments exceeding {amount}."],
         "MATCH (a:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.payment_format = '{fmt}' AND t.amount_paid > {amount} "
         "RETURN DISTINCT a.account_number AS account ORDER BY account LIMIT {n}",
         [dict(fmt=f, amount=a, n=n) for f, a, n in
          itertools.product(formats, amounts, (5, 15))]),
        ("top_recipient_banks", "Complex_Aggregation",
         ["Rank the top {n} recipient banks for {fmt} by total received amount.",
          "Which {n} banks received the most money via {fmt}? Include each total."],
         "MATCH ()-[t:TRANSFERRED_TO]->(:Account)-[:HELD_AT]->(b:Bank) "
         "WHERE t.payment_format = '{fmt}' "
         "RETURN b.name, sum(t.amount_received) AS total "
         "ORDER BY total DESC, b.name LIMIT {n}",
         [dict(fmt=f, n=n) for f, n in itertools.product(formats, (5, 10))]),
    ]


def build(old_count=500, per_family=80, seed=47):
    old = load_jsonl(SOURCE)
    value_rows = load_jsonl(VALUES_SOURCE)
    excluded = AML_QUESTIONS + load_jsonl(OLD_HOLDOUT)
    excluded_q = {norm(row["question"]) for row in excluded}
    excluded_c = {norm(row["cypher"]) for row in excluded}
    v = {"currencies": values(value_rows, "t.payment_currency"),
         "formats": values(value_rows, "t.payment_format"),
         "patterns": values(value_rows, "t.laundering_pattern")}
    if any(not x for x in v.values()):
        raise ValueError("Financial values are missing from the source training file")
    rng = random.Random(seed)
    seen = {(norm(row["question"]), norm(row["cypher"])) for row in old}
    fresh = []
    for family, category, wordings, cypher, slots in definitions(v):
        candidates = list(itertools.product(wordings, slots))
        rng.shuffle(candidates)
        added = 0
        for wording, slot in candidates:
            question, query = wording.format(**slot), cypher.format(**slot)
            key = (norm(question), norm(query))
            if key in seen or key[0] in excluded_q or key[1] in excluded_c:
                continue
            seen.add(key)
            fresh.append({"id": f"aml_v5_{family}_{len(fresh):04d}", "graph": "aml",
                          "database": "aml", "category": category, "question": question,
                          "cypher": query, "verified": False, "split": "aml_train_v5",
                          "template_family": family})
            added += 1
            if added >= per_family:
                break
    selected_old = rng.sample(old, min(old_count, len(old)))
    rows = selected_old + fresh
    rng.shuffle(rows)
    return rows, fresh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--old_count", type=int, default=500)
    parser.add_argument("--per_family", type=int, default=80)
    args = parser.parse_args()
    if args.old_count < 0 or args.per_family < 1:
        parser.error("--old_count must be nonnegative and --per_family must be positive")
    rows, fresh = build(args.old_count, args.per_family)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} pairs to {args.out} ({len(fresh)} new)")
    print("New pairs by category:", dict(Counter(row["category"] for row in fresh)))
    print("New pairs by family:", dict(Counter(row["template_family"] for row in fresh)))


if __name__ == "__main__":
    main()
