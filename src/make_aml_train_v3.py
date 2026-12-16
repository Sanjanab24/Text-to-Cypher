"""Build unique, compositional financial adaptation pairs from existing graph values.

This keeps the original training pairs and adds new multi-condition and multi-hop
families. It does not resample rows to reach a target count. All values come from
the original training file, which excluded the named development-set examples.
The output is synthetic and must not be described as independently annotated.
"""

import argparse
import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path

from aml_questions import AML_QUESTIONS
from make_aml_train import norm

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data/processed/aml_train.jsonl"
OUTPUT = ROOT / "data/processed/aml_train_v3.jsonl"
T = "MATCH ()-[t:TRANSFERRED_TO]->()"


def values(rows, property_name):
    pattern = re.compile(rf"\b{re.escape(property_name)}\s*=\s*'([^']+)'", re.I)
    return sorted({match.group(1) for row in rows
                   for match in pattern.finditer(row["cypher"])})


def families(v):
    currencies = v["payment_currency"]
    receiving = v["receiving_currency"]
    formats = v["payment_format"]
    patterns = v["laundering_pattern"]
    amounts = (1000, 10000, 100000, 1000000)
    return [
        ("distinct_senders_by_currency", "Simple_Aggregation",
         "How many different accounts sent transfers paid in {cur}?",
         "MATCH (a:Account)-[t:TRANSFERRED_TO]->() WHERE t.payment_currency = '{cur}' "
         "RETURN count(DISTINCT a)", [{"cur": c} for c in currencies]),
        ("distinct_receivers_by_currency", "Simple_Aggregation",
         "Count the unique accounts that received transfers in {cur}.",
         "MATCH ()-[t:TRANSFERRED_TO]->(a:Account) WHERE t.receiving_currency = '{cur}' "
         "RETURN count(DISTINCT a)", [{"cur": c} for c in receiving]),
        ("average_paid_by_format_currency", "Simple_Aggregation",
         "What was the average amount paid in {cur} using {fmt}?",
         T + " WHERE t.payment_currency = '{cur}' AND t.payment_format = '{fmt}' "
         "RETURN avg(t.amount_paid)",
         [dict(cur=c, fmt=f) for c, f in itertools.product(currencies, formats)]),
        ("largest_received_by_format_currency", "Simple_Aggregation",
         "What is the largest amount received in {cur} via {fmt} transfers?",
         T + " WHERE t.receiving_currency = '{cur}' AND t.payment_format = '{fmt}' "
         "RETURN max(t.amount_received)",
         [dict(cur=c, fmt=f) for c, f in itertools.product(receiving, formats)]),
        ("format_currency_threshold", "Complex_Retrieval",
         "Give transaction IDs paid in {cur} by {fmt} for more than {amount}.",
         T + " WHERE t.payment_currency = '{cur}' AND t.payment_format = '{fmt}' "
         "AND t.amount_paid > {amount} RETURN t.transaction_id",
         [dict(cur=c, fmt=f, amount=a) for c, f, a in
          itertools.product(currencies, formats, amounts)]),
        ("pattern_currency_transfers", "Complex_Retrieval",
         "Which transaction IDs follow {pattern} and were paid in {cur}?",
         T + " WHERE t.laundering_pattern = '{pattern}' AND t.payment_currency = '{cur}' "
         "RETURN t.transaction_id",
         [dict(pattern=p, cur=c) for p, c in itertools.product(patterns, currencies)]),
        ("laundering_receivers_by_currency", "Complex_Retrieval",
         "List account numbers that received a flagged transfer in {cur}.",
         "MATCH ()-[t:TRANSFERRED_TO]->(a:Account) WHERE t.is_laundering "
         "AND t.receiving_currency = '{cur}' RETURN DISTINCT a.account_number",
         [{"cur": c} for c in receiving]),
        ("sender_banks_by_currency_format", "Complex_Retrieval",
         "Name the banks whose accounts sent {fmt} transfers paid in {cur}.",
         "MATCH (b:Bank)<-[:HELD_AT]-(:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.payment_format = '{fmt}' AND t.payment_currency = '{cur}' "
         "RETURN DISTINCT b.name",
         [dict(cur=c, fmt=f) for c, f in itertools.product(currencies, formats)]),
        ("formats_by_currency", "Complex_Aggregation",
         "For transfers paid in {cur}, give the count for each payment format.",
         T + " WHERE t.payment_currency = '{cur}' "
         "RETURN t.payment_format, count(t)", [{"cur": c} for c in currencies]),
        ("received_amount_by_format", "Complex_Aggregation",
         "For {fmt} transfers, total the received amount by receiving currency.",
         T + " WHERE t.payment_format = '{fmt}' "
         "RETURN t.receiving_currency, sum(t.amount_received)",
         [{"fmt": f} for f in formats]),
        ("distinct_senders_by_pattern", "Complex_Aggregation",
         "Within {pattern}, count unique sending accounts per payment currency.",
         "MATCH (a:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.laundering_pattern = '{pattern}' "
         "RETURN t.payment_currency, count(DISTINCT a)",
         [{"pattern": p} for p in patterns]),
        ("laundering_amount_by_format_currency", "Complex_Aggregation",
         "For flagged {fmt} transfers, total the paid amount per payment currency.",
         T + " WHERE t.is_laundering AND t.payment_format = '{fmt}' "
         "RETURN t.payment_currency, sum(t.amount_paid)",
         [{"fmt": f} for f in formats]),
        ("currency_totals_by_format", "Complex_Aggregation",
         "In {fmt} transfers paid in {cur}, total the amount received by receiving currency.",
         T + " WHERE t.payment_format = '{fmt}' AND t.payment_currency = '{cur}' "
         "RETURN t.receiving_currency, sum(t.amount_received)",
         [dict(cur=c, fmt=f) for c, f in itertools.product(currencies, formats)]),
        ("format_counts_by_pattern_currency", "Complex_Aggregation",
         "For {pattern} transfers paid in {cur}, count transactions per payment format.",
         T + " WHERE t.laundering_pattern = '{pattern}' AND t.payment_currency = '{cur}' "
         "RETURN t.payment_format, count(t)",
         [dict(cur=c, pattern=p) for c, p in itertools.product(currencies, patterns)]),
        ("senders_by_format_currency", "Complex_Aggregation",
         "For {fmt} transfers paid in {cur}, count distinct sending accounts by receiving currency.",
         "MATCH (a:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.payment_format = '{fmt}' AND t.payment_currency = '{cur}' "
         "RETURN t.receiving_currency, count(DISTINCT a)",
         [dict(cur=c, fmt=f) for c, f in itertools.product(currencies, formats)]),
        ("pattern_amounts_by_format", "Complex_Aggregation",
         "In {fmt} transfers received in {cur}, sum paid amounts per laundering pattern.",
         T + " WHERE t.payment_format = '{fmt}' AND t.receiving_currency = '{cur}' "
         "AND t.laundering_pattern IS NOT NULL "
         "RETURN t.laundering_pattern, sum(t.amount_paid)",
         [dict(cur=c, fmt=f) for c, f in itertools.product(receiving, formats)]),
        ("recipient_banks_by_currency", "Simple_Retrieval",
         "Which banks received transfers in {cur}? Give unique bank names.",
         "MATCH ()-[t:TRANSFERRED_TO]->(:Account)-[:HELD_AT]->(b:Bank) "
         "WHERE t.receiving_currency = '{cur}' RETURN DISTINCT b.name",
         [{"cur": c} for c in receiving]),
        ("sending_entity_types_by_format", "Simple_Retrieval",
         "Which kinds of entities sent {fmt} transfers?",
         "MATCH (e:Entity)-[:OWNS]->(:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.payment_format = '{fmt}' RETURN DISTINCT e.entity_type",
         [{"fmt": f} for f in formats]),
        ("recipient_currencies_by_format_paid_currency", "Simple_Retrieval",
         "Which receiving currencies occurred when {fmt} transfers were paid in {cur}?",
         T + " WHERE t.payment_format = '{fmt}' AND t.payment_currency = '{cur}' "
         "RETURN DISTINCT t.receiving_currency",
         [dict(cur=c, fmt=f) for c, f in itertools.product(currencies, formats)]),
    ]


def build(source, seed=23, per_family=80):
    original = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line]
    v = {name: values(original, "t." + name) for name in
         ("payment_currency", "receiving_currency", "payment_format", "laundering_pattern")}
    missing = [name for name, items in v.items() if not items]
    if missing:
        raise ValueError(f"No training values for: {', '.join(missing)}")
    dev_q = {norm(item["question"]) for item in AML_QUESTIONS}
    dev_c = {norm(item["cypher"]) for item in AML_QUESTIONS}
    seen = {(norm(item["question"]), norm(item["cypher"])) for item in original}
    output = [dict(item, template_family=item["id"].split("_")[2]) for item in original]
    rng = random.Random(seed)
    for family, category, wording, query, slots in families(v):
        rng.shuffle(slots)
        for slot in slots[:per_family]:
            question, cypher = wording.format(**slot), query.format(**slot)
            key = (norm(question), norm(cypher))
            if key in seen or key[0] in dev_q or key[1] in dev_c:
                continue
            seen.add(key)
            output.append({"id": f"aml_v3_{family}_{len(output):04d}", "graph": "aml",
                           "database": "aml", "category": category, "question": question,
                           "cypher": cypher, "verified": False, "split": "aml_train_v3",
                           "template_family": family})
    rng.shuffle(output)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--per_family", type=int, default=80)
    args = parser.parse_args()
    if args.per_family < 1:
        parser.error("--per_family must be positive")
    rows = build(SOURCE, per_family=args.per_family)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for item in rows:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} unique training pairs to {args.out}")
    print("Categories:", dict(Counter(row["category"] for row in rows)))
    print("New families:", len({row["template_family"] for row in rows if row["split"] == "aml_train_v3"}))


if __name__ == "__main__":
    main()
