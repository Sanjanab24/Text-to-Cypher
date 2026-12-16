"""Draft a new financial benchmark for verification before v6 evaluation.

This file is generated from new query families, not the v1 model predictions.
The output is a draft until all gold queries execute and return rows on Neo4j.
Freeze and hash the verified output before inspecting v6 predictions on it.
"""

import argparse
import json
import random
from pathlib import Path

from make_aml_train_v3 import values

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data/processed/aml_train_v3.jsonl"
OUTPUT = ROOT / "benchmarks/aml_holdout_v2_draft.jsonl"
T = "MATCH ()-[t:TRANSFERRED_TO]->()"


def families(v):
    c, f, p = v["currencies"], v["formats"], v["patterns"]
    return [
        ("flagged_conversions_by_format", "Simple_Aggregation",
         "How many laundering-flagged {fmt} transfers converted currencies?",
         T + " WHERE t.is_laundering AND t.payment_format = '{fmt}' "
         "AND t.payment_currency <> t.receiving_currency RETURN count(t)",
         [dict(fmt=x) for x in f]),
        ("recipient_entity_count_paid_currency", "Simple_Aggregation",
         "How many unique entities received transfers paid in {cur}?",
         "MATCH (e:Entity)-[:OWNS]->(:Account)<-[t:TRANSFERRED_TO]-() "
         "WHERE t.payment_currency = '{cur}' RETURN count(DISTINCT e)",
         [dict(cur=x) for x in c]),
        ("sender_bank_count_pattern", "Simple_Aggregation",
         "Count distinct sending banks involved in {pattern} transfers.",
         "MATCH (b:Bank)<-[:HELD_AT]-(:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.laundering_pattern = '{pattern}' RETURN count(DISTINCT b)",
         [dict(pattern=x) for x in p]),
        ("recent_flagged_format_ids", "Complex_Retrieval",
         "Give five latest transaction IDs for flagged {fmt} payments.",
         T + " WHERE t.is_laundering AND t.payment_format = '{fmt}' "
         "WITH t ORDER BY t.timestamp DESC, t.transaction_id DESC LIMIT 5 "
         "RETURN t.transaction_id",
         [dict(fmt=x) for x in f if x not in ("Wire", "Reinvestment")]),
        ("top_sender_banks_format", "Complex_Aggregation",
         "Which five banks sent the most {fmt} transfers? Return names and counts.",
         "MATCH (b:Bank)<-[:HELD_AT]-(:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.payment_format = '{fmt}' RETURN b.name, count(t) AS n "
         "ORDER BY n DESC, b.name LIMIT 5", [dict(fmt=x) for x in f]),
        ("cross_border_paid_total_format", "Complex_Aggregation",
         "How much was paid in total by {fmt} transfers between banks in different countries?",
         "MATCH (b1:Bank)<-[:HELD_AT]-(:Account)-[t:TRANSFERRED_TO]->"
         "(:Account)-[:HELD_AT]->(b2:Bank) "
         "WHERE t.payment_format = '{fmt}' AND b1.country <> b2.country "
         "RETURN sum(t.amount_paid)", [dict(fmt=x) for x in f]),
        ("large_recipient_accounts_currency", "Complex_Retrieval",
         "List the first ten recipient account numbers for transfers paid in {cur} "
         "where more than 10000 was received.",
         "MATCH ()-[t:TRANSFERRED_TO]->(a:Account) "
         "WHERE t.payment_currency = '{cur}' AND t.amount_received > 10000 "
         "RETURN DISTINCT a.account_number AS account ORDER BY account LIMIT 10",
         [dict(cur=x) for x in c]),
        ("cross_border_patterns_currency", "Complex_Retrieval",
         "Which laundering patterns occurred in cross-border transfers paid in {cur}?",
         "MATCH (b1:Bank)<-[:HELD_AT]-(:Account)-[t:TRANSFERRED_TO]->"
         "(:Account)-[:HELD_AT]->(b2:Bank) "
         "WHERE t.payment_currency = '{cur}' AND b1.country <> b2.country "
         "AND t.laundering_pattern IS NOT NULL RETURN DISTINCT t.laundering_pattern",
         [dict(cur=x) for x in ("Shekel", "Yuan", "Euro", "UK Pound", "Ruble") if x in c]),
        ("received_totals_by_bank_country", "Complex_Aggregation",
         "For {fmt} transfers, total received amounts by recipient bank country.",
         "MATCH ()-[t:TRANSFERRED_TO]->(:Account)-[:HELD_AT]->(b:Bank) "
         "WHERE t.payment_format = '{fmt}' "
         "RETURN b.country, sum(t.amount_received)", [dict(fmt=x) for x in f]),
        ("paid_currency_counts_by_format", "Complex_Aggregation",
         "Among {fmt} transfers, how many were paid in each currency?",
         T + " WHERE t.payment_format = '{fmt}' "
         "RETURN t.payment_currency, count(t)", [dict(fmt=x) for x in f]),
    ]


def build(seed=59):
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line]
    v = {"currencies": values(rows, "t.payment_currency"),
         "formats": values(rows, "t.payment_format"),
         "patterns": values(rows, "t.laundering_pattern")}
    rng = random.Random(seed)
    output = []
    for family, category, wording, cypher, slots in families(v):
        selected = rng.sample(slots, 5)
        for j, slot in enumerate(selected):
            output.append({"id": f"aml_v2_{family}_{j}", "graph": "aml", "database": "aml",
                           "category": category, "template_family": family,
                           "question": wording.format(**slot), "cypher": cypher.format(**slot)})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Draft already exists: {args.out}")
    draft = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in draft:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(draft)} unverified draft questions to {args.out}")
