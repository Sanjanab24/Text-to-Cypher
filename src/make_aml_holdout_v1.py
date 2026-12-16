"""Freeze a new AML benchmark before the v4 model is trained.

The 20 question families below were written separately from the synthetic
training families. Five distinct value combinations per family produce 100
questions. Gold Cypher still needs live Neo4j verification before scoring.
Do not edit the output after model predictions have been inspected.
"""

import itertools
import json
import random
import re
from pathlib import Path

from aml_questions import AML_QUESTIONS
from make_aml_train import norm
from make_aml_train_v3 import values

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data/processed/aml_train.jsonl"
OUTPUT = ROOT / "benchmarks/aml_holdout_v1.jsonl"
T = "MATCH ()-[t:TRANSFERRED_TO]->()"


def families(v):
    c, r, f, p = (v[k] for k in
                  ("payment_currency", "receiving_currency", "payment_format", "laundering_pattern"))
    cf = [dict(cur=x, fmt=y) for x, y in itertools.product(c, f)]
    pf = [dict(pattern=x, fmt=y) for x, y in itertools.product(p, f)]
    pf_observed = [dict(pattern=x, fmt="ACH") for x in p]
    flagged_formats = [x for x in ("ACH", "Cheque", "Credit Card", "Cash", "Bitcoin") if x in f]
    cross_country_formats = [x for x in f if x != "Reinvestment"]
    cp = [dict(cur=x, pattern=y) for x, y in itertools.product(c, p)]
    return [
        # Retrieval uses distinct paths, cross-field filters, or ranked results.
        ("formats_cross_currency", "Simple_Retrieval",
         "Name the payment methods used when {cur} was paid but a different currency arrived.",
         T + " WHERE t.payment_currency = '{cur}' AND t.payment_currency <> t.receiving_currency "
         "RETURN DISTINCT t.payment_format", [{"cur": x} for x in c]),
        ("recent_ids_by_format", "Simple_Retrieval",
         "Give the five most recent transaction IDs for {fmt} payments.",
         T + " WHERE t.payment_format = '{fmt}' "
         "WITH t ORDER BY t.timestamp DESC, t.transaction_id DESC LIMIT 5 RETURN t.transaction_id",
         [{"fmt": x} for x in f]),
        ("payment_currencies_for_pattern_format", "Simple_Retrieval",
         "List payment currencies present among {pattern} transfers made by {fmt}.",
         T + " WHERE t.laundering_pattern = '{pattern}' AND t.payment_format = '{fmt}' "
         "RETURN DISTINCT t.payment_currency", pf_observed),
        ("receiving_currencies_above_threshold", "Simple_Retrieval",
         "What receiving currencies occur when over {amount} was paid in {cur}?",
         T + " WHERE t.payment_currency = '{cur}' AND t.amount_paid > {amount} "
         "RETURN DISTINCT t.receiving_currency",
         [dict(cur=x, amount=y) for x, y in itertools.product(c, (100, 1000, 10000))]),
        # Counts and scalar aggregates use combinations absent from the new training families.
        ("cross_currency_count_by_format", "Simple_Aggregation",
         "How many {fmt} transfers changed currency between payment and receipt?",
         T + " WHERE t.payment_format = '{fmt}' AND t.payment_currency <> t.receiving_currency "
         "RETURN count(t)", [{"fmt": x} for x in f]),
        ("unique_receiving_banks_by_currency", "Simple_Aggregation",
         "How many different banks received transfers paid in {cur}?",
         "MATCH ()-[t:TRANSFERRED_TO]->(:Account)-[:HELD_AT]->(b:Bank) "
         "WHERE t.payment_currency = '{cur}' RETURN count(DISTINCT b)", [{"cur": x} for x in c]),
        ("received_total_by_pattern_format", "Simple_Aggregation",
         "Across {pattern} transfers made via {fmt}, how much was received altogether?",
         T + " WHERE t.laundering_pattern = '{pattern}' AND t.payment_format = '{fmt}' "
         "RETURN sum(t.amount_received)", pf),
        ("average_changed_currency_by_format", "Simple_Aggregation",
         "For {fmt} transfers that changed currency, what was the mean amount paid?",
         T + " WHERE t.payment_format = '{fmt}' AND t.payment_currency <> t.receiving_currency "
         "RETURN avg(t.amount_paid)", [{"fmt": x} for x in f]),
        # Named lookups use values that exist in the source graph.
        ("bank_account_count", "Evaluation_query",
         "How many accounts belong to the bank called '{bank}'?",
         "MATCH (a:Account)-[:HELD_AT]->(b:Bank {{name: '{bank}'}}) RETURN count(a)",
         [{"bank": x} for x in v["banks"]]),
        ("account_owner_type", "Evaluation_query",
         "What type of entity owns account number '{account}'?",
         "MATCH (e:Entity)-[:OWNS]->(:Account {{account_number: '{account}'}}) "
         "RETURN e.entity_type", [{"account": x} for x in v["accounts"]]),
        ("entity_account_count", "Evaluation_query",
         "How many accounts does '{entity}' own?",
         "MATCH (e:Entity {{name: '{entity}'}})-[:OWNS]->(a:Account) RETURN count(a)",
         [{"entity": x} for x in v["entities"]]),
        ("bank_crypto_and_country", "Evaluation_query",
         "For '{bank}', return its country and crypto-bank flag.",
         "MATCH (b:Bank {{name: '{bank}'}}) RETURN b.country, b.is_crypto",
         [{"bank": x} for x in v["banks"]]),
        # Multi-hop and conditional retrieval.
        ("flagged_sender_entities_by_format", "Complex_Retrieval",
         "Name up to twenty entities whose accounts sent flagged transfers using {fmt}.",
         "MATCH (e:Entity)-[:OWNS]->(:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.is_laundering AND t.payment_format = '{fmt}' "
         "RETURN DISTINCT e.name ORDER BY e.name LIMIT 20",
         [{"fmt": x} for x in flagged_formats]),
        ("recipient_banks_by_pattern_currency", "Complex_Retrieval",
         "Give up to twenty recipient banks for {pattern} transfers paid in {cur}.",
         "MATCH ()-[t:TRANSFERRED_TO]->(:Account)-[:HELD_AT]->(b:Bank) "
         "WHERE t.laundering_pattern = '{pattern}' AND t.payment_currency = '{cur}' "
         "RETURN DISTINCT b.name ORDER BY b.name LIMIT 20", cp),
        ("cross_country_format_ids", "Complex_Retrieval",
         "Give ten IDs of {fmt} transfers sent between banks in different countries.",
         "MATCH (b1:Bank)<-[:HELD_AT]-(:Account)-[t:TRANSFERRED_TO]->(:Account)-[:HELD_AT]->(b2:Bank) "
         "WHERE t.payment_format = '{fmt}' AND b1.country <> b2.country "
         "RETURN t.transaction_id ORDER BY t.transaction_id LIMIT 10",
         [{"fmt": x} for x in cross_country_formats]),
        ("large_sender_accounts_by_format", "Complex_Retrieval",
         "List up to ten accounts that sent {fmt} transfers larger than {amount}.",
         "MATCH (a:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.payment_format = '{fmt}' AND t.amount_paid > {amount} "
         "RETURN DISTINCT a.account_number AS account ORDER BY account LIMIT 10",
         [dict(fmt=x, amount=y) for x, y in itertools.product(f, (1000, 10000, 100000))]),
        # Ranked and grouped multi-hop aggregation.
        ("top_senders_by_currency", "Complex_Aggregation",
         "Which three entities sent the most transfers paid in {cur}? Return names and counts.",
         "MATCH (e:Entity)-[:OWNS]->(:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.payment_currency = '{cur}' "
         "RETURN e.name, count(t) AS n ORDER BY n DESC, e.name LIMIT 3", [{"cur": x} for x in c]),
        ("top_recipient_banks_by_format", "Complex_Aggregation",
         "Which three banks received the largest total amount via {fmt}?",
         "MATCH ()-[t:TRANSFERRED_TO]->(:Account)-[:HELD_AT]->(b:Bank) "
         "WHERE t.payment_format = '{fmt}' "
         "RETURN b.name, sum(t.amount_received) AS total ORDER BY total DESC, b.name LIMIT 3",
         [{"fmt": x} for x in f]),
        ("attempts_by_pattern_currency", "Complex_Aggregation",
         "For {pattern} transfers, count distinct attempts per payment currency.",
         T + " WHERE t.laundering_pattern = '{pattern}' "
         "RETURN t.payment_currency, count(DISTINCT t.attempt_id)",
         [{"pattern": x} for x in p]),
        ("daily_flagged_format", "Complex_Aggregation",
         "For flagged {fmt} transfers, give daily counts ordered by date.",
         T + " WHERE t.is_laundering AND t.payment_format = '{fmt}' "
         "RETURN date(t.timestamp) AS day, count(t) ORDER BY day",
         [{"fmt": x} for x in flagged_formats]),
    ]


def build(source, seed=42):
    original = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line]
    v = {name: values(original, "t." + name) for name in
         ("payment_currency", "receiving_currency", "payment_format", "laundering_pattern")}
    for name in ("banks", "entities", "accounts"):
        if name == "banks":
            pattern = re.compile(r"\bBank\s*\{\{?name:\s*'([^']+)'", re.I)
        elif name == "entities":
            pattern = re.compile(r"\bEntity\s*\{\{?name:\s*'([^']+)'", re.I)
        else:
            pattern = re.compile(r"\bAccount\s*\{\{?account_number:\s*'([^']+)'", re.I)
        v[name] = sorted({value for row in original for value in pattern.findall(row["cypher"])})
    missing = [name for name, items in v.items() if len(items) < 5]
    if missing:
        raise ValueError(f"Need at least five source values for: {', '.join(missing)}")
    old_dev = {norm(item["question"]) for item in AML_QUESTIONS}
    old_train = {norm(item["question"]) for item in original}
    rng = random.Random(seed)
    output = []
    for family, category, wording, query, slots in families(v):
        rng.shuffle(slots)
        picked = []
        for slot in slots:
            question = wording.format(**slot)
            if norm(question) in old_dev or norm(question) in old_train:
                continue
            picked.append((question, query.format(**slot)))
            if len(picked) == 5:
                break
        if len(picked) != 5:
            raise ValueError(f"Insufficient distinct items for {family}")
        for question, cypher in picked:
            output.append({"id": f"aml_holdout_v1_{len(output):03d}", "graph": "aml",
                           "database": "aml", "category": category,
                           "template_family": family, "question": question,
                           "cypher": cypher, "verified": False, "split": "aml_holdout_v1"})
    return output


def main():
    rows = build(SOURCE)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Frozen {len(rows)} questions from 20 families at {OUTPUT}")
    print("Gold queries still require Neo4j verification before model scoring.")


if __name__ == "__main__":
    main()
