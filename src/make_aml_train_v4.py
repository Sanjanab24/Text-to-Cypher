"""Add targeted, unique financial examples for GAT v5 development.

The new families address errors observed on the 55-question development set:
stored string values, numeric magnitudes, schema traversal direction, and
distinct attempt aggregation. The frozen 100-question holdout is never read
for example generation and must remain unscored until model selection ends.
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
from make_aml_train_v3 import values

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data/processed/aml_train_v3.jsonl"
OUTPUT = ROOT / "data/processed/aml_train_v4.jsonl"
FOCUS_OUTPUT = ROOT / "data/processed/aml_train_v4_focus.jsonl"
T = "MATCH ()-[t:TRANSFERRED_TO]->()"


def countries(rows):
    pattern = re.compile(r"\bcountry\s*:\s*'([^']+)'", re.I)
    return sorted({country for row in rows for country in pattern.findall(row["cypher"])})


def families(v):
    cur, fmt, pat, country = (v[k] for k in ("currencies", "formats", "patterns", "countries"))
    typ = ["Corporation", "Individual", "Partnership", "Sole Proprietorship"]
    amounts = [(10_000_000, "10 million"), (25_000_000, "25 million"),
               (50_000_000, "50 million"), (100_000_000, "100 million")]
    return [
        ("crypto_bank_names", "Simple_Retrieval",
         ["Show the names of banks marked {kind}.", "Name the {kind} banking institutions.",
          "Return bank names where the crypto flag is {flag}."],
         "MATCH (b:Bank {{is_crypto: '{flag}'}}) RETURN b.name",
         [dict(kind=kind, flag=flag) for kind, flag in (("crypto", "true"), ("non-crypto", "false"))]),
        ("crypto_bank_counts", "Simple_Aggregation",
         ["Count banks marked {kind}.", "Give the number of {kind} banking institutions.",
          "How many banks have their crypto flag set to {flag}?"],
         "MATCH (b:Bank {{is_crypto: '{flag}'}}) RETURN count(b)",
         [dict(kind=kind, flag=flag) for kind, flag in (("crypto", "true"), ("non-crypto", "false"))]),
        ("entity_type_counts", "Simple_Aggregation",
         ["Count entities classified as {etype}.", "What is the number of {etype} entities?",
          "How many entities have type {etype}?"],
         "MATCH (e:Entity) WHERE e.entity_type = '{etype}' RETURN count(e)",
         [{"etype": t} for t in typ]),
        ("corporate_synonyms", "Simple_Aggregation",
         ["Count corporate entities.", "Give the number of companies in the entity graph.",
          "How many corporations appear as entities?"],
         "MATCH (e:Entity) WHERE e.entity_type = 'Corporation' RETURN count(e)", [{}]),
        ("distinct_patterns_nonnull", "Simple_Retrieval",
         ["Show unique non-null laundering pattern values.",
          "Which laundering pattern names occur in the transfers?",
          "List the different assigned laundering patterns."],
         T + " WITH DISTINCT t.laundering_pattern AS pattern WHERE pattern IS NOT NULL RETURN pattern",
         [{}]),
        ("large_paid_currency", "Complex_Retrieval",
         ["List transaction IDs paid in {cur} above {amount_words}.",
          "Which transfers used {cur} and paid more than {amount_words}? Give IDs."],
         T + " WHERE t.payment_currency = '{cur}' AND t.amount_paid > {amount} RETURN t.transaction_id",
         [dict(cur=c, amount=a, amount_words=w) for c, (a, w) in itertools.product(cur, amounts)]),
        ("cross_currency_large_paid", "Complex_Retrieval",
         ["Give IDs of currency-changing transfers above {amount_words} paid.",
          "Which transfers paid over {amount_words} in a different currency than they received?"],
         T + " WHERE t.payment_currency <> t.receiving_currency "
         "AND t.amount_paid > {amount} RETURN t.transaction_id",
         [dict(amount=a, amount_words=w) for a, w in amounts]),
        ("sender_banks_by_pattern", "Complex_Retrieval",
         ["Which sending banks have accounts that made {pattern} transfers? Return bank names.",
          "Name banks whose accounts sent transfers with laundering pattern {pattern}."],
         "MATCH (b:Bank)<-[:HELD_AT]-(:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE t.laundering_pattern = '{pattern}' RETURN DISTINCT b.name",
         [{"pattern": p} for p in pat]),
        ("flagged_receiver_accounts_by_country", "Complex_Retrieval",
         ["List account numbers at banks in {country} that received flagged transfers.",
          "Which {country} bank accounts were recipients of laundering transfers?"],
         "MATCH ()-[t:TRANSFERRED_TO]->(a:Account)-[:HELD_AT]->(:Bank {{country: '{country}'}}) "
         "WHERE t.is_laundering RETURN DISTINCT a.account_number",
         [{"country": c} for c in country]),
        ("entity_type_accounts_by_bank_country", "Complex_Retrieval",
         ["Give account numbers owned by {etype} entities at banks in {country}.",
          "Which {etype} entity accounts are held by {country} banks?"],
         "MATCH (:Entity {{entity_type: '{etype}'}})-[:OWNS]->(a:Account)-[:HELD_AT]->"
         "(:Bank {{country: '{country}'}}) RETURN a.account_number",
         [dict(etype=t, country=c) for t, c in itertools.product(typ, country)]),
        ("cross_country_laundering_currency", "Complex_Retrieval",
         ["Give up to twenty flagged transfer IDs paid in {cur} between banks in different countries.",
          "Which cross-country laundering transfers were paid in {cur}? Return twenty IDs."],
         "MATCH (b1:Bank)<-[:HELD_AT]-(:Account)-[t:TRANSFERRED_TO]->"
         "(:Account)-[:HELD_AT]->(b2:Bank) WHERE t.is_laundering "
         "AND b1.country <> b2.country AND t.payment_currency = '{cur}' "
         "RETURN t.transaction_id ORDER BY t.transaction_id LIMIT 20",
         [{"cur": c} for c in cur]),
        ("top_outgoing_accounts", "Complex_Aggregation",
         ["Rank the top {n} account numbers by outgoing transfer count.",
          "Which {n} accounts sent the most transfers? Give numbers and counts."],
         "MATCH (a:Account)-[t:TRANSFERRED_TO]->() "
         "RETURN a.account_number, count(t) AS n ORDER BY n DESC LIMIT {n}",
         [{"n": n} for n in (3, 7, 10)]),
        ("top_outgoing_accounts_by_currency", "Complex_Aggregation",
         ["For transfers paid in {cur}, rank the top {n} sender accounts by count.",
          "Which {n} accounts sent the most transfers in {cur}?"],
         "MATCH (a:Account)-[t:TRANSFERRED_TO]->() WHERE t.payment_currency = '{cur}' "
         "RETURN a.account_number, count(t) AS n ORDER BY n DESC LIMIT {n}",
         [dict(cur=c, n=n) for c, n in itertools.product(cur, (3, 7, 10))]),
        ("distinct_attempts_by_currency", "Complex_Aggregation",
         ["For transfers paid in {cur}, count unique laundering attempts per pattern.",
          "Break down distinct attempt IDs by laundering pattern for {cur} payments."],
         T + " WHERE t.laundering_pattern IS NOT NULL AND t.payment_currency = '{cur}' "
         "RETURN t.laundering_pattern, count(DISTINCT t.attempt_id)",
         [{"cur": c} for c in cur]),
        ("pattern_counts_by_currency", "Complex_Aggregation",
         ["For {cur} transfers, show counts grouped by non-null laundering pattern.",
          "How many {cur} transfers belong to each named laundering pattern?"],
         T + " WHERE t.laundering_pattern IS NOT NULL AND t.payment_currency = '{cur}' "
         "RETURN t.laundering_pattern, count(t)",
         [{"cur": c} for c in cur]),
        ("flagged_transfer_count_paraphrases", "Simple_Aggregation",
         ["Count transfers flagged for laundering.",
          "Give the total number of money laundering transactions.",
          "How many transactions have a laundering flag?"],
         T + " WHERE t.is_laundering = true RETURN count(t)", [{}]),
        ("flagged_transfer_counts_by_currency", "Simple_Aggregation",
         ["Count flagged money-laundering transfers paid in {cur}.",
          "How many suspicious transfers used {cur} for payment?"],
         T + " WHERE t.is_laundering = true AND t.payment_currency = '{cur}' RETURN count(t)",
         [{"cur": c} for c in cur]),
        ("bank_country_sender_pattern", "Complex_Retrieval",
         ["List sending bank names in {country} for {pattern} laundering transfers.",
          "Which {country} banks sent transfers in pattern {pattern}?"],
         "MATCH (b:Bank)<-[:HELD_AT]-(:Account)-[t:TRANSFERRED_TO]->() "
         "WHERE b.country = '{country}' AND t.laundering_pattern = '{pattern}' "
         "RETURN DISTINCT b.name",
         [dict(country=c, pattern=p) for c, p in itertools.product(country, pat)]),
    ]


def build(source, seed=31, per_family=80):
    original = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line]
    v = {"currencies": values(original, "t.payment_currency"),
         "formats": values(original, "t.payment_format"),
         "patterns": values(original, "t.laundering_pattern"),
         "countries": countries(original)}
    if any(not items for items in v.values()):
        raise ValueError("A required value list is empty")
    dev_questions = {norm(item["question"]) for item in AML_QUESTIONS}
    dev_queries = {norm(item["cypher"]) for item in AML_QUESTIONS}
    seen = {(norm(item["question"]), norm(item["cypher"])) for item in original}
    output = list(original)
    rng = random.Random(seed)
    for family, category, wordings, cypher, slots in families(v):
        candidates = [(wording, slot) for slot, wording in itertools.product(slots, wordings)]
        rng.shuffle(candidates)
        added = 0
        for wording, slot in candidates:
            question, query = wording.format(**slot), cypher.format(**slot)
            key = (norm(question), norm(query))
            if key in seen or key[0] in dev_questions or key[1] in dev_queries:
                continue
            seen.add(key)
            output.append({"id": f"aml_v4_{family}_{len(output):04d}", "graph": "aml",
                           "database": "aml", "category": category, "question": question,
                           "cypher": query, "verified": False, "split": "aml_train_v4",
                           "template_family": family})
            added += 1
            if added >= per_family:
                break
    rng.shuffle(output)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--focus_out", type=Path, default=FOCUS_OUTPUT)
    parser.add_argument("--per_family", type=int, default=80)
    args = parser.parse_args()
    if args.per_family < 1:
        parser.error("--per_family must be positive")
    rows = build(SOURCE, per_family=args.per_family)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    new = [row for row in rows if row["split"] == "aml_train_v4"]
    old = [row for row in rows if row["split"] != "aml_train_v4"]
    focus = random.Random(31).sample(old, min(len(old), len(new))) + new
    random.Random(32).shuffle(focus)
    args.focus_out.parent.mkdir(parents=True, exist_ok=True)
    with args.focus_out.open("w", encoding="utf-8") as handle:
        for row in focus:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} unique training pairs to {args.out}")
    print("New pairs:", sum(row["split"] == "aml_train_v4" for row in rows))
    print(f"Focused continuation: {len(focus)} rows ({len(new)} new) at {args.focus_out}")
    print("Categories:", dict(Counter(row["category"] for row in rows)))


if __name__ == "__main__":
    main()
