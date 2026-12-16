"""Financial development-set checkpoint selection.

The 55 questions were used to develop repair rules. They are development data,
never a held-out accuracy estimate. This module scores raw greedy model output;
repair and beam selection cannot influence which checkpoint is saved.
"""

from aml_questions import AML_QUESTIONS
from evaluate import fingerprint, is_ordered, run
from neo4j_utils import get_driver
from text2cypher_data import encode, generate

CONNECTION_ERRORS = ("serviceunavailable", "sessionexpired", "databaseunavailable",
                     "couldn't connect", "failed to establish connection",
                     "connectionacquisitiontimeout")


def prepare_financial_dev_gold(questions=AML_QUESTIONS):
    """Run gold queries once before training; fail early if Neo4j is unavailable."""
    driver = get_driver()
    gold = []
    try:
        for i, item in enumerate(questions):
            gold_rows, gold_error = run(driver, item["cypher"], "aml")
            if gold_error:
                gold_rows, gold_error = run(driver, item["cypher"], "aml")
            if gold_error:
                raise RuntimeError(f"Financial development gold query {i} failed: {gold_error}")
            ordered = is_ordered(item["cypher"])
            gold.append((fingerprint(gold_rows, ordered), ordered))
    finally:
        driver.close()
    return gold


def score_financial_dev(model, tok, device, gat, gold, questions=AML_QUESTIONS):
    pairs = [{"id": str(i), "graph": "aml", "question": item["question"]}
             for i, item in enumerate(questions)]
    predictions = generate(model, tok, encode(tok, pairs, with_labels=False, with_graph=gat),
                           device, batch_size=4)
    driver = get_driver()
    correct = valid = 0
    try:
        for i, item in enumerate(questions):
            rows, error = run(driver, predictions[str(i)], "aml")
            if error and any(marker in error.lower() for marker in CONNECTION_ERRORS):
                raise RuntimeError(f"Neo4j connection failed during financial validation at question {i}: {error}")
            if error is None:
                valid += 1
                correct += fingerprint(rows, gold[i][1]) == gold[i][0]
        driver.verify_connectivity()
    finally:
        driver.close()
    n = len(questions)
    return {"exec_acc": round(100 * correct / n, 2),
            "validity": round(100 * valid / n, 2), "correct": correct, "n": n}
