"""Score the baseline and GAT models on financial development or held-out questions.

For each question and model it records the top beam and the execution-guided choice, and whether each
returns the same result as the reference query. Writes results/aml_check.json (read by the app's Results page).
Usage (Neo4j running): .venv\\Scripts\\python.exe src\\check_aml.py [--verify] [--baseline RUN --gat RUN --out NAME]
  --verify  only run the reference queries and report rows and time (no models)
"""
import argparse
import json
import time
from pathlib import Path

import torch

from aml_questions import AML_QUESTIONS
from cypher_repair import repair_candidates
from evaluate import fingerprint, is_ordered, run
from inference import candidates, choose, load_model
from neo4j_utils import get_driver

ROOT = Path(__file__).resolve().parent.parent
CONNECTION_ERRORS = ("serviceunavailable", "sessionexpired", "databaseunavailable",
                     "couldn't connect", "failed to establish connection",
                     "connectionacquisitiontimeout")


def gold_results(driver, questions, progress=False):
    """Reference fingerprint per question; each reference runs once (retried once, for a cold cache)."""
    out = []
    for index, item in enumerate(questions):
        if progress:
            print(f"gold {index + 1}/{len(questions)}: {item['question']}", flush=True)
        t0 = time.time()
        rows, err = run(driver, item["cypher"], "aml")
        if err:
            rows, err = run(driver, item["cypher"], "aml")
        out.append({"rows": rows, "err": err, "seconds": round(time.time() - t0, 1),
                    "hash": None if err else fingerprint(rows, is_ordered(item["cypher"]))})
        if progress:
            print(f"  {'ERROR: ' + err if err else str(len(rows)) + ' rows'} "
                  f"in {out[-1]['seconds']}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--baseline", default="baseline_t5")
    ap.add_argument("--gat", default="gat_t5")
    ap.add_argument("--out", default="aml_check", help="writes results/<out>.json")
    ap.add_argument("--repair_gat", action="store_true",
                    help="apply schema/value repair candidates to the GAT only")
    ap.add_argument("--holdout", action="store_true",
                    help="score benchmarks/aml_holdout_v1.jsonl instead of the 55 development questions")
    ap.add_argument("--questions_file", help="score a separate JSONL benchmark relative to the project root")
    ap.add_argument("--reuse_baseline", metavar="RESULT_NAME",
                    help="copy baseline scores from a completed raw report when scoring repair")
    args = ap.parse_args()
    if args.holdout and args.questions_file:
        ap.error("Use --holdout or --questions_file, not both")
    separate_questions = args.holdout or bool(args.questions_file)
    if separate_questions and args.out == "aml_check":
        args.out = f"{Path(args.questions_file).stem}_check" if args.questions_file else "aml_holdout_v1_check"
    output_path = ROOT / "results" / f"{args.out}.json"
    partial_path = ROOT / "results" / f"{args.out}.partial.json"
    if separate_questions and not args.verify and output_path.exists():
        raise FileExistsError(f"Evaluation already exists: {output_path}; choose a new --out name")
    if separate_questions:
        path = ROOT / (args.questions_file or "benchmarks/aml_holdout_v1.jsonl")
        questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    else:
        questions = AML_QUESTIONS
    driver = get_driver()
    gold = gold_results(driver, questions, progress=args.verify)
    bad_gold = [(i, g["err"]) for i, g in enumerate(gold) if g["err"] or not g["rows"]]
    if separate_questions and bad_gold:
        raise RuntimeError(f"Holdout has {len(bad_gold)} invalid/empty gold results: {bad_gold[:10]}")
    if args.verify:
        for item, g in zip(questions, gold):
            print(f"{g['seconds']:5.1f}s {'ERROR ' + g['err'] if g['err'] else len(g['rows'])} rows | "
                  f"{item['question']} | {g['rows'][:3] if g['rows'] else ''}")
        if separate_questions:
            print(f"Verified all {len(questions)} held-out reference queries; no model was loaded.")
        return

    def correct(cypher, item, g):
        rows, err = run(driver, cypher, "aml")
        if err and any(marker in err.lower() for marker in CONNECTION_ERRORS):
            raise RuntimeError(f"Neo4j connection failed during financial evaluation: {err}")
        return err is None and fingerprint(rows, is_ordered(item["cypher"])) == g["hash"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    expected = [{"question": i["question"], "gold": i["cypher"], "category": i["category"],
            "template_family": i.get("template_family"), "paraphrase_of": i.get("paraphrase_of")}
           for i in questions]
    if partial_path.exists():
        out = json.loads(partial_path.read_text(encoding="utf-8"))
        if len(out) != len(expected) or any(any(row.get(k) != item[k] for k in item)
                                            for row, item in zip(out, expected)):
            raise RuntimeError(f"Partial evaluation does not match the current questions: {partial_path}")
        print(f"resuming partial evaluation from {partial_path}", flush=True)
    else:
        out = expected

    if args.reuse_baseline:
        prior_path = ROOT / "results" / f"{args.reuse_baseline}.json"
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        if len(prior) != len(expected) or any(row.get("question") != item["question"] or
                                             row.get("gold") != item["gold"] or
                                             "baseline" not in row
                                             for row, item in zip(prior, expected)):
            raise ValueError(f"Baseline report does not match these questions: {prior_path}")
        for row, old in zip(out, prior):
            if "baseline" in row and row["baseline"] != old["baseline"]:
                raise ValueError("Partial baseline differs from the reusable report")
            row["baseline"] = old["baseline"]
        print(f"reusing baseline from {prior_path}", flush=True)

    def save_partial():
        temp_path = partial_path.with_suffix(".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(out, handle, ensure_ascii=False, indent=1)
        temp_path.replace(partial_path)

    for key, run_name in [("baseline", args.baseline), ("gat", args.gat)]:
        if all(key in row for row in out):
            print(f"{key}: already complete in partial evaluation", flush=True)
            continue
        model, tok, gat = load_model(run_name, device)
        for r, item, g in zip(out, questions, gold):
            if key in r:
                continue
            cands = candidates(model, tok, gat, r["question"], "aml", device)
            if key == "gat" and args.repair_gat:
                cands = repair_candidates(driver, r["question"], cands, "aml")
            k, _ = choose(driver, cands, "aml", fail_on_connection_error=True)
            exec_top = correct(cands[0], item, g)
            exec_guided = exec_top if k == 0 else correct(cands[k], item, g)
            r[key] = {"top": cands[0], "exec_top": exec_top, "guided": cands[k], "exec_guided": exec_guided}
            save_partial()
            print(key, exec_top, exec_guided, "|", r["question"], flush=True)
        del model
        torch.cuda.empty_cache()
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=1)
    partial_path.unlink(missing_ok=True)
    for key in ["baseline", "gat"]:
        for mode in ["exec_top", "exec_guided"]:
            print(key, mode, sum(r[key][mode] for r in out), "/", len(out))


if __name__ == "__main__":
    main()
