# Financial GAT upgrade benchmark

`aml_holdout_v1.jsonl` was frozen before training `gat_aml_v4` or viewing any of its predictions. It has 100 questions: five value combinations for each of 20 hand-written query families, balanced across the five Mind the Query complexity categories. Its values were selected from the existing financial training data so that they refer to real graph values. The questions and Cypher structures were authored separately from the financial training templates.

Frozen file SHA-256: `055AB0669180EE74586470A5DBB96A81ADB788912F3ACD56A83664CE68FF9925`.

`src/audit_aml_splits.py` checks for duplicate holdout questions, exact question/query overlap, and matching normalized Cypher shapes with training and the 55-question development set. It currently reports zero for all four checks. This is a structural overlap check, not a proof that every question is semantically novel.

All 100 gold queries were run against the local `aml` graph on 2026-12-12; every query executed and returned rows. The database counts and benchmark hash are recorded in `aml_holdout_v1_verification.json`. Recheck when using another graph snapshot:

```powershell
.\.venv\Scripts\python.exe -B src\check_aml.py --holdout --verify
```

The benchmark has now been used to evaluate the selected v5 checkpoints. Keep its questions and reference queries frozen. If you develop further using these results, create a new sealed benchmark for the next final evaluation.

The matched v5 checkpoints were selected on the 55-question development set before scoring this benchmark:

```powershell
.\.venv\Scripts\python.exe -B src\check_aml.py --holdout --baseline baseline_aml_v5 --gat gat_aml_v5 --out aml_holdout_v1_raw
.\.venv\Scripts\python.exe -B src\check_aml.py --holdout --baseline baseline_aml_v5 --gat gat_aml_v5 --repair_gat --reuse_baseline aml_holdout_v1_raw --out aml_holdout_v1_repaired
.\.venv\Scripts\python.exe -B src\summarize_aml_holdout.py
```

The saved results are **42/100 (42%)** for the matched text-only baseline,
**48/100 (48%)** for raw GAT with execution checking, and **48/100 (48%)** for
GAT with repair. GAT alone got 13 questions right that the baseline missed;
the baseline alone got 7 that GAT missed. The six-point difference is
uncertain. GAT scored 14/20 on complex aggregation and 0/20 on complex
retrieval. Five questions within each family share a template, so question-level
intervals may be too narrow. A single graph snapshot tests query generalization
on this graph, not transfer to another financial database.

The evaluator writes a `.partial.json` file after each question. If the database disconnects, restart Neo4j and rerun the same command to resume. The repaired run reuses the baseline scores from the raw report, so it only needs new GAT predictions.

## V2 financial test

The v1 set above became development data for the v6 continuation after its
results were inspected. `aml_holdout_v2.jsonl` was frozen before v6 training:
50 questions in ten new template families, five per family. Its SHA-256 is
`5A36171ED61480CEBC9F60D42647CC99103EB263E3787B09DBE7B94B5151B569`.
All 50 reference queries executed and returned rows against the local `aml`
graph. The verification record is `aml_holdout_v2_verification.json`.
The v2 file has no exact question, exact Cypher, or normalized Cypher-shape
overlap with v6 training or v1.

After v6 checkpoint selection on v1, the matched baseline scored **32/50
(64%)**, the GAT top query **36/50 (72%)**, and GAT plus execution checking
**40/50 (80%)** on v2. Per-question results are saved in
`results/aml_holdout_v2_raw.json`. Repair was not evaluated for v6. Five
questions share each family, and the test uses one graph snapshot. V2 has now
been scored; further tuning based on it needs another sealed test for a new
independent result.
