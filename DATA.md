# Data and evaluation

This project combines the Mind the Query benchmark with a financial transaction graph built from IBM AMLworld
HI-Small. The benchmark teaches cross-schema text-to-Cypher; synthetic financial pairs adapt the model to the
AML schema. Raw data, processed files, and Neo4j databases are local assets, not part of the repository.
See [SETUP.md](SETUP.md) for download and build commands.

## Build the benchmark data

```powershell
.venv\Scripts\python.exe src\prepare_mtq.py                 # splits + schemas (Neo4j must be running)
foreach ($s in "val", "test_unseen", "test_seen") { .venv\Scripts\python.exe src\evaluate.py gold $s }
```

Outputs in `data/processed/`:

| File | Contents |
|---|---|
| `mtq/{train,test_seen,val,test_unseen}.jsonl` | one pair per line: `id, graph, database, category, question, cypher, verified, split` |
| `mtq/{split}.gold_results.jsonl` | cached gold results (fingerprint, row count, error) used by scoring |
| `schemas.json` | schema per graph (`node_props`, `rel_props`, `relationships`), Mind the Query graphs plus `aml` |

The upstream Mind the Query release and these processed splits have different totals: preprocessing removes
invalid and duplicate pairs, and also includes human-verified pairs outside the automated set. Use the
processed split counts below when describing the model's train and evaluation data.

## Benchmark splits

Split by graph, so the unseen-schema sets never share a schema with training.

| Split | Graphs | Pairs | Human-verified | Purpose |
|---|---|---|---|---|
| train | legis_graph, covid, pole, twitter_trolls, star_wars, gdsc, osm (90%) | 15,895 | 17 | training |
| test_seen | same graphs except star_wars (10%) | 1,250 | 3 | seen-schema (i.i.d.) score |
| val | er | 3,137 | 1,391 | unseen schema; model selection |
| test_unseen | wwc, healthcare, bloom50 | 7,851 | 2,964 | unseen schemas; main zero-shot score |

Cleaning, in order:

- 31 pairs a human marked logically wrong are dropped; 2,964 + 1,391 human-verified pairs are flagged `verified`
  (including human-verified pairs that were not in the automated set).
- 277 duplicate questions are removed (same graph, same normalised question).
- The seen-test sample is stratified by category; 250 seen-test pairs whose Cypher also appears in train are dropped.
- Every training query passes `EXPLAIN` on its database (0 failed). Star Wars has no database: training only.
- Category coverage of test_unseen: Simple Retrieval 1,566, Simple Aggregation 1,147, Complex Retrieval 1,820,
  Complex Aggregation 1,622, Evaluation query 1,696.

Schemas: Mind the Query graphs use the benchmark's `db_schema.jsonl` (the questions were generated from it).
`aml` is extracted from the live database with `src/neo4j_utils.py:extract_schema`, which produces the same format;
on WWC it matches `db_schema.jsonl` exactly, and on other graphs the live schema is a superset (rare properties).

## Financial graph and training pairs

`src/build_aml_graph.py` imports IBM AMLworld HI-Small into Neo4j database `aml`. The graph contains 30,470
banks, 166,207 entities, 518,581 accounts, and 5,078,345 `TRANSFERRED_TO` relationships. Transfer amount,
currency, format, laundering flag, pattern, and attempt ID are relationship properties. The source has 5,177
laundering transfers; 3,209 match one of the eight named patterns.

| Local file or source | Size | Role |
|---|---:|---|
| `src/aml_questions.py` | 55 hand-written questions with reference Cypher | Financial evaluation |
| `data/processed/aml_train.jsonl` | 981 synthetic pairs | Earlier baseline and GAT adaptation |
| `data/processed/aml_train_v2.jsonl` | 2,000 resampled rows, 400 per category | Current `gat_aml_v3` training |

`src/make_aml_train.py` builds the 981 pairs from templates and values sampled from the financial graph.
It excludes named values used by the 55 questions and drops pairs matching a test question or query. The
financial test questions are never included as training rows. `src/make_aml_train_v2.py` then
deterministically resamples those 981 pairs into five equally sized categories, sampling with replacement
where a category has fewer than 400 source pairs. The 2,000 rows are therefore not 2,000 independent examples.
The current GAT training command also replays 1,000 benchmark training pairs; these are separate from the
2,000 financial rows.

## Gold query check (Neo4j 2026.10.1)

| Split | Gold queries that run | Return no rows |
|---|---|---|
| val | 3,085 / 3,137 | 244 |
| test_unseen | 7,849 / 7,851 | 692 |
| test_seen | 1,246 / 1,250 | 1 |

All 52 failing val golds are human-reviewed pairs that never passed the benchmark's runtime check (invalid Cypher such
as SQL-style `FROM`); the 4 test_seen failures are 30-second timeouts. Failing golds are excluded from scoring.

## Metrics (`src/evaluate.py`)

- **Execution accuracy** (main): predicted and gold queries return the same rows. Rows are a multiset, or an ordered
  list when the gold has `ORDER BY`; column order and aliases are ignored; floats are rounded to 4 decimals.
- **Exact match**: identical after whitespace and case normalisation.
- **Validity**: the predicted query runs without error (30 s timeout, read-only sessions, at most 10,000 rows).

Each report gives `overall`, `nonempty_gold` (excludes golds with empty results, which any empty wrong answer would
match), `verified_only`, and breakdowns by category and graph.

```powershell
.venv\Scripts\python.exe src\evaluate.py score test_unseen results\baseline_t5\test_unseen.predictions.jsonl
```

Predictions file: one `{"id": ..., "prediction": "<cypher>"}` per line.

For financial evaluation, `src/check_aml.py` compares generated queries with the 55 reference answers and
stores each model's top beam and execution-guided choice in `results/<name>.json`. With `--repair_gat`, it
applies `src/cypher_repair.py` to GAT candidates before the execution check. The raw `gat_aml_v3` result is
43/55 (78.2%); repair-assisted GAT is 49/55 (89.1%). The repair rules were developed after inspecting the
same 55 questions, so 89.1% is a development-set result, not a held-out generalization estimate. See
[EXPERIMENTS.md](EXPERIMENTS.md) for the full comparison.
