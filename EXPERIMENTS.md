# Experiments

The current financial system uses a GAT schema encoder, category-balanced financial adaptation, and an
financial-only schema/value repair step. The saved reports under `results/` support the tables below.
See [SETUP.md](SETUP.md) for environment and reproduction commands and [DATA.md](DATA.md) for data provenance.
Execution accuracy means the predicted Cypher returns the same result as the reference query.

## Phase 3: text-only baseline (no GAT)

**Model.** CodeT5+ 220M (`Salesforce/codet5p-220m`), an encoder-decoder pretrained on code. The same backbone is
used by the GAT model in Phase 4, so the comparison isolates the effect of the graph encoder.

**Input.** `question: <q> | nodes: Label(prop type, ...) | rel props: TYPE(prop type, ...) | edges: (A|B)-[:TYPE]->(C)`
(`src/serialize.py`).
- Edges are grouped by relationship type (multi-label graphs such as gdsc otherwise list every label combination).
- Labels with more than 12 properties keep the question-matched properties plus others up to 12. This uses only the
  question, never the answer; 0.4% of training pairs and 0% of val/test pairs lose a property the gold query uses.
- Inputs up to 1,024 tokens, so no schema is truncated (T5 uses relative positions).

**Training** (`src/train_baseline.py`). AdamW, lr 1e-4, linear schedule with 5% warmup, weight decay 0.01, batch 8 x
gradient accumulation 2, bf16 autocast over fp32 weights, gradient checkpointing, up to 10 epochs. After each epoch,
execution accuracy on a fixed sample of 400 val questions (er, unseen schema, non-empty gold) selects the best epoch;
training stops after 3 epochs without improvement.

Speed on the RTX 5050 laptop GPU: about 22 minutes per epoch including validation.

**Run** (in your own PowerShell terminal, from `C:\Projects\NLP_SEE`):

```powershell
.venv\Scripts\python.exe src\train_baseline.py --run baseline_t5
```

If it stops (closed window, restart), run the same command again: it resumes from the last finished epoch.
Progress: `results\baseline_t5\train_log.jsonl`. Best model: `models\baseline_t5\best`.

**Evaluate** after training:

```powershell
foreach ($s in "test_seen", "test_unseen") { .venv\Scripts\python.exe src\predict.py --run baseline_t5 --split $s }
```

Reports: `results\baseline_t5\<split>.report.json`; per-question details in `<split>.details.jsonl`.

### Saved baseline results

| Split | Scored queries | Exec acc | Exec acc (non-empty gold) | Verified only | Exact match | Validity |
|---|---:|---:|---:|---:|---:|---:|
| test_seen | 1,246 | 77.61% | 77.67% | 66.67% (3 queries) | 42.22% | 98.23% |
| test_unseen | 7,849 | 47.06% | 42.77% | 27.52% (2,962 queries) | 6.33% | 93.08% |

Gold queries that fail to execute are excluded: four from `test_seen` and two from `test_unseen`.
The three verified `test_seen` examples are too few for a useful separate conclusion.

## Phase 4: GAT schema encoder (`src/gat_model.py`)

**Idea (schema linking).** The schema becomes a small graph: one node per label, relationship type and property, with
typed edges (label has property, start label -> relationship type -> end label). Each schema node starts from the
embedding of its name and attends over the encoded question, so the elements the question mentions are highlighted.
Two GATv2 layers with edge-type embeddings (relation-aware) pass this along the schema structure. The node vectors
are appended to the T5 encoder output, so the decoder attends to both the question text and the schema graph.
Same backbone, input text, optimiser and selection as the baseline; only the graph encoder is added.

On the 1,246 scored seen-schema questions, the saved GAT report gives 82.34% execution accuracy versus
77.61% for the baseline. The unseen-schema comparison below uses the same fixed 1,000 question IDs for
both models.

**Train** (2 epochs, the baseline's best epoch was its 2nd; about 25 minutes per epoch):

```powershell
.venv\Scripts\python.exe src\train_baseline.py --gat --run gat_t5 --epochs 2
```

**Evaluate** (test_unseen on a fixed 1,000-question sample to save time; the baseline is compared on the same ids):

```powershell
.venv\Scripts\python.exe src\predict.py --run gat_t5 --split test_seen
.venv\Scripts\python.exe src\predict.py --run gat_t5 --split test_unseen --sample 1000
.venv\Scripts\python.exe src\compare.py test_unseen_1000 baseline_t5:test_unseen gat_t5:test_unseen.sample1000
.venv\Scripts\python.exe src\compare.py test_seen baseline_t5:test_seen gat_t5:test_seen
```

| Unseen-schema sample (1,000 queries) | Baseline CodeT5+ | GAT |
|---|---:|---:|
| Top beam execution accuracy | 47.5% | 58.9% |
| Execution-guided accuracy | 50.5% | 60.5% |

## Execution-guided decoding (`--exec_guided` in `src/predict.py`)

All 4 beams are kept; each is run on Neo4j (best beam first) and the first that runs and returns rows is chosen,
else the first that runs, else the top beam (Wang et al., 2018). Only the database is used, never the gold query.
Applied to both models on the same 1,000 unseen-schema questions:

```powershell
.venv\Scripts\python.exe src\predict.py --run gat_t5 --split test_unseen --sample 1000 --exec_guided
.venv\Scripts\python.exe src\predict.py --run baseline_t5 --split test_unseen --sample 1000 --exec_guided
.venv\Scripts\python.exe src\compare.py test_unseen_1000_eg baseline_t5:test_unseen gat_t5:test_unseen.sample1000 baseline_t5:test_unseen.sample1000.eg gat_t5:test_unseen.sample1000.eg
```

## Financial test set (IBM AML graph, `src/aml_questions.py`, scored by `src/check_aml.py`)

55 hand-written financial questions with reference Cypher (written before looking at model output): 10 simple
retrieval, 11 simple aggregation, 8 evaluation, 10 complex retrieval, 11 complex aggregation, plus 5 paraphrases.
Every reference was run on the graph (non-empty results, no ties at top-N cut-offs). For the initial
zero-shot evaluation below, the financial schema was unseen during training.

| Setup | Correct (of 55) | Nodes and paths (30) | Transfer properties (25) |
|---|---|---|---|
| Baseline | 14 (25.5%) | 14 | 0 |
| Baseline + exec-guided | 15 (27.3%) | 15 | 0 |
| GAT | 17 (30.9%) | 17 | 0 |
| GAT + exec-guided | 19 (34.5%) | 19 | 0 |

GAT + exec-guided vs baseline + exec-guided: 4 questions only GAT gets right, 0 only the baseline.
Paraphrase robustness: same outcome for a question and its rewording in 4 of 5 pairs for both models.

In this initial zero-shot evaluation, every question about transfer properties (amount, currency, format,
laundering flag on the `TRANSFERRED_TO` relationship) fails for all setups: the models write
`(t:TRANSFERRED_TO)` or `(t:Transaction)` as a node, or put
the property on an Account. Training graphs mostly keep such facts on nodes. The financial adaptation below
addresses this domain-transfer gap.

### Domain adaptation (`src/make_aml_train.py`, `--init_from` / `--extra` / `--replay` in `src/train_baseline.py`)

981 synthetic financial question-Cypher pairs from 63 templates (several wordings each), filled with values
sampled from the graph. Held out: every named value the test set uses (Germany, Portugal, Switzerland, the
test banks, entities, accounts and transaction IDs), and any pair whose question or query (ignoring aliases)
equals a test item. Each model continued from its best checkpoint for 2 epochs (lr 5e-5) on these pairs plus
3,000 replayed Mind the Query training pairs; validation accuracy on the benchmark graph did not drop
(GAT 63.5 -> 64.75, baseline 65.5 -> 67.0), so the earlier skills were kept.

| Setup | Zero-shot | After domain adaptation | Transfer-property questions (25), after |
|---|---|---|---|
| Baseline | 14 / 55 (25.5%) | 43 / 55 (78.2%) | 17 |
| Baseline + exec-guided | 15 / 55 (27.3%) | **44 / 55 (80.0%)** | 17 |
| GAT | 17 / 55 (30.9%) | 39 / 55 (70.9%) | 16 |
| GAT + exec-guided | 19 / 55 (34.5%) | 40 / 55 (72.7%) | 16 |

In this earlier adaptation run the baseline is slightly ahead (7 questions only the baseline gets right,
3 only GAT; McNemar p = 0.34). The balanced GAT run below improved on this result, so the earlier gap should
not be treated as a general conclusion about the GAT architecture.

## Current financial GAT run and repair-assisted system

`src/make_aml_train_v2.py` deterministically resamples the 981 original synthetic pairs to 400 per category
(2,000 rows total, with replacement where a category is smaller than 400). These are not 2,000 independent
financial questions. The `gat_aml_v3` run starts from `gat_t5/best`, mixes in 1,000 Mind the Query replay examples,
and trains for three epochs with backbone LR `1e-5` and GAT/schema-layer LR `5e-5`. Validation on 400 questions
from the entity-resolution graph selected epoch 0 as the best checkpoint (66.5% execution accuracy). That
validation score is not the financial score.

| Financial setup | Correct / 55 | Execution accuracy |
|---|---:|---:|
| Zero-shot GAT + execution check | 19 | 34.5% |
| Earlier adapted GAT + execution check | 40 | 72.7% |
| Balanced `gat_aml_v3` + execution check | 43 | 78.2% |
| Balanced GAT + `src/cypher_repair.py` + execution check | 49 | 89.1% |
| Adapted CodeT5+ baseline + execution check | 44 | 80.0% |

The repair stage proposes changes to generated candidates using schema metadata and bounded value lookups,
including literal normalization, numeric magnitudes, and selected `DISTINCT`/non-null projections. The
repair-assisted evaluation has six more correct answers than raw `gat_aml_v3`; per-question outputs are in
`results/aml_check_gat_aml_v3.json` and `results/aml_check_gat_aml_v3_repaired.json`. Because repair rules
were developed after inspecting these 55 financial questions, **89.1% is a development-set score**, not an
independent estimate of generalization. A new held-out financial test set is needed.

Reproduce the two reports with:

```powershell
.venv\Scripts\python.exe src\check_aml.py --baseline baseline_aml --gat gat_aml_v3 --out aml_check_gat_aml_v3
.venv\Scripts\python.exe src\check_aml.py --baseline baseline_aml --gat gat_aml_v3 --repair_gat --out aml_check_gat_aml_v3_repaired
```

The five-page Streamlit demo uses `gat_aml_v3` and financial repair for the `aml` graph, while the other
graphs use `gat_t5`. It can show the top raw GAT candidate alongside the query selected after execution
checks and possible repair. Saved report JSON supports the Results page; live answers also need local model
checkpoints and Neo4j databases.
