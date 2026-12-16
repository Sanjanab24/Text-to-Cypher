# Experiments

The current financial system uses a GAT schema encoder, focused financial adaptation, and
four-beam execution checking. Earlier repair experiments are recorded below. The saved reports
under `results/` support the tables.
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
independent estimate of generalization. The later v5 holdout result is reported below.

Reproduce the two reports with:

```powershell
.venv\Scripts\python.exe src\check_aml.py --baseline baseline_aml --gat gat_aml_v3 --out aml_check_gat_aml_v3
.venv\Scripts\python.exe src\check_aml.py --baseline baseline_aml --gat gat_aml_v3 --repair_gat --out aml_check_gat_aml_v3_repaired
```

The earlier five-page Streamlit demo used `gat_aml_v3` and financial repair for the `aml` graph, while the other
graphs use `gat_t5`. It can show the top raw GAT candidate alongside the query selected after execution
checks and possible repair. Saved report JSON supports the Results page; live answers also need local model
checkpoints and Neo4j databases.

## Financial GAT v4: frozen comparison protocol

The pre-upgrade files, results, and complete `gat_aml_v3` run are saved under
`snapshots/2026-12-12_pre_gat_upgrade/`. The v4, v5, and v6 experiments use new run names;
the current app selects v6 for financial questions.

The new synthetic adaptation file has **1,885 unique question-Cypher pairs**:
the original 981 plus 904 new pairs from 19 compositional query families.
Unlike v2, no category balancing is achieved by copying rows. Its category
counts are 224 simple retrieval, 576 simple aggregation, 267 evaluation,
417 complex retrieval, and 401 complex aggregation. These remain synthetic
pairs, not independent user questions.

The 55 old financial questions are now explicitly the **development set**.
`--financial_val` selects the best epoch by raw greedy execution accuracy on
these questions. It does not use repair or execution-guided beam selection.
The same rule applies to both models. This avoids selecting a financial
checkpoint using entity-resolution accuracy, as v3 did.

The new 100-question, 20-family financial benchmark is in
`benchmarks/aml_holdout_v1.jsonl`. It was frozen before v4 training or model
predictions. `src/audit_aml_splits.py` reports zero exact question, exact
Cypher, or normalized Cypher-shape overlap with training/development data.
All 100 gold queries were verified against Neo4j with nonempty results. See
`benchmarks/README.md` for the frozen SHA-256 and one-shot protocol.

The v4 development reproduction commands were:

```powershell
.\.venv\Scripts\python.exe -B src\audit_aml_splits.py
.\.venv\Scripts\python.exe -B src\train_baseline.py --run baseline_aml_v4 --init_from baseline_t5 --extra data/processed/aml_train_v3.jsonl --replay 1000 --epochs 5 --patience 2 --lr 1e-5 --financial_val
.\.venv\Scripts\python.exe -B src\train_baseline.py --gat --run gat_aml_v4 --init_from gat_t5 --extra data/processed/aml_train_v3.jsonl --replay 1000 --epochs 5 --patience 2 --backbone_lr 1e-5 --gat_lr 5e-5 --financial_val
```

The two models start from their respective cross-schema checkpoints, use the
same new financial examples, the same 1,000 replay examples, and the same
backbone learning rate and training schedule. The GAT layers use the higher
learning rate already supported by the training script. Report the matched
text-only baseline, raw GAT, and repaired GAT system separately. A positive
GAT financial gain is not assumed; only the measured sealed-set result can
support that claim.

If Neo4j disconnects during financial validation, recheck that epoch before
continuing. On 2026-12-12, epoch 1 of `gat_aml_v4` logged 5/55 with only 6/55
valid queries while Neo4j went offline; that score is not reliable. The epoch
1 weights are in `models/gat_aml_v4/last.pt`, and `best` remains epoch 0.
After restarting `aml`, epoch 1 was revalidated on 2026-12-14 at 38/55
(69.09% raw greedy execution accuracy, 96.36% validity). This supersedes its
outage-affected log line and made epoch 1 the new best checkpoint. The next
normal GAT command resumes at epoch 2. The validator now raises on connection
failures instead of counting them as model errors.

The completed `gat_aml_v4` run reached its best raw greedy financial
development accuracy at epoch 2: **39/55 (70.91%)**, with 100% Cypher
execution validity. Epoch 4 tied the score; the checkpoint remains epoch 2
because selection updates only on a strict improvement. This is a development
result and does not establish a gain over the earlier GAT or the text-only
model. The matched `baseline_aml_v4` selected epoch 3 at **38/55 (69.09%)**
raw greedy development accuracy using the same data and checkpoint rule.
The GAT is one development question ahead. At this stage, the sealed benchmark had not
yet been scored. `check_aml.py` now saves progress to a `.partial.json` file and
raises on Neo4j connection failures; rerunning the same command resumes it.

## Focused GAT v5 development

The v4 per-question development report is `results/aml_check_gat_aml_v4_dev.json`.
With four-beam decoding, the GAT scored **40/55 raw top-beam** and **41/55
with execution checking**; the matched text-only model scored **39/55** and
**40/55**, respectively. These remain development scores. The GAT's raw errors
include case-sensitive `is_crypto` values, corporation naming, million-scale
amounts, sender/receiver traversal, and distinct attempt counting.

`src/make_aml_train_v4.py` adds 559 unique examples across 18 targeted query
families. Its focused output contains all 559 new examples plus 559 unique
older financial examples. Continuation from the v4 best checkpoint uses these
1,118 financial pairs and 500 Mind the Query replay pairs. Lower learning
rates reduce the chance of overwriting the previously learned Cypher behavior.
The same data, replay count, backbone learning rate, epoch budget, and
financial checkpoint rule apply to GAT and text-only models. This is a single
development-driven continuation, not an independent test result.

```powershell
.\.venv\Scripts\python.exe -B src\make_aml_train_v4.py
.\.venv\Scripts\python.exe -B src\audit_aml_splits.py --train data/processed/aml_train_v4_focus.jsonl
.\.venv\Scripts\python.exe -B src\train_baseline.py --gat --run gat_aml_v5 --init_from gat_aml_v4 --extra data/processed/aml_train_v4_focus.jsonl --replay 500 --epochs 3 --patience 2 --backbone_lr 5e-6 --gat_lr 2e-5 --financial_val
.\.venv\Scripts\python.exe -B src\train_baseline.py --run baseline_aml_v5 --init_from baseline_aml_v4 --extra data/processed/aml_train_v4_focus.jsonl --replay 500 --epochs 3 --patience 2 --lr 5e-6 --financial_val
```

An 80% raw development score requires at least **44/55**, and 85% requires
**47/55**. No score is guaranteed. Do not evaluate or tune on the frozen
100-question benchmark until the v5 checkpoint choice is final. If v5 does
not improve raw development accuracy, retain the v4 checkpoint and report its
measured result rather than changing the holdout or claiming a target score.

The completed `gat_aml_v5` run selected epoch 0 at **45/55 (81.82%)** raw
greedy development execution accuracy. Epochs 1 and 2 each scored 44/55
(80.00%). The matched `baseline_aml_v5` selected epoch 2 at **45/55
(81.82%)** raw greedy development accuracy. The two models tie on this
development metric. Checkpoints were selected before the holdout was scored.

## V5 financial test (v1 benchmark)

The frozen `benchmarks/aml_holdout_v1.jsonl` contains 100 questions from 20
template families, five per family. After selecting the v5 checkpoints on the
55-question development set, both models were evaluated with four-beam
execution checking against the same Neo4j AML graph. Per-question records are
in `results/aml_holdout_v1_raw.json` and
`results/aml_holdout_v1_repaired.json`.

| System | Correct | Execution accuracy | 95% Wilson interval |
|---|---:|---:|---:|
| Matched text-only `baseline_aml_v5` | 42/100 | 42.0% | 32.8–51.8% |
| Raw `gat_aml_v5` | 48/100 | 48.0% | 38.5–57.7% |
| `gat_aml_v5` with repair | 48/100 | 48.0% | 38.5–57.7% |

GAT alone answered 13 questions correctly that the baseline missed; the
baseline alone answered 7 that GAT missed. The observed paired gain is 6
percentage points (exact two-sided McNemar p ≈ 0.26), so this benchmark does
not establish a reliable overall gain. The Wilson intervals treat questions
as independent and may be too narrow because five share each template.
Repair changed some selected queries but produced no net accuracy gain.

| Category | Baseline | GAT |
|---|---:|---:|
| Complex aggregation | 5/20 | 14/20 |
| Complex retrieval | 5/20 | 0/20 |
| Evaluation query | 20/20 | 20/20 |
| Simple aggregation | 3/20 | 4/20 |
| Simple retrieval | 9/20 | 10/20 |

The 55-question development score of 45/55 (81.82%) for both v5 models and
the earlier v3 repair score of 49/55 (89.1%) must not be presented as
held-out results. The v1 holdout has now been used; any further tuning based
on these failures needs a new sealed test set for a final generalization claim.

## V6 financial continuation and new v2 test

The v1 100-question set became **development data** for v6 after its v5 scores
were inspected. `src/make_aml_train_v5.py` generated 938 unique financial
pairs: 500 sampled from the previous focused set and 438 new pairs aimed at
missing filters, sender/recipient direction, aggregation, and sorting/limits.
It excludes exact v1 and 55-question development questions and gold queries.
Both v6 models used these pairs, 500 Mind the Query replay examples, a 5e-6
backbone learning rate, three epochs, and raw greedy execution accuracy on v1
for checkpoint selection. The GAT/schema layers used a 2e-5 learning rate.

The GAT selected epoch 2 at **91/100 (91%)** on v1; the matched text-only
baseline selected epoch 2 at **69/100 (69%)**. These are **development scores**.
The 50-question v2 test was frozen before v6 training. Its ten new template
families have no exact question, exact Cypher, or normalized Cypher-shape
overlap with the v6 training file or v1, and all 50 gold queries executed and
returned rows on Neo4j. Its SHA-256 and verification record are in
`benchmarks/aml_holdout_v2_verification.json`.

| V2 system | Correct | Execution accuracy | 95% Wilson interval |
|---|---:|---:|---:|
| Matched `baseline_aml_v6` + execution checking | 32/50 | 64.0% | 50.1–75.9% |
| `gat_aml_v6` top query | 36/50 | 72.0% | 58.3–82.5% |
| **`gat_aml_v6` + execution checking** | **40/50** | **80.0%** | **67.0–88.8%** |

Per-question results are saved in `results/aml_holdout_v2_raw.json`. GAT plus
execution checking was uniquely correct on 9 questions; the baseline was
uniquely correct on 1. Complex aggregation scored 20/20 GAT versus 16/20
baseline; complex retrieval 14/15 versus 10/15; simple aggregation 6/15 for
both. The gain is concentrated in a few template families. Five questions
share each family, so the question-level intervals can understate uncertainty.
Schema/value repair was **not** evaluated for v6 and is not part of this 80%
result. Further tuning against v2 would require a new sealed test for another
independent estimate.
