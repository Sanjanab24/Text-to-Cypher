# GraphLens GAT model card

## Task and scope

GraphLens translates a natural-language question and a Neo4j graph schema into a read-only Cypher query. Its main use case is querying the IBM AMLworld financial transaction graph. It does **not** classify laundering transactions or run a GAT over all 5.08 million transaction edges. The GAT encodes the much smaller **database schema graph** to help a CodeT5+ decoder select labels, relationships, properties, and traversal directions.

## Architecture

The backbone is CodeT5+ 220M. `src/gat_model.py` constructs a schema graph with nodes for labels, relationship types, and properties. Typed edges connect labels to properties and to relationship start/end positions. Schema-node name embeddings attend to the encoded question; two relation-aware GATv2 layers pass information over the schema edges. The resulting schema vectors are appended to the T5 encoder memory, where the decoder can attend to them while producing Cypher. The GAT/schema component adds 6,511,104 parameters to the 222,882,048-parameter backbone.

The financial application uses four-beam execution checking. This is a pipeline component, separate from the GAT model's top prediction. Earlier versions also tested schema/value repair; it is not used for the v6 result. The app shows the generated Cypher so a user can inspect it.

## Training and data

The cross-schema GAT checkpoint `gat_t5` was trained on Mind the Query for two epochs. `gat_aml_v3` adapted it to the financial graph using 2,000 resampled rows from 981 original synthetic financial pairs and 1,000 replay pairs. Its best epoch was selected on entity-resolution validation, not financial validation.

The `gat_aml_v4` experiment starts from `gat_t5`, uses 1,885 unique synthetic financial pairs (981 original plus 904 from 19 additional query families) and 1,000 replay pairs. The `--financial_val` option selected its best checkpoint using raw greedy execution accuracy on the 55-question financial development set. A text-only `baseline_aml_v4` used the same financial pairs, replay sample, backbone learning rate, and checkpoint-selection rule. The GAT/schema layers use a separate higher learning rate. V5 continued from v4 on 1,118 focused financial pairs and 500 replay pairs. The current `gat_aml_v6` and matched `baseline_aml_v6` continue from v5 on 938 financial pairs, including 438 new examples focused on multi-condition queries, and 500 replay pairs. V6 checkpoints were selected on the previously scored v1 100-question set, which became development data. Training commands are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Evaluation status

On a fixed 1,000-question unseen-schema Mind the Query sample, the saved cross-schema GAT plus execution checking scored **60.5%** versus **50.5%** for the text-only baseline. On the 55-question financial **development** set, `gat_aml_v3` scored **43/55 (78.2%)** before repair and **49/55 (89.1%)** after repair; the adapted text-only model scored **44/55 (80.0%)**. Repair rules were refined on these 55 questions, so 89.1% must not be called held-out accuracy.

A 100-question financial benchmark was frozen before v4 training. It contains 20 question families, has no duplicate or exact question/query overlap with the training and development sets, and has no matching normalized Cypher shapes in those sets. All 100 reference queries executed and returned rows on the local `aml` graph. The completed v4 GAT run selected epoch 2 at **39/55 (70.91%) raw greedy accuracy** on the financial development set. The matched text-only baseline selected epoch 3 at **38/55 (69.09%)** on the same set. See [benchmarks/README.md](benchmarks/README.md) for the benchmark hash and protocol.

Four-beam development diagnostics later scored v4 GAT at **40/55 raw top-beam**
and **41/55 with execution checking**, compared with **39/55** and **40/55**
for the matched text-only model. The focused v5 continuation addresses those
diagnosed financial errors. The benchmark remained sealed during this development step.

The focused `gat_aml_v5` continuation selected epoch 0 at **45/55 (81.82%)
raw greedy execution accuracy** on the financial development set. The matched
v5 text-only baseline selected epoch 2 at **45/55 (81.82%)**. These are
development scores. The later held-out evaluation used these selected checkpoints.

On the **v1 100-question financial test**, the matched v5 text-only baseline scored
**42/100 (42%)**, raw GAT plus execution checking scored **48/100 (48%)**, and
GAT plus repair also scored **48/100 (48%)**. GAT alone was correct on 13
questions and the baseline alone on 7. This observed six-point gain is
uncertain (exact two-sided McNemar p ≈ 0.26), and family-shared templates
make question-level confidence intervals optimistic. GAT improved complex
aggregation from 5/20 to 14/20 but fell from 5/20 to 0/20 on complex
retrieval. Repair added no v1 benefit. This v1 set was subsequently used for
v6 development and is no longer an independent test for v6.

The frozen **v2 50-question financial test** was authored and verified before
v6 training, with zero exact question, exact Cypher, or normalized Cypher-shape
overlap with v6 training and v1. The matched text-only baseline scored **32/50
(64%)**. GAT's top query scored **36/50 (72%)**; GAT plus four-beam execution
checking scored **40/50 (80%)**. GAT was uniquely correct on 9 questions and
the baseline on 1. By category, GAT scored 20/20 complex aggregation,
14/15 complex retrieval, and 6/15 simple aggregation. These 50 questions
share ten templates, so the observed 16-point gain needs confirmation on
broader questions and other financial graphs. The 91/100 v6 score on v1 was
used for checkpoint selection and is a development result.

## Limitations

- Synthetic training questions cover only selected Cypher structures and financial vocabulary.
- A single financial graph snapshot cannot establish performance on every financial institution's data.
- Execution agreement on one database can accept a logically wrong query that happens to return the same rows.
- Five holdout questions share each template family, so question-level uncertainty understates their dependence.
- Live use needs local model checkpoints and a running Neo4j instance. Generated Cypher is shown for inspection and executed through a read-only session with a timeout.
