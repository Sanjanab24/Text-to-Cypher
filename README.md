# GraphLens: graph attention for financial text-to-Cypher

Ask a graph database a question in plain English and get the answer. The system translates the question into
**Cypher** (the query language of Neo4j), runs it, and returns the result, with a focus on **financial transaction
graphs** (accounts, banks, owners and money transfers).

```
Question:  Who is the entity with the largest number of accounts?
Cypher:    MATCH (e:Entity)-[:OWNS]->(a:Account)
           RETURN e.name, count(a) AS n ORDER BY n DESC LIMIT 1
Answer:    Corporation #34854 (7,820 accounts)
```

This is an NLP **semantic parsing** project: the hard part is *schema linking*, grounding the words of a question
in the labels, relationships and properties of a database the model may never have seen.

## Current version

- **Fine-tuned GAT:** `gat_aml_v6` continues the cross-schema GAT through financial adaptation and focused
  training on multi-condition queries. The CodeT5+ backbone and GAT/schema layers use separate learning rates.
- **Execution checking:** four GAT queries are proposed; Neo4j selects the first valid one that returns rows.
  The top query and selected query can both be inspected in the demo.
- **Streamlit demo:** a focused five-page interface with Overview, Try the model, Results, Method, and Graph
  schema views. The financial page uses `gat_aml_v6`; other graphs use the cross-schema GAT model.
- **Reproducible comparison:** the matched text-only baseline and GAT were evaluated on the same frozen
  50-question financial test. Per-question outputs are saved in `results/aml_holdout_v2_raw.json`.

## Results

On **50 new financial test questions** over a Neo4j graph of **5.08 million transfers** built from IBM AMLworld:

| Setup | Correct | Execution accuracy |
|---|---:|---:|
| Matched CodeT5+ baseline + execution check | 32 / 50 | 64.0% |
| GAT (`gat_aml_v6`) top query | 36 / 50 | 72.0% |
| **GAT + execution check** | **40 / 50** | **80.0%** |

The observed gain over the matched baseline is **16 percentage points** with execution checking. GAT alone
gets 9 questions right that the baseline misses; the baseline alone gets 1 right that GAT misses. Five questions
share each of ten template families, so the result needs confirmation on a larger, more varied test. The
**91/100 v6 score** used previously scored questions for checkpoint selection and is a **development score**.
The older v5 system scored **48/100** on the v1 benchmark before that benchmark was used for v6 development.
On 1,000 questions from unseen graph schemas, GAT + execution check scores **60.5%**, versus **50.5%** for
the CodeT5+ baseline.

Metric: **execution accuracy**, meaning the generated query returns the same result as the reference query.
Full details are in [EXPERIMENTS.md](EXPERIMENTS.md).

## How it works

```mermaid
graph LR
    Q[Question] --> T[Question + schema as text]
    S[(Neo4j schema)] --> T
    S --> G[Schema graph]
    T --> E[CodeT5+ encoder]
    E --> L[GAT schema encoder:<br/>schema linking + 2 GATv2 layers]
    G --> L
    E --> D[CodeT5+ decoder<br/>4 beam candidates]
    L --> D
    D --> X{Execution check<br/>on Neo4j}
    X --> A[Answer + Cypher]
```

1. **Text encoder:** CodeT5+ 220M reads the question and the database schema written as text.
2. **GAT schema encoder (our contribution):** every label, relationship type and property becomes a node; nodes
   attend to the question (schema linking), and two relation-aware GATv2 layers pass this along the schema. The
   node vectors join the encoder output, so the decoder sees both the words and the schema graph.
3. **Financial fine-tuning:** v4 starts from the cross-schema checkpoint and trains on 1,885 unique financial
   pairs with 1,000 replayed benchmark pairs. V5 continues from v4 on 1,118 focused financial pairs and 500
   replay pairs. V6 continues from v5 on 938 financial pairs, including 438 new examples, and 500 replay pairs.
   V6 checkpoints are selected on the previously scored 100-question v1 set, now used as development data.
   The 50-question v2 test was frozen before v6 training and scored after checkpoint selection.
4. **Execution check:** beam search proposes 4 queries; candidates run on Neo4j (read-only), and the first that
   returns rows is kept. The reference answer is never used to choose a query.

| Part | Parameters |
|---|---|
| CodeT5+ backbone (12 + 12 layers, hidden size 768) | 222,882,048 |
| GAT schema encoder | 6,511,104 |
| **Total** | **229,393,152** |

## Datasets

| Dataset | Size | Used for |
|---|---|---|
| [Mind the Query](https://github.com/endeavorXx/Mind-the-Query) | 27,529 question-Cypher pairs, 11 Neo4j databases | Learning Cypher (training, validation) |
| [IBM AMLworld HI-Small](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) (CDLA-Sharing 1.0) | 5,078,345 transfers, 518,581 accounts, 166,207 entities, 30,470 banks | Financial transaction graph |
| Financial development set (ours, `src/aml_questions.py`) | 55 questions with reference Cypher | Model selection and repair development |
| Financial v1 set (ours, `benchmarks/aml_holdout_v1.jsonl`) | 100 questions in 20 template families | V5 test, then V6 development |
| Financial v2 test (ours, `benchmarks/aml_holdout_v2.jsonl`) | 50 questions in 10 template families | V6 final evaluation |
| Original synthetic financial training set (`src/make_aml_train.py`) | 981 question-Cypher pairs | Earlier adaptation |
| Unique financial training set (`src/make_aml_train_v3.py`) | 1,885 pairs | V4 financial adaptation |
| Focused continuation set (`src/make_aml_train_v4.py`) | 1,118 pairs, including 559 new examples | V5 financial continuation |
| Focused continuation set (`src/make_aml_train_v5.py`) | 938 pairs, including 438 new examples | V6 financial continuation |

The v2 test was frozen before v6 training, audited for question, query, and normalized-query-shape overlap,
and its 50 reference queries were verified against Neo4j. See [benchmarks/README.md](benchmarks/README.md).

See [MODEL_CARD.md](MODEL_CARD.md) for the GAT architecture, training data, evaluation status, and limitations.

Raw/processed datasets and trained model checkpoints are **not** in this repository (size and licences). The
saved evaluation JSON files are included, so the Results page can display the measured scores. Running live
inference requires the checkpoints and Neo4j databases described below.

Financial graph schema:

```
(:Entity {name, entity_type})-[:OWNS]->(:Account {account_number})-[:HELD_AT]->(:Bank {name, country, is_crypto})
(:Account)-[:TRANSFERRED_TO {amount_paid, payment_currency, payment_format, is_laundering,
                             laundering_pattern, timestamp, ...}]->(:Account)
```

## Repository structure

```
streamlit_app.py           web demo (entry point)
app_pages/                 overview, live demo, results, method and schema pages
src/
  load_mtq_graphs.py       load the Mind the Query databases into Neo4j
  build_aml_graph.py       build the financial graph from AMLworld
  prepare_mtq.py           clean the benchmark and split it by database
  serialize.py             write a schema as model input text
  gat_model.py             schema graph + GAT schema encoder
  train_baseline.py        training: baseline, GAT (--gat), fine-tuning (--init_from/--extra)
                           supports separate --backbone_lr and --gat_lr for GAT runs
  predict.py               beam search, execution check (--exec_guided), scoring
  evaluate.py              execution accuracy, exact match, validity
  aml_questions.py         55 financial development questions
  make_aml_train.py        synthetic financial training data
  make_aml_train_v3.py     unique financial adaptation pairs
  make_aml_train_v4.py     focused continuation pairs
  make_aml_train_v5.py     v6 multi-condition continuation pairs
  cypher_repair.py         financial schema/value repair candidates
  check_aml.py             financial evaluation
  inference.py, app_utils.py   single-question inference for the demo
benchmarks/                frozen financial test questions and verification records
SETUP.md  DATA.md  EXPERIMENTS.md   detailed setup, data notes and results
```

## Setup

Requirements: Windows or Linux, an NVIDIA GPU (developed on an RTX 5050, 8 GB), Python 3.11, Neo4j Desktop.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

1. Install **Neo4j Desktop**, create and start a local instance, and set its memory (page cache 2 GB recommended
   for the 5-million-transfer graph).
2. Copy `.env.example` to `.env` and fill in the Neo4j password and paths. Never commit `.env`.
3. Download the datasets and load the graphs as described in [SETUP.md](SETUP.md).

> **Windows Smart App Control:** if Windows blocks Python or `streamlit.exe`, base the environment on the signed
> python.org Python 3.11 (`python -m venv --upgrade .venv`) and always start tools as
> `.venv\Scripts\python.exe -m <tool>`.

## Usage

All commands run from the project folder with Neo4j running (PowerShell shown).

**Prepare data**

```bash
.venv\Scripts\python.exe src\load_mtq_graphs.py
.venv\Scripts\python.exe src\build_aml_graph.py
.venv\Scripts\python.exe src\prepare_mtq.py
```

**Train**

```bash
.venv\Scripts\python.exe src\train_baseline.py --run baseline_t5
.venv\Scripts\python.exe src\train_baseline.py --gat --run gat_t5 --epochs 2
```

**Reproduce the current financial GAT run**

```bash
.venv\Scripts\python.exe -B src\make_aml_train_v3.py
.venv\Scripts\python.exe -B src\train_baseline.py --gat --run gat_aml_v4 --init_from gat_t5 --extra data/processed/aml_train_v3.jsonl --replay 1000 --epochs 5 --patience 2 --backbone_lr 1e-5 --gat_lr 5e-5 --financial_val
.venv\Scripts\python.exe -B src\make_aml_train_v4.py
.venv\Scripts\python.exe -B src\train_baseline.py --gat --run gat_aml_v5 --init_from gat_aml_v4 --extra data/processed/aml_train_v4_focus.jsonl --replay 500 --epochs 3 --patience 2 --backbone_lr 5e-6 --gat_lr 2e-5 --financial_val
.venv\Scripts\python.exe -B src\make_aml_train_v5.py
.venv\Scripts\python.exe -B src\train_baseline.py --gat --run gat_aml_v6 --init_from gat_aml_v5 --extra data/processed/aml_train_v5_focus.jsonl --replay 500 --epochs 3 --patience 2 --backbone_lr 5e-6 --gat_lr 2e-5 --financial_val --financial_val_file benchmarks/aml_holdout_v1.jsonl
```

The reported checkpoint is `models/gat_aml_v6/best` (epoch 2). Training resumes from `last.pt` if the same run
name already exists; use a new run name for a fresh experiment. Neo4j must be available during training because
checkpoint selection executes validation queries.

**Evaluate on the frozen 50-question financial test**

```bash
.venv\Scripts\python.exe -B src\check_aml.py --questions_file benchmarks/aml_holdout_v2.jsonl --baseline baseline_aml_v6 --gat gat_aml_v6 --out aml_holdout_v2_raw
```

The matched baseline training commands and full evaluation protocol are in
[EXPERIMENTS.md](EXPERIMENTS.md). The v2 test has now been scored; further model tuning based on its errors
needs a new sealed test set for another final evaluation.

**Run the demo**

```bash
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open http://localhost:8501. The Overview introduces the project, Try the model accepts a question or an example,
Results compares the saved evaluations, Method explains the pipeline, and Graph schema explores the database
structure. The demo shows the answer and the generated Cypher in an expander; when the selected query differs from
the raw top GAT candidate, both are visible. It uses `gat_aml_v6` with execution checking for the financial graph.
The trained checkpoints and Neo4j databases are local assets, so a clone needs the setup in [SETUP.md](SETUP.md)
and a trained or copied `models/gat_aml_v6/best` checkpoint before the live demo can answer questions.

## Limitations and future work

- Value linking covers only a subset of database values and query forms.
- V6 scored 0/5 on recipient entity counts and 1/5 on flagged currency-conversion counts in the new test.
- The 50 test questions share ten templates and use one financial graph snapshot.
- Future work: broader value linking, grammar-constrained decoding, schema augmentation, real banking data.

## Acknowledgements

Mind the Query (Chauhan et al., EMNLP 2025), IBM AMLworld (Altman et al., NeurIPS 2023), CodeT5+ (Salesforce),
PyTorch Geometric, Hugging Face Transformers and Neo4j.
