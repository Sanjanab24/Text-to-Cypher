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

- **Fine-tuned GAT:** `gat_aml_v3` continues the cross-schema GAT model on a category-balanced financial set.
  The training code supports separate learning rates for the CodeT5+ backbone and GAT/schema layers.
- **Financial query repair:** the system proposes schema- and value-aware corrections to generated Cypher,
  then checks candidates on Neo4j. The raw model query and selected query can both be inspected in the demo.
- **Streamlit demo:** a focused five-page interface with Overview, Try the model, Results, Method, and Graph
  schema views. The financial page uses `gat_aml_v3` plus repair; other graphs use the cross-schema GAT model.
- **Reproducible comparison:** raw GAT and repair-assisted financial evaluations are saved separately in
  `results/`, alongside the earlier benchmark results used by the charts.

## Results

On **55 hand-written financial questions** over a Neo4j graph of **5.08 million transfers** built from IBM AMLworld:

| Setup | Correct | Execution accuracy |
|---|---:|---:|
| Zero-shot GAT + execution check | 19 / 55 | 34.5% |
| Earlier GAT adaptation + execution check | 40 / 55 | 72.7% |
| **Balanced GAT adaptation (`gat_aml_v3`) + execution check** | **43 / 55** | **78.2%** |
| **Balanced GAT + schema/value repair** | **49 / 55** | **89.1%** |
| Adapted CodeT5+ baseline + execution check | 44 / 55 | 80.0% |

The 89.1% repair-assisted score is a **development-set result**: repair rules were refined after examining errors
on these same 55 questions. A fresh held-out financial set is needed to estimate generalization. The 78.2% score
is the fine-tuned GAT without the repair step. On 1,000 questions from unseen graph schemas, GAT + execution check
scores **60.5%**, compared with **50.5%** for the CodeT5+ baseline.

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
    D --> R[Schema/value repair<br/>financial graph only]
    R --> X{Execution check<br/>on Neo4j}
    X --> A[Answer + Cypher]
```

1. **Text encoder:** CodeT5+ 220M reads the question and the database schema written as text.
2. **GAT schema encoder (our contribution):** every label, relationship type and property becomes a node; nodes
   attend to the question (schema linking), and two relation-aware GATv2 layers pass this along the schema. The
   node vectors join the encoder output, so the decoder sees both the words and the schema graph.
3. **Financial fine-tuning:** the current GAT run starts from the cross-schema checkpoint and trains on 2,000
   category-balanced rows sampled from 981 original financial pairs, alongside 1,000 replayed benchmark pairs.
   The GAT/schema layers use a higher learning rate than the pretrained CodeT5+ backbone. The best checkpoint
   is selected on the benchmark validation graph, not on the 55 financial questions.
4. **Schema/value repair:** for financial queries only, the app proposes conservative corrections to candidate
   Cypher before execution. It can normalize stored values, numeric magnitudes and selected projections. The
   original candidates remain available.
5. **Execution check:** beam search proposes 4 queries; candidates run on Neo4j (read-only), and the first that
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
| Financial test set (ours, `src/aml_questions.py`) | 55 questions with reference Cypher | Financial evaluation |
| Original synthetic financial training set (`src/make_aml_train.py`) | 981 question-Cypher pairs | Earlier adaptation |
| Balanced financial training set (`src/make_aml_train_v2.py`) | 2,000 resampled rows, 400 per category | Current GAT adaptation |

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
  aml_questions.py         55 financial test questions
  make_aml_train.py        synthetic financial training data
  make_aml_train_v2.py     deterministic category resampling for current GAT run
  cypher_repair.py         financial schema/value repair candidates
  check_aml.py             financial evaluation
  inference.py, app_utils.py   single-question inference for the demo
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

**Fine-tune the current financial GAT run**

```bash
.venv\Scripts\python.exe src\make_aml_train.py
.venv\Scripts\python.exe src\make_aml_train_v2.py --per_category 400
.venv\Scripts\python.exe src\train_baseline.py --gat --run gat_aml_v3 --init_from gat_t5 --extra data/processed/aml_train_v2.jsonl --replay 1000 --epochs 3 --backbone_lr 1e-5 --gat_lr 5e-5
```

The reported checkpoint is `models/gat_aml_v3/best` (epoch 0). Training resumes from `last.pt` if the same run
name already exists; use a new run name for a fresh experiment. Neo4j must be available during training because
checkpoint selection executes validation queries.

**Evaluate on the financial test set**

```bash
.venv\Scripts\python.exe src\check_aml.py --baseline baseline_aml --gat gat_aml_v3 --out aml_check_gat_aml_v3
.venv\Scripts\python.exe src\check_aml.py --baseline baseline_aml --gat gat_aml_v3 --repair_gat --out aml_check_gat_aml_v3_repaired
```

**Run the demo**

```bash
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open http://localhost:8501. The Overview introduces the project, Try the model accepts a question or an example,
Results compares the saved evaluations, Method explains the pipeline, and Graph schema explores the database
structure. The demo shows the answer and the generated Cypher in an expander; when the selected query differs from
the raw top GAT candidate, both are visible. It uses `gat_aml_v3` with schema/value repair for the financial graph.
The trained checkpoints and Neo4j databases are local assets, so a clone needs the setup in [SETUP.md](SETUP.md)
and a trained or copied `models/gat_aml_v3/best` checkpoint before the live demo can answer questions.

## Limitations and future work

- Value linking and repair cover only a subset of database values and query forms.
- Long questions with several conditions remain hard (complex retrieval).
- The repair-assisted financial result needs an independent held-out evaluation set.
- Future work: broader value linking, grammar-constrained decoding, schema augmentation, real banking data.

## Acknowledgements

Mind the Query (Chauhan et al., EMNLP 2025), IBM AMLworld (Altman et al., NeurIPS 2023), CodeT5+ (Salesforce),
PyTorch Geometric, Hugging Face Transformers and Neo4j.
