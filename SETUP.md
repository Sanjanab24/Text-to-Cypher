# Setup and reproduction

Run the commands below from the project root. The examples use Windows PowerShell, Python 3.11, and a local
Neo4j Desktop instance. Training was developed on an NVIDIA RTX 5050 laptop GPU. A supported GPU makes training
practical; install a PyTorch build appropriate for your own machine.

The repository contains source code and saved evaluation reports. Raw datasets, processed data, Neo4j databases,
and trained model checkpoints are local assets and must be prepared separately. See [DATA.md](DATA.md) for the
data splits and [EXPERIMENTS.md](EXPERIMENTS.md) for the measured results.

## 1. Python environment

Create a Python 3.11 environment and install dependencies:

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

The `cu128` PyTorch build is for the local RTX 50-series GPU; choose the build that matches your hardware.
If Windows Smart App Control blocks an executable, use the signed python.org Python 3.11 to create the virtual
environment and invoke tools through `.venv\Scripts\python.exe -m <tool>`.

## 2. Neo4j

Install Neo4j Desktop and start a local instance that supports multiple databases. For the financial graph,
a 2 GB page cache is recommended. Copy `.env.example` to `.env`, then set `NEO4J_PASSWORD`, `NEO4J_HOME`, and
`NEO4J_JAVA_HOME` for your installation. Keep `.env` private.

```powershell
Copy-Item .env.example .env
```

The default URI is `bolt://localhost:7687`. The loaders use `neo4j-admin` from `NEO4J_HOME`; the Java path is
used to run that command. Neo4j must stay available for data preparation, evaluation, the live app, and
validation during model training.

## 3. Download the datasets

Clone [Mind the Query](https://github.com/endeavorXx/Mind-the-Query) into `data/raw/Mind-the-Query`:

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
git clone https://github.com/endeavorXx/Mind-the-Query data/raw/Mind-the-Query
```

Download the [IBM AMLworld HI-Small files](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
into `data/raw/ibm-aml`. The loader needs `HI-Small_Trans.csv`, `HI-Small_accounts.csv`, and
`HI-Small_Patterns.txt`. With a Kaggle API token saved at `C:\Users\<you>\.kaggle\kaggle.json`:

```powershell
foreach ($f in "HI-Small_Trans.csv", "HI-Small_accounts.csv", "HI-Small_Patterns.txt") {
  .venv\Scripts\kaggle.exe datasets download ealtman2019/ibm-transactions-for-anti-money-laundering-aml -f $f -p data\raw\ibm-aml --unzip
}
```

## 4. Build the Neo4j databases and processed data

These import scripts replace databases with the same names. Preserve any existing Neo4j data you need before
running them.

```powershell
.venv\Scripts\python.exe src\load_mtq_graphs.py
.venv\Scripts\python.exe src\build_aml_graph.py
.venv\Scripts\python.exe src\prepare_mtq.py
foreach ($s in "val", "test_unseen", "test_seen") { .venv\Scripts\python.exe src\evaluate.py gold $s }
```

`load_mtq_graphs.py` creates ten Mind the Query databases, including `entity-resolution` for validation.
Star Wars has no Neo4j dump in this workflow and is training-only. `build_aml_graph.py` creates `aml` with
518,581 accounts and 5,078,345 transfers. `prepare_mtq.py` writes the benchmark splits and `schemas.json`;
the last command caches reference query results for scoring.

Check the environment and source dataset locations:

```powershell
.venv\Scripts\python.exe -B src\check_setup.py
```

All five checks should show `[ OK ]`. The Neo4j check verifies the connection to the default database; it
does not verify that the `aml` and `entity-resolution` databases contain data.

## 5. Create financial training data

The first script creates 981 synthetic question-Cypher pairs from the financial graph. The second creates
2,000 category-balanced rows by deterministic resampling (400 per category); these are not 2,000 independent
questions. It writes a new file and leaves the original training set intact.

```powershell
.venv\Scripts\python.exe src\make_aml_train.py
.venv\Scripts\python.exe src\make_aml_train_v2.py --per_category 400
```

## 6. Train or provide checkpoints

For a fresh reproduction, train the cross-schema baseline and GAT models first, then the financial models:

```powershell
.venv\Scripts\python.exe src\train_baseline.py --run baseline_t5
.venv\Scripts\python.exe src\train_baseline.py --gat --run gat_t5 --epochs 2
.venv\Scripts\python.exe -B src\make_aml_train_v3.py
.venv\Scripts\python.exe -B src\train_baseline.py --run baseline_aml_v4 --init_from baseline_t5 --extra data/processed/aml_train_v3.jsonl --replay 1000 --epochs 5 --patience 2 --lr 1e-5 --financial_val
.venv\Scripts\python.exe -B src\train_baseline.py --gat --run gat_aml_v4 --init_from gat_t5 --extra data/processed/aml_train_v3.jsonl --replay 1000 --epochs 5 --patience 2 --backbone_lr 1e-5 --gat_lr 5e-5 --financial_val
.venv\Scripts\python.exe -B src\make_aml_train_v4.py
.venv\Scripts\python.exe -B src\train_baseline.py --run baseline_aml_v5 --init_from baseline_aml_v4 --extra data/processed/aml_train_v4_focus.jsonl --replay 500 --epochs 3 --patience 2 --lr 5e-6 --financial_val
.venv\Scripts\python.exe -B src\train_baseline.py --gat --run gat_aml_v5 --init_from gat_aml_v4 --extra data/processed/aml_train_v4_focus.jsonl --replay 500 --epochs 3 --patience 2 --backbone_lr 5e-6 --gat_lr 2e-5 --financial_val
.venv\Scripts\python.exe -B src\make_aml_train_v5.py
.venv\Scripts\python.exe -B src\train_baseline.py --run baseline_aml_v6 --init_from baseline_aml_v5 --extra data/processed/aml_train_v5_focus.jsonl --replay 500 --epochs 3 --patience 2 --lr 5e-6 --financial_val --financial_val_file benchmarks/aml_holdout_v1.jsonl
.venv\Scripts\python.exe -B src\train_baseline.py --gat --run gat_aml_v6 --init_from gat_aml_v5 --extra data/processed/aml_train_v5_focus.jsonl --replay 500 --epochs 3 --patience 2 --backbone_lr 5e-6 --gat_lr 2e-5 --financial_val --financial_val_file benchmarks/aml_holdout_v1.jsonl
```

The reported financial GAT checkpoint is `models/gat_aml_v6/best`, selected at epoch 2 by raw greedy execution accuracy
on the previously scored 100-question v1 set, now used as development data. Training writes logs under `results/<run>/train_log.jsonl` and
resumes from `models/<run>/last.pt` if the same run name already exists. Use a new run name for a new experiment.
Copying an existing compatible `best` checkpoint into the corresponding `models/<run>/best` folder is another
way to run inference without retraining.

## 7. Evaluate and launch the app

```powershell
.venv\Scripts\python.exe -B src\check_aml.py --questions_file benchmarks/aml_holdout_v2.jsonl --baseline baseline_aml_v6 --gat gat_aml_v6 --out aml_holdout_v2_raw
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The evaluation command saves the v2 financial report. Open
`http://localhost:8501` for the five-page demo. Its Results page can display the reports included in this
repository; live questions need Neo4j and the relevant model checkpoints. The financial demo uses
`gat_aml_v6` if its checkpoint is present, while other graphs use `gat_t5`.

## Colab note

`notebooks/00_colab_setup.ipynb` is an older environment setup notebook. The current training script runs
Neo4j queries after each epoch to select a checkpoint, so a standard Colab session that cannot reach your
local Neo4j instance cannot reproduce the complete training command above without a reachable database.
