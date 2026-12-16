# Focused financial GAT continuation (v6, completed)

The new v2 financial test scored **40/50 (80%) GAT with execution checking**
versus **32/50 (64%)** for the matched text-only baseline. The GAT top query
scored **36/50 (72%)**. The earlier v5 test scored 48/100 versus 42/100.
The 91/100 v6 checkpoint-selection score on v1 is a development result.

`src/make_aml_train_v5.py` produced
`data/processed/aml_train_v5_focus.jsonl`: 938 unique pairs, including 438
new pairs focused on multi-condition financial queries. It excludes the exact
questions and gold Cypher from both the 55-question development set and the
previously scored 100-question benchmark. The old training files, checkpoints,
and results remain in place.

The 100-question v1 benchmark has already been scored. For v6 it is **development
data** used for checkpoint selection, never a new test result. The new frozen
benchmark is `benchmarks/aml_holdout_v2.jsonl`: 50 questions in ten new query
families. Its 50 gold queries executed and returned rows on the local `aml`
graph, and it has no exact question/query or normalized Cypher-shape overlap
with the v6 training file or v1 benchmark. The initial draft and corrected
draft remain beside it. Frozen SHA-256:
`5A36171ED61480CEBC9F60D42647CC99103EB263E3787B09DBE7B94B5151B569`.

## Run from PowerShell

Start the Neo4j DBMS containing `aml`, then check its configured Bolt port:

```powershell
cd C:\Projects\NLP_SEE
Test-NetConnection -ComputerName 127.0.0.1 -Port 7687 -InformationLevel Quiet
```

The command must print `True`. If Desktop uses another port, update
`NEO4J_URI` in the local `.env` to match it.

The gold queries have already been verified and the v2 file frozen. Check its
hash before scoring if it has been copied to another machine:

```powershell
Get-FileHash .\benchmarks\aml_holdout_v2.jsonl -Algorithm SHA256
```

Train the GAT continuation, selecting the best epoch on the now-development
v1 questions. A distinct run name protects the v5 checkpoint:

```powershell
.\.venv\Scripts\python.exe -B src\train_baseline.py --gat --run gat_aml_v6 --init_from gat_aml_v5 --extra data/processed/aml_train_v5_focus.jsonl --replay 500 --epochs 3 --patience 2 --backbone_lr 5e-6 --gat_lr 2e-5 --financial_val --financial_val_file benchmarks/aml_holdout_v1.jsonl
```

Train the matched text-only comparison on the same data and validation set:

```powershell
.\.venv\Scripts\python.exe -B src\train_baseline.py --run baseline_aml_v6 --init_from baseline_aml_v5 --extra data/processed/aml_train_v5_focus.jsonl --replay 500 --epochs 3 --patience 2 --lr 5e-6 --financial_val --financial_val_file benchmarks/aml_holdout_v1.jsonl
```

Score the frozen v2 benchmark once, after checkpoint selection:

```powershell
.\.venv\Scripts\python.exe -B src\check_aml.py --questions_file benchmarks/aml_holdout_v2.jsonl --baseline baseline_aml_v6 --gat gat_aml_v6 --out aml_holdout_v2_raw
```

The saved v2 result is `results/aml_holdout_v2_raw.json`. The Streamlit app
now shows the v2 comparison and selects `gat_aml_v6` for financial questions.
The commands above reproduce the completed run with new run names; they are
kept here as a record. V2 has been scored, so further tuning needs a new
independent test.
