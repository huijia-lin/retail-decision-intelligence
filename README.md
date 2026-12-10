# RetailIQ · Retail Decision Intelligence

Which departments protect gross profit, where do refunds distort the picture, and can yesterday’s activity improve tomorrow’s order forecast? RetailIQ answers those questions on three years of **synthetic Australian retail data** in an independent, AI-assisted portfolio project.

[Business report (PDF)](RetailIQ_Write_Up.pdf) · [Standalone HTML report](RetailIQ_Write_Up.html) · [Analysis notebook](RetailIQ_Analysis.ipynb) · [Data dictionary](DATA_DICTIONARY.md)

![Ridge and a seven-day seasonal baseline compared with actual daily orders across the final 90 days](results/forecast.png)

## Findings

| Business question | Finding |
| --- | --- |
| Where is gross profit concentrated? | Electronics contributed **29.37M**, about 42% of the **69.85M** pre-return total. Clothing had the highest department margin at **68.3%**. |
| Where do scale and unit economics differ? | Queensland led gross profit at **13.74M**. Tasmania led gross profit per order at **435.14**. |
| How do promoted items compare? | Promoted items had lower observed gross profit per unit in all six departments. The comparison supports prioritizing a controlled promotion test. |
| What can change the financial picture? | **120.71M** recorded sales and **1.66M** observed refunds produced **119.05M** observed net sales. **130** item lines had more units returned than sold. All **188** Q3 2018 customer sign-ups lacked a phone number. |

All monetary values are in source currency units. The data contains 598,537 rows across 13 tables, including 164,968 orders and 420,016 line items.

![Recorded sales and pre-return gross profit by department](results/department.png)

## Architecture and methodology

1. **Ingest and audit.** Standard PyArrow reads original Parquet files from a directory or ZIP. The pipeline records SHA-256 for each file and audits duplicate rows, primary keys, and missing values.
2. **Build and reconcile.** Pandas joins order, product, and store dimensions at validated grains. Item totals reconcile to orders. Returns are aggregated to item level before joining, and excess return units remain flagged in the financial figures.
3. **Analyze.** Aggregate sales, margin, and promotion comparisons by department and store region. Estimate repeat purchase by first-observed-purchase cohort. Summarize 3,139 identified buyers using four exploratory K-means clusters on log-transformed, standardized recency, frequency, and net spend.
4. **Evaluate and report.** Use chronological holdouts and simple baselines. The CLI and Jupyter notebook share the same Python implementation. Outputs are aggregate CSVs, Matplotlib figures, and a JSON metrics file.

## Local Delta Lake pipeline

The PySpark pipeline ingests all 13 pinned Parquet tables into Bronze and reconciles item and order facts in Silver. Gold publishes date, product, and store dimensions, a sale-line fact, and daily KPIs overall and by department and store region. Delta MERGE applies new and corrected refunds to the affected sales and their original sale dates. Each snapshot records input checksums and table lineage. See the [lakehouse runbook](docs/lakehouse.md) for the model, batch manifests, and local recovery.

The [Databricks deployment runbook](docs/databricks.md) covers the development bundle for full snapshots in Unity Catalog managed Delta tables.

## RetailIQ Analysis Assistant

The local assistant answers questions against Gold tables, ranks sales segments, and replays late refunds. It can also explain weekly purchase simulations from a local report, including fill, cost, and budget compliance. Sample questions work without an API key. See the [assistant runbook](docs/assistant.md) for the demo, free-form OpenAI mode, and the Gold and planning evaluation suites.

## Supply chain planning experiment

The planning module backtests cumulative sales for a pooled physical-store SKU portfolio, then compares weekly replenishment policies under three explicit inventory scenarios. The `--optimize` experiment uses mixed-integer optimization to select a forecast and safety stock rule for each SKU, then compares those choices with a uniform rule on later data. The `--rolling-optimize` command repeats the comparison on ten historical holdouts. Use `--weekly-budget` to compare purchase allocation rules under a shared weekly cap. See the [planning runbook](docs/planning.md) for the commands, results and assumptions.

## Marketing measurement and causal inference

The marketing module measures promotion economics, quantifies overlap across products, stores, channels and dates, and analyzes randomized offers by assigned unit. It includes a synthetic experiment with known effects and a sample-size calculator. [Marketing measurement runbook](docs/marketing.md)

## Model evaluation

| Task | Holdout | Model and baseline | Decision |
| --- | --- | --- | --- |
| Next-day order volume | Final 90 days, with actual observations available through the prior day | Ridge MAE **28.66** vs **33.59** orders for the seven-day seasonal baseline, a **14.7%** reduction. RMSE **49.18** vs **59.16**. | Backtest across more windows before planning deployment. |
| No purchase in the next 30 days | November 1, 2019 snapshot of 2,936 identified customers active in the prior 90 days | Logistic ROC AUC **0.506**. Average precision **0.199**, in line with prevalence. Brier **0.15987** vs **0.15973** for constant training prevalence (lower is better). | Hold back customer targeting. |

## Reproduce locally

From the repository root, create and activate a Python 3.12 environment and install the dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. If you already have the Parquet files under `data/raw`, skip the download. Otherwise, download the pinned public revision. The hashes are recorded in [data-source.json](data-source.json).

```sh
python -m pip install huggingface_hub
hf download SDataPro/maycee-retail-dataset --repo-type dataset --revision 4ee68a333b61a81feeaa5ed1420661144d48ba16 --include "data/*/*.parquet" --local-dir data/raw
```

```sh
python RetailIQ_Analysis.py --data data/raw --out artifacts/run
python -m pytest -q
jupyter lab RetailIQ_Analysis.ipynb
```

Use `--archive path/to/maycee-retail.zip` in place of `--data` to read an existing ZIP of the original files. For the notebook and tests, set `RETAILIQ_DATA` to a different directory or ZIP. Integration tests use `data/raw` by default and skip if that directory is absent. Reruns write to ignored `artifacts/` paths. The checked-in figures and tables are aggregate results from the verified command-line run. The notebook is distributed with cleared outputs.

The analysis CLI and notebook produce the same 25 aggregate files within a single environment. The published files were generated with Python 3.12, PyArrow 26.0.1, pandas 3.0.2, and scikit-learn 1.9.1. The last digits of numeric exports and the rendered charts can differ across environments. The tests check the 13 input hashes, financial reconciliations, and model evaluation.

### Reproduce the planning and assistant demo

With the pinned data and analysis dependencies in place, run the four planning experiments.

```sh
python -m retailiq_planning
python -m retailiq_planning --optimize
python -m retailiq_planning --rolling-optimize
python -m retailiq_planning --weekly-budget
```

The commands create separate report directories under `artifacts/`. Use `--out` with a fresh directory to rerun a report. To evaluate and browse the weekly budget results, install the optional dependencies and build a local Gold snapshot with JDK 21.

```sh
python -m pip install -r requirements-lakehouse.txt -r requirements-assistant.txt
python -m retailiq_lakehouse --output artifacts/lakehouse
python -m retailiq_assistant.evaluate --planning artifacts/planning-weekly-budget
python -m retailiq_assistant --planning artifacts/planning-weekly-budget
```

Open [localhost:5050](http://127.0.0.1:5050) and choose a weekly purchase planning sample. The 21-case planning evaluation and sample mode run without an API key. Gold refund evaluation also requires the demo comparison snapshot. [Assistant runbook](docs/assistant.md#run-the-evaluation) · [Lakehouse runbook](docs/lakehouse.md#run)

## Limitations

- Synthetic history illustrates the workflow. It provides no evidence of lift or savings at a real retailer.
- The observed refund window ends on December 31, 2019. Late refunds may be missing, and pre-return gross profit excludes refund recovery, restocking, and operating costs.
- Promotion selection and product mix confound the observed comparisons. Store geography and recorded timestamps cannot establish customer residence or staffing needs.
- Current-state dimensions limit historical segmentation. K-means groups describe the observed window. The predictive results cover just one holdout per task, and customers can repeat across training snapshots.

## Dataset credit

SData (2026), *Maycee Retail Dataset*, free 2017–2019 release. RetailIQ joins and aggregates the public data, then adapts it into summary tables, model evaluations, and charts. The repository includes only aggregate outputs. [Dataset card](https://huggingface.co/datasets/SDataPro/maycee-retail-dataset) · [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The dataset is synthetic. AI assisted with the implementation and documentation.
