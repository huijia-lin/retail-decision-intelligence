# RetailIQ Analysis Assistant

The local web app uses three read-only tools against Gold Delta tables. Sample mode runs the same queries directly, with no model credentials. Free-form questions use OpenAI function calling to select tools and explain their results. The page shows the query period, filters, results and Delta table versions independently of the generated answer.

| Tool | Supported analysis |
| --- | --- |
| `sales_kpis` | Orders, sales, refunds, net sales and pre-return gross profit for a period, optionally narrowed by department or store region. |
| `compare_segments` | Rank departments or store regions by sales, refunds, net sales, orders, gross profit or margin. Order counts are distinct within each group. |
| `refund_impact` | Compare a baseline with its successor after a refund batch. Shows changes by original sale day, department and region. |

## Start the app

Install the assistant dependencies in the repository's Python environment. Use the [lakehouse runbook](lakehouse.md) to build the baseline snapshot from the pinned Maycee release.

```sh
python -m pip install -r requirements-assistant.txt
python -m retailiq_assistant --snapshot artifacts/lakehouse
```

Open [localhost:5050](http://127.0.0.1:5050) and choose a sample. To ask your own questions, start the app with `OPENAI_API_KEY` set in the server environment. `OPENAI_MODEL` defaults to `gpt-5-mini`. The API receives the question and aggregate tool results. The queries read Gold tables on your computer. Keep the app bound to localhost.

## Replay a late refund

The demo command creates a separate synthetic refund dated January 5, 2020 for a sale from January 1, 2017. It verifies the pinned input shard before creating the batch under ignored `artifacts/`. Build a successor snapshot and pass it to the assistant.

```sh
python -m retailiq_assistant.demo_batch
python -m retailiq_lakehouse \
  --base artifacts/lakehouse \
  --data artifacts/assistant-refund-batch \
  --manifest artifacts/assistant-refund-batch/batch.json \
  --output artifacts/lakehouse-assistant-demo
python -m retailiq_assistant \
  --snapshot artifacts/lakehouse \
  --comparison artifacts/lakehouse-assistant-demo
```

Choose **Replay a late refund**. The January 1, 2017 Home & Garden group in NSW shows 46.94 more refunds and 46.94 less net sales, in source currency units.

## Run the evaluation

The pinned Maycee suite has 20 questions covering totals, rankings, order grain, refund replay, and out-of-range dates. Exact expected values come from published RetailIQ results and the synthetic batch. The default run is local and checks the tool results.

```sh
python -m retailiq_assistant.evaluate \
  --snapshot artifacts/lakehouse \
  --comparison artifacts/lakehouse-assistant-demo
```

Add `--ai` to also send the questions through the configured model and check its routing and returned evidence. That mode uses the OpenAI API. Run `python -m pytest -q tests/test_assistant.py` for the independent fixture and mocked-model tests.
