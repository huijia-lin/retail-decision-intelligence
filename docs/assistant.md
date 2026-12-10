# RetailIQ Analysis Assistant

The local web app reads Gold Delta tables and optionally uses historical purchase-budget reports. Sample mode runs the same tools without model credentials. Free-form questions use OpenAI function calling to select a tool and its parameters. The page shows the period, filters, results and source versions alongside the answer.

| Tool | Supported analysis |
| --- | --- |
| `sales_kpis` | Orders, sales, refunds, net sales and pre-return gross profit for a period, optionally narrowed by department or store region. |
| `compare_segments` | Rank departments or store regions by sales, refunds, net sales, orders, gross profit or margin. Order counts are distinct within each group. |
| `refund_impact` | Compare a baseline with its successor after a refund batch. Shows changes by original sale day, department and region. |
| `planning_budget` | Compare shortage-priority and proportional allocation in historical simulations by budget tier and scenario. |

## Start the app

Install the assistant dependencies in the repository's Python environment. Use the [lakehouse runbook](lakehouse.md) to build the baseline snapshot from the pinned Maycee release.

```sh
python -m pip install -r requirements-assistant.txt
python -m retailiq_assistant --snapshot artifacts/lakehouse
```

Open [localhost:5050](http://127.0.0.1:5050) and choose a sample. To ask your own questions, start the app with `OPENAI_API_KEY` set in the server environment. `OPENAI_MODEL` defaults to `gpt-5-mini`. For Gold questions, the API receives the question and aggregate tool results. The queries read Gold tables on your computer. Keep the app bound to localhost.

## Explain weekly purchase-budget results

Generate a local report, then add `--planning` when starting the assistant. The report and Gold snapshot must have the same dataset revision. Use a new output directory if you already have a report.

```sh
python -m retailiq_planning --weekly-budget --data data/raw --out artifacts/planning-weekly-budget
python -m retailiq_assistant --snapshot artifacts/lakehouse --planning artifacts/planning-weekly-budget
```

Choose **Compare allocation at the 80% cap** or **Test a seven-day supplier delay at 80%**. The table shows changes in fill and simulated cost, the number of holdouts where both improved, and cap breaches counted from the order log. The evidence includes SHA-256 fingerprints of the report files. The assistant checks that the summary and order log cover the same complete set of holdouts.

With a configured API key, ask in natural language, for example, “Compare fulfillment and cost at 80% when supplier lead time increases by seven days.” OpenAI selects the historical report filters. RetailIQ renders the planning answer from validated local values without sending the planning report rows to the model. The report covers the historical simulation period. Requests passed to the tool for a partial date range, one SKU, or one region receive a scope error. Live inventory and purchase execution are unavailable.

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

For the purchase-budget report, run the 21-case planning suite against the original 30-SKU simulation. It covers all nine budget and scenario combinations, multi-row comparisons, source fingerprints, and requests outside the available scope. Expected metrics come from the holdout comparison and weekly order log.

```sh
python -m retailiq_assistant.evaluate \
  --snapshot artifacts/lakehouse \
  --planning artifacts/planning-weekly-budget
```

The default mode executes each tool with the case's expected parameters. Add `--ai` to send the case questions to OpenAI and check the model's selected parameters and returned evidence. That mode requires `OPENAI_API_KEY`. Run `python -m pytest -q tests/test_assistant.py tests/test_assistant_planning.py` for the independent fixtures and mocked-model tests.
