# Supply chain planning experiment

RetailIQ estimates cumulative observed unit sales and compares weekly replenishment policies in a simulated stock pool. The experiment uses the pinned Maycee release and shares the original Parquet loader. Run it from the repository root with the analysis dependencies installed and the source data in place.

```sh
python -m retailiq_planning --data data/raw --out artifacts/planning
python -m pytest -q tests/test_supply_chain_planning.py
```

Use a new output directory for a rerun. The default selects 30 SKUs. Use `--sku-count` to select 20 through 30.

## Forecast design

- The sales target is gross units sold. It pools `in_store` sales from the 13 physical stores that had opened by April 1, 2019. The selection uses SKUs launched by that date with sales in at least 20 of the 26 complete training weeks. It ranks those SKUs using training units.
- Each Monday from September 30 through December 29, the forecast estimates units over the supplier's static lead time plus seven review days. All methods see the same sales history through Sunday. Scored windows end inside the 13-week holdout. Demand for the simulation is available through December 29.
- The benchmarks are a fixed mean from the 26 training weeks, a repeat of the last seven observed days, and the mean of the last four observations for each weekday. Ridge directly predicts cumulative units. Its training target windows finish before each review. Earlier holdout observations become available at later review dates.
- MAE is in units across review windows. Weighted absolute percentage error (WAPE) divides summed absolute errors by summed actual units. Positive signed bias means overforecasting. Windows can overlap, and longer windows contribute more units to WAPE. [Rolling-origin evaluation](https://otexts.com/fpp3/tscv.html)

## Inventory assumptions

The simulated weekly order quantity is the positive gap between the order-up-to target and inventory position, rounded up to whole units. Inventory position includes on-hand and in-transit units. Each target combines the method's forecast and a nonnegative buffer. The calibrated comparison uses each method's 80th percentile of pre-holdout forecast errors. The common-buffer comparison uses the fixed mean buffer for every method per SKU. Calibration uses Monday origins from July 1 with complete windows before the holdout. The percentile is a buffer heuristic from a limited number of overlapping windows.

Every policy starts each SKU with the same on-hand quantity, calculated from the fixed mean and its buffer, and zero in-transit stock. The model receives deliveries at the start of their scheduled day. The review takes place before that day's sales. An unfilled unit is recorded as a lost sale. Source transaction data provides the demand proxy. The model assumes one pooled inventory position per SKU, unrestricted replenishment, and no warehouse or supplier capacity limits. [Periodic review and protection interval](https://rossetti.github.io/RossettiInventoryBook/slides/ch08/06-PeriodicReview.html)

| Scenario | Assumed demand | Assumed actual lead time |
| --- | --- | --- |
| Base | Historical gross unit sales | Supplier lead time |
| Lead delay | Historical gross unit sales | Supplier lead time plus seven days |
| Demand surge | Historical gross unit sales multiplied by 1.2, rounded cumulatively per SKU | Supplier lead time |

Policies keep the same forecast path and planned lead times during the stress scenarios. Higher demand and delayed arrivals affect inventory operations. The historical sales proxy can miss demand when stock was unavailable. The source supplies neither availability records nor actual purchase and arrival history.

Holding cost uses 25% of catalog unit cost annually, prorated per day on ending on-hand units. Each lost unit incurs an assumed penalty of 25% of catalog unit cost. Scenario cost adds those two components. Fill rate is filled units divided by simulated demand units. The cost and service results describe the stated scenarios.

## Outputs

- `selected_skus.csv` records training coverage, the protection horizon, the cost proxy and each policy's calibrated buffer.
- `forecast_predictions.csv` and `forecast_metrics.csv` show the labeled holdout windows and pooled accuracy.
- `inventory_by_sku.csv` and `inventory_scenarios.csv` show simulated costs, fill rates, inventory and stock shortages by scenario, buffer mode and policy.
- `run.json` records the pinned checksums, evaluation dates and assumptions.

## Budget-constrained policy selection

```sh
python -m retailiq_planning --optimize --data data/raw --out artifacts/planning-optimization
python -m pytest -q tests/test_planning_optimization.py
```

For each SKU, the experiment pairs the four forecast methods with 0, 7, 14 and 21 days of safety coverage. It converts that coverage to units using the SKU's mean daily sales before the simulation period. Each period also starts with the same on-hand units for all policies on a SKU, using that mean times the planned protection interval, rounded up. Initial in-transit inventory is zero.

The default 30-SKU portfolio is selected using sales through September 29. Policy selection uses the July 1–September 29 base scenario. The mixed-integer solver chooses exactly one policy per SKU and minimizes simulated holding plus shortage cost. The constraint caps summed average end-of-day on-hand units valued at catalog unit cost. The reference budget is the calibration inventory value of a uniform last-week forecast with seven safety days. Each tier applies 80%, 100% or 120% of that value. Its comparator is the least-cost uniform policy that fits the same calibration cap.

Both portfolios are fixed before the September 30–December 29 holdout. At each weekly review, the forecast uses observed sales through the previous day. The simulator reports realized average on-hand inventory against the calibration cap. Weekly orders have no shared cash or inventory constraint, and the cap does not include stock in transit. The inventory and cost figures are simulation estimates from the stated assumptions.

| Calibration budget | Holdout base fill rate, MILP / uniform | Holdout base cost, MILP / uniform | Holdout base average on-hand value, MILP / uniform |
| --- | --- | --- | --- |
| 80% | 78.01% / 71.96% | 18,457 / 20,870 | 27,503 / 22,415 |
| 100% | 78.01% / 82.82% | 18,457 / 14,605 | 27,503 / 31,757 |
| 120% | 78.01% / 82.82% | 18,457 / 14,605 | 27,503 / 31,757 |

The lead-delay and demand-surge scenarios preserve the same ranking within each tier. The solver chose the same rules at all three caps because its lowest-cost assignment already fit at 80%. The cap is shared within each comparison, while realized inventory varies by policy. The results cover one historical holdout and do not establish a general advantage for either approach.

- `calibration_candidates.csv` records per-SKU simulation totals for each rule.
- `budget_calibration.csv` shows feasibility, capital, cost and fill rate by portfolio.
- `policy_assignments.csv` records the frozen SKU rules.
- `holdout_comparison.csv` reports cost, fill rate, average on-hand value and whether each portfolio exceeds the calibration cap in each scenario.
- `run.json` records the data hashes, periods, budget reference and simulation assumptions.

## Rolling holdout robustness

```sh
python -m retailiq_planning --rolling-optimize --data data/raw --out artifacts/planning-rolling
python -m pytest -q tests/test_planning_rolling.py
```

Ten non-overlapping 13-week holdouts run from July 3, 2017 through December 29, 2019. Each fold selects SKUs from the prior 26 weeks and uses the final 13 weeks of that history for policy calibration. It rebuilds the eligible stores and SKU portfolio, estimates its own reference budget, and freezes both choices before the holdout. Later folds can use sales observed before their own holdout. The last fold reproduces the preceding single-period experiment.

The summary reports two aggregation methods. Fold means weight each paired holdout equally. Pooled fill uses total filled and requested units across paired holdouts. Pooled cost uses summed scenario cost. Fill rate changes are in percentage points. Cost and average on-hand value changes are relative to the uniform policy. Pairs use the same demand and calibration cap. Percentage changes require a positive uniform denominator. The paired and total fold counts show where a comparison was possible.

| Calibration budget | Base folds with lower cost and higher fill | Mean base fill change | Mean base cost change | Pooled base cost change | Mean base on-hand value change |
| --- | --- | --- | --- | --- | --- |
| 80% | 3 of 10 | +1.28 pp | +10.54% | −4.58% | +18.78% |
| 100% | 0 of 10 | −2.34 pp | +19.38% | +24.17% | +1.53% |
| 120% | 0 of 10 | −2.38 pp | +20.84% | +25.63% | +2.78% |

At 80%, the three base wins occurred in the year-end holdout in each year. Base cost was higher when weighting windows equally and lower when summing cost, which gives higher-cost windows more influence. Under a seven-day lead delay and under a 20% demand increase, MILP reduced cost and raised fill rate in four folds each. Mean costs rose 0.25% and 5.00%, while pooled costs fell 8.50% and 7.22%, respectively. The base case at 80% also exceeded the calibration cap in four folds for each method. The holiday pattern is descriptive across three years. The fold populations change over time, and the source has snapshot unit-cost and lead-time proxies. The simulation still allows weekly orders without a portfolio-level cap.

- `folds.csv` records dates, portfolio sizes, and reference budgets.
- `budget_calibration.csv` and `policy_assignments.csv` record feasibility and the frozen SKU rules by fold.
- `holdout_comparison.csv` records each portfolio's results.
- `paired_comparison.csv` and `robustness_summary.csv` give per-fold and aggregate differences.
- `run.json` records the pinned dataset and experiment assumptions.

## Shared weekly purchase budget

```sh
python -m retailiq_planning --weekly-budget --data data/raw --out artifacts/planning-weekly-budget
python -m pytest -q tests/test_planning_purchasing.py
```

This experiment uses the same ten historical folds and SKU selection. Both allocators request enough to reach the last-week forecast for the nominal protection interval plus seven days of safety coverage. A fold's fixed weekly cap is 80%, 100% or 120% of the average weekly purchase value in its uncapped base calibration simulation. Catalog prices are rounded to cents and weekly caps are rounded down. Unspent budget expires at the end of each review, and initial and in-transit inventory are tracked separately.

The proportional rule fills the same share of each requested quantity before rounding to whole units. It distributes any remainder to affordable requests. The shortage-priority rule first projects shortages between the nominal arrival of a new order and the end of the protection interval, using the prior week's sales and the original due dates of outstanding stock. An overdue order is expected on the next day. It funds units expected to prevent a shortage, starting with the cheapest eligible units, then uses the proportional rule for the remaining requests. Scenario delays determine actual receipts. Neither allocator observes later demand or receives advance warning of delays.

| Weekly cap | Base folds with lower cost and higher fill | Mean base fill change | Mean base cost change | Pooled base cost change |
| --- | --- | --- | --- | --- |
| 80% | 2 of 10 | +1.35 pp | +3.70% | +0.63% |
| 100% | 3 of 10 | +0.91 pp | +1.47% | −1.03% |
| 120% | 4 of 10 | +0.55 pp | −0.77% | −2.15% |

The table compares shortage priority with proportional allocation. Averages give each fold equal weight. Pooled rates use total cost or demand. Under the 80% cap, the mean service gain was 1.58 percentage points for the demand surge and 0.34 for the lead delay. Simulated cost increased in both cases. Floor and rounding effects can change actual spend within the same cap. Scenario cost still includes holding and shortage penalties. Purchase value is reported separately. Budget compliance applies to simulated new order commitments at catalog prices. Actual cash flow would require supplier invoices and payment terms.

- `budget_calibration.csv` records the pre-holdout spend and each weekly cap.
- `weekly_orders.csv` records requested and ordered amounts with the cap in cents at each review.
- `holdout_comparison.csv` shows demand, fill, inventory, cost and spending by allocator.
- `allocation_summary.csv` reports the differences, with equal-weight and pooled views.
- `run.json` records the pinned data hashes and experiment assumptions.
