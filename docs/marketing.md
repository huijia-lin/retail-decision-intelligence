# Marketing Measurement & Causal Inference

## Measure recorded promotions

Run with the analysis dependencies and pinned Maycee data installed. Each run writes to a new output directory.

```sh
python -m retailiq_marketing measure --data data/raw --out artifacts/marketing
python -m retailiq_marketing demo --out artifacts/marketing-demo
python -m pytest -q tests/test_marketing.py
```

The observed dataset contains 420,016 sale lines and 104,966 tagged promotion lines. Thirty-nine of the 45 catalog campaigns had an observed redemption. All tagged lines fell within their catalog campaign dates. The module shares the original sales and refund reconciliation and attributes observed refunds to the original sale line. Campaign and arm order counts are distinct within their group. An order can appear in multiple campaigns or arms.

| Comparison of gross profit per unit | Promoted line coverage | Promoted minus comparison |
| --- | ---: | ---: |
| All recorded sale lines | 100% | −25.54 |
| Same product, channel and month | 96.38% | −24.93 |
| Same product, store, channel and month | 59.78% | −25.46 |
| Same product, store, channel and week | 6.66% | −26.95 |

The matched cells require at least one observed sale line in each arm. The control mean is standardized to the promoted **units** across supported cells, while the coverage column counts promoted **lines**. A three-line-per-arm sensitivity check reduces same-store monthly coverage to 5.43% and leaves two same-store weekly cells. Overlap rules compare different subsets of observed purchases. These amounts are pre-return gross profit in source currency units.

The promotion flag records redemption after a sale occurs. Eligible non-buyers, pre-purchase exposure, randomized assignment, and campaign delivery costs are unavailable. Matching recorded sale lines addresses measured product, geography and calendar mix within shared cells. Purchase selection and unmeasured differences remain. The report supports promotion economics and overlap diagnostics. Incremental demand, incremental profit and return on ad spend require additional evidence. [Hernán and Robins on causal identification and target trials](https://miguelhernan.org/whatifbook)

| Output | Contents |
| --- | --- |
| `observed_promotion_groups.csv`, `observed_by_department.csv` | Unit economics, recorded discounts, refunds and net sales by observed promotion status |
| `campaign_measurement.csv` | Catalog campaign dates, measured activity and zero-redemption campaigns |
| `overlap_sensitivity.csv`, `overlap.png` | Supported-cell counts, coverage, and product, geography and time sensitivity |
| `run.json` | Source fingerprints, scope, and missing identification evidence |

## Measure incremental profit in a randomized holdout

Randomize eligible customers before offer delivery. Use a stable customer identifier and retain a no-offer control. If the offer cannot be confined to individual customers, use independent stores as the randomization units and analyze one outcome per assigned store. Decide the primary outcome, minimum effect size, follow-up window, refund cutoff, and sample size before looking at results. Avoid evaluating a campaign with known interference across units or conditioning on redemption. [Designing and analyzing randomized interventions](https://miguelhernan.org/whatifbook)

Supply separate local CSV files and a design JSON. Each CSV must contain one row per randomized unit.

| File | Required contents |
| --- | --- |
| Assignment roster | `unit_id,arm`, with arm equal to `control` or `treatment` |
| Outcomes | `unit_id,contribution_profit,net_sales`, aggregated over the same post-assignment observation window for every unit |
| Design JSON | Randomization unit, outcome window in days, expected treatment share, primary measure and alpha |

```json
{"unit": "customer", "outcome_window_days": 30, "treatment_share": 0.5, "primary_metric": "contribution_profit", "alpha": 0.05}
```

Net sales are after recorded discounts and refunds. Define contribution profit before the experiment using the agreed product and variable campaign costs. A discount already reflected in net sales should be counted once. Non-buyers still need an outcome row. Use zero for a measured financial outcome with zero value. Missing outcomes require investigation and block analysis. The module checks roster identity, uniqueness, coverage, valid arms and finite outcomes. It relies on the supplied design for actual randomization, consistent follow-up, correct accounting, and independent units.

```sh
python -m retailiq_marketing experiment \
  --assignments data/experiment/assignments.csv \
  --outcomes data/experiment/outcomes.csv \
  --design data/experiment/design.json \
  --out artifacts/marketing-experiment
```

The intent-to-treat estimate is the treatment-minus-control mean per assigned customer or store, including units that never redeemed. The report gives two-sided Welch intervals for the prespecified primary and exploratory secondary outcome. Relative changes require a positive control mean. If both within-arm variances are zero, the report shows the difference with no interval. An exact binomial sample-ratio check compares the roster against the expected allocation and suppresses effect estimates when its p-value is below 0.01. These checks do not establish the validity of the original assignment mechanism. Intervals are approximate and small, heavy-tailed samples need additional care. [Welch confidence limits](https://itl.nist.gov/div898/software/dataplot/refman1/auxillar/diffmean.htm) · [Microsoft Research on sample-ratio mismatch](https://www.microsoft.com/en-us/research/publication/diagnosing-sample-ratio-mismatch-in-online-controlled-experiments-a-taxonomy-and-rules-of-thumb-for-practitioners/)

The separate synthetic demo has 8,000 randomized customers and known counterfactuals. Its default seed estimates +0.72 net sales per customer with a 95% interval from −0.43 to +1.87 and −0.26 contribution profit with an interval from −0.59 to +0.07. Both intervals include their known synthetic effects. The CLI saves aggregate results and input hashes when files are supplied. The effects figure shows estimates and intervals when inference is available.

## Size an experiment

```sh
python -m retailiq_marketing power --sd 20 --mde 2 --power 0.8 --alpha 0.05
```

This scenario requires 1,570 units per arm under a balanced, two-sided normal approximation. Enter the expected standard deviation and minimum effect in the same units as the primary outcome. When stores are randomized, use variability at the store level. The calculation assumes independent units with comparable variance and provides no allowance for missing outcomes.
