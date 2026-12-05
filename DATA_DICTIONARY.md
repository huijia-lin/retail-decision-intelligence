# Data dictionary and metric definitions

| Source table | Grain | Primary key | Relationships used or available |
| --- | --- | --- | --- |
| `transactions` | One order | `transaction_id` | Customer, store, calendar day |
| `items` | One sale line | `item_id` | Order, product, optional promotion |
| `returns` | One refund event | `return_id` | Sale line, original order, refund calendar day |
| `customers` | Current customer snapshot | `customer_id` | All-zero ID denotes anonymous orders |
| `products` | Current product snapshot | `product_id` | Category, brand, supplier |
| `categories` | Category node | `category_id` | Optional parent category |
| `stores` | Store snapshot | `store_id` | District |
| `districts` | Geographic district | `district_id` | Region |
| `regions` | Geographic region | `region_id` | None |
| `brands` | Brand | `brand_id` | None |
| `suppliers` | Supplier | `supplier_id` | None |
| `promotions` | Campaign | `promotion_id` | Campaign scope is available in `applies_to` and `applies_to_value` |
| `date_dim` | Calendar day | `date_id` | None |

## Financial and commercial measures

| Measure | Calculation and interpretation |
| --- | --- |
| Recorded sales | Sum of stored `items.line_total`. At line grain it reconciles to `quantity × (unit_price − discount_amount)`. Discount amount is per unit. |
| Pre-return gross profit | `line_total − quantity × cost_unit_price`, reconciled to the stored line field. Excludes return recovery, restocking, and operating expenses. |
| Observed refunds | Sum of recorded `refund_amount`, aggregated to `item_id` before joining. Cumulative returned units exceeding units sold are flagged and all recorded refunds are retained. |
| Observed net sales | Recorded sales less observed refunds, attributed to the original sale date. Cash flow by refund date would require a separate aggregation. |
| Gross margin | Pre-return gross profit divided by recorded sales. Department is the root of the product category hierarchy. Region comes from store geography. |
| Promotion status | A line with a populated, valid `promotion_id`. The observed data reconciles this flag with positive per-unit discounts. |
| Recorded hour | Hour parsed from the source order timestamp. The source timezone is unverified. |
| Phone completeness | Count of populated phone fields divided by the number of non-anonymous customer snapshots in each creation quarter. Only counts are exported. |

## Customer and model measures

| Measure | Calculation and interpretation |
| --- | --- |
| RFM | Recency is days since the last observed order at the dataset end. Frequency is observed order count. Monetary value is observed net spend. Identified buyers are clustered on log-transformed, standardized features. |
| Monthly cohort retention | Identified customers with an order at a given cohort age divided by their original first-observed-purchase cohort size. Ages beyond the observation window are blank. |
| 30-day non-purchase | Among identified customers active in the preceding 90 days, the target is no order in the 30 days beginning on the cutoff. Monthly training cutoffs run from January 2018 through June 2019, with November 1, 2019 held out. Adjacent training label windows can overlap. Features use pre-cutoff orders and omit refunds and current-state dimensions. |
| Daily demand | One-day-ahead transaction count using calendar terms and earlier orders. The final 90 days are held out. The baseline uses the observed count seven days earlier. |

The source is synthetic. Actual return dates in the pinned Parquet release end on 2019-12-31. The dataset card describes a late-return backlog scenario. Earlier sales are paired only with refunds observed in the downloaded files.

Adapted from SData (2026), *Maycee Retail Dataset*, free 2017–2019 release. [Source dataset](https://huggingface.co/datasets/SDataPro/maycee-retail-dataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
