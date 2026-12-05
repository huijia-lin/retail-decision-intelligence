"""RetailIQ: reproducible commercial analytics on Maycee synthetic retail data.
Run: python RetailIQ_Analysis.py --data data/raw --out artifacts/run
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import zipfile
import numpy as np
import pandas as pd
KEYS={'customers':'customer_id','regions':'region_id','products':'product_id','suppliers':'supplier_id','date_dim':'date_id','districts':'district_id','brands':'brand_id','stores':'store_id','transactions':'transaction_id','promotions':'promotion_id','returns':'return_id','items':'item_id','categories':'category_id'}
ANON='00000000-0000-0000-0000-000000000000'
SOURCE='https://huggingface.co/datasets/SDataPro/maycee-retail-dataset'

def load_tables(source):
    """Read the Maycee Parquet files and return tables and input SHA-256 hashes."""
    source = Path(source)
    tables = {}
    hashes = {}

    def read_file(relative_path, payload):
        table = relative_path.parent.name
        if table not in KEYS:
            raise ValueError(f"Unexpected Maycee table in {relative_path}")
        key = f"{table}/{relative_path.name}"
        if key in hashes:
            raise ValueError(f"Duplicate Parquet file {key}")
        hashes[key] = sha256(payload).hexdigest()
        tables.setdefault(table, []).append(pd.read_parquet(BytesIO(payload), engine="pyarrow"))

    if source.is_dir():
        for path in sorted(source.rglob("*.parquet")):
            read_file(path.relative_to(source), path.read_bytes())
    elif source.is_file():
        with zipfile.ZipFile(source) as archive:
            for entry in sorted(archive.infolist(), key=lambda entry: entry.filename):
                path = PurePosixPath(entry.filename)
                if path.suffix == ".parquet" and not entry.is_dir():
                    read_file(path, archive.read(entry))
    else:
        raise FileNotFoundError(f"Maycee input not found at {source}. See README.md for download instructions.")

    missing = sorted(KEYS.keys() - tables.keys())
    if missing:
        raise ValueError(f"Missing Maycee tables in {source}: {', '.join(missing)}")
    frames = {
        name: parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
        for name, parts in tables.items()
    }
    return frames, hashes


def safe_join(left,right,key,cols):
    assert right[key].notna().all() and right[key].is_unique
    result=left.merge(right[[key,*cols]],on=key,how='left',validate='many_to_one',indicator=True)
    assert len(result)==len(left) and result['_merge'].eq('both').all(), key
    return result.drop(columns='_merge')

def audit_tables(t):
    rows=[]; nulls=[]
    for name,d in t.items():
        key=KEYS[name]
        rows.append(dict(table=name,rows=len(d),columns=d.shape[1],exact_duplicates=int(d.duplicated().sum()),null_keys=int(d[key].isna().sum()),duplicate_keys=int(d[key].duplicated().sum())))
        for col,n in d.isna().sum().items():
            if n: nulls.append(dict(table=name,field=col,missing=int(n),pct=100*n/len(d)))
    a=pd.DataFrame(rows); assert not a[['exact_duplicates','null_keys','duplicate_keys']].to_numpy().any()
    return a,pd.DataFrame(nulls)

def build_facts(t):
    i=t['items'].copy();tx=t['transactions'].copy();r=t['returns'].copy()
    tx['date']=pd.to_datetime(tx.transaction_date).dt.normalize();tx['hour']=pd.to_datetime(tx.transaction_date).dt.hour
    r['returned_at']=pd.to_datetime(r.return_date)
    assert i.quantity.gt(0).all() and i.discount_amount.ge(0).all()
    # Discount amount is per unit. Reconcile to stored cents, not a second deduction.
    np.testing.assert_allclose(i.quantity*(i.unit_price-i.discount_amount),i.line_total,atol=.011,rtol=0)
    np.testing.assert_allclose(i.line_total-i.quantity*i.cost_unit_price,i.gross_profit,atol=.011,rtol=0)
    sums=i.groupby('transaction_id').line_total.sum().reindex(tx.transaction_id)
    np.testing.assert_allclose(sums.to_numpy(),tx.total_amount.to_numpy(),atol=.011,rtol=0)
    assert i.promotion_id.dropna().isin(t['promotions'].promotion_id).all()
    assert i.promotion_id.notna().equals(i.discount_amount.gt(0))
    # Check return-to-line and order ownership before aggregating multiple return events.
    ri=r.merge(i[['item_id','transaction_id','quantity','line_total']],on='item_id',how='left',validate='many_to_one',suffixes=('','_sale'),indicator=True)
    assert ri['_merge'].eq('both').all() and ri.transaction_id.eq(ri.transaction_id_sale).all()
    np.testing.assert_allclose(ri.refund_amount,ri.quantity_returned*ri.line_total/ri.quantity,atol=.011,rtol=0)
    ri=ri.merge(tx[['transaction_id','date']],on='transaction_id',validate='many_to_one')
    ri['lag_days']=(ri.returned_at-ri.date).dt.days
    assert ri.lag_days.ge(0).all()
    ret=ri.groupby('item_id').agg(return_units=('quantity_returned','sum'),refund=('refund_amount','sum'))
    i=i.merge(ret,on='item_id',how='left',validate='one_to_one');i[['return_units','refund']]=i[['return_units','refund']].fillna(0)
    i['over_return']=i.return_units.gt(i.quantity)
    # Observed refund amounts remain intact; over-return records are flagged, never silently capped.
    i['net_sales']=i.line_total-i.refund
    i['discount_total']=i.quantity*i.discount_amount
    # Report pre-return gross profit; no assumption about return recovery or restocking costs.
    c=t['categories'].copy(); root=c.set_index('category_id').name; parent=c.set_index('category_id').parent_category_id
    def top_category(x):
        seen=set()
        while pd.notna(parent.loc[x]):
            if x in seen: raise ValueError('category cycle')
            seen.add(x);x=parent.loc[x]
        return root.loc[x]
    c['department']=c.category_id.map(top_category)
    prod=safe_join(t['products'],c,'category_id',['department'])
    s=safe_join(t['stores'],t['districts'].rename(columns={'name':'district'}),'district_id',['region_id','district'])
    s=safe_join(s,t['regions'].rename(columns={'name':'region'}),'region_id',['region'])
    tx=safe_join(tx,s,'store_id',['region','store_type'])
    tx=safe_join(tx,t['customers'],'customer_id',['loyalty_tier'])
    tx['identified']=tx.customer_id.ne(ANON)
    tx['loyalty_tier']=tx.loyalty_tier.fillna('Anonymous')
    i=safe_join(i,prod,'product_id',['department','category_id'])
    i=safe_join(i,tx,'transaction_id',['date','hour','customer_id','channel','region','loyalty_tier','identified'])
    i['promoted']=i.promotion_id.notna()
    assert i.partition_date.eq(i.date.dt.strftime('%Y-%m-%d')).all()
    assert tx.date_id.isin(t['date_dim'].date_id).all()
    tx=tx.merge(i.groupby('transaction_id').agg(gross_profit=('gross_profit','sum'),refund=('refund','sum'),net_sales=('net_sales','sum'),units=('quantity','sum')),on='transaction_id',validate='one_to_one')
    return i,tx,ri

def commercial(i,tx,ri,t):
    daily=tx.groupby('date').agg(orders=('transaction_id','size'),sales=('total_amount','sum'),net_sales=('net_sales','sum')).asfreq('D',fill_value=0)
    monthly=daily.resample('MS').sum();yearly=daily.resample('YS').sum()
    hourly=tx.groupby(['channel','hour']).size().unstack(fill_value=0)
    department=i.groupby('department').agg(sales=('line_total','sum'),profit=('gross_profit','sum'),refund=('refund','sum'),units=('quantity','sum'),returned_units=('return_units','sum'))
    department['margin']=department.profit/department.sales;department['refund_share']=department.refund/department.sales
    department=department.sort_values('profit',ascending=False)
    promo=i.groupby(['department','promoted']).agg(lines=('item_id','size'),sales=('line_total','sum'),profit=('gross_profit','sum'),discount=('discount_total','sum'),units=('quantity','sum'))
    promo['profit_per_unit']=promo.profit/promo.units;promo['margin']=promo.profit/promo.sales
    region=tx.groupby('region').agg(orders=('transaction_id','size'),sales=('total_amount','sum'),profit=('gross_profit','sum'),refund=('refund','sum'));region['profit_per_order']=region.profit/region.orders
    region=region.sort_values('profit',ascending=False)
    reason=ri.reason_code.fillna('Unknown').value_counts()
    cust=t['customers'].copy();cust['quarter']=pd.to_datetime(cust.created_at,format='mixed',errors='coerce').dt.to_period('Q').astype(str)
    phone=cust[cust.customer_id.ne(ANON)].groupby('quarter').phone.agg(['size','count']);phone['missing_share']=1-phone['count']/phone['size']
    return daily,monthly,yearly,hourly,department,promo,region,reason,phone

def customer_analytics(tx):
    from sklearn.cluster import KMeans
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    known=tx[tx.identified].copy();end=tx.date.max();first=known.groupby('customer_id').date.min();known['first']=known.customer_id.map(first)
    known['cohort']=known['first'].dt.to_period('M');known['month']=known.date.dt.to_period('M');known['age']=(known['month'].astype('int64')-known['cohort'].astype('int64'))
    counts=known.groupby(['cohort','age']).customer_id.nunique().unstack(fill_value=0);den=counts[0];cohort=counts.div(den,axis=0)
    for month in cohort.index:
        for age in cohort.columns:
            if month+int(age)>end.to_period('M'):cohort.loc[month,age]=np.nan
    rfm=known.groupby('customer_id').agg(last=('date','max'),frequency=('transaction_id','size'),monetary=('net_sales','sum'))
    rfm['recency']=(end-rfm['last']).dt.days
    # Exploratory clustering, not prediction. Clusters use all observed history.
    X=np.log1p(rfm[['recency','frequency','monetary']].clip(lower=0));model=make_pipeline(StandardScaler(),KMeans(n_clusters=4,random_state=42,n_init=10));rfm['cluster']=model.fit_predict(X)
    cluster=rfm.groupby('cluster').agg(customers=('frequency','size'),median_recency=('recency','median'),median_frequency=('frequency','median'),median_net_sales=('monetary','median')).sort_values('median_net_sales',ascending=False)
    return cohort,cluster

def churn_model(tx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Predict no order in the next 30 days for customers active in the prior 90 days.
    # Adjacent monthly label windows can overlap, and customers can recur.
    known=tx[tx.identified].copy()
    def snapshot(cut):
        cut=pd.Timestamp(cut); hist=known[(known.date>=cut-pd.Timedelta(days=90)) & (known.date<cut)]
        f=hist.groupby('customer_id').agg(last=('date','max'),frequency=('transaction_id','size'),sales=('total_amount','sum'),profit=('gross_profit','sum'),units=('units','sum'))
        f['recency']=(cut-f['last']).dt.days;f['aov']=f.sales/f.frequency
        future=known[(known.date>=cut)&(known.date<cut+pd.Timedelta(days=30))].customer_id.unique()
        f['target']=(~f.index.isin(future)).astype(int);f['cutoff']=cut
        return f
    train=pd.concat([snapshot(x) for x in pd.date_range('2018-01-01','2019-06-01',freq='MS')]);test=snapshot('2019-11-01')
    features=['frequency','sales','profit','units','recency','aov'];X=train[features];y=train.target
    m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000));m.fit(X,y);pred=m.predict_proba(test[features])[:,1];base=np.repeat(y.mean(),len(test))
    metrics={'train_rows':len(train),'test_rows':len(test),'train_rate':float(y.mean()),'test_rate':float(test.target.mean()),'roc_auc':roc_auc_score(test.target,pred),'average_precision':average_precision_score(test.target,pred),'brier':brier_score_loss(test.target,pred),'baseline_brier':brier_score_loss(test.target,base)}
    scored=test.assign(score=pred).sort_values('score',ascending=False);top=scored.head(max(1,len(scored)//10));metrics['top_decile_rate']=float(top.target.mean())
    coef=pd.Series(m[-1].coef_[0],index=features).sort_values();return metrics,coef

def demand_model(daily):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features = pd.DataFrame({"orders": daily.orders.astype(float)})
    for lag in (1, 7, 14):
        features[f"lag{lag}"] = features.orders.shift(lag)
    prior_orders = features.orders.shift(1)
    features["avg7"] = prior_orders.rolling(7).mean()
    features["avg28"] = prior_orders.rolling(28).mean()
    weekday = 2 * np.pi * features.index.day_of_week / 7
    year_day = 2 * np.pi * features.index.day_of_year / 365.25
    features["dow_sin"] = np.sin(weekday)
    features["dow_cos"] = np.cos(weekday)
    features["year_sin"] = np.sin(year_day)
    features["year_cos"] = np.cos(year_day)

    features = features.dropna().rename(columns={"orders": "y"})
    train = features.iloc[:-90]
    test = features.iloc[-90:].copy()
    predictors = features.columns.drop("y")
    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    model.fit(train[predictors], train.y)

    test["forecast"] = model.predict(test[predictors]).clip(0)
    test["naive"] = test.lag7
    metrics = {
        "train_days": len(train),
        "test_days": len(test),
        "mae": mean_absolute_error(test.y, test.forecast),
        "naive_mae": mean_absolute_error(test.y, test.naive),
        "rmse": float(np.sqrt(mean_squared_error(test.y, test.forecast))),
        "naive_rmse": float(np.sqrt(mean_squared_error(test.y, test.naive))),
    }
    return metrics, test


def run(source, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, input_hashes = load_tables(source)
    audit, nulls = audit_tables(data)
    items, orders, returns = build_facts(data)
    daily, monthly, yearly, hourly, department, promo, region, reason, phone = commercial(
        items, orders, returns, data
    )
    cohort, cluster = customer_analytics(orders)
    churn, coef = churn_model(orders)
    demand, forecast = demand_model(daily)
    metrics = {
        "source": SOURCE,
        "synthetic": True,
        "input_sha256": input_hashes,
        "reader": "pyarrow",
        "rows": int(audit.rows.sum()),
        "orders": len(orders),
        "lines": len(items),
        "customers": int(orders.loc[orders.identified, "customer_id"].nunique()),
        "anonymous_orders": int((~orders.identified).sum()),
        "sales": float(items.line_total.sum()),
        "profit": float(items.gross_profit.sum()),
        "refunds": float(items.refund.sum()),
        "net_sales": float(items.net_sales.sum()),
        "discounts": float(items.discount_total.sum()),
        "promoted_lines": int(items.promoted.sum()),
        "over_return_lines": int(items.over_return.sum()),
        "return_lag_p95": float(returns.lag_days.quantile(0.95)),
        "churn": churn,
        "demand": demand,
    }

    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    aggregates = {
        "audit": audit, "nulls": nulls, "daily": daily, "monthly": monthly,
        "yearly": yearly, "hourly": hourly, "department": department, "promo": promo,
        "region": region, "reason": reason, "phone": phone, "cohort": cohort,
        "cluster": cluster, "coef": coef, "forecast": forecast,
    }
    for name, aggregate in aggregates.items():
        aggregate.to_csv(output / f"{name}.csv")

    def save(name):
        plt.tight_layout()
        plt.savefig(output / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close()

    monthly[["sales", "net_sales"]].div(1e6).plot(
        figsize=(9, 3.3), ylabel="Millions (source currency)",
        title="Monthly sales and observed net sales",
    )
    save("monthly")
    hourly.T.plot(figsize=(9, 3.3), ylabel="Orders", title="Hourly orders by sales channel")
    save("hourly")
    department[["sales", "profit"]].div(1e6).sort_values("profit").plot.barh(
        figsize=(9, 3.5), xlabel="Millions (source currency)",
        title="Department sales and pre-return gross profit",
    )
    save("department")
    promo.profit_per_unit.unstack().rename(
        columns={False: "No promotion", True: "Promotion"}
    ).plot.barh(
        figsize=(9, 3.4), xlabel="Gross profit per unit",
        title="Observed promotion economics by department",
    )
    save("promo")
    phone.missing_share.mul(100).plot.bar(
        figsize=(9, 3), ylabel="Missing phone (%)",
        title="Customer contact completeness by creation quarter",
    )
    save("phone")
    plt.figure(figsize=(9, 4))
    cohort_preview = cohort.iloc[:, :13]
    heatmap = plt.imshow(cohort_preview, aspect="auto", vmin=0, vmax=1)
    plt.colorbar(heatmap, label="Active share")
    plt.yticks(range(0, len(cohort_preview), 3), cohort_preview.index[::3].astype(str))
    plt.xticks(range(cohort_preview.shape[1]))
    plt.xlabel("Months since first observed purchase")
    plt.title("Identified customer cohort retention")
    save("cohort")
    region[["profit_per_order"]].sort_values("profit_per_order").plot.barh(
        legend=False, figsize=(9, 3), xlabel="Gross profit per order",
        title="Regional unit economics",
    )
    save("region")
    forecast[["y", "forecast", "naive"]].plot(
        figsize=(9, 3.3), ylabel="Daily orders", title="One-day-ahead forecast across the final 90 days"
    )
    save("forecast")
    coef.plot.barh(figsize=(9, 3), title="Standardized logistic regression coefficients")
    save("churn")

    serialized = json.dumps(metrics, indent=2)
    (output / "metrics.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--data", type=Path, help="Directory with the downloaded Maycee Parquet files")
    inputs.add_argument("--archive", type=Path, help="ZIP with the original Maycee Parquet files")
    parser.add_argument("--out", type=Path, default=Path("artifacts/run"), help="Output directory")
    args = parser.parse_args()
    run(args.data or args.archive or Path("data/raw"), args.out)
