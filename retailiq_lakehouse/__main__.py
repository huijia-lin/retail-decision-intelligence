"""Command-line entry point for the local RetailIQ lakehouse."""

import argparse
from pathlib import Path

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession

from .incremental import apply_return_batch
from .pipeline import build_snapshot


def spark_session(master, ivy_cache, *, warehouse_dir=None):
    warehouse_dir = warehouse_dir or ivy_cache.resolve().parent / "spark-warehouse"
    builder = (
        SparkSession.builder.appName("RetailIQ Lakehouse")
        .master(master)
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.warehouse.dir", str(warehouse_dir.resolve()))
        .config("spark.databricks.delta.snapshotPartitions", "4")
        .config("spark.jars.ivy", str(ivy_cache.resolve()))
        .config("spark.jars.repositories", "https://repo.maven.apache.org/maven2")
        .config("spark.ui.enabled", "false")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory containing data/<table>/<shard>.parquet")
    parser.add_argument("--manifest", type=Path, help="JSON manifest with source checksums")
    parser.add_argument("--base", type=Path, help="Apply a return batch to this existing snapshot")
    parser.add_argument("--output", type=Path, default=Path("artifacts/lakehouse"))
    parser.add_argument("--ivy-cache", type=Path, default=Path("artifacts/spark-ivy"))
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()
    if args.base and (args.data is None or args.manifest is None):
        parser.error("--base requires both --data and --manifest for the return batch")

    spark = spark_session(args.master, args.ivy_cache)
    try:
        if args.base:
            destination = apply_return_batch(spark, args.base, args.data, args.manifest, args.output)
        else:
            build_snapshot(spark, args.data or Path("data/raw"), args.manifest or Path("data-source.json"), args.output)
            destination = args.output.resolve()
    finally:
        spark.stop()
    print(f"RetailIQ Delta snapshot ready at {destination}")


if __name__ == "__main__":
    main()
