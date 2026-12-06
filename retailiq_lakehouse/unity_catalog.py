"""Publish a full RetailIQ snapshot to isolated Unity Catalog schemas."""

import argparse
import json
from pathlib import Path
import re

from pyspark.sql import SparkSession, functions as F

from .delta_io import CatalogTables
from .pipeline import build_layers, snapshot_lineage, verify_source


def volume_root(value):
    path = Path(value)
    if path.parts[:2] != ("/", "Volumes") or len(path.parts) < 5 or ".." in path.parts:
        raise argparse.ArgumentTypeError("Expected /Volumes/<catalog>/<schema>/<volume>[/directory]")
    return path


def publish_managed_snapshot(spark, data, catalog, snapshot_id):
    """Build managed tables and write a completion marker after all data tables succeed."""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]{0,127}", catalog):
        raise ValueError("Invalid target catalog identifier")
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,99}", snapshot_id):
        raise ValueError("Snapshot identifier must start with a lowercase letter and contain only letters, digits, and underscores")

    manifest = json.loads((data / "data-source.json").read_text(encoding="utf-8"))
    files = verify_source(data, manifest)
    lineage = snapshot_lineage(manifest, files)

    bronze, silver, gold = (
        CatalogTables(spark, catalog, f"{snapshot_id}_{layer}") for layer in ("bronze", "silver", "gold")
    )
    tables = (bronze, silver, gold)
    for store in tables:
        if spark.catalog.databaseExists(store.namespace):
            raise FileExistsError(f"Snapshot namespace already exists: {store.namespace}")
    for store in tables:
        spark.sql(f"CREATE SCHEMA {store.namespace}")

    build_layers(spark, files, bronze, silver, gold)
    receipt = spark.createDataFrame(
        [(snapshot_id, manifest["revision"], manifest["source"], json.dumps(lineage, sort_keys=True))],
        "snapshot_id string, source_revision string, source_url string, lineage_json string",
    ).withColumn("published_at", F.current_timestamp())
    gold.write("snapshot_manifest", receipt)
    return gold.name("snapshot_manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=volume_root, required=True, help="Unity Catalog volume folder with the Maycee release")
    parser.add_argument("--catalog", required=True, help="Existing target Unity Catalog catalog")
    parser.add_argument("--snapshot-id", required=True, help="Unique prefix for the three managed schemas")
    args = parser.parse_args()

    spark = SparkSession.builder.getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    marker = publish_managed_snapshot(spark, args.data, args.catalog, args.snapshot_id)
    print(f"RetailIQ managed snapshot published: {marker}")
