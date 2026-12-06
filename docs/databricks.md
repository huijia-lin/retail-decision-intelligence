# Databricks deployment runbook

The development bundle runs the full RetailIQ pipeline on Databricks Runtime 17.3 LTS with standard access mode. It reads Maycee Parquet from a Unity Catalog volume and writes managed Delta tables through the same transformations as the local pipeline. The wheel uses the Spark and Delta libraries supplied by Databricks.

## Prerequisites

- A Databricks workspace with Unity Catalog and an allowed worker node type for the job cluster. The job uses one worker and starts only when run.
- An existing source volume and target catalog. The job identity needs `USE CATALOG` and `USE SCHEMA` for the source, `READ VOLUME` on the volume, and `USE CATALOG` and `CREATE SCHEMA` on the target catalog. The identity also needs workspace permission to run the configured job compute. The person staging data needs `WRITE VOLUME`.
- Python 3.12, the `build` package, and Databricks CLI 0.245.0 or later on the deployment machine. Authenticate with a CLI profile using workspace OAuth. See the [Databricks CLI authentication guide](https://docs.databricks.com/aws/en/dev-tools/cli/authentication).

## Stage the release

Use a dedicated folder in the source volume. Copy the repository's `data-source.json` to that folder and preserve the paths of the 13 Parquet shards under its `data/` subdirectory.

```text
/Volumes/<source-catalog>/<source-schema>/<volume>/maycee/
  data-source.json
  data/<table>/<shard>.parquet
```

Use the pinned download from the [README](../README.md). The job verifies the manifest checksums before creating output schemas. Keep the staged shards unchanged while the job runs. Bundle deployment uploads the Python wheel as an artifact. Stage the source data separately in the volume.

## Validate, deploy, and run

From the repository root, activate a Python environment and set the workspace-specific values. Replace the placeholders before running the commands. The deployment target is development only.

```sh
python -m pip install build
databricks auth login --host 'https://<workspace-host>' --profile retailiq-dev

export BUNDLE_VAR_target_catalog='<target-catalog>'
export BUNDLE_VAR_source_root='/Volumes/<source-catalog>/<source-schema>/<volume>/maycee'
export BUNDLE_VAR_node_type_id='<allowed-node-type>'

databricks bundle validate -p retailiq-dev
databricks bundle deploy -p retailiq-dev
databricks bundle run -p retailiq-dev bootstrap_snapshot
```

The default prefix is `retailiq`. Set `BUNDLE_VAR_snapshot_prefix` to another lowercase prefix with letters, numbers and underscores if needed. The job appends the Databricks run ID and creates `<snapshot>_bronze`, `<snapshot>_silver`, and `<snapshot>_gold` in the target catalog. The job output prints the fully qualified name of the final marker.

## Verify and recover

Check that `<snapshot>_gold.snapshot_manifest` has one row before using the snapshot. It records the source revision, hashes, lineage and completion timestamp. The published Maycee release should produce 164,968 Bronze transactions, 420,016 Gold sale lines and 1,095 overall KPI days.

The job does not replace existing schemas. An unsuccessful build can leave partial schemas without a completion marker. Use a new job run to retry after fixing the input or permissions. Grant readers access to the completed Gold schema and its tables. Restrict Bronze access because it retains source contact fields from the synthetic data. See [Unity Catalog privileges](https://docs.databricks.com/aws/en/data-governance/unity-catalog/manage-privileges/privileges).

This bundle supports full managed snapshots. The existing refund MERGE runs against local Delta snapshots. See the [local runbook](lakehouse.md) for that workflow.
