"""Create one late synthetic refund from the pinned Maycee release."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pyarrow as pa
import pyarrow.parquet as pq


def build_demo_batch(data, manifest, output):
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    name = "returns/train-00000.parquet"
    source = data / "data" / name
    with source.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != metadata["sha256"][name]:
            raise ValueError("The return shard differs from the pinned Maycee release.")
    event = next(pq.ParquetFile(source).iter_batches(batch_size=1))
    table = pa.Table.from_batches([event])
    event_id = str(uuid5(NAMESPACE_URL, "retailiq/maycee/demo-refund/" + metadata["revision"]))
    for field, value in {
        "return_id": event_id, "return_date": "2020-01-05",
        "partition_date": "2020-01-05", "date_id": "2020-01-05",
    }.items():
        position = table.schema.get_field_index(field)
        schema = table.schema.field(position)
        table = table.set_column(position, schema, pa.array([value], type=schema.type))
    output.mkdir(parents=True, exist_ok=False)
    path = output / "data/returns/refund-demo.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(table, path)
    batch = {
        "batch_id": "assistant-refund-demo",
        "sha256": {"returns/refund-demo.parquet": sha256(path.read_bytes()).hexdigest()},
    }
    (output / "batch.json").write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data-source.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/assistant-refund-batch"))
    args = parser.parse_args()
    build_demo_batch(args.data, args.manifest, args.output)
    print(f"Created one synthetic refund batch in {args.output}")


if __name__ == "__main__":
    main()
