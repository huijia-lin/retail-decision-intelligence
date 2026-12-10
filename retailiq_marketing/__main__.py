"""Audit promotion economics or analyze a randomized marketing experiment."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from RetailIQ_Analysis import load_tables
from .experiment import ExperimentDesign, analyze_experiment, required_sample_size, simulate_experiment
from .measurement import measure_promotions
from .visuals import effect_chart, overlap_chart


@contextmanager
def output_run(path):
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"Choose a new output directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".marketing-", dir=path.parent) as staging:
        output = Path(staging) / "run"
        output.mkdir()
        yield output
        output.rename(path)


def save_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_measurement(data, manifest_path, out):
    if out.resolve().is_relative_to(data.resolve()):
        raise ValueError("Write the report outside the source data directory.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with output_run(out) as output:
        tables, hashes = load_tables(data)
        if hashes != manifest["sha256"]:
            raise ValueError("Input hashes do not match the pinned Maycee release.")
        frames, report = measure_promotions(tables)
        report.update(source=manifest["source"], revision=manifest["revision"], input_sha256=hashes)
        for filename, frame in frames.items():
            frame.to_csv(output / f"{filename}.csv", index=False, float_format="%.6f")
        overlap_chart(frames["overlap_sensitivity"], report["raw_gross_profit_gap_per_unit"], output / "overlap.png")
        save_json(output / "run.json", report)
    return report


def run_experiment(assignments, outcomes, design, out):
    inputs = {name: path.read_bytes() for name, path in (
        ("assignments", assignments), ("outcomes", outcomes), ("design", design),
    )}
    with output_run(out) as output:
        frames = [pd.read_csv(BytesIO(inputs[key]), dtype={"unit_id": "string"}, keep_default_na=False)
                  for key in ("assignments", "outcomes")]
        plan = ExperimentDesign(**json.loads(inputs["design"]))
        result = analyze_experiment(*frames, plan)
        result["input_sha256"] = {name: sha256(data).hexdigest() for name, data in inputs.items()}
        write_experiment(output, result)
    return result


def write_experiment(output, result):
    save_json(output / "experiment.json", result)
    if result["effects"]:
        effect_chart(result, output / "effects.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measurement = commands.add_parser("measure", help="Measure observed Maycee promotion economics")
    measurement.add_argument("--data", type=Path, default=Path("data/raw"))
    measurement.add_argument("--manifest", type=Path, default=Path("data-source.json"))
    measurement.add_argument("--out", type=Path, default=Path("artifacts/marketing"))
    demo = commands.add_parser("demo", help="Analyze synthetic randomized outcomes with known effects")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--out", type=Path, default=Path("artifacts/marketing-demo"))
    experiment = commands.add_parser("experiment", help="Analyze a supplied assignment roster and outcomes")
    experiment.add_argument("--assignments", type=Path, required=True)
    experiment.add_argument("--outcomes", type=Path, required=True)
    experiment.add_argument("--design", type=Path, required=True)
    experiment.add_argument("--out", type=Path, default=Path("artifacts/marketing-experiment"))
    power = commands.add_parser("power", help="Estimate the sample size for a balanced two-arm test")
    power.add_argument("--sd", type=float, required=True, help="Expected primary outcome SD per randomized unit")
    power.add_argument("--mde", type=float, required=True, help="Minimum effect in outcome units")
    power.add_argument("--power", type=float, default=.8)
    power.add_argument("--alpha", type=float, default=.05)
    args = parser.parse_args()

    try:
        if args.command == "measure":
            report = run_measurement(args.data, args.manifest, args.out)
            print(f"Measured {report['promotion_tagged_lines']:,} promoted lines. Causal lift is unidentified.")
        elif args.command == "demo":
            result = simulate_experiment(args.seed)
            with output_run(args.out) as output:
                write_experiment(output, result)
            print("Wrote a synthetic randomized experiment with known effects.")
        elif args.command == "experiment":
            result = run_experiment(args.assignments, args.outcomes, args.design, args.out)
            print(result["status"])
        else:
            print(json.dumps(required_sample_size(args.sd, args.mde, args.power, args.alpha), indent=2))
            return
    except (OSError, OverflowError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"Outputs at {args.out.resolve()}")


if __name__ == "__main__":
    main()
