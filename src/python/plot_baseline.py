"""Plot baseline metrics and confusion matrices from a results CSV."""

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__:
    from .view_results import CONFUSION_COUNTS, METRICS, MODEL_ORDER
    from .visualization import plot_baseline_metrics
else:
    from view_results import CONFUSION_COUNTS, METRICS, MODEL_ORDER
    from visualization import plot_baseline_metrics


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example (from the repository root; replace RUN_FOLDER):\n  python src/python/plot_baseline.py docs/results/RUN_FOLDER/five_seed_results.csv --output-dir figures/baseline",
    )
    parser.add_argument("csv", type=Path, help="Path to five_seed_results.csv")
    parser.add_argument("--output-dir", type=Path, help="Save figures in this folder")
    parser.add_argument("--no-show", action="store_true", help="Do not open windows")
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        parser.exit(2)
    args = parser.parse_args()
    try:
        frame = pd.read_csv(args.csv)
        columns = METRICS + CONFUSION_COUNTS
        missing = set(columns + ["Model", "Tập"]) - set(frame.columns)
        if missing:
            raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
        frame = frame[frame["Tập"] == "Test"]
        models = [name for name in MODEL_ORDER if name in frame["Model"].unique()]
        if not models:
            raise ValueError("No recognized baseline models with Test results")
        stats = frame.groupby("Model", sort=False)[columns].agg(["mean", "std"]).reindex(models)
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
        plot_baseline_metrics(stats, models, output_dir=args.output_dir, show=not args.no_show)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
