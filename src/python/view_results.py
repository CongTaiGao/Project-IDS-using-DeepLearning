"""Read saved experiment CSVs and display summaries or baseline plots."""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

METRICS = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC"]
CONFUSION_COUNTS = ["TN", "FP", "FN", "TP"]
MODEL_ORDER = (
    "MSLG-CAE",
    "CNN-AE",
    "Isolation Forest",
    "One-Class SVM",
    "LOF",
    "LSTM-AE",
)


def _read_results(result_dir, filename):
    path = result_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required result file not found: {path}")
    return pd.read_csv(path)


def _print_summary(frame, group_columns, value_columns):
    available = [column for column in value_columns if column in frame.columns]
    summary = frame.groupby(group_columns, sort=False)[available].agg(
        ["mean", "std"]
    )
    print(summary.round(4).to_string())


def _show_metrics(result_dir):
    frame = _read_results(result_dir, "five_seed_results.csv")
    _print_summary(frame, ["Model", "Tập"], METRICS)


def _show_ablation(result_dir):
    frame = _read_results(result_dir, "ablation_results.csv")
    _print_summary(frame, ["Cấu hình", "Tập"], METRICS)


def _show_attacks(result_dir):
    frame = _read_results(result_dir, "attack_results.csv")
    _print_summary(frame, ["Model", "Attack"], ["Recall", "F1"])


def _show_plots(result_dir):
    frame = _read_results(result_dir, "five_seed_results.csv")
    columns = METRICS + CONFUSION_COUNTS
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(
            "The baseline CSV is missing required columns: "
            + ", ".join(missing)
        )

    models = [name for name in MODEL_ORDER if name in frame["Model"].unique()]
    test_stats = (
        frame.groupby(["Model", "Tập"], sort=False)[columns]
        .agg(["mean", "std"])
        .xs("Test", level="Tập")
        .reindex(models)
    )
    if __package__:
        from .visualization import plot_baseline_metrics
    else:
        from visualization import plot_baseline_metrics

    plot_baseline_metrics(test_stats, models)


def main():
    project_root = Path(__file__).resolve().parents[2]
    os.chdir(project_root)
    parser = argparse.ArgumentParser(
        description="Inspect saved baseline and ablation results without training.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Example (from the repository root; replace RUN_FOLDER):\n"
                "  python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view metrics"),
    )
    parser.add_argument(
        "--results-dir",
        required=True,
        help="Run folder, e.g. docs/results/SHARED_SPLITS_...",
    )
    parser.add_argument(
        "--view",
        required=True,
        choices=("metrics", "ablation", "attacks", "plots"),
        help="Choose a saved result table or baseline plots to display.",
    )
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        parser.exit(2)
    args = parser.parse_args()
    result_dir = Path(args.results_dir)
    if not result_dir.is_absolute():
        result_dir = project_root / result_dir

    actions = {
        "metrics": _show_metrics,
        "ablation": _show_ablation,
        "attacks": _show_attacks,
        "plots": _show_plots,
    }
    try:
        actions[args.view](result_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
