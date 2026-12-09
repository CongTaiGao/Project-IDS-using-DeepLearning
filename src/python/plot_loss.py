"""Plot MSLG-CAE loss and gradient curves from a saved history CSV."""

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__:
    from .visualization import plot_training_history
else:
    from visualization import plot_training_history


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example (from the repository root; replace RUN_FOLDER):\n  python src/python/plot_loss.py docs/results/RUN_FOLDER/mslg_c3_benign_split_986923_seed_986923_history.csv --seed 986923 --output-dir figures/loss",
    )
    parser.add_argument("csv", type=Path, help="Path to a checkpoint history CSV")
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--clip-norm", type=float)
    parser.add_argument("--output-dir", type=Path, help="Save figures in this folder")
    parser.add_argument("--no-show", action="store_true", help="Do not open windows")
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        parser.exit(2)
    args = parser.parse_args()
    try:
        history = pd.read_csv(args.csv)
        needed = {"Epoch", "L_total", "Val Total", "G_total", "G_rec", "G_con"}
        missing = needed - set(history.columns)
        if missing:
            raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
        if history.empty:
            raise ValueError("History is empty")
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
        plot_training_history(history, args.split, args.seed, args.clip_norm,
                              output_dir=args.output_dir, show=not args.no_show)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
