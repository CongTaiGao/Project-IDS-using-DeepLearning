"""Plot the ablation t-SNE from a saved latent-vector NPZ file."""

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__:
    from .visualization import plot_ablation_tsne
else:
    from visualization import plot_ablation_tsne


CONFIGS = {
    "MS-CAE": "c1_z",
    "MSLG-CAE": "c2_z",
    "MSLG-CAE + L_con + L_sparse": "c3_z",
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example (from the repository root; replace RUN_FOLDER):\n  python src/python/plot_tsne.py docs/results/RUN_FOLDER/ablation_tsne_split1_seed986923.npz --output figures/tsne.png",
    )
    parser.add_argument("latent_file", type=Path, help="Saved ablation_tsne_*.npz")
    parser.add_argument("--output", type=Path, help="Save the figure as PNG or PDF")
    parser.add_argument("--no-show", action="store_true", help="Do not open a window")
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        parser.exit(2)
    args = parser.parse_args()
    try:
        with np.load(args.latent_file, allow_pickle=False) as data:
            required = {"ids", "y", "split", "split_seed", "seed", *CONFIGS.values()}
            missing = required.difference(data.files)
            if missing:
                raise ValueError("Missing arrays: " + ", ".join(sorted(missing)))
            shared = {key: data[key] for key in ("ids", "y", "split", "split_seed", "seed")}
            for key in ("split", "split_seed", "seed"):
                shared[key] = int(shared[key].item())
            n = len(shared["ids"])
            if len(shared["y"]) != n or any(data[key].ndim != 2 or len(data[key]) != n for key in CONFIGS.values()):
                raise ValueError("Latent vectors, sample IDs and labels must have matching lengths")
            ablation = {name: {**shared, "z": data[key]} for name, key in CONFIGS.items()}
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        plot_ablation_tsne(ablation, output=args.output, show=not args.no_show)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
