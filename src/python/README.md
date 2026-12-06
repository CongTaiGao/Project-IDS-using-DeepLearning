
# Installing a Virtual Enviroment & Dependencies 

**Create a virtual enviroment**

From the repository root, run:
    
- Windows / Powershell

```bash
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

- Linux / zsh Terminal


```bash
python3 -m venv .venv
source ./.venv/bin/activate
```


**Install dependencies**

From the repository root, run:

```bash
py -m pip install -r requirements.txt
```

---

# Running the Python Programs

This guide covers the full experiment and the short commands for reviewing saved metrics and plots without training the models again.

## 1. Run the complete experiment

From the repository root, run:

```bash
python src/python/main.py
```

The program sets the working directory to the repository root automatically and does not read or execute the Jupyter notebook. Make sure the required Python packages are installed and that either `datasets/data_capec_multilabel.csv` or `datasets/SR-BH 2020.zip` is available.

The full run performs preprocessing, baseline training and evaluation, ablation experiments, attack-label analysis, and plotting. It can take a long time because it trains multiple models and seeds. Checkpoints are stored under `models/`. Result files are written to a new folder under `docs/results/`; use the folder name printed in the run output.

## 2. Run only one experiment section

Run baseline only:

```bash
python src/python/main.py --mode baseline
```

Run ablation only:

```bash
python src/python/main.py --mode ablation
```

The baseline mode runs the configured shared splits and baseline models. The ablation mode runs the configured ablation configurations and splits. Both modes still prepare the dataset and create a new result/checkpoint folder. If `--mode` is omitted, the program runs both sections.

For a one-seed check, use the first configured seed:

```bash
python src/python/main.py --mode all --n-seeds 1
```

The option also works with `--mode baseline` or `--mode ablation`. Ablation runs at most three shared splits.

To reuse checkpoints from a previous run, pass the folder containing the matching split checkpoints:

```bash
python src/python/main.py --mode baseline --reuse-model-dir models/RUN_FOLDER/SHARED_SPLITS_FOLDER
```

For ablation checkpoints, use the corresponding shared-splits folder; it should contain an `ablation/` subfolder. Reuse succeeds only when the checkpoint matches the current data split and model configuration. Missing or mismatched checkpoints are trained again.

The reusable files in `src/python/` are imported by these entry points. They are not meant to be run individually.

## 3. Review saved metrics

Run these commands from the repository root. Replace `RUN_FOLDER` with the name of the relevant folder under `docs/results/`.

Show mean and standard deviation for the five-seed baseline results:

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view metrics
```

Show ablation results:

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view ablation
```

Show metrics by attack label:

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view attacks
```

These commands read the existing CSV files and do not start training.

## 4. View baseline plots from saved metrics

Recreate the baseline metric bar charts and confusion-matrix plots from `five_seed_results.csv`:

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view plots
```

The plots are displayed on screen with `plt.show()` and are not saved as PNG files. This saved-results command does not retrain models. During a complete run, `main.py` also displays preprocessing, training-history, and ablation latent-space plots. The t-SNE latent vectors are currently kept in memory rather than saved to a result file, so the t-SNE plot cannot be recreated from the CSV files alone.

## 5. Run CLI demo

```bash
python src/python/demo.py 
```

Display available command-line options:

```bash
python src/python/demo.py --help
```

## 6. Result files

A completed run may contain these files under `docs/results/RUN_FOLDER/`:

- `five_seed_results.csv`: baseline metrics for each split and model.
- `ablation_results.csv`: validation and test metrics for ablation configurations.
- `attack_results.csv`: recall and F1 broken down by attack label.
- `mslg_stage_results.csv`: MSLG-CAE results by training/scoring stage.
- `run_config.json` and `ablation_config.json`: experiment settings.
- `raw_scores_*.npz`: validation and test scores used for threshold-based evaluation.

A run interrupted before completion may contain only some of these files. The `--view` option requires the corresponding CSV to exist in the selected results folder.
