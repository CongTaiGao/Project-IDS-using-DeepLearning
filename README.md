# Latent-Consistent Convolutional Autoencoder for Web Request Anomaly Detection

*Official thesis title: Development of Web Query Anomaly Detection System Using Latent-Consistent Autoencoder*


**Developed  by**:

- Cao Thong Thai ([CongTaiGao](https://github.com/CongTaiGao))
- Pham Thuy Tien ([ttien-pham](https://github.com/ttien-pham))

**Academic Supervisor**: Dr. Tran Trung Tin (Github: [tranttin](https://github.com/tranttin) | Email: trantrungtin@tdtu.edu.vn)

---

This repository presents a study on web request anomaly detection using the SR-BH 2020 dataset. The proposed MSLG-CAE is a character-level autoencoder that combines multi-scale convolution, a latent feature gate, and latent consistency loss. The study compares MSLG-CAE with traditional and deep learning baselines, examines the contributions of its components and adaptive loss weighting through ablation studies, and analyzes latent representations and anomaly scores to assess how well normal and attack requests are separated.

## Dataset

### Dataset Information

- **Name**: SR-BH20 Multi-label Dataset

- **Authors**: Tomás Sureda Riera, Juan Ramón Bermejo Higuera, Javier Bermejo Higuera, José Javier Martínez Herraiz, Juan Antonio Sicilia Montalvo

- **Source**: [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OGOIXX)

- **DOI**: 10.7910/DVN/OGOIXX

- **Purpose**: Model training and evaluation

- **Usage**: Academic and research purposes only

- **License**: CC0 1.0

- **Reference**: *A new multi-label dataset for Web attacks CAPEC classification using machine learning techniques, Computers & Security, 2022.*


## Repository structure
```bash
Project/
│
├── datasets/     # include dataset
│
├── docs/         # include documents, logs
│   │ 
│   ├─ logs/      # weekly logs
│   │ 
│   ├─ notes/     # notes
│   │ 
│   ├─ papers/    # references
│   │
│   └─ report/    # thesis report
│
├── models/       # include model checkpoints 
│
├── src/          # include source code python & notebook
│   │
│   ├─ python/    # all python sources including demo.py
│   │
│   └─ snapshots/ # python & notebook snapshots (mostly in /test git branch)
│
├──.gitignore
│
├── README.md   
│
└── requirements.txt
```


## Installation

- Python version requirement: 3.12

**Download:** Download the repository from GitHub, or clone it using:
```bash
git clone https://github.com/CongTaiGao/Project-IDS-using-DeepLearning
cd Project-IDS-using-DeepLearning
```

**Download dataset**
```bash
python datasets/download_data.py
```


**Create a virtual enviroment**
    
- Windows / Powershell

```bash
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

- Linux / zsh Terminal


```bash
python -m venv .venv
source ./.venv/bin/activate
```


**Install dependencies**

```bash
python -m pip install -r requirements.txt
```




## Run Commands

**Run the complete experiment**


```bash
python src/python/main.py
```

The program sets the working directory to the repository root automatically and does not read or execute the Jupyter notebook. Make sure the required Python packages are installed and that either `datasets/data_capec_multilabel.csv` or `datasets/SR-BH 2020.zip` is available.

The full run performs preprocessing, baseline training and evaluation, ablation experiments, attack-label analysis, and plotting. It can take a long time because it trains multiple models and seeds. Checkpoints are stored under `models/`. Result files are written to a new folder under `docs/results/`; use the folder name printed in the run output.


**Run baseline only**

```bash
python src/python/main.py --mode baseline
```

**Run ablation only**

```bash
python src/python/main.py --mode ablation
```

The baseline mode runs the configured shared splits and baseline models. The ablation mode runs the configured ablation configurations and splits. Both modes still prepare the dataset and create a new result/checkpoint folder. If `--mode` is omitted, the program runs both sections.

**To reuse checkpoints from a previous run**

```bash
python src/python/main.py --mode baseline --reuse-model-dir models/RUN_FOLDER/SHARED_SPLITS_FOLDER
```

For ablation checkpoints, use the corresponding shared-splits folder; it should contain an `ablation/` subfolder. Reuse succeeds only when the checkpoint matches the current data split and model configuration. Missing or mismatched checkpoints are trained again.

The reusable files in `src/package/` are imported by these entry points. They are not meant to be run individually.


**Show mean and standard deviation for the five-seed baseline results**

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view metrics
```

**Show ablation results**

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view ablation
```

**Show metrics by attack label**

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view attacks
```

These commands read the existing CSV files and do not start training.

**View baseline plots from saved metrics**

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view plots
```

**Run CLI demo**

```bash
python src/python/demo.py 
```

Display available command-line options:

```bash
python src/python/demo.py --help
```

## Resources


| Resource | Description | 
| --- | ------ | 
| [Project Report](docs/report/Baocao.pdf)  | Full thesis report for our project | 
| [Weekly Progress Log](docs/logs/) | Weekly updates on project progress and experiments | 
| [Installation & Usage Guide](src/python/README.md) | Detailed setup instructions and run commands | 
| [Reference Papers](docs/papers/papers.md) | Research papers and related references |

---

*Last Updated: 2026 Nov 25th*



