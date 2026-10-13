# Multi-Scale Latent-Gated Convolutional Autoencoder for Unsupervised HTTP Request Anomaly Detection


**Developed  by**:

- Cao Thong Thai (https://github.com/CongTaiGao)
- Pham Thuy Tien (https://github.com/ttien-pham)

**Academic Supervisor**: Dr. Tran Trung Tin (Email: trantrungtin@tdtu.edu.vn)

---


### Research Questions:

- **RQ1:** How effectively does MSLG-CAE detect anomalous HTTP requests compared with deep-learning baselines and traditional methods?
- **RQ2:** How do the Latent Feature Gate, Latent Consistency Loss, and adaptive loss-weighting mechanism contribute to detection performance, as evaluated through ablation studies?
- **RQ3:** How do latent-space representations and anomaly-score distributions reflect the separation between benign and attack requests?

---

### Dataset

Dataset Information

- **Name**: SR-BH20 Multi-label Dataset

- **Authors**: Tomás Sureda Riera, Juan Ramón Bermejo Higuera, Javier Bermejo Higuera, José Javier Martínez Herraiz, Juan Antonio Sicilia Montalvo

- **Source**: https://fkie-cad.github.io/COMIDDS/content/datasets/sr_bh_2020/

- **DOI**: 10.7910/DVN/OGOIXX

- **Purpose**: Model training and evaluation

- **Usage**: Academic and research purposes only

- **License**: CC0 1.0

- **Reference**: *A new multi-label dataset for Web attacks CAPEC classification using machine learning techniques, Computers & Security, 2022.*

---

### Repository structure:
```bash
Project/
│
├── datasets/    #include dataset
│
├── docs/        #include documents, logs
│
├── models/      #include model checkpoints 
│
├── src/         #include source code
│
├──.gitignore
│
└── README.md   
```
---

### Installation:

- Python version requirement: 3.12

**Download:** Download the repository from GitHub, or clone it using:
```bash
git clone https://github.com/CongTaiGao/Project-IDS-using-DeepLearning
cd Project-IDS-using-DeepLearning
```


**Create a virtual enviroment**
    
- Windows / Powershell

```bash
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

- Linux / zsh Terminal


```bash
python3 -m venv .venv
./.venv/bin/Activate
```


**Install dependencies**

```bash
py -m pip install -r src/requirements.txt
```

---

### References

- [Weekly Progress Log](docs/logs/week10/sv1.md)


*Work in progress...*



