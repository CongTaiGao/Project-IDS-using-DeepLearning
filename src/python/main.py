"""Entry point for running the experiment flow independently."""

import argparse as _argparse
import os as _os
from pathlib import Path as _Path


def display(value):
    """Print tabular results when running outside an IPython notebook."""
    to_string = getattr(value, "to_string", None)
    print(to_string() if callable(to_string) else value)


def main():
    parser = _argparse.ArgumentParser(
        description="Run baseline, ablation, or the complete experiment."
    )
    parser.add_argument(
        "--mode",
        choices=("all", "baseline", "ablation"),
        default="all",
        help="Experiment section to run (default: all).",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=5,
        help="Number of configured shared splits to run (1-5; default: 5).",
    )
    parser.add_argument(
        "--reuse-model-dir",
        help=(
            "Optional checkpoint folder to reuse. Pass the SHARED_SPLITS_... "
            "folder containing the matching .pth files."
        ),
    )
    args = parser.parse_args()
    if not 1 <= args.n_seeds <= 5:
        parser.error("--n-seeds must be between 1 and 5")
    run_baseline = args.mode in ("all", "baseline")
    run_ablation_mode = args.mode in ("all", "ablation")

    src_dir = _Path(__file__).resolve().parents[1]
    project_root = src_dir.parent
    _os.chdir(project_root)
    # # **Multi-Scale Latent-Gated Convolutional Autoencoder for Unsupervised HTTP Request Anomaly Detection** Thực hiện: - Cao Thông Thái - Phạm Thủy Tiên GVHD: TS. Trần Trung Tín ---
    # ### **Thư viện**
    # Cell 2
    # !pip install torch numpy matplotlib pandas seaborn scikit-learn

    import gc
    import hashlib
    import json
    import os
    import time
    from collections import Counter
    from datetime import datetime

    import numpy as np
    import pandas as pd
    import torch
    from torch import nn

    if __package__:
        from .visualization import (
            plot_ablation_tsne,
            plot_baseline_metrics,
            plot_character_frequency,
            plot_label_balance,
            plot_request_lengths,
            plot_training_history,
        )
        from .data import find_csv, prep_web, split_web
        from .data import encode_char_level, encode_matrix
        from .data import SplitContext, WebSource, make_loaders
        from .data import reset_seed
        from .classical import make_features
        from .metrics import eval_t, make_stage_rows
        from .models import make_dl
        from .scoring import (
            save_scores,
        )
        from .classical import make_ml
        from .training import train_dl
        from .resources import measure_latency_vram
        from .ablation import run_ablation_case
    else:
        from visualization import (
            plot_ablation_tsne,
            plot_baseline_metrics,
            plot_character_frequency,
            plot_label_balance,
            plot_request_lengths,
            plot_training_history,
        )
        from data import find_csv, prep_web, split_web
        from data import encode_char_level, encode_matrix
        from data import SplitContext, WebSource, make_loaders
        from data import reset_seed
        from classical import make_features
        from metrics import eval_t, make_stage_rows
        from models import make_dl
        from scoring import (
            save_scores,
        )
        from classical import make_ml
        from training import train_dl
        from resources import measure_latency_vram
        from ablation import run_ablation_case

    # ### **Kiểm tra GPU**
    # Cell 4
    import shutil
    import subprocess


    if shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi"], check=False)
    print(torch.__version__)
    print(torch.cuda.is_available())
    print(torch.version.cuda)
    print(torch.cuda.device_count())

    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))

    # ### **Tiền xử lý truy vấn Web/HTTP**
    # Cell 6

    data_dir = (
        "../datasets" if os.path.basename(os.getcwd()) == "src" else "datasets"
    )
    try:
        data_path = find_csv(data_dir)
    except FileNotFoundError as exc:
        parser.error(f"{exc}. Place the SR-BH 2020 ZIP or data_capec_multilabel.csv under datasets/; see src/python/README.md")
    web_data = prep_web(data_path)
    print("Dataset:", data_path)
    # Chia nhóm request trước; vocabulary lấy từ Train benign cuối cùng.
    web_stamp = int(pd.util.hash_pandas_object(web_data, index=True).sum())
    split_seed = 523

    split_ids, char_to_index, max_len = split_web(web_data, split_seed)
    # Các cell thống kê của SV2 dùng Train benign; chiều dài mã hóa giữ ở 216.
    clean_data = web_data.iloc[split_ids[0]]
    print(
        "Fit preprocessing trên Train benign cuối cùng:",
        len(clean_data),
        "| Vocab:",
        len(char_to_index),
        "| Độ dài mã hóa:",
        max_len,
    )

    # ### **Tuần 2 - SV2: Char-level Indexing & Thống kê dữ liệu**
    # Cell 8

    label_columns = [
        column
        for column in clean_data.columns
        if column not in ("source_record_id", "normalized_request")
    ]

    # Mã hóa từng ký tự trong normalized_request sang chỉ số qua char_to_index.
    # Cắt chuỗi dài hơn max_len và đệm chuỗi ngắn hơn bằng <PAD> (0),
    # để mọi mẫu có cùng độ dài trước khi đưa vào Conv1D.

    # Sanity check độc lập: đệm <PAD>, cắt bớt và ánh xạ ký tự lạ thành <UNK>.
    _test_vocab = {"<PAD>": 0, "<UNK>": 1, "a": 2, "b": 3, "c": 4}
    assert encode_char_level("abc", _test_vocab, max_len=5) == [
        2,
        3,
        4,
        0,
        0,
    ], "Lỗi đệm <PAD>"
    assert encode_char_level("abcabc", _test_vocab, max_len=4) == [
        2,
        3,
        4,
        2,
    ], "Lỗi cắt bớt (truncation)"
    assert encode_char_level("azx", _test_vocab, max_len=3) == [
        2,
        1,
        1,
    ], "Lỗi xử lý ký tự ngoài từ điển (<UNK>)"
    print("Sanity check encode_char_level: PASS")

    # Cell 9
    # Phân vị 95% chỉ để tham khảo; độ dài mã hóa thực tế là 216.
    request_lengths = clean_data["normalized_request"].str.len()
    length_percentiles = request_lengths.quantile(
        [0.50, 0.90, 0.95, 0.99, 1.0]
    )

    MAX_LEN = int(np.ceil(length_percentiles[0.95] / 8) * 8)
    truncated_ratio = request_lengths.gt(MAX_LEN).mean() * 100

    print("PHÂN VỊ ĐỘ DÀI REQUEST (SỐ KÝ TỰ)")
    print(length_percentiles.to_string())
    print(
        f"\nĐộ dài tham khảo theo phân vị 95% "
        f"(không phải độ dài mã hóa 216): {MAX_LEN}"
    )
    print(f"Tỷ lệ request dài hơn độ dài tham khảo: {truncated_ratio:.2f}%")

    # Cell 10
    # Độ dài cố định 216; phân vị ở cell trên chỉ dùng tham khảo.
    MAX_LEN = max_len
    clean_data = web_data
    # Vector hóa toàn bộ dataset bằng dtype int16 để giảm dung lượng.
    # Kiểu này đủ chứa chỉ số vì kích thước từ điển nhỏ hơn 32.767.
    encoded_cache = {
        "key": (
            id(web_data),
            web_stamp,
            MAX_LEN,
            tuple(char_to_index.items()),
        ),
        "x": encode_matrix(
            clean_data["normalized_request"], char_to_index, MAX_LEN
        ),
    }
    print(
        f"Kích thước dataset sau mã hóa Char-level: "
        f"{encoded_cache['x'].shape} (N mẫu, MAX_LEN)"
    )
    print("Vector của 3 request đầu tiên (20 chỉ số đầu mỗi vector):")
    print(encoded_cache["x"][:3, :20])

    # `Kết quả SV2 - Thống kê dữ liệu sau tiền xử lý`
    # Cell 12
    # --- Thống kê 1: Phân bố độ dài chuỗi ---
    print("THỐNG KÊ ĐỘ DÀI normalized_request (SỐ KÝ TỰ)")
    print(request_lengths.describe().to_string())

    plot_request_lengths(request_lengths, MAX_LEN)

    # Cell 13
    # --- Thống kê 2: Phân bố ký tự ---
    character_counter = Counter()
    for request in clean_data["normalized_request"]:
        character_counter.update(request)

    char_freq = pd.DataFrame(
        character_counter.items(), columns=["Ký tự", "Số lần xuất hiện"]
    )
    char_freq["Tỷ lệ"] = (
        char_freq["Số lần xuất hiện"]
        / char_freq["Số lần xuất hiện"].sum()
        * 100
    ).round(2)
    char_freq = char_freq.sort_values(
        "Số lần xuất hiện", ascending=False
    ).reset_index(drop=True)

    top20 = char_freq.head(20).copy()
    top20["Ký tự"] = top20["Ký tự"].replace({" ": "<SPACE>"})
    print(
        f"Số ký tự khác nhau xuất hiện trong dữ liệu: {len(char_freq)} "
        "(từ điển char_to_index có thêm <PAD>, <UNK>)"
    )
    print("\nTOP 20 KÝ TỰ XUẤT HIỆN NHIỀU NHẤT")
    print(top20.to_string(index=False))

    plot_character_frequency(top20)

    # Cell 14
    # --- Thống kê 3: Tỷ lệ Benign / Attack ---
    # Quy ước: "000 - Normal" = 1 là mẫu thường; CAPEC khác = 1 là tấn công.
    # Gộp nhãn đa lớp thành nhị phân cho Autoencoder one-class; chỉ học mẫu thường.
    normal_column = "000 - Normal"
    attack_columns = [
        column for column in label_columns if column != normal_column
    ]

    is_attack = clean_data[attack_columns].sum(axis=1).gt(0)
    is_benign = clean_data[normal_column].eq(1) & ~is_attack
    label_conflict = (
        clean_data[normal_column].eq(1) & is_attack
    )  # vừa gắn "000 - Normal" vừa có nhãn tấn công khác

    binary_label = is_attack.astype("int8")  # 0 = Benign, 1 = Attack

    ratio_summary = pd.DataFrame(
        {
            "Nhãn": [
                "Benign",
                "Attack",
                "Mâu thuẫn nhãn (Normal + Attack cùng lúc)",
            ],
            "Số lượng": [
                int(is_benign.sum()),
                int(is_attack.sum()),
                int(label_conflict.sum()),
            ],
        }
    )
    ratio_summary["Tỷ lệ"] = (
        ratio_summary["Số lượng"]
        .div(len(clean_data))
        .mul(100)
        .map(lambda value: f"{value:.2f}%")
    )
    print("BẢNG TỶ LỆ BENIGN / ATTACK")
    print(ratio_summary.to_string(index=False))

    plot_label_balance(int(is_benign.sum()), int(is_attack.sum()))

    # Cell 15
    # Lưu dataset Char-level và từ điển ký tự để dùng trong các bước huấn luyện.
    # Không commit vào git (file lớn) - xem datasets/processed/ trong .gitignore.
    processed_dir = os.path.join(data_dir, "processed", "mslg_cae")
    os.makedirs(processed_dir, exist_ok=True)

    np.savez_compressed(
        os.path.join(processed_dir, "char_level_dataset.npz"),
        X=encoded_cache["x"],
        y_binary=binary_label.to_numpy(),
        y_multilabel=clean_data[label_columns].to_numpy(dtype="int8"),
        max_len=np.array([MAX_LEN]),
    )
    with open(
        os.path.join(processed_dir, "char_to_index.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(char_to_index, f, ensure_ascii=False, indent=2)

    print(
        f"Đã lưu dataset Char-level (X, y_binary, y_multilabel, max_len) "
        f"và char_to_index.json tại: {processed_dir}"
    )

    # ### **Dataloader**
    # Cell 17

    web_source = WebSource(web_data, web_stamp, encoded_cache)

    # ### **Seed Init**
    # Cell 19

    # Bật random_seeds để sinh bộ seed mới; tắt để tái hiện bộ seed cố định.
    random_seeds = False
    n_seeds = args.n_seeds
    seed_pool = (986923, 553058, 217872, 778667, 175094)
    seeds = (
        tuple(
            np.random.default_rng().choice(1_000_000, n_seeds, replace=False)
        )
        if random_seeds
        else seed_pool[:n_seeds]
    )
    seeds = tuple(int(s) for s in seeds)
    seed = seeds[0]
    seed_mode = "ngẫu nhiên" if random_seeds else "cố định"
    print(
        f"Seeds {seed_mode}:",
        seeds,
        "| Seed chia dữ liệu ban đầu:",
        split_seed,
    )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = (
            True,
            False,
        )

    reset_seed(seed)

    # ### **Training/Validation Epoch - checkpoint theo Validation**
    # Cell 21

    models_root = (
        os.path.join("..", "models")
        if os.path.basename(os.getcwd()) == "src"
        else "models"
    )
    run_id = datetime.now().strftime("WEEK5_4MODELS_%Y%m%d_%H%M%S_%f")
    models_dir = os.path.join(models_root, run_id)

    # ### **Multi-scale (MSLG-CAE)**
    # Cell 23
    # ### **Latent consistency loss**
    # Cell 25
    # ### **Adaptive Gradient Weighting**
    # Cell 27

    # ### **Kiểm thử Adaptive Gradient Loss**
    # Cell 29

    mslg_cfg = {
        "reconstruction": "ce",
        "gate": "multiplicative",
        "consistency": True,
        "adaptive": False,
        "lambda_con": 0.1,
        "lambda_sparse": 1e-5,
        "beta": 0.9,
        "lambda_max": 1.0,
        "update_every": 1,
        "learning_rate": 5e-4,
        "max_epochs": 30,
        "patience": 10,
        "denoising": 0.05,
        "label_smoothing": 0.0,
        "score_fraction": 0.10,
        "score_temperature": 2.0,
        "score_error_power": 1.25,
        "score_length_power": 0.50,
        "score_gate_weight": None,
        "score_calibration": None,
        "clip_norm": None,
    }

    # #### **Đặc trưng cho Isolation Forest, One-Class SVM và LOF**
    # Cell 31
    # Cell 32

    # Cell 35
    # Cell 37

    # Cell 36

    # ### **Đánh giá 5 seeds MSLG-CAE và các baseline, gồm CNN-AE**
    # Cell 34

    # Chọn T* trên Validation để tối đa F1 (beta=1), với FPR <= 10%.
    # Dùng cùng chính sách cho mọi mô hình.
    t_beta = 1.0
    exp_dir = os.path.join(
        models_dir, datetime.now().strftime("SHARED_SPLITS_%Y%m%d_%H%M%S_%f")
    )
    results_dir = os.path.join(
        ".." if os.path.basename(os.getcwd()) == "src" else ".",
        "docs",
        "results",
        os.path.basename(exp_dir),
    )
    # Tái sử dụng checkpoint cũ khi khớp cấu hình và dữ liệu.
    reuse_model_dir = args.reuse_model_dir or models_root
    os.makedirs(results_dir, exist_ok=True)
    base_rows, stage_records = [], []
    base_params, base_history = {}, {}
    # Mỗi phần tử là một shared split; cùng seed khởi tạo cho cặp so sánh.
    split_seeds, init_seeds = seeds, seeds
    base_predictions, split_tests = {}, {}
    feature_times = []
    plot_split, n_plot = 1, 2000
    five_seed_results = pd.DataFrame()
    latency_results = pd.DataFrame()

    criterion = nn.MSELoss()
    # Baseline và ablation tối đa 30 epoch, patience 10.
    # Chọn checkpoint theo total loss trên Validation mẫu thường.
    base_mslg_cfg = dict(mslg_cfg)
    lstm_cfg = {
        "learning_rate": 3e-3,
        "max_epochs": 30,
        "patience": 10,
        "score_fraction": 0.2,
        "score_temperature": 1.0,
        "score_error_power": 1.0,
        "score_length_power": 0.3,
    }
    cnn_cfg = {
        "kernel": 17,
        "width": 576,
        "learning_rate": 1e-3,
        "max_epochs": 30,
        "patience": 10,
        "score_fraction": 1.0,
        "score_temperature": 1.7,
        "score_error_power": 1.0,
        "score_length_power": -0.8,
        "denoising": 0.05,
    }
    # CNN-AE giữ bộ tham số đã tuning; cả hai bảng lấy cùng một cấu hình này.
    cnn_train_cfg = {
        **base_mslg_cfg,
        **cnn_cfg,
        "gate": "none",
        "consistency": False,
        "lambda_sparse": 0.0,
        "branch_channels": (cnn_cfg["width"],),
        "kernels": (cnn_cfg["kernel"],),
    }
    dl_cfg = {
        "MSLG-CAE": base_mslg_cfg,
        "CNN-AE": cnn_train_cfg,
        "LSTM-AE": lstm_cfg,
    }
    ablation_epochs = 30
    # Fine-tune thêm 12 epoch từ C3 ablation, dùng fixed loss.
    mslg_ft_cfg = {
        **base_mslg_cfg,
        "learning_rate": 1e-4,
        "max_epochs": 12,
        "denoising": 0.10,
        "label_smoothing": 0.005,
        "score_fraction": 0.06,
        "score_temperature": 1.25,
        "score_length_power": 0.30,
        "latent_weight": 0.30,
        "latent_components": 8,
    }

    # Lưu cấu hình và thông tin lần chạy.
    run_cfg = {
        "mode": args.mode,
        "reuse_model_dir": reuse_model_dir,
        "models": dl_cfg,
        "seeds": list(map(int, split_seeds)),
        "ratios": [0.70, 0.15, 0.15],
        "max_len": 216,
        "beta": t_beta,
        "max_fpr": 0.10,
        "fine_tune": False,
        "checkpoint_selection": "minimum_validation_total_loss_benign_only",
        "ablation_epochs": ablation_epochs,
        "ablation_fine_tune": mslg_ft_cfg,
        "date": datetime.now().isoformat(),
        "gpu": (
            torch.cuda.get_device_name()
            if torch.cuda.is_available()
            else "CPU"
        ),
        "commit": os.popen("git rev-parse HEAD 2>/dev/null").read().strip(),
    }
    run_cfg["fingerprint"] = hashlib.sha256(
        json.dumps(run_cfg, sort_keys=True).encode()
    ).hexdigest()
    with open(
        os.path.join(results_dir, "run_config.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(run_cfg, file, ensure_ascii=False, indent=2)

    # Cell 38
    # Cell 39

    # Khi báo cáo cuối: khóa hyperparameter trước khi xem Test.

    if run_baseline:
        # Cell 40
        for store in (
            base_rows,
            base_params,
            base_history,
            base_predictions,
            split_tests,
            stage_records,
            feature_times,
        ):
            store.clear()
        five_seed_results = pd.DataFrame()
        print(
            f"Chạy {len(split_seeds)} shared split:",
            split_seeds,
            "| Checkpoints:",
            exp_dir,
        )

        for split_no, (split_id, seed_id) in enumerate(
            zip(split_seeds, init_seeds), 1
        ):
            split_id = int(split_id)
            print(
                f"\n===== SPLIT {split_no} | split_seed={split_id} | "
                f"init_seed={seed_id} ====="
            )
            split = SplitContext(
                *make_loaders(web_source, batch=256, seed=split_id),
                split_id,
                device,
                results_dir,
                criterion,
            )
            with open(
                os.path.join(results_dir, f"preprocess_split{split_no}.json"),
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    {
                        **split.info["preprocess"],
                        "n_samples": len(web_data),
                        "n_train_benign": len(split.train.dataset),
                        "vocab_size": split.info["vocab_size"],
                    },
                    file,
                )
            split_loaders = (split.train, split.val, split.test)
            y_val, y_test = (
                loader.dataset.y[loader.dataset.indices].astype(np.int64)
                for loader in (split.val, split.test)
            )
            test_ids = split.test.dataset.indices.copy()
            split_tests[split_no] = {
                "Split Seed": split.seed,
                "Seed": seed_id,
                "ids": test_ids,
                "y": y_test.copy(),
            }
            scores, fit_times, latencies, vrams = {}, {}, {}, {}

            for name in ("MSLG-CAE", "CNN-AE", "LSTM-AE"):
                result = train_dl(
                    name, seed_id, dl_cfg[name], split, exp_dir, reuse_model_dir
                )
                fit_times[name] = result["train_time"]
                latencies[name], vrams[name] = (
                    result["latency"],
                    result["peak_vram"],
                )
                base_params[name] = result["n_params"]
                base_history[(split_no, name)] = result["history"]
                if name == "MSLG-CAE":
                    _, stage_rows = eval_t(
                        y_val,
                        result["s_val"],
                        y_test,
                        result["s_test"],
                        beta=t_beta,
                    )
                    stage_records.extend(
                        make_stage_rows(
                            stage_rows,
                            "Baseline",
                            "Base",
                            split_no,
                            split,
                            seed_id,
                            result["selected_epoch"],
                            base_mslg_cfg["max_epochs"],
                        )
                    )
                    mslg_stage_results = pd.DataFrame(stage_records)
                    mslg_stage_results.to_csv(
                        os.path.join(results_dir, "mslg_stage_results.csv"),
                        index=False,
                    )
                scores[name] = result["s_val"], result["s_test"]
                save_scores(
                    os.path.join(
                        results_dir,
                        f"raw_scores_split{split_no}_{name.replace(' ', '_')}.npz",
                    ),
                    *scores[name],
                    split.val,
                    split.test,
                )
                result["model"].cpu()
                del result

            feature_start = time.perf_counter()
            features = make_features(
                split_loaders, split.seed, split.info["preprocess"]["vocab"]
            )
            feature_time = time.perf_counter() - feature_start
            feature_times.append(
                {
                    "Split": split_no,
                    "Split Seed": split.seed,
                    "Seed": seed_id,
                    "Tạo đặc trưng ML (s)": feature_time,
                }
            )
            pd.DataFrame(feature_times).to_csv(
                os.path.join(results_dir, "feature_times.csv"), index=False
            )
            print(f"Tạo đặc trưng ML dùng chung: {feature_time:.2f} s")
            ml_models = make_ml(seed_id, features)
            with open(
                os.path.join(results_dir, f"ml_config_split{split_no}.json"),
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    {
                        name: {
                            "params": values[0].get_params(),
                            "n_train": len(values[1]),
                        }
                        for name, values in ml_models.items()
                    },
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
            for name, values in ml_models.items():
                model, x_tr, x_va, x_te = values
                train_start = time.perf_counter()
                model.fit(x_tr)
                fit_times[name] = time.perf_counter() - train_start
                s_val = -model.decision_function(x_va)
                infer_start = time.perf_counter()
                s_test = -model.decision_function(x_te)
                latencies[name] = (
                    1000 * (time.perf_counter() - infer_start) / len(x_te)
                )
                vrams[name] = np.nan
                scores[name] = s_val, s_test
                save_scores(
                    os.path.join(
                        results_dir,
                        f"raw_scores_split{split_no}_{name.replace(' ', '_')}.npz",
                    ),
                    *scores[name],
                    split.val,
                    split.test,
                )

            for name, (s_val, s_test) in scores.items():
                if name == "MSLG-CAE":
                    rows = stage_rows
                else:
                    _, rows = eval_t(y_val, s_val, y_test, s_test, beta=t_beta)
                base_predictions[(split_no, name)] = {
                    "T*": rows[1]["T*"],
                    "pred": s_test >= rows[1]["T*"],
                    "Split Seed": split.seed,
                    "Seed": seed_id,
                }
                base_rows.extend(
                    {
                        "Split": split_no,
                        "Split Seed": split.seed,
                        "Seed": seed_id,
                        "Model": name,
                        "Tập": row["Tập"],
                        "Số tham số": base_params.get(name),
                        "Thời gian huấn luyện (s)": fit_times[name],
                        "Latency (ms/mẫu)": latencies[name],
                        "Peak VRAM (MB)": vrams[name],
                        **row,
                    }
                    for row in rows
                )

            five_seed_results = pd.DataFrame(base_rows)
            five_seed_results.to_csv(
                os.path.join(results_dir, "five_seed_results.csv"), index=False
            )
            split_test = five_seed_results[
                (five_seed_results["Split"] == split_no)
                & (five_seed_results["Tập"] == "Test")
            ]
            print(split_test.round(6).to_string(index=False))
            del (
                features,
                ml_models,
                scores,
                fit_times,
                latencies,
                vrams,
                model,
                values,
                x_tr,
                x_va,
                x_te,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        reset_seed(seed)
        print(f"Hoàn tất {len(split_seeds)} shared split cho toàn bộ mô hình.")
        print("CSV và điểm thô:", results_dir)

        # ### **Hội tụ MSLG-CAE trên baseline**
        # Cell 42
        h = base_history.get((plot_split, "MSLG-CAE"))
        plot_training_history(
            h,
            plot_split,
            split_seeds[plot_split - 1],
            base_mslg_cfg["clip_norm"],
        )

        # Cell 43
        model_names = (
            "MSLG-CAE",
            "CNN-AE",
            "Isolation Forest",
            "One-Class SVM",
            "LOF",
            "LSTM-AE",
        )
        metrics = ("Precision", "Recall", "F1", "F2", "AUROC", "AUPRC")
        summary_cols = (
            "Thời gian huấn luyện (s)",
            "Latency (ms/mẫu)",
            "Peak VRAM (MB)",
            "T*",
            *metrics,
            "FPR",
            "TN",
            "FP",
            "FN",
            "TP",
        )

        base_groups = five_seed_results.groupby(["Model", "Tập"], sort=False)
        base_stats = base_groups[list(summary_cols)].agg(["mean", "std"])
        base_summary = pd.DataFrame({"Số split": base_groups["Split"].nunique()})
        base_summary["Số tham số"] = [
            (
                f"{base_params[model]:,}".replace(",", ".")
                if model in base_params
                else "—"
            )
            for model, _ in base_summary.index
        ]
        for name in (
            "Thời gian huấn luyện (s)",
            "Latency (ms/mẫu)",
            "Peak VRAM (MB)",
            "T*",
            *metrics,
            "FPR",
        ):
            digits = (
                2 if name in ("Thời gian huấn luyện (s)", "Peak VRAM (MB)") else 6
            )
            base_summary[name] = [
                (
                    "—"
                    if pd.isna(mean)
                    else (
                        f"{mean:.{digits}f} ± {std:.{digits}f}"
                        if pd.notna(std)
                        else f"{mean:.{digits}f} (1 split)"
                    )
                )
                for mean, std in base_stats[name].to_numpy()
            ]
        print(f"MEAN ± STD QUA {len(split_seeds)} SHARED SPLIT")
        display(
            base_summary.reset_index()[
                [
                    "Model",
                    "Số split",
                    "Tập",
                    "Số tham số",
                    "Thời gian huấn luyện (s)",
                    "T*",
                    *metrics,
                    "FPR",
                    "Latency (ms/mẫu)",
                    "Peak VRAM (MB)",
                ]
            ]
        )
        print(
            "Tạo đặc trưng ML dùng chung (s):",
            pd.DataFrame(feature_times)["Tạo đặc trưng ML (s)"]
            .agg(["mean", "std"])
            .round(2)
            .to_dict(),
        )

        base_test_stats = base_stats.xs("Test", level="Tập").reindex(model_names)
        plot_baseline_metrics(base_test_stats, model_names)

        # Cell 44

        # Đo latency suy luận và peak VRAM cho ba mô hình học sâu

        latency_rows = []
        latency_models = ("MSLG-CAE", "CNN-AE", "LSTM-AE")
        for split_no, (split_id, seed_id) in enumerate(
            zip(split_seeds, init_seeds), 1
        ):
            current_seed = int(split_id)
            current_test, current_info = make_loaders(
                web_source, batch=256, seed=current_seed
            )[2:]
            sample = next(iter(current_test))[0][:1]
            for name in latency_models:
                model = make_dl(
                    name, seed_id, dl_cfg[name], current_info["vocab_size"], device
                )
                ckpt_name = (
                    f"{model.variant}_split_{current_seed}_seed_{seed_id}.pth"
                )
                ckpt_path = next(
                    (
                        os.path.join(folder, ckpt_name)
                        for folder in (exp_dir, reuse_model_dir)
                        if os.path.isfile(os.path.join(folder, ckpt_name))
                    ),
                    None,
                )
                if ckpt_path is None:
                    print(
                        f"Bỏ qua {name} | split={current_seed}: "
                        "không có checkpoint; không train lại."
                    )
                    del model
                    continue
                saved = torch.load(
                    ckpt_path, map_location="cpu", weights_only=True
                )
                valid = (
                    saved.get("variant") == model.variant
                    and int(saved.get("seed", -1)) == int(seed_id)
                    and int(saved.get("split_seed", current_seed)) == current_seed
                    and (
                        name != "MSLG-CAE"
                        or saved.get("config", {}).get("gate")
                        == base_mslg_cfg["gate"]
                    )
                )
                if not valid:
                    print(f"Bỏ qua checkpoint không khớp: {ckpt_path}")
                    del model, saved
                    continue
                model.load_state_dict(saved["model_state_dict"], strict=True)
                del saved
                measured = measure_latency_vram(model, sample, device)
                for batch, values in measured.items():
                    latency_rows.append(
                        {
                            "Split": split_no,
                            "Split Seed": current_seed,
                            "Seed": int(seed_id),
                            "Model": name,
                            "Batch": batch,
                            **values,
                        }
                    )
                print(
                    f"{name} | split {split_no}/{len(split_seeds)} | "
                    f'b1={measured[1]["ms_request"]:.3f} ms/request | '
                    f'b256={measured[256]["ms_request"]:.3f} ms/request | '
                    f'VRAM b256={measured[256]["peak_vram_mb"]:.1f} MB'
                )
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        latency_results = pd.DataFrame(latency_rows)
        if not latency_results.empty:
            print("Tóm tắt mean ± std qua các split")
            display(
                latency_results.groupby(["Model", "Batch"])[
                    [
                        "ms_request",
                        "ms_batch",
                        "requests_s",
                        "p90_batch_ms",
                        "peak_vram_mb",
                    ]
                ]
                .agg(["mean", "std"])
                .round(4)
            )
        else:
            print(
                "Chưa có checkpoint hợp lệ để đo; "
                "cell này không tự huấn luyện mô hình."
            )

    # ### **Ablation Study theo cơ chế bật/tắt**
    # Cell 46

    # Cell 47
    ablation_cfg = {
        "CNN-AE": {**cnn_train_cfg},
        "CNN-AE + Gate + L_con + L_sparse": {
            **cnn_train_cfg,
            "gate": "multiplicative",
            "consistency": True,
            "lambda_sparse": base_mslg_cfg["lambda_sparse"],
        },
        "MS-CAE": {
            **base_mslg_cfg,
            "gate": "none",
            "consistency": False,
            "lambda_sparse": 0.0,
        },
        "MSLG-CAE": {
            **base_mslg_cfg,
            "consistency": False,
            "lambda_sparse": 0.0,
        },
        "MSLG-CAE + L_con + L_sparse": {**base_mslg_cfg},
        "MSLG_CAE + L_con + Adaptive": {**base_mslg_cfg, "adaptive": True},
    }
    ablation_cfg = {
        name: {**cfg, "max_epochs": ablation_epochs}
        for name, cfg in ablation_cfg.items()
    }
    ablation_cfg["MSLG-CAE + fine-tune"] = {**mslg_ft_cfg}
    ablation_tags = dict(
        zip(
            ablation_cfg,
            (
                "ab_CNN-AE",
                "ab_CNN-AE_Gate_L_con",
                "ab_C1_Baseline",
                "ab_C2_Gate",
                "ab_C3_L_con",
                "ab_C4_Adaptive",
                "ab_C3_fine-tune",
            ),
        )
    )
    ablation_beta, ablation_seeds = t_beta, 3
    stage_records[:] = [
        row for row in stage_records if row.get("Scope") != "Ablation"
    ]
    run_ablation, ablation_rows, ablation_params = run_ablation_mode, [], {}
    ablation_tsne_data = {}
    ablation_results = pd.DataFrame()
    if run_ablation:
        with open(
            os.path.join(results_dir, "ablation_config.json"),
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                {"configs": ablation_cfg, "n_splits": ablation_seeds},
                file,
                ensure_ascii=False,
                indent=2,
            )
        for split_no, (split_id, seed_id) in enumerate(
            zip(split_seeds[:ablation_seeds], init_seeds[:ablation_seeds]), 1
        ):
            split_id = int(split_id)
            split = SplitContext(
                *make_loaders(web_source, batch=256, seed=split_id),
                split_id,
                device,
                results_dir,
                criterion,
            )
            for name, cfg in ablation_cfg.items():
                case = run_ablation_case(
                    name,
                    cfg,
                    ablation_tags[name],
                    split_no,
                    seed_id,
                    split,
                    exp_dir,
                    reuse_model_dir,
                    results_dir,
                    ablation_beta,
                    ablation_epochs,
                    mslg_ft_cfg,
                    save_latent=(
                        split_no == plot_split
                        and name
                        in (
                            "MS-CAE",
                            "MSLG-CAE",
                            "MSLG-CAE + L_con + L_sparse",
                        )
                    ),
                    n_plot=n_plot,
                )
                ablation_rows.extend(case["metrics"])
                stage_records.extend(case["stages"])
                ablation_params[name] = case["params"]
                if case["latent"] is not None:
                    if ablation_tsne_data:
                        first_latent = next(iter(ablation_tsne_data.values()))
                        if not (np.array_equal(first_latent["ids"], case["latent"]["ids"])
                                and np.array_equal(first_latent["y"], case["latent"]["y"])):
                            raise ValueError("Các cấu hình t-SNE không dùng cùng mẫu và nhãn")
                    ablation_tsne_data[name] = case["latent"]
                    keys = {
                        "MS-CAE": "c1_z",
                        "MSLG-CAE": "c2_z",
                        "MSLG-CAE + L_con + L_sparse": "c3_z",
                    }
                    first = next(iter(ablation_tsne_data.values()))
                    np.savez_compressed(
                        os.path.join(results_dir, f"ablation_tsne_split{split_no}_seed{seed_id}.npz"),
                        ids=first["ids"], y=first["y"], split=first["split"],
                        split_seed=first["split_seed"], seed=first["seed"],
                        **{keys[key]: value["z"] for key, value in ablation_tsne_data.items()},
                    )
                if case["stages"]:
                    pd.DataFrame(stage_records).to_csv(
                        os.path.join(results_dir, "mslg_stage_results.csv"),
                        index=False,
                    )
                ablation_results = pd.DataFrame(ablation_rows)
                ablation_results.to_csv(
                    os.path.join(results_dir, "ablation_results.csv"),
                    index=False,
                )
                del case
            print(
                f"\nAblation | Split {split_no} | Seed {seed_id} | "
                f"hoàn tất {len(ablation_cfg)} cấu hình"
            )
            print(
                ablation_results[ablation_results["Split"] == split_no]
                .round(6)
                .to_string(index=False)
            )
        reset_seed(seed)
    ablation_results = pd.DataFrame(ablation_rows)
    if not ablation_results.empty:
        print(
            "CSV Ablation:", os.path.join(results_dir, "ablation_results.csv")
        )

    # Cell 48
    ablation_metrics = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC"]
    if not ablation_results.empty:
        ablation_summary = (
            ablation_results.groupby(["Tập", "Cấu hình"])[
                ["Thời gian huấn luyện (s)", "T*", *ablation_metrics, "FPR"]
            ]
            .agg(["mean", "std"])
            .loc[["Validation", "Test"]]
        )
        ablation_summary.insert(
            0,
            ("Số tham số", ""),
            [
                f"{ablation_params[name]:,}".replace(",", ".")
                for _, name in ablation_summary.index
            ],
        )
        display(ablation_summary)
    else:
        print(
            f"Bỏ qua ablation theo --mode={args.mode}; phần này gồm "
            f"{len(ablation_cfg)} cấu hình × "
            f"{min(ablation_seeds, len(split_seeds))} shared split "
            "trên Validation và Test."
        )
    if stage_records:
        mslg_stage_results = pd.DataFrame(stage_records)
        print("MSLG-CAE theo giai đoạn, tách riêng baseline và ablation")
        display(
            mslg_stage_results.groupby(["Scope", "Tập", "Stage"])[
                ablation_metrics
            ].agg(["mean", "std"])
        )

    # Cell 49
    if not ablation_results.empty:
        means = ablation_results.groupby(["Tập", "Cấu hình"])[
            ablation_metrics
        ].mean()
        ablation_delta = pd.concat(
            {
                split: pd.DataFrame(
                    {
                        "CNN-AE: thêm Gate + L_con + L_sparse": means.loc[
                            split, "CNN-AE + Gate + L_con + L_sparse"
                        ]
                        - means.loc[split, "CNN-AE"],
                        "MS-CAE: thêm Gate": means.loc[split, "MSLG-CAE"]
                        - means.loc[split, "MS-CAE"],
                        "MSLG-CAE: thêm L_con + L_sparse": means.loc[
                            split, "MSLG-CAE + L_con + L_sparse"
                        ]
                        - means.loc[split, "MSLG-CAE"],
                        "MSLG-CAE: thêm Adaptive": means.loc[
                            split, "MSLG_CAE + L_con + Adaptive"
                        ]
                        - means.loc[split, "MSLG-CAE + L_con + L_sparse"],
                        "MSLG-CAE: thêm fine-tune + scoring mới": means.loc[
                            split, "MSLG-CAE + fine-tune"
                        ]
                        - means.loc[split, "MSLG-CAE + L_con + L_sparse"],
                    }
                ).T
                for split in ("Validation", "Test")
            },
            names=["Tập", "So sánh"],
        )
        display(ablation_delta)

    # ### **F1/Recall theo toàn bộ nhãn tấn công trong tập test**
    # Cell 51
    attack_results = pd.DataFrame()

    if not base_predictions:
        print("Bỏ qua phân tích nhãn tấn công vì baseline chưa chạy.")
    else:
        split_masks = {}
        with np.load(f"{processed_dir}/char_level_dataset.npz") as data:
            for split_no, meta in split_tests.items():
                labels = pd.DataFrame(
                    data["y_multilabel"][meta["ids"]], columns=label_columns
                )
                cols = [
                    col
                    for col in label_columns
                    if col != "000 - Normal" and labels[col].eq(1).any()
                ]
                split_masks[split_no] = labels[cols].eq(1)

        rows = []
        for (split_no, name), item in base_predictions.items():
            pred, test_y = item["pred"], split_tests[split_no]["y"]
            fp = int(((test_y == 0) & pred).sum())
            tn = int(((test_y == 0) & ~pred).sum())
            for kind in split_masks[split_no]:
                mask = split_masks[split_no][kind].to_numpy()
                tp, fn = int((mask & pred).sum()), int((mask & ~pred).sum())
                rows.append(
                    {
                        "Split": split_no,
                        "Split Seed": item["Split Seed"],
                        "Seed": item["Seed"],
                        "Model": name,
                        "Attack": kind,
                        "T*": item["T*"],
                        "N benign": fp + tn,
                        "N attack": tp + fn,
                        "TP": tp,
                        "FN": fn,
                        "FP": fp,
                        "TN": tn,
                        "Recall": tp / (tp + fn) if tp + fn else np.nan,
                        "F1": (
                            2 * tp / (2 * tp + fp + fn) if tp + fn else np.nan
                        ),
                    }
                )
        attack_results = pd.DataFrame(rows)
        attack_csv = os.path.join(results_dir, "attack_results.csv")
        attack_results.to_csv(attack_csv, index=False)
        print(f"Đã lưu {len(attack_results):,} dòng vào: {attack_csv}")

    # Cell 52
    if not attack_results.empty:
        grouped = attack_results.groupby(["Model", "Attack"], sort=False)
        stats = grouped[["Recall", "F1"]].agg(["mean", "std"])
        attack_summary = pd.DataFrame(
            {
                "Số split": grouped["Split"].nunique(),
                "Số mẫu attack (mean)": grouped["N attack"].mean().round(1),
            }
        )
        for metric in ("Recall", "F1"):
            attack_summary[metric] = [
                (
                    f"{mean:.6f} ± {std:.6f}"
                    if pd.notna(std)
                    else f"{mean:.6f} (1 split)"
                )
                for mean, std in stats[metric].to_numpy()
            ]
        print("MEAN ± STD THEO NHÃN ATTACK QUA SHARED SPLIT")
        with pd.option_context("display.max_rows", None):
            display(attack_summary.reset_index())

    # ### **t-SNE trên latent space của các cấu hình ablation**
    # Cell 54
    # Vẽ latent đã trích trong vòng lặp ablation; cell này không huấn luyện lại.
    plot_ablation_tsne(ablation_tsne_data)


if __name__ == "__main__":
    main()
