#!pip install torch numpy matplotlib pandas seaborn

#TORCH
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

#STANDARD
import numpy as np
import os
import re
import time
import pandas as pd
import zipfile

#VISUALIZE
import matplotlib.pyplot as plt
import seaborn as sns

# Chỉ dùng dữ liệu thuộc HTTP request; bỏ metadata mạng và response để tránh nhiễu, rò rỉ nhãn.
def preprocess_web_logs(file_path):
    request_columns = ["request_http_method", "request_http_request", "request_http_protocol", "request_user_agent", "request_referer", "request_origin", "request_cookie", "request_content_type", "request_accept", "request_accept_language", "request_accept_encoding", "request_do_not_track", "request_connection", "request_body"]
    label_columns = ["000 - Normal", "272 - Protocol Manipulation", "242 - Code Injection", "88 - OS Command Injection", "126 - Path Traversal", "66 - SQL Injection", "16 - Dictionary-based Password Attack", "310 - Scanning for Vulnerable Software", "153 - Input Data Manipulation", "248 - Command Injection", "274 - HTTP Verb Tampering", "194 - Fake the Source of Data", "34 - HTTP Response Splitting", "33 - HTTP Request Smuggling"]
    data = pd.read_csv(file_path, usecols=request_columns + label_columns, dtype=str)
    original_size = len(data)
    data.insert(0, "source_record_id", data.index + 1)
    error_reason = pd.Series("", index=data.index)

    # NULL chỉ bị loại khi nằm trong request line; header tùy chọn được phép thiếu.
    error_reason.loc[data[request_columns[:3]].isna().any(axis=1)] = "null_request_line"
    data[request_columns] = data[request_columns].fillna("").apply(lambda column: column.str.normalize("NFKC").str.replace(r"[\x00-\x1f\x7f]+", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip().str.lower())
    data[label_columns] = data[label_columns].apply(pd.to_numeric, errors="coerce")

    # Mỗi request lỗi chỉ nhận lý do đầu tiên để bảng thống kê không đếm chồng lặp.
    rejected_requests = data.loc[error_reason.ne(""), ["source_record_id"] + request_columns[:3]].copy().replace("", "<EMPTY>")
    rejected_requests["Lý do"] = error_reason.loc[error_reason.ne("")].replace({"null_request_line": "NULL method/URI/protocol"}).values
    data = data.loc[error_reason.eq("")].copy()

    # Ghép request line, header và body; không dùng HTTP status vì 4xx/5xx có thể là tấn công bị chặn.
    data["normalized_request"] = data[request_columns[0]] + " " + data[request_columns[1]] + " " + data[request_columns[2]]
    for column in request_columns[3:]:
        data["normalized_request"] += np.where(data[column].eq(""), "", " " + column.removeprefix("request_") + "=" + data[column])

    # Giữ một bản ghi cho mỗi request-nhãn và loại request có nhãn mâu thuẫn.
    before_deduplication = len(data)
    data = data.drop_duplicates(subset=["normalized_request"] + label_columns).copy()
    duplicate_size = before_deduplication - len(data)
    conflicts = data["normalized_request"].duplicated(keep=False)
    conflict_size = int(conflicts.sum())
    data = data.loc[~conflicts, ["source_record_id", "normalized_request"] + label_columns].reset_index(drop=True)
    data[label_columns] = data[label_columns].astype("int8")

    characters = set()
    for request in data["normalized_request"]:
        characters.update(request)
    char_to_index = {"<PAD>": 0, "<UNK>": 1}
    char_to_index.update({character: index for index, character in enumerate(sorted(characters), start=2)})

    summary = pd.DataFrame({"Tiêu chí cleaning": ["Request ban đầu", "NULL ở method/URI/protocol", "Trùng hoàn toàn request và nhãn", "Cùng request nhưng khác nhãn", "Tổng request bị loại", "Request sau cleaning"], "Số lượng": [original_size, int(error_reason.eq("null_request_line").sum()), duplicate_size, conflict_size, original_size - len(data), len(data)]})
    summary["Tỷ lệ"] = summary["Số lượng"].div(original_size).mul(100).map(lambda value: f"{value:.2f}%")
    summary["Số lượng"] = summary["Số lượng"].map(lambda value: f"{value:,}".replace(",", "."))
    print("BẢNG THỐNG KÊ LÀM SẠCH REQUEST")
    print(summary.to_string(index=False))
    if not rejected_requests.empty:
        print("\nREQUEST LỖI NULL (TỐI ĐA 5 MẪU)")
        print(rejected_requests.head().to_string(index=False))
    print(f"\nKích thước từ điển (gồm <PAD>, <UNK>): {len(char_to_index)}")
    return data, char_to_index

def resolve_dataset_csv(datasets_dir, csv_name="data_capec_multilabel.csv", zip_name="SR-BH 2020.zip"):
    # CSV đã có sẵn dạng phẳng (đã giải nén và đặt đúng chỗ từ trước)
    flat_path = os.path.join(datasets_dir, csv_name)
    if os.path.exists(flat_path):
        return flat_path
    # CSV đã giải nén nhưng nằm trong thư mục con (đúng cấu trúc gốc bên trong SR-BH 2020.zip)
    for root, _, files in os.walk(datasets_dir):
        if csv_name in files:
            return os.path.join(root, csv_name)
    # Chưa giải nén -> tự giải nén từ file zip có sẵn trong datasets/
    zip_path = os.path.join(datasets_dir, zip_name)
    if not os.path.exists(zip_path):
        raise FileNotFoundError(
            f"Không tìm thấy '{csv_name}' hoặc '{zip_name}' trong '{datasets_dir}'. "
            "Kiểm tra lại: đã clone/upload đúng thư mục datasets/ chưa, và notebook đang chạy từ đúng thư mục (src/) chưa."
        )
    with zipfile.ZipFile(zip_path) as compressed_file:
        compressed_file.extractall(datasets_dir)
    for root, _, files in os.walk(datasets_dir):
        if csv_name in files:
            return os.path.join(root, csv_name)
    raise FileNotFoundError(f"Đã giải nén '{zip_name}' nhưng không thấy '{csv_name}' bên trong.")


datasets_dir = os.path.join("..", "datasets") if os.path.basename(os.getcwd()) == "src" else "datasets"
data_path = resolve_dataset_csv(datasets_dir)
print(f"Dùng dataset tại: {data_path}")
clean_data, char_to_index = preprocess_web_logs(data_path)

request_preview = clean_data[["source_record_id", "normalized_request"]].head(5).copy()
request_preview["normalized_request"] = request_preview["normalized_request"].map(lambda request: request if len(request) <= 500 else request[:500] + "...")
vocabulary_preview = pd.DataFrame(char_to_index.items(), columns=["Ký tự", "Chỉ số"]).head(20)
vocabulary_preview["Ký tự"] = vocabulary_preview["Ký tự"].replace({" ": "<SPACE>"})
print("5 REQUEST ĐẦU TIÊN SAU CLEANING")
print(request_preview.to_string(index=False))
print("\n20 MỤC ĐẦU TIÊN TRONG TỪ ĐIỂN KÝ TỰ")
print(vocabulary_preview.to_string(index=False))