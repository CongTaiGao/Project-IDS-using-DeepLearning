import os
import re
import zipfile
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset


def prep_web(path):
    req_cols = [
        "request_http_method",
        "request_http_request",
        "request_http_protocol",
    ]
    label_cols = [
        "000 - Normal",
        "272 - Protocol Manipulation",
        "242 - Code Injection",
        "88 - OS Command Injection",
        "126 - Path Traversal",
        "66 - SQL Injection",
        "16 - Dictionary-based Password Attack",
        "310 - Scanning for Vulnerable Software",
        "153 - Input Data Manipulation",
        "248 - Command Injection",
        "274 - HTTP Verb Tampering",
        "194 - Fake the Source of Data",
        "34 - HTTP Response Splitting",
        "33 - HTTP Request Smuggling",
    ]
    df = pd.read_csv(path, usecols=req_cols + label_cols, dtype=str)
    n_raw = len(df)
    df.insert(0, "source_record_id", df.index + 1)
    nulls = df[req_cols].isna().any(axis=1)

    def clean_text(col):
        return (
            col.str.normalize("NFKC")
            .str.replace(r"[\x00-\x1f\x7f]+", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
            .str.lower()
        )

    df[req_cols] = df[req_cols].fillna("").apply(clean_text)
    df[label_cols] = df[label_cols].apply(pd.to_numeric, errors="coerce")
    df = df.loc[~nulls].copy()
    df["normalized_request"] = (
        df[req_cols[0]] + " " + df[req_cols[1]] + " " + df[req_cols[2]]
    )

    n_before = len(df)
    df = df.drop_duplicates(["normalized_request", *label_cols])
    n_dup = n_before - len(df)
    conflicts = df["normalized_request"].duplicated(keep=False)
    n_conflict = int(conflicts.sum())
    keep_cols = ["source_record_id", "normalized_request", *label_cols]
    df = df.loc[~conflicts, keep_cols].reset_index(drop=True)
    df[label_cols] = df[label_cols].astype("int8")

    print(
        f"Request: {n_raw:,} → {len(df):,} | NULL: {nulls.sum()} | "
        f"Trùng: {n_dup:,} | Xung đột: {n_conflict:,}"
    )
    return df


def find_csv(
    folder, csv_name="data_capec_multilabel.csv", zip_name="SR-BH 2020.zip"
):
    paths = [
        os.path.join(root, csv_name)
        for root, _, files in os.walk(folder)
        if csv_name in files
    ]
    if not paths:
        with zipfile.ZipFile(os.path.join(folder, zip_name)) as file:
            file.extractall(folder)
        paths = [
            os.path.join(root, csv_name)
            for root, _, files in os.walk(folder)
            if csv_name in files
        ]
    return paths[0]


def split_web(web_data, seed_id, ratios=(0.70, 0.15, 0.15), length=216):
    text = web_data["normalized_request"]
    y = web_data["000 - Normal"].eq(0).to_numpy(dtype="int8")
    prefix = text.str[:length]

    def group_labels(values):
        _, groups = np.unique(values.to_numpy(), return_inverse=True)
        low = np.ones(groups.max() + 1, dtype="int8")
        high = np.zeros(groups.max() + 1, dtype="int8")
        np.minimum.at(low, groups, y)
        np.maximum.at(high, groups, y)
        return groups, low, high

    groups, low, high = group_labels(prefix)
    valid = np.flatnonzero(low == high)
    train, remain = train_test_split(
        valid, train_size=ratios[0], stratify=high[valid], random_state=seed_id
    )
    val_test = remain
    if not np.isclose(sum(ratios), 1.0):
        val_test, _ = train_test_split(
            remain,
            train_size=sum(ratios[1:]) / (1 - ratios[0]),
            stratify=high[remain],
            random_state=seed_id,
        )
    val, test = train_test_split(
        val_test,
        test_size=ratios[2] / sum(ratios[1:]),
        stratify=high[val_test],
        random_state=seed_id,
    )
    owners = np.full(len(low), -1, dtype="int8")
    for i, rows in enumerate((train, val, test)):
        owners[rows] = i
    ids = [np.flatnonzero(owners[groups] == i) for i in range(3)]
    ids[0] = ids[0][y[ids[0]] == 0]

    # Kiểm tra cả trùng phát sinh do ký tự ngoài vocabulary trở thành <UNK>.
    chars = sorted(set("".join(text.iloc[ids[0]])))
    encoded = prefix.str.replace(
        f"[^{re.escape(''.join(chars))}]", "\x01", regex=True
    )
    groups, low, high = group_labels(encoded)
    train_groups = np.unique(groups[ids[0]])
    shared = np.intersect1d(groups[ids[1]], groups[ids[2]])
    for i in (1, 2):
        rows = ids[i]
        keep = ~np.isin(groups[rows], train_groups) & ~np.isin(
            groups[rows], shared
        )
        keep &= low[groups[rows]] == high[groups[rows]]
        ids[i] = rows[keep]
    vocabulary = {
        "<PAD>": 0,
        "<UNK>": 1,
        **{char: i for i, char in enumerate(chars, 2)},
    }
    return ids, vocabulary, length


def encode_char_level(text, char_to_index, max_len, unk_index=1, pad_index=0):
    indices = [
        char_to_index.get(character, unk_index) for character in text[:max_len]
    ]
    indices += [pad_index] * (max_len - len(indices))
    return indices


def encode_matrix(texts, vocabulary, length):
    matrix = np.empty((len(texts), length), dtype=np.int16)
    for i, text in enumerate(texts):
        matrix[i] = encode_char_level(text, vocabulary, length)
    return matrix


class CharDataset(Dataset):
    def __init__(self, x, y, ids):
        self.X, self.y, self.indices = x, y, np.asarray(ids)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.indices[index]
        return torch.as_tensor(self.X[row], dtype=torch.long), torch.tensor(
            self.y[row], dtype=torch.long
        )


class WebSource(NamedTuple):
    data: pd.DataFrame
    stamp: int
    cache: dict


class SplitContext(NamedTuple):
    train: DataLoader
    val: DataLoader
    test: DataLoader
    info: dict
    seed: int
    device: torch.device
    results_dir: str
    criterion: nn.Module


def make_loaders(
    source, batch=64, ratios=(0.70, 0.15, 0.15), seed=254, workers=0
):
    ids, vocab, length = split_web(source.data, seed, ratios)
    y = source.data["000 - Normal"].eq(0).to_numpy(dtype="int8")
    key = (id(source.data), source.stamp, length, tuple(vocab.items()))
    if source.cache["key"] != key:
        source.cache["key"] = None
        source.cache["x"] = encode_matrix(
            source.data["normalized_request"], vocab, length
        )
        source.cache["key"] = key
    x = source.cache["x"]
    datasets = [CharDataset(x, y, rows) for rows in ids]
    loaders = [
        DataLoader(
            ds,
            batch_size=batch,
            shuffle=i == 0,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed) if i == 0 else None,
        )
        for i, ds in enumerate(datasets)
    ]
    summary = pd.DataFrame(
        {
            "Loader": ("Train (AE)", "Validation", "Test"),
            "Số mẫu": [len(rows) for rows in ids],
            "Benign": [int((y[rows] == 0).sum()) for rows in ids],
            "Attack": [int((y[rows] == 1).sum()) for rows in ids],
        }
    )
    info = {
        "vocab_size": len(vocab),
        "preprocess": {
            "protocol": "train_only_groups_v3",
            "data": source.stamp,
            "vocab": dict(vocab),
            "max_len": length,
            "ids": [rows.tolist() for rows in ids],
        },
    }
    print(summary.to_string(index=False))
    print(
        "Train-only preprocessing | Vocab:", len(vocab), "| MAX_LEN:", length
    )
    return (*loaders, info)


def reset_seed(seed_id, loader=None):
    seed_id = int(seed_id)
    np.random.seed(seed_id)
    torch.manual_seed(seed_id)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_id)
    if loader is not None and loader.generator is not None:
        loader.generator.manual_seed(seed_id)
    return seed_id
