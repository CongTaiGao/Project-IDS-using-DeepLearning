#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import gc
import io
import json
import math
import os
import random
import re
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, fbeta_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from torch.nn.parameter import Parameter
from torch.utils.data import DataLoader, TensorDataset

MAX_LEN = 216
RATIOS = (0.70, 0.15, 0.15)
SEED_POOL = (986923, 553058, 217872, 778667, 175094)
PAD = 0

# MemAE memory components retain their upstream MIT attribution.
# Original authors: Dong Gong and collaborators (2019).
# https://github.com/donggong1/memae-anomaly-detection

def find_project_root():
    current = Path(__file__).resolve()
    for parent in (current.parent, *current.parents):
        if (parent / "datasets").is_dir():
            return parent
    return Path.cwd()


ROOT = find_project_root()
REQ_COLS = ["request_http_method", "request_http_request", "request_http_protocol"]
LABEL_COLS = [
    "000 - Normal", "272 - Protocol Manipulation", "242 - Code Injection",
    "88 - OS Command Injection", "126 - Path Traversal", "66 - SQL Injection",
    "16 - Dictionary-based Password Attack", "310 - Scanning for Vulnerable Software",
    "153 - Input Data Manipulation", "248 - Command Injection", "274 - HTTP Verb Tampering",
    "194 - Fake the Source of Data", "34 - HTTP Response Splitting",
    "33 - HTTP Request Smuggling",
]
DATA_COLS = REQ_COLS + LABEL_COLS


def read_source_csv(data_path):
    """Read the source CSV from a CSV path, ZIP archive, or containing folder."""
    path = Path(data_path).expanduser().resolve()
    if path.is_dir():
        csv_candidates = sorted(path.rglob("data_capec_multilabel.csv"))
        zip_candidates = sorted(path.rglob("*.zip"))
        if csv_candidates:
            path = csv_candidates[0]
        elif zip_candidates:
            path = zip_candidates[0]
        else:
            raise FileNotFoundError(f"No dataset CSV or ZIP found in {path}")
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist()
                       if name.lower().endswith("data_capec_multilabel.csv")]
            if not members:
                raise FileNotFoundError(f"data_capec_multilabel.csv is absent from {path}")
            member = sorted(members)[0]
            frame = pd.read_csv(io.BytesIO(archive.read(member)), usecols=DATA_COLS, dtype=str)
            return frame, str(path)
    frame = pd.read_csv(path, usecols=DATA_COLS, dtype=str)
    return frame, str(path)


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
    df = path.copy() if isinstance(path, pd.DataFrame) else pd.read_csv(path, usecols=req_cols + label_cols, dtype=str)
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


def make_loaders(frame, seed, batch_size, workers=0):
    split_ids, vocabulary, _ = split_web(frame, seed, RATIOS, MAX_LEN)
    y = frame["000 - Normal"].eq(0).to_numpy(dtype="int8")
    encoded = encode_matrix(frame["normalized_request"], vocabulary, MAX_LEN)
    if np.any(y[split_ids[0]] != 0):
        raise ValueError("Linux02 protocol violation: Train contains attack samples")
    loaders = []
    for split_index, rows in enumerate(split_ids):
        dataset = TensorDataset(
            torch.as_tensor(encoded[rows].astype(np.int64)),
            torch.as_tensor(y[rows].astype(np.int64)))
        generator = torch.Generator().manual_seed(int(seed)) if split_index == 0 else None
        loaders.append(DataLoader(
            dataset, batch_size=batch_size, shuffle=(split_index == 0),
            generator=generator, num_workers=workers,
            pin_memory=torch.cuda.is_available()))
    counts = {
        name: {"n": int(len(rows)), "benign": int((y[rows] == 0).sum()),
              "attack": int((y[rows] == 1).sum())}
        for name, rows in zip(("train", "validation", "test"), split_ids)
    }
    print(f"Seed {seed} | vocab={len(vocabulary)} | max_len={MAX_LEN} | counts={counts}", flush=True)
    return (*loaders, len(vocabulary), split_ids, counts)


def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def scores_for_loader(model, loader, score_fn, device, benign_only=False):
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for ids, y in loader:
            if benign_only:
                keep = y == 0
                ids, y = ids[keep], y[keep]
                if len(ids) == 0:
                    continue
            scores.append(score_fn(model, ids.to(device, non_blocking=True)).float().cpu().numpy())
            labels.append(y.numpy())
    if not scores:
        return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.int8)
    return np.concatenate(scores), np.concatenate(labels).astype(np.int8)


def fit_by_validation_benign(model, loss_fn, train_loader, val_loader, device,
                             learning_rate, weight_decay, max_epochs=30,
                             patience=10, lr_milestone=None, stage=""):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, [lr_milestone] if lr_milestone else [], gamma=0.1)
    best_loss, best_epoch, best_state, wait = float("inf"), 0, None, 0
    history = []
    for epoch in range(1, max_epochs + 1):
        started = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        for ids, _ in train_loader:
            ids = ids.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, ids).mean()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
            count += len(ids)
        scheduler.step()
        val_loss, _ = scores_for_loader(model, val_loader, loss_fn, device, benign_only=True)
        val_mean = float(np.mean(val_loss))
        row = {"Stage": stage, "Epoch": epoch, "Train loss": total / max(count, 1),
               "Validation benign loss": val_mean,
               "Seconds": time.perf_counter() - started}
        history.append(row)
        improved = np.isfinite(val_mean) and val_mean < best_loss
        if improved:
            best_loss, best_epoch, wait = val_mean, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        print(f"  {stage} epoch {epoch:02d}: train={row['Train loss']:.6f}, "
              f"val-benign={val_mean:.6f}{' *' if improved else ''}", flush=True)
        if wait >= patience:
            break
    if best_state is None:
        raise RuntimeError(f"No valid validation checkpoint selected for {stage}")
    model.load_state_dict(best_state)
    return pd.DataFrame(history), best_epoch


def choose_threshold(y_val, scores_val, max_fpr=0.10):
    precision, recall, thresholds = precision_recall_curve(y_val, scores_val)
    negatives = np.sort(np.asarray(scores_val)[np.asarray(y_val) == 0])
    fpr = (len(negatives) - np.searchsorted(negatives, thresholds, side="left")) / max(len(negatives), 1)
    thresholds = np.append(thresholds, np.nextafter(np.max(scores_val), np.inf))
    precision = np.append(precision[:-1], 1.0)
    recall = np.append(recall[:-1], 0.0)
    fpr = np.append(fpr, 0.0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    valid = fpr <= max_fpr
    if not np.any(valid):
        raise RuntimeError("No validation threshold satisfies the requested FPR cap")
    return float(thresholds[np.argmax(np.where(valid, f1, -np.inf))])


def compute_metrics(y, scores, threshold, split_name):
    prediction = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "Tập": split_name, "T*": float(threshold),
        "Accuracy": accuracy_score(y, prediction),
        "Precision": precision_score(y, prediction, zero_division=0),
        "Recall": recall_score(y, prediction, zero_division=0),
        "F1": f1_score(y, prediction, zero_division=0),
        "F2": fbeta_score(y, prediction, beta=2, zero_division=0),
        "AUROC": roc_auc_score(y, scores),
        "AUPRC": average_precision_score(y, scores),
        "FPR": fp / max(tn + fp, 1),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def write_results(output_dir, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "metrics.csv", index=False)
    test_rows = frame[frame["Tập"] == "Test"]
    if not test_rows.empty:
        metric_names = ["Accuracy", "Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR"]
        summary = test_rows.groupby("Model")[metric_names].agg(["mean", "std"])
        summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
        summary.reset_index().to_csv(output_dir / "test_mean_std.csv", index=False)


class MemoryUnit(nn.Module):
    def __init__(self, mem_dim, fea_dim, shrink_thres=0.0025):
        super(MemoryUnit, self).__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.weight = Parameter(torch.Tensor(self.mem_dim, self.fea_dim))  # M x C
        self.bias = None
        self.shrink_thres= shrink_thres
        # self.hard_sparse_shrink_opt = nn.Hardshrink(lambd=shrink_thres)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input):
        att_weight = F.linear(input, self.weight)  # Fea x Mem^T, (TxC) x (CxM) = TxM
        att_weight = F.softmax(att_weight, dim=1)  # TxM
        # ReLU based shrinkage, hard shrinkage for positive value
        if(self.shrink_thres>0):
            att_weight = hard_shrink_relu(att_weight, lambd=self.shrink_thres)
            # att_weight = F.softshrink(att_weight, lambd=self.shrink_thres)
            # normalize???
            att_weight = F.normalize(att_weight, p=1, dim=1)
            # att_weight = F.softmax(att_weight, dim=1)
            # att_weight = self.hard_sparse_shrink_opt(att_weight)
        mem_trans = self.weight.permute(1, 0)  # Mem^T, MxC
        output = F.linear(att_weight, mem_trans)  # AttWeight x Mem^T^T = AW x Mem, (TxM) x (MxC) = TxC
        return {'output': output, 'att': att_weight}  # output, att_weight

    def extra_repr(self):
        return 'mem_dim={}, fea_dim={}'.format(
            self.mem_dim, self.fea_dim is not None
        )

class MemModule(nn.Module):
    def __init__(self, mem_dim, fea_dim, shrink_thres=0.0025, device='cuda'):
        super(MemModule, self).__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.shrink_thres = shrink_thres
        self.memory = MemoryUnit(self.mem_dim, self.fea_dim, self.shrink_thres)

    def forward(self, input):
        s = input.data.shape
        l = len(s)

        if l == 3:
            x = input.permute(0, 2, 1)
        elif l == 4:
            x = input.permute(0, 2, 3, 1)
        elif l == 5:
            x = input.permute(0, 2, 3, 4, 1)
        else:
            x = []
            print('wrong feature map size')
        x = x.contiguous()
        x = x.view(-1, s[1])
        #
        y_and = self.memory(x)
        #
        y = y_and['output']
        att = y_and['att']

        if l == 3:
            y = y.view(s[0], s[2], s[1])
            y = y.permute(0, 2, 1)
            att = att.view(s[0], s[2], self.mem_dim)
            att = att.permute(0, 2, 1)
        elif l == 4:
            y = y.view(s[0], s[2], s[3], s[1])
            y = y.permute(0, 3, 1, 2)
            att = att.view(s[0], s[2], s[3], self.mem_dim)
            att = att.permute(0, 3, 1, 2)
        elif l == 5:
            y = y.view(s[0], s[2], s[3], s[4], s[1])
            y = y.permute(0, 4, 1, 2, 3)
            att = att.view(s[0], s[2], s[3], s[4], self.mem_dim)
            att = att.permute(0, 4, 1, 2, 3)
        else:
            y = x
            att = att
            print('wrong feature map size')
        return {'output': y, 'att': att}

def hard_shrink_relu(input, lambd=0, epsilon=1e-12):
    output = (F.relu(input-lambd) * input) / (torch.abs(input - lambd) + epsilon)
    return output

def feature_map_permute(input):
    s = input.data.shape
    l = len(s)

    # permute feature channel to the last:
    # NxCxDxHxW --> NxDxHxW x C
    if l == 2:
        x = input # NxC
    elif l == 3:
        x = input.permute(0, 2, 1)
    elif l == 4:
        x = input.permute(0, 2, 3, 1)
    elif l == 5:
        x = input.permute(0, 2, 3, 4, 1)
    else:
        x = []
        print('wrong feature map size')
    x = x.contiguous()
    # NxDxHxW x C --> (NxDxHxW) x C
    x = x.view(-1, s[1])
    return x

class EntropyLoss(nn.Module):
    def __init__(self, eps = 1e-12):
        super(EntropyLoss, self).__init__()
        self.eps = eps

    def forward(self, x):
        b = x * torch.log(x + self.eps)
        b = -1.0 * b.sum(dim=1)
        b = b.mean()
        return b

class EntropyLossEncap(nn.Module):
    def __init__(self, eps = 1e-12):
        super(EntropyLossEncap, self).__init__()
        self.eps = eps
        self.entropy_loss = EntropyLoss(eps)

    def forward(self, input):
        score = feature_map_permute(input)
        ent_loss_val = self.entropy_loss(score)
        return ent_loss_val

def ce_tung_mau(logits, ids):
    """Cross-entropy trung bình theo ký tự (bỏ <PAD>) cho từng mẫu: (B, V, L), (B, L) -> (B,)."""
    loss = F.cross_entropy(logits, ids, ignore_index=PAD, reduction="none")
    return loss.sum(1) / ids.ne(PAD).sum(1).clamp_min(1)

class CharMemAE(nn.Module):
    """Khung CNN-AE của nhóm (giống MS1DCNNAE với 1 nhánh kernel 17 × 576 kênh) + bộ nhớ MemAE giữa encoder và decoder."""

    def __init__(self, vocab_size, emb=32, width=576, kernel=17, latent=69, mem_dim=2000, shrink_thres=1 / 2000):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.encoder = nn.Sequential(nn.Conv1d(emb, width, kernel, 2, kernel // 2), nn.ReLU(),
                                     nn.Conv1d(width, latent, 4, 2, 1), nn.ReLU())
        self.memory = MemModule(mem_dim, latent, shrink_thres)
        self.decoder = nn.Sequential(nn.ConvTranspose1d(latent, 768, 4, 2, 1), nn.ReLU(),
                                     nn.ConvTranspose1d(768, vocab_size, 4, 2, 1))

    def forward(self, ids):
        z = self.encoder(self.embedding(ids).transpose(1, 2))
        mem = self.memory(z)
        return self.decoder(mem["output"]), mem["att"]

MEMAE_CFG = {"mem_dim": 2000, "shrink_thres": 1 / 2000,
              "entropy_weight": 0.0002, "lr": 1e-4}


def run_model(train_loader, val_loader, test_loader, vocab_size, device):
    model = CharMemAE(vocab_size, mem_dim=MEMAE_CFG["mem_dim"],
                      shrink_thres=MEMAE_CFG["shrink_thres"]).to(device)
    entropy = EntropyLossEncap()

    def objective(net, ids):
        logits, attention = net(ids)
        return ce_tung_mau(logits, ids) + MEMAE_CFG["entropy_weight"] * entropy(attention)

    history, selected_epoch = fit_by_validation_benign(
        model, objective, train_loader, val_loader, device,
        MEMAE_CFG["lr"], 0.0, stage="MemAE")
    score_fn = lambda net, ids: ce_tung_mau(net(ids)[0], ids)
    s_val, y_val = scores_for_loader(model, val_loader, score_fn, device)
    s_test, y_test = scores_for_loader(model, test_loader, score_fn, device)
    return {"model": model, "s_val": s_val, "y_val": y_val, "s_test": s_test,
            "y_test": y_test, "history": history, "selected_epoch": selected_epoch,
            "n_params": sum(p.numel() for p in model.parameters()),
            "extra_state": {"mem_dim": MEMAE_CFG["mem_dim"],
                            "shrink_thres": MEMAE_CFG["shrink_thres"]}}



def main():
    parser = argparse.ArgumentParser(description="Standalone Linux02-pipeline experiment for MemAE")
    parser.add_argument("--data", default=str(ROOT / "datasets" / "SR-BH 2020.zip"),
                        help="Path to SR-BH 2020 ZIP, CSV, or a folder containing it")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEED_POOL),
                        help="Split/initialization seeds; default matches Linux02's five seeds")
    parser.add_argument("--out-dir", default="",
                        help="Output folder; default creates a timestamped folder under experiments")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--max-fpr", type=float, default=0.10)
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Allow CPU execution when CUDA is unavailable")
    args = parser.parse_args()
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if not 0 < args.max_fpr < 1:
        parser.error("--max-fpr must be between 0 and 1")
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is unavailable; use --allow-cpu to explicitly allow CPU execution")
    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    raw_frame, source_path = read_source_csv(args.data)
    frame = prep_web(raw_frame)
    if args.out_dir:
        output_dir = Path(args.out_dir).expanduser()
        if not output_dir.is_absolute():
            output_dir = ROOT / output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = ROOT / "experiments" / f"results_memae_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model": "MemAE", "dataset": source_path,
        "preprocessing": "Linux02: NFKC/lowercase/whitespace normalization; remove null, duplicate, conflicting requests; group by first 216 chars; train-only benign vocabulary",
        "split_ratios": RATIOS, "max_len": MAX_LEN, "seeds": args.seeds,
        "batch_size": args.batch_size, "max_epochs": 30, "patience": 10,
        "checkpoint": "minimum model-specific validation loss on benign samples",
        "threshold": "validation F1 maximized subject to FPR <= max_fpr",
        "max_fpr": args.max_fpr, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__, "source_files_required": [],
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(json.dumps(config, indent=2, ensure_ascii=False), flush=True)

    rows = []
    for split_no, seed in enumerate(args.seeds, start=1):
        set_seed(seed)
        train_loader, val_loader, test_loader, vocab_size, split_ids, counts = make_loaders(
            frame, seed, args.batch_size)
        print(f"\n=== MemAE split {split_no}, seed={seed}, device={device} ===", flush=True)
        started = time.perf_counter()
        result = run_model(train_loader, val_loader, test_loader, vocab_size, device)
        train_seconds = time.perf_counter() - started
        s_val, y_val = result["s_val"], result["y_val"]
        s_test, y_test = result["s_test"], result["y_test"]
        threshold = choose_threshold(y_val, s_val, args.max_fpr)
        split_rows = [compute_metrics(y_val, s_val, threshold, "Validation"),
                      compute_metrics(y_test, s_test, threshold, "Test")]
        for row in split_rows:
            row.update({"Split": split_no, "Split Seed": int(seed), "Seed": int(seed),
                        "Model": "MemAE", "Selected Epoch": result["selected_epoch"],
                        "Selected Epoch AE": result.get("selected_epoch_ae", np.nan),
                        "Train Seconds": train_seconds, "Batch Size": args.batch_size,
                        "Params": result["n_params"]})
        rows.extend(split_rows)
        result["history"].to_csv(output_dir / f"history_split{split_no}_seed{seed}.csv", index=False)
        np.savez_compressed(
            output_dir / f"raw_scores_split{split_no}_seed{seed}.npz",
            s_val=s_val, y_val=y_val, s_test=s_test, y_test=y_test,
            val_ids=split_ids[1], test_ids=split_ids[2], seed=seed)
        torch.save({"state_dict": result["model"].state_dict(),
                    "extra_state": result.get("extra_state", {}),
                    "model": "MemAE", "seed": int(seed),
                    "selected_epoch": result["selected_epoch"],
                    "selected_epoch_ae": result.get("selected_epoch_ae"),
                    "threshold": threshold, "config": config},
                   output_dir / f"checkpoint_split{split_no}_seed{seed}.pth")
        write_results(output_dir, rows)
        print(pd.DataFrame(split_rows).to_string(index=False), flush=True)
        print(f"Saved results under: {output_dir}", flush=True)
        del result, train_loader, val_loader, test_loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    (output_dir / "run_complete.json").write_text(json.dumps({"completed": True, "seeds": args.seeds}, indent=2))
    print(f"\nCompleted. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
