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

# Derived from Bosch Research's NeuTraL-AD reference implementation.
# Copyright (c) 2022 Robert Bosch GmbH; AGPL-3.0.
# https://github.com/boschresearch/NeuTraL-AD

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


class SeqNets():

    def _make_nets(self,x_dim,config):
        enc_nlayers = config['enc_nlayers']
        enc_hdim = config['enc_hdim']
        z_dim = config['latent_dim']
        x_len = config['x_length']
        trans_nlayers = config['trans_nlayers']
        num_trans = config['num_trans']
        batch_norm = config['batch_norm']

        enc = nn.ModuleList(
            [SeqEncoder(x_dim,x_len, enc_hdim, z_dim, config['enc_bias'],enc_nlayers,batch_norm) for _ in range(num_trans+1)])
        trans = nn.ModuleList(
            [SeqTransformNet(x_dim, x_dim, trans_nlayers) for _ in range(num_trans)])

        return enc,trans

class res_trans1d_block(torch.nn.Module):

    def __init__(self, channel,bias=False):
        super(res_trans1d_block, self).__init__()

        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv1d(channel, channel, 3, 1, 1, bias=bias)
        self.in1 = nn.InstanceNorm1d(channel, affine=bias)
        self.conv2 = nn.Conv1d(channel, channel, 3, 1, 1, bias=bias)
        self.in2 = nn.InstanceNorm1d(channel, affine=bias)

    def forward(self, x):
        residual = x
        out = self.relu(self.in1(self.conv1(x)))
        #        out = self.pool(out)
        out = self.in2(self.conv2(out))
        out = out + residual
        out = self.relu(out)
        return out

class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation=1,bias = False):
        super(ConvLayer, self).__init__()
        #        padding = kernel_size // 2
        padding = dilation * (kernel_size // 2)
        self.reflection_pad = nn.ReflectionPad1d(padding)
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride, bias=bias)  # , padding)

    def forward(self, x):
        out = self.reflection_pad(x)
        out = self.conv1d(out)
        return out

class SeqTransformNet(nn.Module):
    def __init__(self, x_dim,hdim,num_layers):
        super(SeqTransformNet, self).__init__()
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.conv1 = ConvLayer(x_dim, hdim, 3, 1,bias=False)
        #        self.conv1 = nn.Conv1d(args.x_dim,2*args.x_dim,3,1,0,dilation=2**i)
        self.in1 = nn.InstanceNorm1d(hdim, affine=False)
        res_blocks = []
        for _ in range(num_layers-2):
            res_blocks.append(res_trans1d_block(hdim,False))
        self.res = nn.Sequential(*res_blocks)
        #        self.conv2 = nn.ConvTranspose1d(args.x_dim,2*args.x_dim,3,1,0,dilation=2**i)
        self.conv2 = ConvLayer(hdim, x_dim, 3, 1,bias=False)

    def forward(self, x):
        out = self.relu(self.in1(self.conv1(x)))
        for block in self.res:
            out = block(out)
        out = self.conv2(out)

        return out

class res_block(nn.Module):

    def __init__(self, in_dim, out_dim, conv_param=None, downsample=None, batchnorm=False,bias=False):
        super(res_block, self).__init__()

        self.conv1 = nn.Conv1d(in_dim, in_dim, 1, 1, 0,bias=bias)
        if conv_param is not None:
            self.conv2 = nn.Conv1d(in_dim, in_dim, conv_param[0], conv_param[1], conv_param[2],bias=bias)
        else:
            self.conv2 = nn.Conv1d(in_dim, in_dim, 3, 1, 1,bias=bias)

        self.conv3 = nn.Conv1d(in_dim, out_dim, 1, 1, 0,bias=bias)
        if batchnorm:
            self.bn1 = nn.BatchNorm1d(in_dim)
            self.bn2 = nn.BatchNorm1d(in_dim)
            self.bn3 = nn.BatchNorm1d(out_dim)
            if downsample:
                self.bn4 = nn.BatchNorm1d(out_dim)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.batchnorm = batchnorm

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        if self.batchnorm:
            out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        if self.batchnorm:
            out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        if self.batchnorm:
            out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)
            if self.batchnorm:
                residual = self.bn4(residual)

        out += residual
        out = self.relu(out)

        return out

class SeqEncoder(nn.Module):
    def __init__(self, x_dim,x_len,h_dim,z_dim,bias,num_layers,batch_norm):

        super(SeqEncoder, self).__init__()

        self.bias = bias
        self.batchnorm = batch_norm
        enc = [self._make_layer(x_dim,h_dim,(3,1,1))]
        in_dim = h_dim
        window_size = x_len
        for i in range(num_layers - 2):
            out_dim = h_dim*2**i
            enc.append(self._make_layer(in_dim,out_dim,(3,2,1)))
            in_dim =out_dim
            window_size = np.floor((window_size+2-3)/2)+1


        self.enc = nn.Sequential(*enc)
        self.final_layer = nn.Conv1d(in_dim,z_dim,int(window_size),1,0)


    def _make_layer(self, in_dim, out_dim, conv_param=None):
        downsample = None
        if conv_param is not None:
            downsample = nn.Conv1d(in_dim, out_dim, conv_param[0], conv_param[1], conv_param[2],bias=self.bias)
        elif in_dim != out_dim:
            downsample = nn.Conv1d(in_dim, out_dim, 1, 1, 0,bias=self.bias)

        layer = res_block(in_dim, out_dim, conv_param, downsample=downsample, batchnorm=self.batchnorm,bias = self.bias)

        return layer

    def forward(self, x):

        z = self.enc(x)
        z = self.final_layer(z)

        return z.squeeze(-1)

class SeqNeutralAD(nn.Module):
    def __init__(self, model, x_dim,config):
        super(SeqNeutralAD, self).__init__()

        self.enc,self.trans = model._make_nets(x_dim,config)
        self.num_trans = config['num_trans']
        self.trans_type = config['trans_type']
        self.device = config['device']
        self.z_dim = config['latent_dim']

    def forward(self,x):
        x = x.type(torch.FloatTensor).to(self.device)

        x_T = torch.empty(x.shape[0],self.num_trans,x.shape[1],x.shape[2]).to(x)
        for i in range(self.num_trans):
            mask = self.trans[i](x)

            if self.trans_type == 'forward':
                x_T[:, i] = mask
            elif self.trans_type == 'mul':
                mask = torch.sigmoid(mask)
                x_T[:, i] = mask * x
            elif self.trans_type == 'residual':
                x_T[:, i] = mask + x
        x_cat = torch.cat([x.unsqueeze(1),x_T],1)
        zs = self.enc[0](x_cat.reshape(-1,x.shape[1],x.shape[2]))
        zs = zs.reshape(x.shape[0],self.num_trans+1,self.z_dim)

        return zs

class DCL(nn.Module):
    def __init__(self,temperature=0.1):
        super(DCL, self).__init__()
        self.temp = temperature
    def forward(self,z,eval=False):
        z = F.normalize(z, p=2, dim=-1)
        z_ori = z[:, 0]  # n,z
        z_trans = z[:, 1:]  # n,k-1, z
        batch_size, num_trans, z_dim = z.shape

        sim_matrix = torch.exp(torch.matmul(z, z.permute(0, 2, 1) / self.temp))  # n,k,k
        mask = (torch.ones_like(sim_matrix).to(z) - torch.eye(num_trans).unsqueeze(0).to(z)).bool()
        sim_matrix = sim_matrix.masked_select(mask).view(batch_size, num_trans, -1)
        trans_matrix = sim_matrix[:, 1:].sum(-1)  # n,k-1

        pos_sim = torch.exp(torch.sum(z_trans * z_ori.unsqueeze(1), -1) / self.temp) # n,k-1
        K = num_trans - 1
        scale = 1 / np.abs(K*np.log(1.0 / K))

        loss_tensor = (torch.log(trans_matrix) - torch.log(pos_sim)) * scale

        if eval:
            score = loss_tensor.sum(1)
            return score
        else:
            loss = loss_tensor.sum(1)
            return loss

class CharNeuTraLAD(nn.Module):
    """Bọc SeqNeutralAD: id ký tự (B, L) -> one-hot (B, V, L) -> các view biến đổi -> biểu diễn (B, K+1, z)."""

    def __init__(self, vocab_size, max_len, cfg, device):
        super().__init__()
        self.vocab_size = vocab_size
        config = {**cfg, "x_length": max_len, "device": device}
        self.net = SeqNeutralAD(SeqNets(), vocab_size, config)

    def forward(self, ids):
        x = F.one_hot(ids.long(), self.vocab_size).permute(0, 2, 1).float()
        return self.net(x)

    def so_tham_so_dung(self):
        """SeqNets tạo num_trans + 1 encoder nhưng SeqNeutralAD chỉ dùng enc[0]; chỉ đếm phần thực sự dùng."""
        return sum(p.numel() for p in self.net.enc[0].parameters()) + sum(p.numel() for p in self.net.trans.parameters())

NEUTRAL_CFG = {"num_trans": 11, "trans_type": "residual", "trans_nlayers": 5, "enc_hdim": 32, "enc_nlayers": 8,
               "latent_dim": 128, "enc_bias": False, "batch_norm": False, "loss_temp": 0.2,
               "learning_rate": 1e-3, "l2": 1e-5, "max_epochs": 30, "patience": 10}


def run_model(train_loader, val_loader, test_loader, vocab_size, device):
    cfg = {**NEUTRAL_CFG}
    model = CharNeuTraLAD(vocab_size, MAX_LEN, cfg, str(device)).to(device)
    dcl = DCL(cfg["loss_temp"])
    objective = lambda net, ids: dcl(net(ids), eval=True)
    history, selected_epoch = fit_by_validation_benign(
        model, objective, train_loader, val_loader, device,
        cfg["learning_rate"], cfg["l2"], stage="NeuTraL AD")
    s_val, y_val = scores_for_loader(model, val_loader, objective, device)
    s_test, y_test = scores_for_loader(model, test_loader, objective, device)
    return {"model": model, "s_val": s_val, "y_val": y_val,
            "s_test": s_test, "y_test": y_test, "history": history,
            "selected_epoch": selected_epoch,
            "n_params": model.so_tham_so_dung(),
            "extra_state": {"config": cfg}}



def main():
    parser = argparse.ArgumentParser(description="Standalone Linux02-pipeline experiment for NeuTraL AD")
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
        output_dir = ROOT / "experiments" / f"results_neutralad_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model": "NeuTraL AD", "dataset": source_path,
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
        print(f"\n=== NeuTraL AD split {split_no}, seed={seed}, device={device} ===", flush=True)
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
                        "Model": "NeuTraL AD", "Selected Epoch": result["selected_epoch"],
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
                    "model": "NeuTraL AD", "seed": int(seed),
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
