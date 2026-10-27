import argparse
import os
import random
import re
import string
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split



def prep_web(path):
    req_cols = ["request_http_method", "request_http_request", "request_http_protocol"]
    label_cols = [
        "000 - Normal", "272 - Protocol Manipulation", "242 - Code Injection",
        "88 - OS Command Injection", "126 - Path Traversal", "66 - SQL Injection",
        "16 - Dictionary-based Password Attack", "310 - Scanning for Vulnerable Software",
        "153 - Input Data Manipulation", "248 - Command Injection",
        "274 - HTTP Verb Tampering", "194 - Fake the Source of Data",
        "34 - HTTP Response Splitting", "33 - HTTP Request Smuggling"
    ]
    df = pd.read_csv(path, usecols=req_cols + label_cols, dtype=str)
    n_raw = len(df)
    df.insert(0, "source_record_id", df.index + 1)
    nulls = df[req_cols].isna().any(axis=1)

    def clean_text(col):
        return (col.str.normalize("NFKC").str.replace(r"[\x00-\x1f\x7f]+", " ", regex=True)
                .str.replace(r"\s+", " ", regex=True).str.strip().str.lower())
    df[req_cols] = df[req_cols].fillna("").apply(clean_text)
    df[label_cols] = df[label_cols].apply(pd.to_numeric, errors="coerce")
    df = df.loc[~nulls].copy()
    df["normalized_request"] = df[req_cols[0]] + " " + df[req_cols[1]] + " " + df[req_cols[2]]

    n_before = len(df)
    df = df.drop_duplicates(["normalized_request", *label_cols])
    n_dup = n_before - len(df)
    conflicts = df["normalized_request"].duplicated(keep=False)
    n_conflict = int(conflicts.sum())
    keep_cols = ["source_record_id", "normalized_request", *label_cols]
    df = df.loc[~conflicts, keep_cols].reset_index(drop=True)
    df[label_cols] = df[label_cols].astype("int8")

    print(f"Request: {n_raw:,} → {len(df):,} | NULL: {nulls.sum()} | Trùng: {n_dup:,} | Xung đột: {n_conflict:,}")
    return df


def load_web(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith("data_capec_multilabel.csv"))
            with archive.open(name) as file:
                return prep_web(file)
    return prep_web(path)


def split_web(web, seed, length=216, ratios=(0.70, 0.15, 0.15)):
    text = web["normalized_request"].astype(str)
    y = web["000 - Normal"].eq(0).to_numpy(dtype=np.int8)
    prefix = text.str[:length]
    _, groups = np.unique(prefix.to_numpy(), return_inverse=True)
    low = np.ones(groups.max() + 1, dtype=np.int8)
    high = np.zeros(groups.max() + 1, dtype=np.int8)
    np.minimum.at(low, groups, y)
    np.maximum.at(high, groups, y)
    valid = np.flatnonzero(low == high)
    train, remain = train_test_split(
        valid, train_size=ratios[0], stratify=high[valid], random_state=seed
    )
    val_test = remain
    if not np.isclose(sum(ratios), 1.0):
        val_test, _ = train_test_split(
            remain, train_size=sum(ratios[1:]) / (1 - ratios[0]),
            stratify=high[remain], random_state=seed,
        )
    val, test = train_test_split(
        val_test, test_size=ratios[2] / sum(ratios[1:]),
        stratify=high[val_test], random_state=seed,
    )
    owners = np.full(len(low), -1, dtype=np.int8)
    for i, rows in enumerate((train, val, test)):
        owners[rows] = i
    ids = [np.flatnonzero(owners[groups] == i) for i in range(3)]
    ids[0] = ids[0][y[ids[0]] == 0]

    chars = sorted(set("".join(text.iloc[ids[0]])))
    char_pattern = "".join(re.escape(char) for char in chars)
    encoded = prefix.str.replace(f"[^{char_pattern}]", "\x01", regex=True)
    _, groups = np.unique(encoded.to_numpy(), return_inverse=True)
    low = np.ones(groups.max() + 1, dtype=np.int8)
    high = np.zeros(groups.max() + 1, dtype=np.int8)
    np.minimum.at(low, groups, y)
    np.maximum.at(high, groups, y)
    train_groups = np.unique(groups[ids[0]])
    shared = np.intersect1d(groups[ids[1]], groups[ids[2]])
    for i in (1, 2):
        rows = ids[i]
        keep = ~np.isin(groups[rows], train_groups) & ~np.isin(groups[rows], shared)
        keep &= low[groups[rows]] == high[groups[rows]]
        ids[i] = rows[keep]
    vocab = {"<PAD>": 0, "<UNK>": 1,
             **{char: i for i, char in enumerate(chars, 2)}}
    return ids, vocab, y


def make_ids(texts, vocab, max_len):
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, text in enumerate(texts):
        seq = [vocab.get(ch, 1) for ch in str(text)[:max_len]]
        arr[i, :len(seq)] = seq
    return arr


class LatentFeatureGate(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.gate = nn.Linear(channels, channels)

    def forward(self, z):
        g = torch.sigmoid(self.gate(z.mean(dim=2)))
        return z * g.unsqueeze(2), g


class MS1DCNNAE(nn.Module):
    def __init__(self, vocab_size, embedding_dim=32, branch_channels=(256, 256, 256),
                 channels=(768, 69), kernels=(3, 9, 17), pad_index=0, use_gate=True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_index)
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(embedding_dim, width, kernel, 2, kernel // 2), nn.ReLU())
            for kernel, width in zip(kernels, branch_channels)
        ])
        self.encoder = nn.Sequential(nn.Conv1d(sum(branch_channels), channels[1], 4, 2, 1), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(channels[1], channels[0], 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(channels[0], vocab_size, 4, 2, 1),
        )
        self.gate_module = LatentFeatureGate(channels[1]) if use_gate else None

    def encode_parts(self, input_ids):
        embedded = self.embedding(input_ids).transpose(1, 2)
        pre_gate = self.encoder(torch.cat([branch(embedded) for branch in self.branches], dim=1))
        if self.gate_module is not None:
            latent, gate = self.gate_module(pre_gate)
        else:
            latent = pre_gate
            gate = torch.ones(pre_gate.shape[:2], device=pre_gate.device)
        return pre_gate, latent, gate

    def encode(self, input_ids):
        _, latent, gate = self.encode_parts(input_ids)
        return latent, gate

    def forward(self, input_ids, return_latent=False):
        _, latent, gate = self.encode_parts(input_ids)
        recon = self.decoder(latent)
        return (recon, latent, gate) if return_latent else recon


class Coupling(nn.Module):
    def __init__(self, dim: int, hidden: int, parity: int):
        super().__init__()
        mask = ((torch.arange(dim) + parity) % 2).float()
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        mask = self.mask
        st = self.net(x * mask)
        shift, raw_scale = st.chunk(2, dim=-1)
        scale = 2.0 * torch.tanh(raw_scale / 2.0) * (1.0 - mask)
        shift = shift * (1.0 - mask)
        y = x * mask + (1.0 - mask) * (x * torch.exp(scale) + shift)
        return y, scale.sum(-1)


class RealNVP(nn.Module):
    def __init__(self, dim: int, hidden: int, layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Coupling(dim, hidden, i % 2) for i in range(layers)])
        self.register_buffer("log2pi", torch.tensor(float(np.log(2.0 * np.pi))))

    def log_prob(self, x):
        z = x
        logdet = torch.zeros(len(x), device=x.device)
        for layer in self.layers:
            z, ld = layer(z)
            logdet = logdet + ld
        log_base = -.5 * (z.square() + self.log2pi).sum(-1)
        return log_base + logdet


def query_items(request):
    parts = str(request).lower().split()
    target = parts[1] if len(parts) > 1 else ""
    _, sep, query = target.partition("?")
    if not sep:
        return []
    items = []
    for pair in query.split("&"):
        key, sep, value = pair.partition("=")
        items.append((key, value if sep else ""))
    return items


def trigrams(value):
    return [value[i:i + 3] for i in range(max(len(value) - 2, 0))]


def path_segments(request):
    parts = str(request).lower().split()
    target = parts[1] if len(parts) > 1 else ""
    return [segment for segment in target.partition("?")[0].split("/") if segment]


def canonical(segment):
    def strip(match):
        char = chr(int(match.group()[1:], 16))
        return "" if char in set(string.punctuation) - set("/.-_~") else match.group()
    return re.sub(r"%[0-9a-f]{2}", strip, segment)


def edge_mutated(segment):
    punct = set(string.punctuation) - set("/.-_~")
    prefix = re.match(r"%[0-9a-f]{2}", segment)
    suffix = re.search(r"%[0-9a-f]{2}$", segment)
    return any(match and chr(int(match.group()[1:], 16)) in punct for match in (prefix, suffix))


def fit_structure(requests):
    per_key, key_counts, values = defaultdict(list), Counter(), []
    suffixes, query_vocab, roots = set(), set(), set()
    raw, clean = Counter(), Counter()
    root_re = re.compile(r"[a-z0-9_-]{1,8}")
    for request in requests:
        for key, value in query_items(request):
            key_counts[key] += 1
            per_key[key].append(value)
            values.append(value)
            query_vocab.update(s for s in re.split(r"[/\\]+", unquote(value).lower()) if s)
        segments = path_segments(request)
        if len(segments) == 1 and root_re.fullmatch(segments[0]):
            roots.add(segments[0])
        parent = ""
        for segment in segments:
            if "." in segment:
                suffix = segment.rsplit(".", 1)[-1]
                if suffix and re.fullmatch(r"[a-z0-9_-]{1,16}", suffix):
                    suffixes.add(suffix)
            parent = "/".join([parent, canonical(segment)]).strip("/")
            raw[(parent.rpartition("/")[0], segment)] += 1
            clean[(parent.rpartition("/")[0], canonical(segment))] += 1
    return {"key_counts": key_counts,
            "key_vocab": {k: {g for v in items for g in trigrams(v)} for k, items in per_key.items()},
            "global_vocab": {g for v in values for g in trigrams(v)},
            "global_bigram": {v[j:j + 2] for v in values for j in range(len(v) - 1)},
            "suffixes": suffixes, "route_raw": raw, "route_clean": clean,
            "query_vocab": query_vocab, "roots": roots}


def structural_scores(stats, requests):
    keys = ("conditional_query_max_oov3", "path_suffix_unseen_count",
            "encoded_punctuation_boundary_count", "route_restore_log_ratio_sum",
            "decoded_path_parent_count", "query_encoded_punctuation_count",
            "query_segment_oov", "root_short_unseen")
    result = {key: [] for key in keys}
    path_punct = set(string.punctuation) - set("/.-_~")
    query_punct = set("'\"=;<>()[{}]`|&!:$\\")
    root_re = re.compile(r"[a-z0-9_-]{1,8}")
    for request in requests:
        rates, unseen = [], 0
        for key, value in query_items(request):
            vocab = (stats["key_vocab"].get(key, stats["global_vocab"])
                     if stats["key_counts"].get(key, 0) >= 50 else stats["global_vocab"])
            grams = trigrams(value)
            if grams:
                rates.append(sum(g not in vocab for g in grams) / len(grams))
            elif value:
                bigrams = [value[j:j + 2] for j in range(len(value) - 1)]
                if bigrams:
                    rates.append(sum(g not in stats["global_bigram"] for g in bigrams) / len(bigrams))
            unseen += sum(s not in stats["query_vocab"] for s in re.split(r"[/\\]+", unquote(value).lower()) if s)
        segments = path_segments(request)
        suffix_count = boundary_count = 0
        route, parent = [], ""
        for segment in segments:
            if "." in segment:
                suffix = segment.rsplit(".", 1)[-1]
                if suffix and re.fullmatch(r"[a-z0-9_-]{1,16}", suffix):
                    suffix_count += int(suffix not in stats["suffixes"])
            for match in (re.match(r"%[0-9a-f]{2}", segment), re.search(r"%[0-9a-f]{2}$", segment)):
                if match and chr(int(match.group()[1:], 16)) in path_punct:
                    boundary_count += 1
            if edge_mutated(segment):
                normalized = canonical(segment)
                clean = stats["route_clean"][(parent, normalized)]
                raw = stats["route_raw"][(parent, segment)]
                route.append(max(0.0, np.log((clean + 1) / (raw + 1))))
            parent = "/".join([parent, canonical(segment)]).strip("/")
        parts = str(request).lower().split()
        target = parts[1] if len(parts) > 1 else ""
        path, _, query = target.partition("?")
        parent_count = sum(s == ".." for s in unquote(path).replace("\\", "/").split("/"))
        punct_count = sum(chr(int(m.group()[1:], 16)) in query_punct
                          for m in re.finditer(r"%[0-9a-f]{2}", query, re.I))
        root_unseen = float(len(segments) == 1 and bool(root_re.fullmatch(segments[0]))
                            and segments[0] not in stats["roots"])
        values = (max(rates, default=0.0), suffix_count, boundary_count, sum(route),
                  parent_count, punct_count, unseen, root_unseen)
        for key, value in zip(keys, values):
            result[key].append(value)
    return {key: np.asarray(value, dtype=np.float64) for key, value in result.items()}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mask_chars(ids, p=0.05):
    return ids.masked_fill((torch.rand(ids.shape, device=ids.device) < p) & ids.ne(0), 1)


def ce_loss(logits, ids):
    n, vocab, _ = logits.shape
    loss = F.cross_entropy(logits.transpose(1, 2).reshape(-1, vocab), ids.reshape(-1),
                           ignore_index=0, reduction="none").view(n, -1)
    return (loss.sum(1) / ids.ne(0).sum(1).clamp_min(1)).mean()


def train_c3(x_train, x_val, vocab_size, seed, device, epochs=30, patience=10):
    seed_all(seed)
    model = MS1DCNNAE(vocab_size, 32, (256, 256, 256), (768, 69), (3, 9, 17), use_gate=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    gen = torch.Generator().manual_seed(seed)
    train = DataLoader(TensorDataset(torch.from_numpy(x_train)), batch_size=256, shuffle=True,
                       generator=gen, pin_memory=device.type == "cuda", num_workers=0)
    val = DataLoader(TensorDataset(torch.from_numpy(x_val)), batch_size=256, shuffle=False,
                     pin_memory=device.type == "cuda", num_workers=0)
    best, best_state, best_epoch, wait = float("inf"), None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        train_sum = count = 0
        for (ids,) in train:
            ids = ids.to(device, non_blocking=True)
            noisy, aug = mask_chars(ids), mask_chars(ids)
            optimizer.zero_grad(set_to_none=True)
            recon, z, _ = model(noisy, return_latent=True)
            z_aug, _ = model.encode(aug)
            loss = ce_loss(recon, ids) + 0.1 * F.mse_loss(z, z_aug)
            loss.backward()
            optimizer.step()
            train_sum += float(loss.detach()) * len(ids)
            count += len(ids)
        model.eval()
        val_sum = n_val = 0
        devices = [torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed + 101)
            with torch.inference_mode():
                for (ids,) in val:
                    ids = ids.to(device, non_blocking=True)
                    recon, z, _ = model(ids, return_latent=True)
                    z_aug, _ = model.encode(mask_chars(ids))
                    loss = ce_loss(recon, ids) + 0.1 * F.mse_loss(z, z_aug)
                    val_sum += float(loss) * len(ids)
                    n_val += len(ids)
        value = val_sum / n_val
        if np.isfinite(value) and value < best:
            best, best_epoch, wait = value, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        print(f"C3 | seed {seed} | epoch {epoch}/{epochs} | train {train_sum / count:.5f} | "
              f"val {value:.5f} | patience {wait}/{patience}", flush=True)
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch


@torch.inference_mode()
def score_c3(model, ids, device):
    model.eval()
    x = torch.as_tensor(ids, dtype=torch.long, device=device)
    logits = model(x) / 2.0
    loss = F.cross_entropy(logits.transpose(1, 2).reshape(-1, logits.shape[1]),
                           x.reshape(-1), reduction="none").reshape_as(x)
    length = x.ne(0).sum(1).clamp_min(1)
    loss = loss.masked_fill(x.eq(0), 0.0)
    k = (length.float() * 0.1).ceil().long().clamp_min(1)
    sorted_loss = loss.sort(1, descending=True).values
    score = sorted_loss.pow(1.25).cumsum(1).gather(1, (k - 1)[:, None]).squeeze(1) / k
    score = score.pow(1 / 1.25) * (length.float() / x.shape[1]).pow(0.5)
    return score.double().cpu().numpy()


@torch.inference_mode()
def score_flow(model, x, device, batch=2048):
    model.eval()
    result = []
    for i in range(0, len(x), batch):
        data = torch.as_tensor(x[i:i + batch], dtype=torch.float32, device=device)
        result.append((-model.log_prob(data)).double().cpu().numpy())
    return np.concatenate(result)


def train_flow(x_train, x_val, seed, device, epochs=400, patience=8):
    order = np.random.default_rng(seed).permutation(len(x_train))
    fit = x_train[order[:int(0.9 * len(order))]]
    data = DataLoader(TensorDataset(torch.from_numpy(fit)), batch_size=1024, shuffle=True,
                      generator=torch.Generator().manual_seed(seed), num_workers=0,
                      pin_memory=device.type == "cuda")
    model = RealNVP(300, 256, 8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    best, best_state, best_epoch, wait = float("inf"), None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for (batch,) in data:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = -model.log_prob(batch).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        val = float(score_flow(model, x_val, device).mean())
        if val < best - 1e-4:
            best, best_epoch, wait = val, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        print(f"RealNVP | seed {seed} | epoch {epoch}/{epochs} | train {np.mean(losses):.4f} | "
              f"val {val:.4f} | patience {wait}/{patience}", flush=True)
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch


def tokens(requests, vocab, length=216):
    ids = make_ids(requests, vocab, length)
    chars = np.asarray([chr(256 + i) for i in range(len(vocab))])
    return ids, ["".join(chars[row[row != 0]]) for row in ids]


def fit_ngram(train, val, vocab):
    _, tr_tokens = tokens(train, vocab)
    _, val_tokens = tokens(val, vocab)
    vectorizer = CountVectorizer(analyzer="char", ngram_range=(2, 3), max_features=1024,
                                 lowercase=False, dtype=np.float32).fit(tr_tokens)
    def matrix(requests, encoded):
        denom = np.maximum(np.asarray([min(len(s), 216) - 1 for s in requests], np.float32), 1)
        return vectorizer.transform(encoded).toarray().astype(np.float32) / denom[:, None]
    x_train = matrix(train, tr_tokens)
    x_val = matrix(val, val_tokens)
    active = x_train.std(0) > 0
    x_train, x_val = x_train[:, active], x_val[:, active]
    nonconstant = np.asarray([np.unique(x_train[:, j], return_counts=True)[1].max() / len(x_train) < 0.9999
                              for j in range(x_train.shape[1])])
    x_train, x_val = x_train[:, nonconstant], x_val[:, nonconstant]
    pca = PCA(svd_solver="full").fit(x_train)
    valid_pc = pca.explained_variance_ > 1e-12
    x_train = pca.transform(x_train)[:, valid_pc][:, :300].astype(np.float32)
    x_val = pca.transform(x_val)[:, valid_pc][:, :300].astype(np.float32)
    mean = x_train.mean(0, keepdims=True)
    std = x_train.std(0, keepdims=True).clip(1e-6)
    x_train = ((x_train - mean) / std).astype(np.float32)
    x_val = ((x_val - mean) / std).astype(np.float32)
    return {"vectorizer": vectorizer, "active": active, "nonconstant": nonconstant,
            "pca": pca, "valid_pc": valid_pc, "mean": mean, "std": std}, x_train, x_val


def transform_ngram(requests, encoded, fitted):
    denom = np.maximum(np.asarray([min(len(s), 216) - 1 for s in requests], np.float32), 1)
    x = fitted["vectorizer"].transform(encoded).toarray().astype(np.float32) / denom[:, None]
    x = x[:, fitted["active"]][:, fitted["nonconstant"]]
    x = fitted["pca"].transform(x)[:, fitted["valid_pc"]][:, :300].astype(np.float32)
    return ((x - fitted["mean"]) / fitted["std"]).astype(np.float32)


def tail(values, reference):
    count = len(reference) - np.searchsorted(reference, values, side="left") + 1
    return -np.log(np.clip(count / (len(reference) + 1.0), 1.0 / (len(reference) + 1.0), 1.0))


def make_refs(train, val, benign, c3_val, flow_val):
    structure = fit_structure(train)
    val_struct = structural_scores(structure, val)
    refs = {key: np.sort(value[benign]) for key, value in val_struct.items()}
    refs["c3"] = np.sort(c3_val[benign])
    refs["flow"] = np.sort(flow_val[benign])
    return structure, refs, val_struct


def combine(c3, flow, structure, refs):
    weights = {"conditional_query_max_oov3": 0.75, "path_suffix_unseen_count": 0.75,
               "encoded_punctuation_boundary_count": 0.75, "route_restore_log_ratio_sum": 0.50,
               "decoded_path_parent_count": 0.25, "query_encoded_punctuation_count": 0.25,
               "query_segment_oov": 0.25, "root_short_unseen": 0.25}
    scores = tail(c3, refs["c3"]) + tail(flow, refs["flow"])
    for name, weight in weights.items():
        scores = scores + weight * tail(structure[name], refs[name])
    return scores


def infer(requests, vocab, ngram, structure, refs, c3, flow, device):
    ids, encoded = tokens(requests, vocab)
    c3_scores = np.concatenate([score_c3(c3, ids[i:i + 256], device)
                                for i in range(0, len(ids), 256)])
    flow_input = transform_ngram(requests, encoded, ngram)
    flow_scores = score_flow(flow, flow_input, device, batch=2048)
    structural = structural_scores(structure, requests)
    return combine(c3_scores, flow_scores, structural, refs)


def score_c3_batches(model, x, device):
    return np.concatenate([score_c3(model, x[i:i + 256], device) for i in range(0, len(x), 256)])


def choose_t(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    benign = np.sort(scores[y == 0])
    fpr = (len(benign) - np.searchsorted(benign, thresholds, side="left")) / len(benign)
    thresholds = np.append(thresholds, np.nextafter(np.max(scores), np.inf))
    precision = np.append(precision[:-1], 1.0)
    recall = np.append(recall[:-1], 0.0)
    fpr = np.append(fpr, 0.0)
    den = precision + recall
    f1 = np.divide(2 * precision * recall, den, out=np.zeros_like(den), where=den > 0)
    return float(thresholds[np.argmax(np.where(fpr <= 0.10, f1, -np.inf))])


def metrics(y, scores, threshold):
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "F2": fbeta_score(y, pred, beta=2, zero_division=0),
            "AUROC": roc_auc_score(y, scores), "AUPRC": average_precision_score(y, scores),
            "FPR": fp / (fp + tn)}


def show_metrics(label, y, scores, threshold):
    result = metrics(y, scores, threshold)
    print(f"\n{label} | T* = {threshold:.6f}")
    print(pd.DataFrame([result]).to_string(index=False, float_format=lambda x: f"{x:.6f}"), flush=True)
    return result


def timing_single(test, pipeline, device, warmup=5, repeats=20):
    times = []
    for i in range(warmup + repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        pipeline([test[i % len(test)]])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if i >= warmup:
            times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times))


def run_seed(web, seed, device, c3_epochs=30, flow_epochs=400):
    seed_all(seed)
    ids, vocab, labels = split_web(web, seed)
    train_ids, val_ids, test_ids = ids
    val_y, test_y = labels[val_ids], labels[test_ids]
    train = web.iloc[train_ids]["normalized_request"].astype(str).tolist()
    val = web.iloc[val_ids]["normalized_request"].astype(str).tolist()
    test = web.iloc[test_ids]["normalized_request"].astype(str).tolist()
    benign = val_y == 0
    print(f"\n===== split / seed {seed} =====")
    print(f"Train benign: {len(train):,} | Validation: {len(val):,} "
          f"({benign.sum():,} benign, {(~benign).sum():,} attack) | "
          f"Test: {len(test):,} ({(test_y == 0).sum():,} benign, {(test_y == 1).sum():,} attack)", flush=True)

    x_train = make_ids(train, vocab, 216)
    x_val_benign = make_ids([val[i] for i in np.flatnonzero(benign)], vocab, 216)
    c3, c3_epoch = train_c3(x_train, x_val_benign, len(vocab), seed, device, epochs=c3_epochs)
    del x_train, x_val_benign
    print(f"C3 chọn epoch {c3_epoch} theo Validation benign.", flush=True)

    val_ids_encoded = make_ids(val, vocab, 216)
    c3_val = score_c3_batches(c3, val_ids_encoded, device)
    del val_ids_encoded
    print("Đang dựng n-gram và PCA-300 từ Train benign...", flush=True)
    ngram, x_train_pca, x_val_pca = fit_ngram(train, val, vocab)
    flow, flow_epoch = train_flow(x_train_pca, x_val_pca[benign], seed, device, epochs=flow_epochs)
    print(f"RealNVP chọn epoch {flow_epoch} theo Validation benign.", flush=True)
    del x_train_pca
    flow_val = score_flow(flow, x_val_pca, device)
    del x_val_pca
    print("Đang dựng các đặc trưng cấu trúc và tail...", flush=True)
    structure, refs, val_struct = make_refs(train, val, benign, c3_val, flow_val)
    val_scores = combine(c3_val, flow_val, val_struct, refs)
    threshold = choose_t(val_y, val_scores)
    val_result = show_metrics("Validation", val_y, val_scores, threshold)
    run_pipeline = lambda req: infer(req, vocab, ngram, structure, refs, c3, flow, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    test_scores = run_pipeline(test)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else np.nan
    test_result = show_metrics("Test", test_y, test_scores, threshold)
    throughput_ms = 1000 * elapsed / len(test)
    latency_ms = timing_single(test, run_pipeline, device)
    print(f"Latency batch 1 (trung vị): {latency_ms:.4f} ms/request | "
          f"Toàn tập Test: {throughput_ms:.4f} ms/mẫu | "
          f"Peak VRAM suy luận Test: {peak_vram:.2f} MB" if device.type == "cuda" else
          f"Latency batch 1 (trung vị): {latency_ms:.4f} ms/request | Toàn tập Test: {throughput_ms:.4f} ms/mẫu | Peak VRAM: N/A (CPU)", flush=True)
    return {"Seed": seed, "Validation": val_result, "Test": test_result,
            "Latency batch 1 (ms/request)": latency_ms, "Test (ms/mẫu)": throughput_ms,
            "Peak VRAM suy luận (MB)": peak_vram}


def main():
    parser = argparse.ArgumentParser(description="C3 + PCA-300 + RealNVP + tail")
    parser.add_argument("--data", default=str(Path(__file__).resolve().parents[2] / "datasets/data_capec_multilabel.csv"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[694133, 174643, 838347, 609542, 892943])
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--c3-epochs", type=int, default=30)
    parser.add_argument("--flow-epochs", type=int, default=400)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    print(f"Thiết bị: {device} | Seeds: {args.seeds} | C3 {args.c3_epochs} epoch | "
          f"RealNVP {args.flow_epochs} epoch | T*: F1 Validation, FPR ≤ 10%", flush=True)
    web = load_web(args.data)
    results = []
    for seed in args.seeds:
        results.append(run_seed(web, seed, device, args.c3_epochs, args.flow_epochs))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    columns = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR"]
    for split in ("Validation", "Test"):
        frame = pd.DataFrame([{**{"Seed": row["Seed"]}, **row[split]} for row in results])
        print(f"\n===== {split}: từng split =====")
        print(frame.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
        summary = frame[columns].agg(["mean", "std"])
        print(f"\n{split}: mean ± std")
        print(summary.to_string(float_format=lambda x: f"{x:.6f}"))
    resources = pd.DataFrame([{k: row[k] for k in ("Seed", "Latency batch 1 (ms/request)",
                  "Test (ms/mẫu)", "Peak VRAM suy luận (MB)")} for row in results])
    print("\n===== Tài nguyên theo split =====")
    print(resources.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nTài nguyên: mean ± std")
    print(resources.drop(columns="Seed").agg(["mean", "std"]).to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
