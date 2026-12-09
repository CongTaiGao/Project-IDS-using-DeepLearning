import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

if __package__:
    from .losses import char_ce_tokens
    from .models import set_score
else:
    from losses import char_ce_tokens
    from models import set_score


def ce_scores(model, logits, ids):
    errors = char_ce_tokens(
        logits / getattr(model, "score_temperature", 1.0), ids
    ).masked_fill(ids.eq(model.pad_index), 0)
    lengths = ids.ne(model.pad_index).sum(1).clamp_min(1)
    fraction = getattr(model, "score_top_fraction", 1.0) or 1.0
    counts = (lengths * fraction).ceil().long().clamp_min(1)
    power = getattr(model, "score_error_power", 1.0)
    ordered = errors.sort(1, descending=True).values
    scores = (
        ordered.pow(power)
        .cumsum(1)
        .gather(1, (counts - 1)[:, None])
        .squeeze(1)
        / counts
    ).pow(1 / power)
    return scores * (lengths / ids.shape[1]).pow(
        getattr(model, "score_length_power", 0.0)
    )


def pool_latent(latent, ids):
    counts = ((ids.ne(0).sum(1) + 3) // 4).clamp(1, latent.shape[2])
    mask = (
        torch.arange(latent.shape[2], device=latent.device)[None, :]
        < counts[:, None]
    )
    return (latent * mask[:, None, :]).sum(2) / counts[:, None]


@torch.inference_mode()
def fit_mslg_score(model, loader, device, split_seed):
    model.eval()
    ce_parts, latent_parts = [], []
    for ids, _ in loader:
        ids = ids.to(device, non_blocking=True)
        logits, latent, _ = model(ids, return_latent=True)
        ce_parts.append(ce_scores(model, logits, ids).cpu().numpy())
        latent_parts.append(pool_latent(latent, ids).cpu().numpy())
    ce = np.concatenate(ce_parts)
    features = np.concatenate(latent_parts).astype(np.float64)
    mean, scale = features.mean(0), features.std(0).clip(1e-8)
    normalized = (features - mean) / scale
    pca = PCA(
        n_components=model.score_latent_components,
        svd_solver="randomized",
        random_state=split_seed,
    )
    projected = pca.fit_transform(normalized)
    latent = np.square(normalized - pca.inverse_transform(projected)).mean(1)
    ce_q, latent_q = np.percentile(ce, (25, 50, 75)), np.percentile(
        latent, (25, 50, 75)
    )
    model.latent_score_stats = {
        "mean": mean,
        "scale": scale,
        "pca_mean": pca.mean_,
        "pca_components": pca.components_,
        "ce_center": ce_q[1],
        "ce_scale": max(ce_q[2] - ce_q[0], 1e-8),
        "latent_center": latent_q[1],
        "latent_scale": max(latent_q[2] - latent_q[0], 1e-8),
    }


@torch.inference_mode()
def get_scores(model, loader, device):
    model.eval()
    scores, labels = [], []
    uses_ce = getattr(model, "reconstruction_loss", None) is not None
    latent_weight = (
        getattr(model, "score_latent_weight", None) if uses_ce else None
    )
    gate_weight = (
        getattr(model, "score_gate_weight", None) if uses_ce else None
    )

    for ids, batch_y in loader:
        ids = ids.to(device, non_blocking=True)
        target = (
            None
            if uses_ce
            else F.one_hot(ids, model.vocab_size).permute(0, 2, 1).float()
        )
        if latent_weight is None:
            recon, latent = model(ids), None
        else:
            recon, latent, _ = model(ids, return_latent=True)

        if uses_ce:
            batch_scores = ce_scores(model, recon, ids)
        elif getattr(model, "score_top_fraction", None) is None:
            batch_scores = ((recon - target) ** 2).mean((1, 2))
        else:
            errors = ((recon - target) ** 2).mean(1)
            errors = errors.masked_fill(ids.eq(model.pad_index), 0)
            fraction = getattr(model, "score_top_fraction", 1.0) or 1.0
            counts = (
                (ids.ne(model.pad_index).sum(1) * fraction)
                .ceil()
                .long()
                .clamp_min(1)
            )
            sorted_errors = errors.sort(1, descending=True).values
            batch_scores = (
                sorted_errors.cumsum(1)
                .gather(1, (counts - 1)[:, None])
                .squeeze(1)
                / counts
            )

        if latent_weight is not None:
            stats = model.latent_score_stats
            mean = torch.as_tensor(
                stats["mean"], device=device, dtype=latent.dtype
            )
            scale = torch.as_tensor(
                stats["scale"], device=device, dtype=latent.dtype
            )
            normalized = (pool_latent(latent, ids) - mean) / scale
            pca_mean = torch.as_tensor(
                stats["pca_mean"], device=device, dtype=latent.dtype
            )
            components = torch.as_tensor(
                stats["pca_components"], device=device, dtype=latent.dtype
            )
            projected = (normalized - pca_mean) @ components.T
            residual = normalized - (projected @ components + pca_mean)
            latent_score = residual.square().mean(1)
            batch_scores = (batch_scores - stats["ce_center"]) / stats[
                "ce_scale"
            ]
            batch_scores += latent_weight * (
                (latent_score - stats["latent_center"]) / stats["latent_scale"]
            )
        if gate_weight is not None:
            calibration = model.score_calibration
            gate_scores = model.last_gate_values.min(1).values
            batch_scores = (
                batch_scores - calibration["base_center"]
            ) / calibration["base_scale"] + gate_weight * (
                gate_scores - calibration["gate_center"]
            ) / calibration[
                "gate_scale"
            ]

        scores.append(batch_scores.cpu().numpy())
        labels.append(batch_y.numpy())

    return (
        np.concatenate(scores) if scores else np.asarray(scores),
        np.concatenate(labels) if labels else np.asarray(labels),
    )


def save_scores(path, s_val, s_test, val_loader, test_loader):
    val, test = val_loader.dataset, test_loader.dataset
    np.savez_compressed(
        path,
        s_val=s_val,
        s_test=s_test,
        y_val=val.y[val.indices].astype(np.int64),
        y_test=test.y[test.indices].astype(np.int64),
        val_ids=val.indices,
        test_ids=test.indices,
    )


@torch.inference_mode()
def get_latent(model, loader, split_seed, n=2000):
    ids = np.arange(len(loader.dataset))
    labels = loader.dataset.y[loader.dataset.indices]
    if len(ids) > n:
        _, ids = train_test_split(
            ids, test_size=n, stratify=labels, random_state=split_seed
        )
    ids = np.sort(ids)
    batches = DataLoader(
        torch.utils.data.Subset(loader.dataset, ids.tolist()),
        batch_size=64,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(split_seed),
    )
    model.eval()
    parts = []
    for x, _ in batches:
        x = x.to(next(model.parameters()).device)
        z, _ = model.encode(x)
        parts.append(pool_latent(z, x).cpu().numpy())
    return {"ids": ids, "z": np.concatenate(parts)}


def set_ft_score(model, cfg, split):
    set_score(model, cfg)
    model.score_latent_weight = cfg["latent_weight"]
    model.score_latent_components = cfg["latent_components"]
    batches = DataLoader(
        split.train.dataset,
        batch_size=split.train.batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(split.seed),
    )
    fit_mslg_score(model, batches, split.device, split.seed)
