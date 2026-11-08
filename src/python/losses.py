import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def char_ce_tokens(logits, target, smooth=0.0):
    if target.ndim == 3:
        target = target.argmax(1)
    batch, vocab, length = logits.shape
    flat_logits = logits.transpose(1, 2).reshape(-1, vocab)
    flat_target = target.reshape(-1)
    return F.cross_entropy(
        flat_logits,
        flat_target,
        ignore_index=0,
        reduction="none",
        label_smoothing=float(smooth),
    ).view(batch, length)


class CharCE(nn.Module):
    def __init__(self, smooth=0.0):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits, target):
        target = target.argmax(1) if target.ndim == 3 else target
        loss = char_ce_tokens(logits, target, self.smooth)
        return (loss.sum(1) / target.ne(0).sum(1).clamp_min(1)).mean()


def mask_chars(ids, p=0.05, pad=0, unk=1):
    mask = (torch.rand_like(ids, dtype=torch.float32) < p) & ids.ne(pad)
    return ids.masked_fill(mask, unk)


def aug_ids(ids, p=0.05, pad=0, unk=1):
    mask = (torch.rand(ids.shape, device=ids.device) < p) & ids.ne(pad)
    return ids.masked_fill(mask, unk)


def shared_encoder_parameters(model):
    if not hasattr(model, "encoder"):
        raise AttributeError("Model không có encoder.")
    params = [p for p in model.encoder.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Encoder không có tham số cần gradient.")
    return params


def _grad_norm(grads):
    total = torch.zeros((), dtype=torch.float64, device=grads[0].device)
    for grad in grads:
        total += grad.detach().double().square().sum()
    return total.sqrt()


def gradient_norm_ratio(rec, con, params, eps=1e-8):
    params = list(params)
    g_rec = [
        g
        for g in torch.autograd.grad(
            rec, params, retain_graph=True, allow_unused=True
        )
        if g is not None
    ]
    if not g_rec:
        raise ValueError("Loss không phụ thuộc vào Encoder dùng chung.")
    n_rec = _grad_norm(g_rec)
    del g_rec

    g_con = [
        g
        for g in torch.autograd.grad(
            con, params, retain_graph=True, allow_unused=True
        )
        if g is not None
    ]
    if not g_con:
        raise ValueError("Loss không phụ thuộc vào Encoder dùng chung.")
    n_con = _grad_norm(g_con)
    return (n_rec / (n_con + eps)).item(), n_rec.item(), n_con.item()


class AdaptiveLambdaCon:
    def __init__(
        self,
        beta=0.9,
        lambda_init=1.0,
        eps=1e-8,
        lambda_min=1e-4,
        lambda_max=1e3,
        update_every=1,
    ):
        if (
            not 0 <= beta < 1
            or not 0 < lambda_min < lambda_max
            or update_every < 1
        ):
            raise ValueError("Cấu hình AdaptiveLambdaCon không hợp lệ.")
        self.beta, self.eps = beta, eps
        self.lambda_min, self.lambda_max = lambda_min, lambda_max
        self.update_every = update_every
        self.lambda_value = float(np.clip(lambda_init, lambda_min, lambda_max))
        self.step_count = 0

    def update(self, rec, con, params):
        recomputed = self.step_count % self.update_every == 0
        if recomputed:
            hat, g_rec, g_con = gradient_norm_ratio(rec, con, params, self.eps)
            value = self.beta * self.lambda_value + (1 - self.beta) * hat
            self.lambda_value = float(
                np.clip(value, self.lambda_min, self.lambda_max)
            )
        else:
            hat = g_rec = g_con = np.nan
        self.step_count += 1
        row = {
            "step": self.step_count,
            "lambda_con": self.lambda_value,
            "lambda_hat": hat,
            "G_rec": g_rec,
            "G_con": g_con,
            "recomputed": recomputed,
        }
        return row


def adaptive_loss(
    recon,
    target,
    z,
    z_aug,
    gate,
    l_con=0.1,
    l_sparse=1e-3,
    rec_loss=None,
    mode="fixed",
    controller=None,
    shared=None,
):
    if mode not in ("fixed", "adaptive"):
        raise ValueError('mode phải là "fixed" hoặc "adaptive".')
    if mode == "adaptive" and (controller is None or shared is None):
        raise ValueError(
            "Adaptive cần controller và tham số Encoder dùng chung."
        )
    rec_fn = rec_loss if rec_loss is not None else CharCE()
    rec = rec_fn(recon, target)
    con, sparse = F.mse_loss(z, z_aug), gate.abs().mean()
    info = controller.update(rec, con, shared) if mode == "adaptive" else None
    weight = info["lambda_con"] if info else l_con
    out = {
        "L_rec": rec,
        "L_con": con,
        "L_sparse": sparse,
        "L_total": rec + weight * con + l_sparse * sparse,
        "lambda_con": float(weight),
        "lambda_sparse": float(l_sparse),
    }
    if info:
        out.update({k: info[k] for k in ("lambda_hat", "G_rec", "G_con")})
    return out
