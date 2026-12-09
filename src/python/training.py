import gc
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

if __package__:
    from .data import reset_seed
    from .losses import (
        AdaptiveLambdaCon,
        adaptive_loss,
        aug_ids,
        gradient_norm_ratio,
        mask_chars,
        shared_encoder_parameters,
    )
    from .models import MS1DCNNAE, make_dl
    from .scoring import get_scores
else:
    from data import reset_seed
    from losses import (
        AdaptiveLambdaCon,
        adaptive_loss,
        aug_ids,
        gradient_norm_ratio,
        mask_chars,
        shared_encoder_parameters,
    )
    from models import MS1DCNNAE, make_dl
    from scoring import get_scores


def reconstruction_loss(model, ids, model_input, criterion):
    loss_fn = getattr(model, "reconstruction_loss", None) or criterion
    target = (
        ids
        if getattr(model, "reconstruction_loss", None)
        else (
            F.one_hot(ids, num_classes=model.vocab_size)
            .permute(0, 2, 1)
            .float()
        )
    )
    return loss_fn(model(model_input), target)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for input_ids, _ in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        denoise_p = float(getattr(model, "denoising_probability", 0.0))
        model_input = (
            mask_chars(input_ids, denoise_p) if denoise_p > 0 else input_ids
        )
        loss = reconstruction_loss(model, input_ids, model_input, criterion)
        loss.backward()
        if getattr(model, "clip_norm", None) is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), model.clip_norm)
        optimizer.step()
        total_loss += loss.item() * input_ids.size(0)
    return total_loss / len(loader.dataset)


def validate_epoch(model, loader, criterion, device):
    # Chỉ tính loss trên Validation benign để chọn checkpoint.
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.inference_mode():
        for input_ids, label in loader:
            benign_mask = label == 0
            if benign_mask.sum() == 0:
                continue
            input_ids = input_ids[benign_mask].to(device, non_blocking=True)
            loss = reconstruction_loss(model, input_ids, input_ids, criterion)
            total_loss += loss.item() * input_ids.size(0)
            total_samples += input_ids.size(0)
    return total_loss / total_samples if total_samples else float("nan")


def train_adaptive(model, loader, optimizer, device, controller, cfg):
    model.train()
    shared, rows = shared_encoder_parameters(model), []
    for step, (ids, _) in enumerate(loader, 1):
        ids = ids.to(device, non_blocking=True)
        aug = aug_ids(ids)
        noisy = aug_ids(ids, model.denoising_probability)
        optimizer.zero_grad(set_to_none=True)
        recon, z, gate = model(noisy, return_latent=True)
        z_aug = model.encode(aug)[0] if cfg["consistency"] else z
        g = gate if model.use_gate else torch.zeros_like(gate)
        mode = "adaptive" if cfg["adaptive"] else "fixed"
        loss = adaptive_loss(
            recon,
            ids,
            z,
            z_aug,
            g,
            cfg["lambda_con"] if cfg["consistency"] else 0.0,
            cfg["lambda_sparse"] if model.use_gate else 0.0,
            model.reconstruction_loss,
            mode,
            controller,
            shared if cfg["adaptive"] else None,
        )
        if not cfg["adaptive"]:
            loss["lambda_hat"], loss["G_rec"], loss["G_con"] = (
                gradient_norm_ratio(loss["L_rec"], loss["L_con"], shared)
            )
        loss["L_total"].backward()
        clip = float("inf") if cfg["clip_norm"] is None else cfg["clip_norm"]
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), clip, error_if_nonfinite=False
        )
        optimizer.step()
        rows.append(
            {
                "Step": step,
                "Samples": len(ids),
                **{
                    k: loss[k].item()
                    for k in ("L_total", "L_rec", "L_con", "L_sparse")
                },
                **{
                    k: loss[k]
                    for k in ("G_rec", "G_con", "lambda_hat", "lambda_con")
                },
                "G_total": grad.item(),
                "g_mean": gate.detach().mean().item(),
            }
        )

    steps = pd.DataFrame(rows)

    def avg(key):
        ok = steps[key].notna()
        return float(
            np.average(steps.loc[ok, key], weights=steps.loc[ok, "Samples"])
        )

    keys = (
        "L_total",
        "L_rec",
        "L_con",
        "L_sparse",
        "G_rec",
        "G_con",
        "G_total",
        "g_mean",
    )
    result = {key: avg(key) for key in keys}
    result["lambda_last"] = float(steps["lambda_con"].iloc[-1])
    return result, steps


@torch.inference_mode()
def validate_adaptive(model, loader, device, cfg, weight):
    model.eval()
    total = count = 0
    for ids, labels in loader:
        ids = ids[labels == 0].to(device, non_blocking=True)
        if not len(ids):
            continue
        recon, z, gate = model(ids, return_latent=True)
        z_aug = model.encode(aug_ids(ids))[0] if cfg["consistency"] else z
        g = gate if model.use_gate else torch.zeros_like(gate)
        loss = adaptive_loss(
            recon,
            ids,
            z,
            z_aug,
            g,
            weight,
            cfg["lambda_sparse"] if model.use_gate else 0.0,
            model.reconstruction_loss,
        )["L_total"]
        total += loss.item() * len(ids)
        count += len(ids)
    return total / count


def fit_checkpoint(model, cfg, seed_id, split, path, reuse_path, name):
    def normalize_cfg(config):
        if not isinstance(config, dict) or config.get("fallback", False):
            return None
        config = {
            k: v
            for k, v in config.items()
            if k not in ("fallback", "fallback_lambda")
        }
        if isinstance(config.get("base_config"), dict):
            config["base_config"] = normalize_cfg(config["base_config"])
            if config["base_config"] is None:
                return None
        return config

    saved = None
    for candidate in dict.fromkeys((path, reuse_path)):
        if not os.path.isfile(candidate):
            continue
        try:
            item = torch.load(candidate, map_location="cpu", weights_only=True)
            saved_cfg = normalize_cfg(item.get("config"))
            valid = (
                item.get("variant") == model.variant
                and saved_cfg is not None
                and saved_cfg == normalize_cfg(cfg)
                and item.get("seed") == int(seed_id)
                and item.get("split_seed") == int(split.seed)
                and item.get("preprocess") == split.info["preprocess"]
                and item.get("training_procedure") == "best_benign_total_v1"
                and item.get("completed") is True
            )
            if valid:
                model.load_state_dict(item["model_state_dict"], strict=True)
                saved = item
                print(f"Nạp {name} | Epoch {saved['epoch']} | {candidate}")
                break
        except Exception as exc:  # noqa: BLE001
            print(
                "Checkpoint không hợp lệ; huấn luyện lại "
                "nếu chưa có bản khớp:",
                exc,
            )

    os.makedirs(os.path.dirname(path), exist_ok=True)
    history_path = os.path.join(
        split.results_dir,
        os.path.basename(path).replace(".pth", "_history.csv"),
    )
    if saved is None:
        reset_seed(seed_id, split.train)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg["learning_rate"]
        )
        is_ms = isinstance(model, MS1DCNNAE)
        controller = (
            AdaptiveLambdaCon(
                cfg["beta"],
                cfg["lambda_con"],
                lambda_max=cfg["lambda_max"],
                update_every=cfg["update_every"],
            )
            if is_ms and cfg["adaptive"]
            else None
        )
        best, best_epoch, best_state, wait = float("inf"), 0, None, 0
        rows, traces = [], []
        start = time.perf_counter()
        for epoch in range(1, cfg["max_epochs"] + 1):
            tick = time.perf_counter()
            if is_ms:
                row, steps = train_adaptive(
                    model,
                    split.train,
                    optimizer,
                    split.device,
                    controller,
                    cfg,
                )
                steps["Epoch"] = epoch
                traces.extend(steps.to_dict("records"))
            else:
                rec = train_epoch(
                    model,
                    split.train,
                    optimizer,
                    split.criterion,
                    split.device,
                )
                row = {"L_total": rec, "L_rec": rec}

            # Validation dùng seed cố định; RNG huấn luyện không đổi.
            devices = (
                [torch.cuda.current_device()]
                if split.device.type == "cuda"
                else []
            )
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(int(seed_id) + 101)
                val_ce = validate_epoch(
                    model, split.val, model.reconstruction_loss, split.device
                )
                val_total = (
                    validate_adaptive(
                        model, split.val, split.device, cfg, row["lambda_last"]
                    )
                    if is_ms
                    else val_ce
                )

            row.update(
                {
                    "Epoch": epoch,
                    "Val CE": val_ce,
                    "Val Total": val_total,
                    "Seconds": time.perf_counter() - tick,
                }
            )
            rows.append(row)
            if np.isfinite(val_total) and val_total < best:
                best, best_epoch, wait = float(val_total), epoch, 0
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
                saved = {
                    "variant": model.variant,
                    "seed": int(seed_id),
                    "split_seed": int(split.seed),
                    "config": dict(cfg),
                    "preprocess": split.info["preprocess"],
                    "training_procedure": "best_benign_total_v1",
                    "epoch": best_epoch,
                    "val_loss": best,
                    "model_state_dict": best_state,
                    "completed": False,
                }
            else:
                wait += 1

            if saved is not None:
                saved.update(
                    train_seconds=time.perf_counter() - start,
                    stopped_epoch=epoch,
                    history=rows,
                    traces=traces,
                )
                torch.save(saved, path)
            pd.DataFrame(rows).to_csv(history_path, index=False)
            print(
                f"{name} | Epoch {epoch:02d}/{cfg['max_epochs']} | "
                f"Train {row['L_total']:.6f} | Val {val_total:.6f} | "
                f"patience {wait}/{cfg['patience']}"
            )
            if wait >= cfg["patience"]:
                break

        model.load_state_dict(best_state, strict=True)
        saved["completed"] = True

    torch.save(saved, path)
    history = pd.DataFrame(saved["history"])
    history.to_csv(history_path, index=False)
    return {
        "history": history,
        "train_time": float(saved["train_seconds"]),
        "selected_epoch": saved["epoch"],
    }


def train_dl(name, seed_id, cfg, split, exp_dir, reuse_dir):
    reset_seed(seed_id, split.train)
    model = make_dl(name, seed_id, cfg, split.info["vocab_size"], split.device)
    cfg = {**cfg, "vocab_size": split.info["vocab_size"]}
    path = os.path.join(
        exp_dir, f"{model.variant}_split_{split.seed}_seed_{seed_id}.pth"
    )
    result = fit_checkpoint(
        model,
        cfg,
        seed_id,
        split,
        path,
        os.path.join(reuse_dir, os.path.basename(path)),
        name,
    )
    s_val, _ = get_scores(model, split.val, split.device)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(split.device)
        torch.cuda.synchronize()
    start = time.perf_counter()
    s_test, _ = get_scores(model, split.test, split.device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency = 1000 * (time.perf_counter() - start) / len(split.test.dataset)
    vram = (
        torch.cuda.max_memory_allocated(split.device) / 1024**2
        if torch.cuda.is_available()
        else np.nan
    )
    return {
        **result,
        "model": model,
        "n_params": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "latency": latency,
        "peak_vram": vram,
        "s_val": s_val,
        "s_test": s_test,
    }
