import gc
import hashlib
import os

import torch

if __package__:
    from .data import reset_seed
    from .metrics import eval_t, make_stage_rows
    from .models import build_conv_ae
    from .scoring import get_latent, get_scores, save_scores, set_ft_score
    from .training import fit_checkpoint
else:
    from data import reset_seed
    from metrics import eval_t, make_stage_rows
    from models import build_conv_ae
    from scoring import get_latent, get_scores, save_scores, set_ft_score
    from training import fit_checkpoint


def run_ablation_case(
    name,
    cfg,
    tag,
    split_no,
    seed_id,
    split,
    exp_dir,
    reuse_dir,
    results_dir,
    beta,
    max_epochs,
    ft_cfg,
    save_latent=False,
    n_plot=2000,
):
    is_base = name == "MSLG-CAE + L_con + L_sparse"
    is_finetune = name == "MSLG-CAE + fine-tune"
    reset_seed(seed_id, split.train)
    cfg = {**cfg, "vocab_size": split.info["vocab_size"]}
    model = build_conv_ae(cfg, split.info["vocab_size"], split.device)
    model.variant = tag
    folder, reuse_folder = os.path.join(exp_dir, "ablation"), os.path.join(
        reuse_dir, "ablation"
    )

    base_time = 0.0
    if is_finetune:
        base_name = f"ab_C3_L_con_split_{split.seed}_seed_{seed_id}.pth"
        base_path = next(
            (
                path
                for path in (
                    os.path.join(folder, base_name),
                    os.path.join(reuse_folder, base_name),
                )
                if os.path.isfile(path)
            ),
            None,
        )
        if base_path is None:
            raise FileNotFoundError(
                f"Thiếu checkpoint C3 nền cho fine-tune: {base_name}"
            )
        base = torch.load(base_path, map_location="cpu", weights_only=True)
        model.load_state_dict(base["model_state_dict"], strict=True)
        base_time = float(base["train_seconds"])
        weights = hashlib.sha256(
            b"".join(
                value.numpy().tobytes()
                for value in base["model_state_dict"].values()
            )
        ).hexdigest()
        cfg = {
            **cfg,
            "base_config": base["config"],
            "base_epoch": base["epoch"],
            "base_sha256": weights,
        }

    filename = f"{tag}_split_{split.seed}_seed_{seed_id}.pth"
    result = fit_checkpoint(
        model,
        cfg,
        seed_id,
        split,
        os.path.join(folder, filename),
        os.path.join(reuse_folder, filename),
        name,
    )
    if is_finetune:
        result["train_time"] += base_time
        set_ft_score(model, ft_cfg, split)
        del base

    latent_data = None
    if save_latent:
        latent = get_latent(model, split.test, split.seed, n_plot)
        labels = split.test.dataset.y[split.test.dataset.indices]
        latent_data = {
            "ids": latent["ids"],
            "z": latent["z"],
            "y": labels[latent["ids"]],
            "split": split_no,
            "split_seed": split.seed,
            "seed": int(seed_id),
        }

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    val_scores, val_y = get_scores(model, split.val, split.device)
    test_scores, test_y = get_scores(model, split.test, split.device)
    save_scores(
        os.path.join(
            results_dir, f"raw_scores_ablation_split{split_no}_{tag}.npz"
        ),
        val_scores,
        test_scores,
        split.val,
        split.test,
    )
    _, rows = eval_t(val_y, val_scores, test_y, test_scores, beta=beta)
    metric_rows = [
        {
            **row,
            "Cấu hình": name,
            "Split": split_no,
            "Split Seed": split.seed,
            "Seed": int(seed_id),
            "Số tham số": n_params,
            "Epoch chọn": result["selected_epoch"],
            "Thời gian huấn luyện (s)": result["train_time"],
        }
        for row in rows
    ]

    stages = []
    if is_base or is_finetune:
        stage = "Base" if is_base else "Base + fine-tune + scoring mới"
        stages.extend(
            make_stage_rows(
                rows,
                "Ablation",
                stage,
                split_no,
                split,
                seed_id,
                result["selected_epoch"],
                max_epochs,
                cfg["max_epochs"] if is_finetune else 0,
            )
        )
        if is_base:
            set_ft_score(model, ft_cfg, split)
            new_val, _ = get_scores(model, split.val, split.device)
            new_test, _ = get_scores(model, split.test, split.device)
            _, rescored_rows = eval_t(
                val_y, new_val, test_y, new_test, beta=beta
            )
            stages.extend(
                make_stage_rows(
                    rescored_rows,
                    "Ablation",
                    "Base + scoring mới",
                    split_no,
                    split,
                    seed_id,
                    result["selected_epoch"],
                    max_epochs,
                    0,
                )
            )
            save_scores(
                os.path.join(
                    results_dir,
                    f"raw_scores_ablation_split{split_no}_"
                    "base_new_scoring.npz",
                ),
                new_val,
                new_test,
                split.val,
                split.test,
            )

    del model, result, val_scores, test_scores
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "metrics": metric_rows,
        "stages": stages,
        "params": n_params,
        "latent": latent_data,
    }
