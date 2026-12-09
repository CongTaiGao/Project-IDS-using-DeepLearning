import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def plot_request_lengths(request_lengths, max_len):
    _fig, axis = plt.subplots(figsize=(9, 4.5))
    sns.histplot(request_lengths, bins=60, ax=axis, color="#4C72B0")
    axis.axvline(
        max_len, color="red", linestyle="--", label=f"MAX_LEN = {max_len}"
    )
    axis.set_title("Phân bố độ dài chuỗi normalized_request")
    axis.set_xlabel("Số ký tự")
    axis.set_ylabel("Số lượng request")
    axis.legend()
    plt.tight_layout()
    plt.show()


def plot_character_frequency(top20):
    _fig, axis = plt.subplots(figsize=(10, 4.5))
    sns.barplot(
        data=top20,
        x="Ký tự",
        y="Số lần xuất hiện",
        ax=axis,
        color="#55A868",
    )
    axis.set_title(
        "Top 20 ký tự xuất hiện nhiều nhất trong normalized_request"
    )
    axis.set_xlabel("Ký tự")
    axis.set_ylabel("Số lần xuất hiện")
    plt.tight_layout()
    plt.show()


def plot_label_balance(benign_count, attack_count):
    counts = [int(benign_count), int(attack_count)]
    _fig, axis = plt.subplots(figsize=(5, 4.5))
    sns.barplot(
        x=["Benign", "Attack"],
        y=counts,
        ax=axis,
        palette=["#4C72B0", "#C44E52"],
    )
    axis.set_title("Tỷ lệ Benign / Attack sau tiền xử lý")
    axis.set_ylabel("Số lượng request")
    for index, value in enumerate(counts):
        axis.text(
            index,
            value,
            f"{value:,}".replace(",", "."),
            ha="center",
            va="bottom",
        )
    plt.tight_layout()
    plt.show()


def plot_training_history(history, split_no, seed, clip_norm=None, output_dir=None, show=True):
    if history is None or history.empty:
        print(
            f"Chưa có lịch sử MSLG-CAE cho split {split_no}; "
            "hãy chạy baseline trước."
        )
        return

    print(f"MSLG-CAE | Split {split_no} | Seed {seed}")
    plots = (
        (
            "Hội tụ Total Loss trên Train và Validation",
            "Total Loss",
            (
                ("L_total", "Train Total Loss", "-"),
                ("Val Total", "Validation Total Loss", "--"),
            ),
        ),
        (
            "Global Gradient Norm trước Gradient Clipping",
            "Gradient Norm",
            (("G_total", "Global gradient norm", "-"),),
        ),
        (
            "Gradient Norm của các thành phần Loss trên Encoder",
            "Gradient Norm",
            (
                ("G_rec", "Reconstruction gradient", "-"),
                ("G_con", "Consistency gradient", "--"),
            ),
        ),
    )
    for index, (title, ylabel, curves) in enumerate(plots):
        plt.figure(figsize=(8, 5))
        for column, label, style in curves:
            plt.plot(history["Epoch"], history[column], style, label=label)
        if index == 1 and clip_norm is not None:
            plt.axhline(
                clip_norm,
                color="red",
                linestyle="--",
                label="Clipping threshold",
            )
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.yscale("log")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        if output_dir is not None:
            plt.savefig(output_dir / ("loss.png", "gradient_norm.png", "loss_gradients.png")[index], dpi=200, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close()


def plot_baseline_metrics(test_stats, model_names, output_dir=None, show=True):
    colors = sns.color_palette("Blues", n_colors=len(model_names) + 2)[2:]
    hatches = ("", "//", "", "", "//", "")
    for pair in (("Precision", "Recall"), ("F1", "F2"), ("AUROC", "AUPRC")):
        figure, axes = plt.subplots(1, 2, figsize=(14, 5))
        for axis, metric in zip(axes, pair):
            bars = axis.bar(
                model_names,
                test_stats[(metric, "mean")],
                yerr=test_stats[(metric, "std")].fillna(0),
                capsize=4,
                color=colors,
                edgecolor="black",
                linewidth=1,
                error_kw={
                    "ecolor": "black",
                    "elinewidth": 1.2,
                    "capthick": 1.2,
                },
            )
            for bar, hatch in zip(bars, hatches):
                bar.set_hatch(hatch)
            axis.set(
                title=f"{metric} (mean ± std)",
                ylabel="Giá trị",
                ylim=(0.85, 1.0),
                yticks=np.arange(0.85, 1.001, 0.05),
            )
            axis.set_yticks(np.arange(0.85, 1.001, 0.01), minor=True)
            axis.tick_params(axis="x", bottom=False, labelbottom=False)
            axis.grid(axis="y", which="major", alpha=0.25)
            axis.grid(axis="y", which="minor", alpha=0.10, linewidth=0.5)
        figure.legend(
            list(bars),
            model_names,
            loc="lower center",
            ncol=len(model_names),
            frameon=False,
            fontsize=9,
            handlelength=2.2,
            handleheight=1.2,
            columnspacing=1.2,
        )
        figure.tight_layout(rect=(0, 0.12, 1, 1))
        if output_dir is not None:
            figure.savefig(output_dir / f"baseline_{pair[0]}_{pair[1]}.png", dpi=200, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(16, 9))
    for axis, name in zip(axes.flat, model_names):
        values = [
            test_stats.loc[name, (cm_name, "mean")]
            for cm_name in ("TN", "FP", "FN", "TP")
        ]
        stds = [
            test_stats.loc[name, (cm_name, "std")]
            for cm_name in ("TN", "FP", "FN", "TP")
        ]
        labels = [
            (
                f"{cm_name}\n{value:.1f} ± {std:.1f}"
                if pd.notna(std)
                else f"{cm_name}\n{value:.1f} (1 split)"
            )
            for cm_name, value, std in zip(
                ("TN", "FP", "FN", "TP"), values, stds
            )
        ]
        sns.heatmap(
            np.array(values).reshape(2, 2),
            annot=np.array(labels).reshape(2, 2),
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=("Benign", "Attack"),
            yticklabels=("Benign", "Attack"),
            ax=axis,
        )
        axis.set(title=name, xlabel="Dự đoán", ylabel="Thực tế")
    plt.tight_layout()
    if output_dir is not None:
        figure.savefig(output_dir / "baseline_confusion.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)


def plot_ablation_tsne(ablation_data, config_names=None, output=None, show=True):
    if config_names is None:
        config_names = ("MS-CAE", "MSLG-CAE", "MSLG-CAE + L_con + L_sparse")
    if not all(name in ablation_data for name in config_names):
        print(
            "Chưa có latent ablation. Hãy chạy Ablation Study "
            "trước để trích C1/C2/C3."
        )
        return

    first = ablation_data[config_names[0]]
    sample_ids, labels = first["ids"], first["y"]
    split_no, seed = first["split"], first["seed"]
    z_all = np.concatenate([ablation_data[name]["z"] for name in config_names])
    z_all = StandardScaler().fit_transform(z_all)
    z_all = PCA(
        n_components=min(30, z_all.shape[1], len(z_all) - 1),
        svd_solver="full",
    ).fit_transform(z_all)
    xy_all = TSNE(
        n_components=2,
        perplexity=min(30, (len(z_all) - 1) / 3),
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        random_state=first["split_seed"],
        n_jobs=2,
    ).fit_transform(z_all)

    labels = np.where(labels == 0, "Benign", "Attack")
    figure, axes = plt.subplots(
        1, 3, figsize=(18, 6), sharex=True, sharey=True
    )
    colors = {"Benign": "#2878B5", "Attack": "#D9534F"}
    n_samples = len(sample_ids)
    for index, (axis, config_name) in enumerate(zip(axes, config_names)):
        xy = xy_all[index * n_samples : (index + 1) * n_samples]
        for label in ("Benign", "Attack"):
            mask = labels == label
            axis.scatter(
                xy[mask, 0],
                xy[mask, 1],
                s=9,
                alpha=0.55,
                color=colors[label],
                label=f"{label} (n={mask.sum()})",
                rasterized=True,
            )
        axis.set_title(config_name)
        axis.set_xlabel("t-SNE 1")
        axis.grid(alpha=0.15)
    axes[0].set_ylabel("t-SNE 2")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, legend_labels, loc="lower center", ncol=2, frameon=False
    )
    figure.suptitle(
        f"Latent mẫu thường/tấn công từ ablation | "
        f"split {split_no}, seed {seed}"
    )
    figure.tight_layout(rect=(0, 0.10, 1, 0.94))
    if output is not None:
        figure.savefig(output, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)
