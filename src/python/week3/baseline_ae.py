import os
import torch
import torch.nn.functional as F
import numpy as np
from torch import nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)



class CNN1DAE(nn.Module):
    def __init__(self, vocab_size, embedding_dim=16, channels=(32, 64), kernel_size=4, pad_index=0):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_index)
        self.encoder = nn.Sequential(nn.Conv1d(embedding_dim, channels[0], kernel_size, 2, 1), nn.ReLU(), nn.Conv1d(channels[0], channels[1], kernel_size, 2, 1), nn.ReLU())
        self.decoder = nn.Sequential(nn.ConvTranspose1d(channels[1], channels[0], kernel_size, 2, 1), nn.ReLU(), nn.ConvTranspose1d(channels[0], vocab_size, kernel_size, 2, 1))

    def forward(self, input_ids):
        reconstruction = self.decoder(self.encoder(self.embedding(input_ids).transpose(1, 2)))
        return reconstruction


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for input_ids, nah in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        target = F.one_hot(input_ids, num_classes=model.vocab_size).permute(0, 2, 1).float()
        optimizer.zero_grad()
        reconstruction = model(input_ids)
        loss = criterion(reconstruction, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * input_ids.size(0)
    return total_loss / len(loader.dataset)


def validate_epoch(model, loader, criterion, device):
    # Chỉ tính Val Loss trên mẫu Benign (label == 0): khớp đúng mục tiêu huấn luyện one-class
    # của AE (chỉ học tái tạo Benign) - dùng để chọn checkpoint/early-stop, KHÔNG dùng chung
    # với tập Validation trộn cả Attack (vốn để dành tính ngưỡng T*/AUROC ở các tuần sau).
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for input_ids, label in loader:
            benign_mask = label == 0
            if benign_mask.sum() == 0:
                continue
            input_ids = input_ids[benign_mask].to(device, non_blocking=True)
            target = F.one_hot(input_ids, num_classes=model.vocab_size).permute(0, 2, 1).float()
            reconstruction = model(input_ids)
            loss = criterion(reconstruction, target)
            total_loss += loss.item() * input_ids.size(0)
            total_samples += input_ids.size(0)
    return total_loss / total_samples if total_samples else float("nan")


class EarlyStopping:
    """Theo dõi Val Loss qua từng epoch: lưu checkpoint khi cải thiện, bật early_stop khi
    không cải thiện quá `patience` epoch liên tiếp. patience/min_delta là giá trị khởi điểm,
    có thể tinh chỉnh qua thực nghiệm."""

    def __init__(self, patience=5, min_delta=0.0, checkpoint_path="best_model.pth"):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def step(self, val_loss, model, epoch=None):
        improved = val_loss < self.best_loss - self.min_delta
        if improved:
            self.best_loss = val_loss
            self.counter = 0
            checkpoint_dir = os.path.dirname(self.checkpoint_path)
            if checkpoint_dir:
                os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_loss": val_loss}, self.checkpoint_path)
        else:
            self.counter += 1
            self.early_stop = self.counter >= self.patience
        return improved


def test_model(model, test_loader, device, threshold):
    model.eval()
    scores = []
    labels = []

    for input_ids, y in test_loader:
        input_ids = input_ids.to(device)
        target = F.one_hot(
            input_ids,
            num_classes=model.vocab_size
        ).permute(0, 2, 1).float()
        reconstruction = model(input_ids)
        mse = ((reconstruction - target) ** 2).mean(dim=(1, 2))
        scores.extend(mse.detach().cpu().numpy())
        labels.extend(y.numpy())

    scores = np.array(scores)
    labels = np.array(labels)
    pred = (scores > threshold).astype(int)

    print("Accuracy :", accuracy_score(labels, pred))
    print("Precision:", precision_score(labels, pred, zero_division=0))
    print("Recall   :", recall_score(labels, pred, zero_division=0))
    print("F1       :", f1_score(labels, pred, zero_division=0))
    print("ROC-AUC  :", roc_auc_score(labels, scores))