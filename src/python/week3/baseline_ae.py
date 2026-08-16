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