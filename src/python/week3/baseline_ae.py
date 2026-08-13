import torch
import torch.nn.functional as F
from torch import nn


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
