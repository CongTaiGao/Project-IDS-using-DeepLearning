import torch
import torch.nn.functional as F
from torch import nn

if __package__:
    from .losses import CharCE
else:
    from losses import CharCE


class LatentFeatureGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Linear(channels, channels)

    def forward(self, z):
        g = torch.sigmoid(self.gate(z.mean(dim=2)))
        return z * g.unsqueeze(2), g


class MS1DCNNAE(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=32,
        branch_channels=(256, 256, 256),
        channels=(768, 69),
        kernels=(3, 5, 7),
        pad_index=0,
        use_gate=False,
    ):
        super().__init__()
        self.vocab_size, self.kernels, self.branch_channels = (
            vocab_size,
            tuple(kernels),
            tuple(branch_channels),
        )
        self.use_gate = use_gate
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_index
        )
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(embedding_dim, width, kernel, 2, kernel // 2),
                    nn.ReLU(),
                )
                for kernel, width in zip(kernels, branch_channels)
            ]
        )
        self.encoder = nn.Sequential(
            nn.Conv1d(sum(branch_channels), channels[1], 4, 2, 1), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(channels[1], channels[0], 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose1d(channels[0], vocab_size, 4, 2, 1),
        )
        self.gate_module = LatentFeatureGate(channels[1]) if use_gate else None
        self.last_gate_values = None

    def encode(self, input_ids):
        embedded = self.embedding(input_ids).transpose(1, 2)
        latent = self.encoder(
            torch.cat([branch(embedded) for branch in self.branches], dim=1)
        )
        if self.use_gate:
            latent, g = self.gate_module(latent)
            self.last_gate_values = g.detach()
        else:
            g, self.last_gate_values = (
                torch.ones(latent.shape[:2], device=latent.device),
                None,
            )
        return latent, g

    def forward(self, input_ids, return_latent=False):
        latent, g = self.encode(input_ids)
        reconstruction = self.decoder(latent)
        return (reconstruction, latent, g) if return_latent else reconstruction


class HighwayGate(LatentFeatureGate):
    def __init__(self, channels):
        super().__init__(channels)
        self.transform = nn.Sequential(
            nn.Conv1d(channels, channels, 1), nn.ReLU()
        )

    def forward(self, z):
        g = torch.sigmoid(self.gate(z.mean(2)))
        return (1 - g.unsqueeze(2)) * z + g.unsqueeze(2) * self.transform(z), g


def set_score(model, cfg):
    for key in (
        "score_fraction",
        "score_temperature",
        "score_error_power",
        "score_length_power",
    ):
        setattr(
            model,
            key.replace("score_fraction", "score_top_fraction"),
            cfg[key],
        )


def build_conv_ae(cfg, vocab_size, device):
    model = MS1DCNNAE(
        vocab_size,
        32,
        cfg.get("branch_channels", (256, 256, 256)),
        (768, 69),
        cfg.get("kernels", (3, 9, 17)),
        use_gate=cfg["gate"] != "none",
    )
    if cfg["gate"] == "highway":
        model.gate_module = HighwayGate(69)
    model.pad_index, model.denoising_probability = 0, cfg["denoising"]
    model.reconstruction_loss = CharCE(cfg["label_smoothing"])
    set_score(model, cfg)
    model.score_gate_weight, model.score_calibration = (
        cfg["score_gate_weight"],
        cfg["score_calibration"],
    )
    return model.to(device)


class LSTMAE(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=32,
        hidden_size=128,
        num_layers=1,
        pad_index=0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.pad_index = pad_index
        self.score_top_fraction = 0.025
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_index
        )
        self.encoder_lstm = nn.LSTM(
            embedding_dim, hidden_size, num_layers=num_layers, batch_first=True
        )
        self.decoder_lstm = nn.LSTM(
            embedding_dim, hidden_size, num_layers=num_layers, batch_first=True
        )
        self.output_layer = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids):
        embedded = self.embedding(input_ids)
        _, (hidden, cell) = self.encoder_lstm(embedded)
        decoder_input = F.pad(embedded[:, :-1], (0, 0, 1, 0))
        decoder_out, _ = self.decoder_lstm(decoder_input, (hidden, cell))
        logits = self.output_layer(decoder_out)
        return logits.permute(0, 2, 1)


def make_dl(name, seed_id, cfg, vocab_size, device):
    if name == "LSTM-AE":
        model = LSTMAE(vocab_size).to(device)
        model.reconstruction_loss = CharCE()
        model.clip_norm = 5.0
        set_score(model, cfg)
    else:
        model = build_conv_ae(cfg, vocab_size, device)
    model.variant = {
        "MSLG-CAE": "mslg_c3_benign",
        "CNN-AE": "cnn_ae_benign",
        "LSTM-AE": "lstm_ae_benign",
    }[name]
    model.seed_id = int(seed_id)
    return model
