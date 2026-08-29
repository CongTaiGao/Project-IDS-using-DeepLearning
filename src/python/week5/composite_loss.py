import torch
import torch.nn.functional as F


def augment_char_ids(input_ids, probability=0.05, pad_index=0, unk_index=1):
    mask = (torch.rand(input_ids.shape, device=input_ids.device) < probability) & input_ids.ne(pad_index)
    return input_ids.masked_fill(mask, unk_index)


def fixed_composite_loss(reconstruction, target, z_tilde, z_tilde_prime, gate, lambda_con=0.1, lambda_sparse=1e-3):
    losses = {"L_rec": F.mse_loss(reconstruction, target), "L_con": F.mse_loss(z_tilde, z_tilde_prime), "L_sparse": gate.abs().mean()}
    losses["L_total"] = losses["L_rec"] + lambda_con * losses["L_con"] + lambda_sparse * losses["L_sparse"]
    return losses
