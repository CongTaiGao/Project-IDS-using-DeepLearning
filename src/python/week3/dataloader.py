import json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


class CharDataset(Dataset):
    def __init__(self, X, y, indices):
        self.X, self.y, self.indices = X, y, np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.indices[index]
        return torch.as_tensor(self.X[row], dtype=torch.long), torch.tensor(self.y[row], dtype=torch.long)


def create_dataloaders(data_path, vocabulary_path, batch_size=64, ratios=(0.70, 0.15, 0.15), seed=254, num_workers=0):
    with np.load(data_path) as data:
        print(f"NPZ keys: {data.files}")
        X, y, y_multilabel, max_len = data["X"], data["y_binary"], data["y_multilabel"], int(data["max_len"][0])
    with open(vocabulary_path, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    # Loại group khác nhãn; giữ duplicate cùng nhãn trong một split để bảo toàn tần suất.
    rows = np.ascontiguousarray(X).view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()
    _, first_rows, groups = np.unique(rows, return_index=True, return_inverse=True)
    group_min, group_max = np.ones(len(first_rows), dtype=np.int8), np.zeros(len(first_rows), dtype=np.int8)
    np.minimum.at(group_min, groups, y)
    np.maximum.at(group_max, groups, y)
    conflict_groups = group_min != group_max
    conflict_samples = int(conflict_groups[groups].sum())
    valid_groups = np.flatnonzero(~conflict_groups)
    train_groups, remaining_groups = train_test_split(valid_groups, test_size=ratios[1] + ratios[2], stratify=group_max[valid_groups], random_state=seed)
    validation_groups, test_groups = train_test_split(remaining_groups, test_size=ratios[2] / (ratios[1] + ratios[2]), stratify=group_max[remaining_groups], random_state=seed)
    group_split = np.full(len(first_rows), -1, dtype=np.int8)
    for split_id, split_groups in enumerate((train_groups, validation_groups, test_groups)):
        group_split[split_groups] = split_id
    split_indices = [np.flatnonzero(group_split[groups] == split_id) for split_id in range(3)]
    split_indices[0] = split_indices[0][y[split_indices[0]] == 0]

    group_sizes = np.bincount(groups)

    duplicate_samples = int(
        (group_sizes[valid_groups] - 1).sum()
    )

    datasets = [CharDataset(X, y, indices) for indices in split_indices]
    options = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": torch.cuda.is_available(), "drop_last": False}
    loaders = [DataLoader(dataset, shuffle=index == 0, generator=torch.Generator().manual_seed(seed) if index == 0 else None, **options) for index, dataset in enumerate(datasets)]
    summary = pd.DataFrame([{"Loader": name, "Số mẫu": len(indices), "Benign": int((y[indices] == 0).sum()), "Attack": int((y[indices] == 1).sum())} for name, indices in zip(("Train (AE)", "Validation", "Test"), split_indices)])
    information = {"input_shape": X.shape, "vocab_size": len(vocabulary), "padding_ratio": float((X == 0).mean()), "retained_duplicates": duplicate_samples, "removed_conflict_samples": conflict_samples, "removed_conflict_groups": int(conflict_groups.sum()), "summary": summary}

    print(f"Giữ {duplicate_samples} duplicate cùng nhãn trong cùng split | Loại {conflict_samples} mẫu thuộc {conflict_groups.sum()} nhóm khác nhãn")
    print(summary.to_string(index=False))
    print(f"Sau xử lý: Nhãn mâu thuẫn = 0 | Padding = {information['padding_ratio']:.2%}")
    return (*loaders, information)
