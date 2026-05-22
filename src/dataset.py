"""
src/dataset.py

Custom PyTorch Dataset and DataLoader generation for the THz Channel Estimation model.
Handles data loading, train/val/test splitting, and crucial feature scaling.
"""

import os
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader


class THzChannelDataset(Dataset):
    """
    Custom PyTorch Dataset for THz Channel Data.

    Args:
        X_tensor (torch.Tensor): Normalised intensity waveforms I(t), shape (N, 1, T).
        Y_tensor (torch.Tensor): Normalised channel targets H(f), shape (N, 2*F).
    """
    def __init__(self, X_tensor: torch.Tensor, Y_tensor: torch.Tensor):
        self.X = X_tensor
        self.Y = Y_tensor

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.Y[idx]


def get_dataloaders(
    data_path: str  = "data/processed/thz_dataset.pt",
    batch_size: int = 64,
    test_split: float = 0.1,
    val_split: float  = 0.1,
    num_workers: int  = 0,       # 0 is safe on Windows; increase on Linux/Mac
    random_seed: int  = 42,
):
    """
    Loads the saved .pt dataset, normalises it, splits it, and returns DataLoaders.

    Args:
        data_path   : Path to the generated PyTorch dataset file.
        batch_size  : Number of samples per batch.
        test_split  : Fraction of data reserved for the test set.
        val_split   : Fraction of data reserved for validation.
        num_workers : DataLoader worker processes (use 0 on Windows).
        random_seed : Seed for reproducible train/val/test splits.

    Returns:
        train_loader, val_loader, test_loader, scalers (dict)
    """
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'.\n"
            "Run  python src/data_generator.py  from the project root first."
        )

    print(f"Loading dataset from {data_path}...")
    data_dict = torch.load(str(data_path), weights_only=True)

    X = data_dict["X"]   # Shape: (Samples, 1000)
    Y = data_dict["Y"]   # Shape: (Samples, 800)

    total_samples = len(X)

    # -- Split indices ---------------------------------------------------------
    test_size  = int(total_samples * test_split)
    val_size   = int(total_samples * val_split)
    train_size = total_samples - test_size - val_size

    print(f"  Samples -> Train: {train_size}  |  Val: {val_size}  |  Test: {test_size}")

    generator = torch.Generator().manual_seed(random_seed)
    indices   = torch.randperm(total_samples, generator=generator)

    train_idx = indices[:train_size]
    val_idx   = indices[train_size : train_size + val_size]
    test_idx  = indices[train_size + val_size :]

    X_train, Y_train = X[train_idx], Y[train_idx]
    X_val,   Y_val   = X[val_idx],   Y[val_idx]
    X_test,  Y_test  = X[test_idx],  Y[test_idx]

    # -- Normalisation (fit only on training data to prevent data leakage) -----
    X_mean = X_train.mean(dim=0, keepdim=True)
    X_std  = X_train.std(dim=0,  keepdim=True) + 1e-8

    Y_mean = Y_train.mean(dim=0, keepdim=True)
    Y_std  = Y_train.std(dim=0,  keepdim=True) + 1e-8

    X_train_s = (X_train - X_mean) / X_std
    Y_train_s = (Y_train - Y_mean) / Y_std
    X_val_s   = (X_val   - X_mean) / X_std
    Y_val_s   = (Y_val   - Y_mean) / Y_std
    X_test_s  = (X_test  - X_mean) / X_std
    Y_test_s  = (Y_test  - Y_mean) / Y_std

    # -- Datasets & DataLoaders ------------------------------------------------
    # unsqueeze(1) adds the channel dim required by 1D Conv -> (N, 1, T)
    train_dataset = THzChannelDataset(X_train_s.unsqueeze(1), Y_train_s)
    val_dataset   = THzChannelDataset(X_val_s.unsqueeze(1),   Y_val_s)
    test_dataset  = THzChannelDataset(X_test_s.unsqueeze(1),  Y_test_s)

    # pin_memory=True speeds up CPU->GPU transfers when num_workers > 0
    pin = num_workers > 0
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  pin_memory=pin, num_workers=num_workers)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, pin_memory=pin, num_workers=num_workers)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, pin_memory=pin, num_workers=num_workers)

    scalers = {
        "X_mean": X_mean, "X_std": X_std,
        "Y_mean": Y_mean, "Y_std": Y_std,
    }

    return train_loader, val_loader, test_loader, scalers


if __name__ == "__main__":
    try:
        PROJECT_ROOT = Path(__file__).resolve().parent.parent
        data_path = PROJECT_ROOT / "data" / "processed" / "thz_dataset.pt"

        print("Testing dataset loading...")
        train_loader, val_loader, test_loader, scalers = get_dataloaders(
            data_path=str(data_path), batch_size=32
        )

        x_batch, y_batch = next(iter(train_loader))
        print(f"\nSuccess!")
        print(f"  Batch X shape : {x_batch.shape}  (expected: [32, 1, 1000])")
        print(f"  Batch Y shape : {y_batch.shape}  (expected: [32, 800])")

    except Exception as e:
        print(f"Error: {e}")