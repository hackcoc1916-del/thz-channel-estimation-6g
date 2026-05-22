"""
src/train.py

The main training loop for the THz Channel Estimation model (KKNet).
Reads all hyperparameters from configs/config.yaml for reproducibility.
Handles data loading, model initialization, optimization, and saving the best weights.
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

# -- Resolve project root regardless of where the script is called from ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH  = PROJECT_ROOT / "configs" / "config.yaml"

# Allow imports from src/ when called as a module
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dataset import get_dataloaders
from model import KKNet


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Loads the YAML configuration file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def train_model(config: dict | None = None):
    """
    Executes the training and validation loop using parameters from config.yaml.
    """
    if config is None:
        config = load_config()

    cfg_train  = config["training"]
    cfg_ds     = config["dataset"]
    cfg_model  = config["model"]
    cfg_paths  = config["paths"]

    # -- Resolve paths ------------------------------------------------------------
    data_path  = PROJECT_ROOT / cfg_paths["data_dir"] / cfg_paths["dataset_file"]
    model_dir  = PROJECT_ROOT / cfg_paths["model_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    save_path  = model_dir / cfg_paths["model_file"]
    results_dir = PROJECT_ROOT / cfg_paths["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    # -- Hardware -----------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*60}")
    print(f"  KKNet Training -- THz Channel Estimation")
    print(f"{'='*60}")
    print(f"  Device  : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"  Epochs  : {cfg_train['epochs']}")
    print(f"  LR      : {cfg_train['learning_rate']}")
    print(f"  Batch   : {cfg_train['batch_size']}")
    print(f"  Config  : {CONFIG_PATH}")
    print(f"{'='*60}\n")

    # -- Data ---------------------------------------------------------------------
    print("Loading datasets...")
    train_loader, val_loader, _, _ = get_dataloaders(
        data_path   = str(data_path),
        batch_size  = cfg_train["batch_size"],
        val_split   = cfg_ds["val_split"],
        test_split  = cfg_ds["test_split"],
        num_workers = cfg_ds["num_workers"],
    )

    # -- Model, Loss, Optimiser ---------------------------------------------------
    model = KKNet(
        input_length = cfg_model["input_length"],
        output_size  = cfg_model["output_size"],
        dropout_1    = cfg_model["dropout_1"],
        dropout_2    = cfg_model["dropout_2"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {total_params:,}\n")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr           = cfg_train["learning_rate"],
        weight_decay = cfg_train["weight_decay"],
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode    = "min",
        factor  = cfg_train["lr_scheduler"]["factor"],
        patience= cfg_train["lr_scheduler"]["patience"],
        verbose = True,
    )

    # -- Training Loop ------------------------------------------------------------
    train_losses = []
    val_losses   = []
    best_val_loss = float("inf")
    grad_clip = cfg_train.get("grad_clip_norm", 1.0)

    for epoch in range(cfg_train["epochs"]):
        # -- Train --
        model.train()
        running_train_loss = 0.0

        for batch_X, batch_Y in tqdm(train_loader, desc=f"Epoch {epoch+1:03d}/{cfg_train['epochs']} [Train]", leave=False):
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)

            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_Y)
            loss.backward()

            # Gradient clipping -- prevents exploding gradients & training instability
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()
            running_train_loss += loss.item()

        avg_train_loss = running_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # -- Validate --
        model.eval()
        running_val_loss = 0.0

        with torch.no_grad():
            for batch_X, batch_Y in tqdm(val_loader, desc=f"Epoch {epoch+1:03d}/{cfg_train['epochs']} [Val]", leave=False):
                batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
                predictions = model(batch_X)
                running_val_loss += criterion(predictions, batch_Y).item()

        avg_val_loss = running_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        scheduler.step(avg_val_loss)

        print(f"  Epoch [{epoch+1:03d}/{cfg_train['epochs']}] | Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)
            print(f"    [OK] Validation loss improved -> saved to {save_path}")

    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"  Best Validation Loss : {best_val_loss:.6f}")
    print(f"  Model saved to       : {save_path}")
    print(f"{'='*60}\n")

    plot_training_curves(train_losses, val_losses, results_dir)


def plot_training_curves(train_losses: list, val_losses: list, results_dir: Path):
    """Plots and saves the training vs. validation loss curves."""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Training Loss",   color="teal",   linewidth=2)
    plt.plot(val_losses,   label="Validation Loss", color="orange", linewidth=2)
    plt.title("KKNet Training Curves", fontsize=14)
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.yscale("log")
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()

    # Save to both results/ and saved_models/ for backward compatibility
    out_path = results_dir / "learning_curves.png"
    plt.savefig(out_path, dpi=150)
    plt.savefig(PROJECT_ROOT / "saved_models" / "learning_curves.png", dpi=150)
    print(f"  Learning curves saved to {out_path}")
    plt.show()


if __name__ == "__main__":
    cfg = load_config()
    train_model(cfg)