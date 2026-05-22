"""
src/demo.py

Interactive single-sample demo for KKNet.

Loads a trained model, picks one test sample, runs inference, and plots
the predicted channel transfer function against the ground truth.

Run from the project root:
    python src/demo.py
    python src/demo.py --sample 42
"""

import sys
import argparse
import torch
import matplotlib.pyplot as plt
from pathlib import Path

# -- Resolve project root regardless of CWD -------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml
from model import KKNet
from dataset import get_dataloaders


def load_config(path: Path = PROJECT_ROOT / "configs" / "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run_demo(sample_idx: int = 15, config: dict | None = None):
    """
    Runs a single-sample prediction demo and displays the channel response plot.

    Args:
        sample_idx : Index within the test set to visualise.
        config     : Loaded config dict (loaded from configs/config.yaml if None).
    """
    if config is None:
        config = load_config()

    cfg_paths  = config["paths"]
    cfg_model  = config["model"]
    cfg_ds     = config["dataset"]

    data_path  = PROJECT_ROOT / cfg_paths["data_dir"] / cfg_paths["dataset_file"]
    model_path = PROJECT_ROOT / cfg_paths["model_dir"] / cfg_paths["model_file"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Demo] Running on {device}")

    # -- Load Model -------------------------------------------------------------
    model = KKNet(
        input_length = cfg_model["input_length"],
        output_size  = cfg_model["output_size"],
        dropout_1    = cfg_model["dropout_1"],
        dropout_2    = cfg_model["dropout_2"],
    ).to(device)
    model.load_state_dict(torch.load(str(model_path), map_location=device, weights_only=True))
    model.eval()
    print(f"[Demo] Model loaded from {model_path}")

    # -- Load Test Sample -------------------------------------------------------
    _, _, test_loader, scalers = get_dataloaders(
        data_path   = str(data_path),
        batch_size  = 1,
        val_split   = cfg_ds["val_split"],
        test_split  = cfg_ds["test_split"],
        num_workers = cfg_ds["num_workers"],
    )

    X_sample, Y_sample = None, None
    for i, (X, Y) in enumerate(test_loader):
        if i == sample_idx:
            X_sample, Y_sample = X.to(device), Y.to(device)
            break

    if X_sample is None:
        raise IndexError(f"sample_idx={sample_idx} is out of range for the test set.")

    # -- Inference --------------------------------------------------------------
    with torch.no_grad():
        Y_pred = model(X_sample)

    # -- Denormalise ------------------------------------------------------------
    Y_std  = scalers["Y_std"].to(device)
    Y_mean = scalers["Y_mean"].to(device)
    Y_true_phys = (Y_sample * Y_std) + Y_mean
    Y_pred_phys = (Y_pred   * Y_std) + Y_mean

    # Reconstruct magnitude from [Re | Im]
    n = cfg_model["output_size"] // 2   # = 400 subcarriers
    true_mag = 20 * torch.log10(
        torch.sqrt(Y_true_phys[0, :n] ** 2 + Y_true_phys[0, n:] ** 2)
    ).cpu().numpy()
    pred_mag = 20 * torch.log10(
        torch.sqrt(Y_pred_phys[0, :n] ** 2 + Y_pred_phys[0, n:] ** 2)
    ).cpu().numpy()

    # -- Plot -------------------------------------------------------------------
    import numpy as np
    freqs = np.linspace(500, 1000, n)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(freqs, true_mag, label="Ground Truth  H(f)",          color="#2196F3", linewidth=2)
    ax.plot(freqs, pred_mag, label="KKNet Prediction  H(f)", color="#F44336", linewidth=1.5, linestyle="--")

    ax.set_title(f"KKNet Demo -- THz Channel (Test Sample #{sample_idx})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel("Channel Magnitude [dB]")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.show()
    print(f"[Demo] Done -- close the plot window to exit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KKNet single-sample demo.")
    parser.add_argument("--sample", type=int, default=15,
                        help="Test-set sample index to visualise (default: 15)")
    args = parser.parse_args()

    cfg = load_config()
    run_demo(sample_idx=args.sample, config=cfg)