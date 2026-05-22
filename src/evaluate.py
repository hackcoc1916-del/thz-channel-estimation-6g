"""
src/evaluate.py

Evaluates the trained KKNet model on the held-out test set.
Calculates Normalized Mean Square Error (NMSE) and generates publication-quality plots.

Run from the project root:
    python src/evaluate.py
"""

import sys
import torch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

# -- Resolve project root --------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml
from dataset import get_dataloaders
from model import KKNet


def load_config(path: Path = PROJECT_ROOT / "configs" / "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def calculate_nmse(Y_true: torch.Tensor, Y_pred: torch.Tensor) -> float:
    """
    Normalised Mean Square Error (NMSE) in dB -- as defined in the reference paper.

    NMSE = E[ |H_pred - H_true|^2 / |H_true|^2 ]

    Returns:
        NMSE in dB (lower is better; < -10 dB is generally considered good)
    """
    error_power = torch.abs(Y_pred - Y_true) ** 2
    true_power  = torch.abs(Y_true) ** 2
    nmse = torch.mean(error_power / (true_power + 1e-10)).item()
    return 10 * np.log10(nmse)


def evaluate_model(config: dict | None = None):
    """
    Loads the test data and the trained KKNet model, computes NMSE,
    and generates evaluation plots saved to the results/ directory.
    """
    if config is None:
        config = load_config()

    cfg_paths  = config["paths"]
    cfg_model  = config["model"]
    cfg_ds     = config["dataset"]

    data_path  = PROJECT_ROOT / cfg_paths["data_dir"] / cfg_paths["dataset_file"]
    model_path = PROJECT_ROOT / cfg_paths["model_dir"] / cfg_paths["model_file"]
    results_dir = PROJECT_ROOT / cfg_paths["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*60}")
    print(f"  KKNet Evaluation")
    print(f"{'='*60}")
    print(f"  Device : {device}")

    # -- Load data --------------------------------------------------------------
    _, _, test_loader, scalers = get_dataloaders(
        data_path   = str(data_path),
        batch_size  = 256,
        val_split   = cfg_ds["val_split"],
        test_split  = cfg_ds["test_split"],
        num_workers = cfg_ds["num_workers"],
    )
    Y_mean = scalers["Y_mean"].to(device)
    Y_std  = scalers["Y_std"].to(device)

    # -- Load model -------------------------------------------------------------
    print(f"  Loading model from {model_path}...")
    model = KKNet(
        input_length = cfg_model["input_length"],
        output_size  = cfg_model["output_size"],
        dropout_1    = cfg_model["dropout_1"],
        dropout_2    = cfg_model["dropout_2"],
    ).to(device)
    model.load_state_dict(torch.load(str(model_path), map_location=device, weights_only=True))
    model.eval()

    # -- Inference --------------------------------------------------------------
    all_true, all_pred = [], []
    print("  Running inference on test set...")

    with torch.no_grad():
        for X_batch, Y_batch in test_loader:
            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device)

            predictions = model(X_batch)

            # Reverse normalisation -> physical units
            Y_true_phys = (Y_batch      * Y_std) + Y_mean
            Y_pred_phys = (predictions  * Y_std) + Y_mean

            # Reconstruct complex H(f) from [Re | Im] concatenation
            n = cfg_model["output_size"] // 2           # = 400 subcarriers
            Y_true_c = torch.complex(Y_true_phys[:, :n], Y_true_phys[:, n:])
            Y_pred_c = torch.complex(Y_pred_phys[:, :n], Y_pred_phys[:, n:])

            all_true.append(Y_true_c.cpu())
            all_pred.append(Y_pred_c.cpu())

    final_true = torch.cat(all_true, dim=0)
    final_pred = torch.cat(all_pred, dim=0)

    # -- Metrics ----------------------------------------------------------------
    nmse_db = calculate_nmse(final_true, final_pred)
    print(f"\n  [OK] NMSE on Test Set : {nmse_db:.2f} dB")
    print(f"  [OK] Test samples     : {len(final_true)}")

    # Save metric to text file
    results_txt = results_dir / "evaluation_results.txt"
    with open(results_txt, "w") as f:
        f.write(f"KKNet -- THz Channel Estimation Evaluation Results\n")
        f.write(f"{'='*50}\n")
        f.write(f"NMSE on Test Set : {nmse_db:.4f} dB\n")
        f.write(f"Test Samples     : {len(final_true)}\n")
        f.write(f"Model            : {model_path}\n")
    print(f"  [OK] Results saved to {results_txt}")

    # -- Plots ------------------------------------------------------------------
    _plot_channel_response(final_true, final_pred, results_dir, sample_indices=[0, 5, 20])
    _plot_magnitude_error_distribution(final_true, final_pred, results_dir)

    print(f"\n{'='*60}\n")
    return nmse_db, final_true, final_pred


def _plot_channel_response(
    Y_true: torch.Tensor,
    Y_pred: torch.Tensor,
    results_dir: Path,
    sample_indices: list[int] | None = None,
):
    """Plots predicted vs. ground-truth channel magnitude for several test samples."""
    if sample_indices is None:
        sample_indices = [0]

    freqs = np.linspace(500, 1000, Y_true.shape[1])   # GHz

    fig, axes = plt.subplots(1, len(sample_indices), figsize=(6 * len(sample_indices), 5), sharey=True)
    if len(sample_indices) == 1:
        axes = [axes]

    for ax, idx in zip(axes, sample_indices):
        true_mag = 20 * torch.log10(torch.abs(Y_true[idx])).numpy()
        pred_mag = 20 * torch.log10(torch.abs(Y_pred[idx])).numpy()

        ax.plot(freqs, true_mag, label="Ground Truth $H(f)$",       color="#2196F3", linewidth=2)
        ax.plot(freqs, pred_mag, label="KKNet Estimate $\\hat{H}(f)$", color="#F44336", linewidth=1.5, linestyle="--")
        ax.set_title(f"Test Sample #{idx}", fontsize=12)
        ax.set_xlabel("Frequency [GHz]")
        if idx == sample_indices[0]:
            ax.set_ylabel("Magnitude [dB]")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle("KKNet: Predicted vs. Ground-Truth Channel Transfer Function", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = results_dir / "channel_response_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  [OK] Channel response plot saved to {out}")
    plt.show()


def _plot_magnitude_error_distribution(
    Y_true: torch.Tensor,
    Y_pred: torch.Tensor,
    results_dir: Path,
):
    """Histogram of per-subcarrier magnitude errors across the test set."""
    true_mag = torch.abs(Y_true)
    pred_mag = torch.abs(Y_pred)
    rel_err  = ((pred_mag - true_mag) / (true_mag + 1e-10)).flatten().numpy()

    plt.figure(figsize=(8, 5))
    plt.hist(rel_err, bins=100, color="#4CAF50", edgecolor="white", alpha=0.85)
    plt.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Zero error")
    plt.xlabel("Relative Magnitude Error  (pred - true) / true")
    plt.ylabel("Count")
    plt.title("KKNet -- Magnitude Error Distribution (Test Set)", fontsize=13, fontweight="bold")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out = results_dir / "error_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  [OK] Error distribution plot saved to {out}")
    plt.show()


if __name__ == "__main__":
    cfg = load_config()
    evaluate_model(cfg)