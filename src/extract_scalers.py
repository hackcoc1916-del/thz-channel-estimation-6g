import torch
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from dataset import get_dataloaders

def extract():
    print("Extracting scalers...")
    _, _, _, scalers = get_dataloaders(
        data_path=str(PROJECT_ROOT / "data" / "processed" / "thz_dataset.pt"),
        batch_size=1
    )
    save_path = PROJECT_ROOT / "saved_models" / "scalers.pt"
    torch.save(scalers, save_path)
    print(f"Scalers saved to {save_path}")

if __name__ == "__main__":
    extract()
