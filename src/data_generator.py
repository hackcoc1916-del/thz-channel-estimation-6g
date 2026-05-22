"""
src/data_generator.py

Simulates the THz MIMO-FDM channel environment to generate
the time-domain intensity I(t) and the frequency-domain channel H(f).
Optimised for GPU acceleration via vectorised PyTorch operations.

Physics Reference:
    - Water vapour absorption modelled via Gaussian absorption peaks at
      0.56 THz, 0.75 THz, and 0.988 THz (scaled by humidity factor).
    - NLoS reflections computed using Fresnel reflection coefficients
      and a surface roughness scattering term (Beckmann model).

Run from the project root:
    python src/data_generator.py
"""

import os
import sys
import yaml
import torch
from pathlib import Path
from tqdm import tqdm

# -- Resolve project root --------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def load_config(path: Path = PROJECT_ROOT / "configs" / "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# -- Physical Constants ----------------------------------------------------------
C        = 3e8                     # Speed of light (m/s)
D_REF    = 15.0                    # Link distance (m)
F_MIN    = 500e9                   # Lower frequency bound (500 GHz)
F_MAX    = 1000e9                  # Upper frequency bound (1 THz)
N_SUBC   = 400                     # Number of FDM subcarriers
L_PATHS  = 10                      # Number of NLoS multipath components
SIGMA_R  = 0.088e-3                # Surface roughness RMS height (m)
N_R      = complex(2.24, -0.025)   # Complex refractive index of indoor material
TIME_STEPS = 1000
T_MIN    = -10e-12                 # Start of observation window (ps)
T_MAX    =  50e-12                 # End of observation window (ps)


def get_k_abs(f_hz: torch.Tensor, humidity_factor: torch.Tensor) -> torch.Tensor:
    """
    Computes the frequency-dependent water vapour absorption coefficient k_abs(f).

    Models three major THz absorption lines at 0.56, 0.75, and 0.988 THz.
    Humidity factor scales peak absorption (1.0 = dry, 5.0 = humid).

    Args:
        f_hz           : Frequency grid, shape (subcarriers,) or (batch, subcarriers).
        humidity_factor: Per-sample humidity scalar, shape (batch, 1).

    Returns:
        k_abs in m-^1, shape (batch, subcarriers).
    """
    f_thz = f_hz / 1e12
    base  = 0.002

    peak1 = 0.020 * torch.exp(-((f_thz - 0.560) / 0.005) ** 2)
    peak2 = 0.015 * torch.exp(-((f_thz - 0.750) / 0.006) ** 2)
    peak3 = 0.020 * torch.exp(-((f_thz - 0.988) / 0.007) ** 2)

    k_abs_cm = base + (peak1 + peak2 + peak3) * humidity_factor
    return k_abs_cm * 100   # Convert cm-^1 -> m-^1


def generate_batch(batch_size: int, device: torch.device):
    """
    Generates one batch of (I(t), H(f)) pairs entirely in GPU VRAM.

    Returns:
        I_t : Time-domain intensity waveform, shape (batch, TIME_STEPS).
        H_f : Complex channel transfer function, shape (batch, N_SUBC).
    """
    f = torch.linspace(F_MIN, F_MAX, N_SUBC,    device=device)
    t = torch.linspace(T_MIN, T_MAX, TIME_STEPS, device=device)

    # Randomise humidity (simulates weather / indoor AC variation)
    humidity_factors = torch.empty(batch_size, 1, device=device).uniform_(1.0, 5.0)

    # -- LoS Attenuation: alpha0(f) -------------------------------------------------
    # alpha0(f) = (c / 4pifD) . exp(-k_abs(f) . D / 2)
    k_abs          = get_k_abs(f.unsqueeze(0), humidity_factors)   # (B, F)
    free_space_att = C / (4 * torch.pi * f.unsqueeze(0) * D_REF)   # (B, F)
    alpha_0        = free_space_att * torch.exp(-k_abs * D_REF / 2)

    # -- NLoS Reflection Coefficients: Gammal(f) ------------------------------------
    gamma_l      = torch.empty(batch_size, L_PATHS, 1, device=device).uniform_(0.1, torch.pi / 2 - 0.1)
    sin_gamma    = torch.sin(gamma_l)
    sin_gamma_p  = sin_gamma / N_R
    cos_gamma_p  = torch.sqrt(1 - sin_gamma_p ** 2)
    cos_gamma    = torch.cos(gamma_l)

    term1  = (cos_gamma   - N_R * cos_gamma_p) / (cos_gamma   + N_R * cos_gamma_p)
    term2  = (cos_gamma_p - N_R * cos_gamma)   / (cos_gamma_p + N_R * cos_gamma)
    Gamma_l = 0.5 * (term1 + term2)                                 # (B, L, 1)

    # -- NLoS Attenuation: alphal(f) ------------------------------------------------
    # Beckmann surface scattering: exp(-8pi^2f^2sigmar^2cos^2gammal / c^2)
    roughness = torch.exp(
        -8 * torch.pi ** 2
        * f.unsqueeze(0).unsqueeze(0) ** 2
        * SIGMA_R ** 2
        * cos_gamma ** 2
        / C ** 2
    )                                                                # (B, L, F)
    alpha_l = torch.abs(Gamma_l) * alpha_0.unsqueeze(1) * roughness # (B, L, F)

    # -- Channel Transfer Function: H(f) ----------------------------------------
    tau_0 = torch.full((batch_size, 1),       50e-9, device=device)   # LoS delay
    tau_l = torch.empty(batch_size, L_PATHS, device=device).uniform_(50e-9, 55e-9)

    H_f = torch.zeros(batch_size, N_SUBC, dtype=torch.complex64, device=device)

    # LoS contribution
    phase_0 = -2 * torch.pi * f * tau_0
    H_f += torch.complex(alpha_0 * torch.cos(phase_0),
                         alpha_0 * torch.sin(phase_0))

    # NLoS contributions
    for l in range(L_PATHS):
        phase_l = -2 * torch.pi * f.unsqueeze(0) * tau_l[:, l].unsqueeze(1)
        H_f += torch.complex(alpha_l[:, l, :] * torch.cos(phase_l),
                             alpha_l[:, l, :] * torch.sin(phase_l))

    # -- Time-Domain Intensity Waveform: I(t) -----------------------------------
    tau_pulse  = 2e-12   # 2 ps Gaussian pulse width
    pulse_base = torch.exp(-(t / tau_pulse) ** 2) * torch.cos(2 * torch.pi * 0.75e12 * t)

    r_t = alpha_0.mean(dim=1, keepdim=True) * pulse_base.unsqueeze(0)

    for l in range(L_PATHS):
        rel_delay = (tau_l[:, l] - tau_0.squeeze()).unsqueeze(1)  # (B, 1)
        d_t       = t.unsqueeze(0) - rel_delay                    # (B, T)
        mean_al   = alpha_l[:, l, :].mean(dim=1, keepdim=True)
        r_t += mean_al * torch.exp(-(d_t / (tau_pulse * 1.5)) ** 2) * torch.cos(2 * torch.pi * 0.75e12 * d_t)

    # Add Local Oscillator -> I(t) = |r(t) + A.e^(jpiBt)|^2
    u = 4.0
    A = u * torch.amax(torch.abs(r_t), dim=1, keepdim=True)
    B = F_MAX - F_MIN
    lo_phase  = torch.pi * B * t.unsqueeze(0)
    lo_signal = A * torch.complex(torch.cos(lo_phase), torch.sin(lo_phase))
    I_t       = torch.abs(r_t.to(torch.complex64) + lo_signal) ** 2

    return I_t, H_f


def generate_full_dataset(config: dict | None = None):
    """
    Orchestrates batch generation and saves the complete dataset to disk.

    Dataset layout:
        X          : (N, TIME_STEPS)  -- normalised intensity I(t)
        Y          : (N, 2.N_SUBC)   -- [Re H(f) | Im H(f)]
        frequencies: (N_SUBC,)       -- frequency grid in Hz
        time_steps : (TIME_STEPS,)   -- time grid in seconds
    """
    if config is None:
        config = load_config()

    total_samples = config["dataset"]["total_samples"]
    batch_size    = config["dataset"]["generation_batch_size"]
    cfg_paths     = config["paths"]

    save_dir  = PROJECT_ROOT / cfg_paths["data_dir"]
    save_path = save_dir / cfg_paths["dataset_file"]
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*60}")
    print(f"  THz Dataset Generation")
    print(f"{'='*60}")
    print(f"  Device         : {device}")
    print(f"  Total samples  : {total_samples:,}")
    print(f"  Batch size     : {batch_size}")
    print(f"  Save path      : {save_path}")
    print(f"{'='*60}\n")

    all_I_t, all_H_f = [], []
    num_batches = total_samples // batch_size

    with torch.no_grad():
        for _ in tqdm(range(num_batches), desc="Generating batches"):
            I_t_batch, H_f_batch = generate_batch(batch_size, device)
            all_I_t.append(I_t_batch.cpu())
            all_H_f.append(H_f_batch.cpu())

    X_data        = torch.cat(all_I_t, dim=0)
    Y_data_complex = torch.cat(all_H_f, dim=0)

    # Split complex H(f) into real + imaginary for neural network output
    Y_data = torch.cat((Y_data_complex.real, Y_data_complex.imag), dim=1)

    dataset_dict = {
        "X"          : X_data,
        "Y"          : Y_data,
        "frequencies": torch.linspace(F_MIN, F_MAX, N_SUBC),
        "time_steps" : torch.linspace(T_MIN, T_MAX, TIME_STEPS),
    }
    torch.save(dataset_dict, str(save_path))

    print(f"\n  [OK] Dataset saved to {save_path}")
    print(f"  [OK] X shape  (I(t))     : {X_data.shape}")
    print(f"  [OK] Y shape  ([Re|Im] H): {Y_data.shape}")
    print(f"  [OK] File size           : {save_path.stat().st_size / 1e6:.1f} MB\n")


if __name__ == "__main__":
    cfg = load_config()
    generate_full_dataset(cfg)