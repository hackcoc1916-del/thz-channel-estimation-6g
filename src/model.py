"""
src/model.py

Defines the KKNet (Kramers-Kronig Network) architecture.

A 1D Convolutional Neural Network designed to replace the computationally
expensive Kramers-Kronig mathematical integration. It maps time-domain
intensity waveforms I(t) directly to the complex frequency-domain channel
transfer function H(f) for THz MIMO-FDM systems.

Architecture:
    Feature Extractor : 3 x (Conv1D -> BatchNorm -> ReLU -> MaxPool)
    Regressor         : 2 x (Linear -> BatchNorm -> ReLU -> Dropout) -> Linear
"""

import torch
import torch.nn as nn


class KKNet(nn.Module):
    """
    Kramers-Kronig Network (KKNet) -- 1D CNN for THz channel estimation.

    Replaces Kramers-Kronig dispersion integrals with a learned mapping
    from time-domain intensity to the complex frequency-domain channel.

    Args:
        input_length (int) : Number of time steps in the input I(t) waveform.
        output_size  (int) : Total output features (400 Real + 400 Imaginary subcarriers).
        dropout_1    (float): Dropout probability after the first FC layer.
        dropout_2    (float): Dropout probability after the second FC layer.
    """

    def __init__(
        self,
        input_length: int   = 1000,
        output_size:  int   = 800,
        dropout_1:    float = 0.3,
        dropout_2:    float = 0.2,
    ):
        super(KKNet, self).__init__()

        # -- Feature Extractor: 1D Convolutions --------------------------------
        # 1D CNNs act as learned filters detecting phase shifts, NLoS echoes,
        # and water-vapor absorption signatures in the sub-picosecond pulse.
        self.feature_extractor = nn.Sequential(
            # Block 1 -- broad receptive field to capture pulse envelope
            nn.Conv1d(in_channels=1,  out_channels=32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            # Block 2 -- medium features: echo timing & dispersion
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            # Block 3 -- fine features: subcarrier-level amplitude variations
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )

        # Compute flattened size dynamically -- safe against future input changes
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_length)
            self._flat_size = self.feature_extractor(dummy).numel()

        # -- Regressor: Fully Connected Layers ---------------------------------
        # Maps extracted delay/dispersion features to H(f) in frequency domain.
        self.regressor = nn.Sequential(
            nn.Flatten(),

            nn.Linear(self._flat_size, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_1),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_2),

            # Linear output -- H(f) values can be negative or positive
            nn.Linear(512, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x : Input tensor of shape (Batch, 1, Time_Steps)

        Returns:
            Output tensor of shape (Batch, Output_Size)
                -> first half = Re[H(f)], second half = Im[H(f)]
        """
        return self.regressor(self.feature_extractor(x))


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing KKNet on {device}...")

    model = KKNet(input_length=1000, output_size=800).to(device)

    dummy_batch = torch.randn(16, 1, 1000).to(device)
    out = model(dummy_batch)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Input  shape : {dummy_batch.shape}")
    print(f"  Output shape : {out.shape}")
    print(f"  Trainable parameters : {total_params:,}")