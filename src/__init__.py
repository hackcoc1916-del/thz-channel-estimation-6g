"""THz channel estimation package -- KKNet."""
"""
src/__init__.py

Source package for THz Broadband Channel Characterisation & Estimation.
Implements KKNet: a 1D CNN that replaces Kramers-Kronig dispersion integrals
with a learned mapping from time-domain intensity to complex H(f).
"""

__version__ = "1.0.0"
__author__  = "THz Channel Estimation Team"

from .model         import KKNet
from .dataset       import THzChannelDataset, get_dataloaders
from .data_generator import generate_batch, generate_full_dataset

__all__ = [
    "KKNet",
    "THzChannelDataset",
    "get_dataloaders",
    "generate_batch",
    "generate_full_dataset",
]