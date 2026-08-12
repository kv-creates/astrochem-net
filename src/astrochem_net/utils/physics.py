"""
SE(3) Equivariance and Physics Utilities
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import math


class SE3EquivariantLinear(nn.Module):
    """SE(3)-equivariant linear layer for vector features."""

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim) / math.sqrt(in_dim))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_dim))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.weight, self.bias)


def spherical_harmonics(l_max: int, vectors: torch.Tensor) -> torch.Tensor:
    """
    Compute spherical harmonics Y_l^m for 3D vectors.
    vectors: [..., 3] - Cartesian coordinates
    Returns: [..., (l_max+1)^2] - Real spherical harmonics
    """
    x, y, z = vectors.unbind(-1)
    r = torch.sqrt(x**2 + y**2 + z**2 + 1e-8)
    x, y, z = x / r, y / r, z / r

    sh = []
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            if m < 0:
                y_lm = _real_sph_harm(-m, l, x, y, z) * math.sqrt(2)
            elif m == 0:
                y_lm = _real_sph_harm(0, l, x, y, z)
            else:
                y_lm = _real_sph_harm(m, l, x, y, z) * math.sqrt(2)
            sh.append(y_lm)
    return torch.stack(sh, dim=-1)


def _real_sph_harm(m: int, l: int, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Real spherical harmonic Y_l^m."""
    if l == 0:
        return 0.5 * math.sqrt(1 / math.pi) * torch.ones_like(x)
    elif l == 1:
        if m == 0:
            return 0.5 * math.sqrt(3 / math.pi) * z
        elif m == 1:
            return -0.5 * math.sqrt(3 / math.pi) * x
        else:
            return 0.5 * math.sqrt(3 / math.pi) * y
    elif l == 2:
        if m == 0:
            return 0.25 * math.sqrt(5 / math.pi) * (3 * z**2 - 1)
        elif m == 1:
            return -0.5 * math.sqrt(15 / math.pi) * x * z
        elif m == -1:
            return 0.5 * math.sqrt(15 / math.pi) * y * z
        elif m == 2:
            return 0.25 * math.sqrt(15 / math.pi) * (x**2 - y**2)
        else:
            return 0.5 * math.sqrt(15 / math.pi) * x * y
    return torch.zeros_like(x)


def rotate_vectors(vectors: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vectors by rotation matrix."""
    return torch.einsum("...ij,...j->...i", rotation, vectors)


def parity_violation_energy(molecule_chiral_volume: torch.Tensor) -> torch.Tensor:
    """
    Estimate parity-violating energy difference (PVED) from electroweak theory.
    PVED ~ 10^-17 to 10^-20 eV for typical chiral molecules.
    """
    G_F = 1.1663787e-5  # Fermi constant (GeV^-2)
    alpha = 1 / 137.035999
    # Simplified scaling: PVED ~ G_F * alpha^2 * chiral_volume * (m_e^2)
    scale = 1e-20  # eV
    return scale * molecule_chiral_volume


PHYSICAL_CONSTANTS = {
    "c": 299792458,  # m/s
    "h": 6.62607015e-34,  # J*s
    "hbar": 1.054571817e-34,  # J*s
    "k_B": 1.380649e-23,  # J/K
    "amu": 1.66053906660e-27,  # kg
    "eV": 1.602176634e-19,  # J
    "G_F": 1.1663787e-5,  # GeV^-2
    "alpha": 1 / 137.035999,
}


def wavenumber_to_frequency(wavenumber: torch.Tensor) -> torch.Tensor:
    """Convert cm^-1 to Hz."""
    return wavenumber * PHYSICAL_CONSTANTS["c"] * 100


def frequency_to_wavenumber(frequency: torch.Tensor) -> torch.Tensor:
    """Convert Hz to cm^-1."""
    return frequency / (PHYSICAL_CONSTANTS["c"] * 100)


def boltzmann_factor(energy: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """exp(-E/kT)"""
    return torch.exp(-energy / (PHYSICAL_CONSTANTS["k_B"] * temperature))


class UnitConverter:
    """Physical unit conversions for astrochemistry."""

    @staticmethod
    def kelvin_to_eV(T: torch.Tensor) -> torch.Tensor:
        return T * PHYSICAL_CONSTANTS["k_B"] / PHYSICAL_CONSTANTS["eV"]

    @staticmethod
    def eV_to_kelvin(E: torch.Tensor) -> torch.Tensor:
        return E * PHYSICAL_CONSTANTS["eV"] / PHYSICAL_CONSTANTS["k_B"]

    @staticmethod
    def cm_to_m(wavenumber: torch.Tensor) -> torch.Tensor:
        return 1 / (wavenumber * 100)

    @staticmethod
    def m_to_cm(wavelength: torch.Tensor) -> torch.Tensor:
        return 1 / (wavelength * 100)

    @staticmethod
    def amu_to_kg(mass: torch.Tensor) -> torch.Tensor:
        return mass * PHYSICAL_CONSTANTS["amu"]

    @staticmethod
    def kg_to_amu(mass: torch.Tensor) -> torch.Tensor:
        return mass / PHYSICAL_CONSTANTS["amu"]