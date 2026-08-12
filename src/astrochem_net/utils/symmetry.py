"""
Symmetry and Equivariance Utilities
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional
import math


class TensorProduct(nn.Module):
    """Equivariant tensor product for SE(3) representations."""

    def __init__(self, irreps_in1: List[Tuple[int, int]], irreps_in2: List[Tuple[int, int]], irreps_out: List[Tuple[int, int]]):
        """
        irreps: List of (mul, l) where mul=multiplicity, l=degree
        """
        super().__init__()
        self.irreps_in1 = irreps_in1
        self.irreps_in2 = irreps_in2
        self.irreps_out = irreps_out
        self.weight = nn.Parameter(torch.randn(sum(m for m, _ in irreps_out),
                                                sum(m for m, _ in irreps_in1),
                                                sum(m for m, _ in irreps_in2)))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # Simplified: just linear combination for now
        # Full implementation would use Clebsch-Gordan coefficients
        batch = x1.shape[0]
        x1_flat = x1.view(batch, -1)
        x2_flat = x2.view(batch, -1)
        combined = torch.einsum("bi,bj->bij", x1_flat, x2_flat).view(batch, -1)
        return combined @ self.weight.T


def get_clebsch_gordan(l1: int, l2: int, l3: int) -> torch.Tensor:
    """Get Clebsch-Gordan coefficients for coupling l1 x l2 -> l3."""
    # Placeholder - would use sympy or precomputed tables
    dim = (2 * l1 + 1) * (2 * l2 + 1)
    return torch.eye(dim)[:2 * l3 + 1]


class SphericalTensor(nn.Module):
    """Wrapper for spherical tensor operations."""

    def __init__(self, irreps: List[Tuple[int, int]]):
        super().__init__()
        self.irreps = irreps
        self.dim = sum(m * (2 * l + 1) for m, l in irreps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def rotate(self, x: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """Apply rotation to spherical tensor components."""
        # Decompose by irreps, apply Wigner-D matrices
        out = []
        idx = 0
        for mul, l in self.irreps:
            dim = 2 * l + 1
            for m in range(mul):
                component = x[..., idx:idx + dim]
                D = wigner_d_matrix(l, R)
                rotated = component @ D.T
                out.append(rotated)
                idx += dim
        return torch.cat(out, dim=-1)


def wigner_d_matrix(l: int, R: torch.Tensor) -> torch.Tensor:
    """Wigner D-matrix for rotation R (SO(3) -> SU(2) rep)."""
    dim = 2 * l + 1
    # Simplified: identity for now
    return torch.eye(dim, device=R.device, dtype=R.dtype).expand(R.shape[0], dim, dim)


def decompose_tensor_product(irreps1: List[Tuple[int, int]], irreps2: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Decompose tensor product of two irrep lists."""
    result = {}
    for m1, l1 in irreps1:
        for m2, l2 in irreps2:
            for l3 in range(abs(l1 - l2), l1 + l2 + 1):
                result[(m1 * m2, l3)] = result.get((m1 * m2, l3), 0) + m1 * m2
    return [(mul, l) for (mul, l), count in result.items() if count > 0]


class NormEquivariant(nn.Module):
    """Norm-preserving equivariant layer."""

    def __init__(self, irreps: List[Tuple[int, int]]):
        super().__init__()
        self.irreps = irreps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize each irrep component separately
        out = []
        idx = 0
        for mul, l in self.irreps:
            dim = 2 * l + 1
            for m in range(mul):
                component = x[..., idx:idx + dim]
                norm = torch.norm(component, dim=-1, keepdim=True)
                out.append(component / (norm + 1e-8))
                idx += dim
        return torch.cat(out, dim=-1)


def symmetric_tensor_product(x: torch.Tensor, y: torch.Tensor, l_max: int) -> torch.Tensor:
    """Symmetric tensor product up to degree l_max."""
    # Compute outer product and project to symmetric traceless tensors
    batch = x.shape[0]
    outer = torch.einsum("bi,bj->bij", x, y)
    # Symmetrize
    sym = 0.5 * (outer + outer.transpose(-1, -2))
    return sym.view(batch, -1)


def invariant_polynomials(positions: torch.Tensor, max_degree: int = 4) -> torch.Tensor:
    """
    Generate rotation-invariant polynomials from atomic positions.
    positions: [N, 3] atomic coordinates
    Returns: invariant features
    """
    N = positions.shape[0]
    invs = []

    # Pairwise distances (degree 2)
    for i in range(N):
        for j in range(i + 1, N):
            d = torch.norm(positions[i] - positions[j])
            invs.append(d**2)

    # Triple products (degree 3)
    if max_degree >= 3:
        for i in range(N):
            for j in range(i + 1, N):
                for k in range(j + 1, N):
                    v1 = positions[i] - positions[j]
                    v2 = positions[i] - positions[k]
                    vol = torch.abs(torch.dot(v1, torch.cross(v2, v1)))
                    invs.append(vol)

    # Quadruple products (degree 4)
    if max_degree >= 4:
        for i in range(N):
            for j in range(i + 1, N):
                for k in range(j + 1, N):
                    for l in range(k + 1, N):
                        # Cayley-Menger determinant for volume
                        pass

    return torch.tensor(invs, device=positions.device)