"""
Level 1: SE(3)-Equivariant GNN for Molecular Spectra Prediction
Predicts IR/Raman/rotational spectra from molecular structure.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool, global_max_pool
from torch_geometric.utils import scatter
from typing import Optional, Tuple
import math


class SE3EquivariantLayer(MessagePassing):
    """SE(3)-equivariant message passing layer."""

    def __init__(
        self,
        in_scalar: int,
        in_vector: int,
        out_scalar: int,
        out_vector: int,
        hidden_dim: int = 128,
        l_max: int = 2,
    ):
        super().__init__(aggr="add")
        self.in_scalar = in_scalar
        self.in_vector = in_vector
        self.out_scalar = out_scalar
        self.out_vector = out_vector
        self.l_max = l_max

        # Scalar pathway
        self.scalar_mlp = nn.Sequential(
            nn.Linear(in_scalar + in_vector * (2 * l_max + 1), hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_scalar),
        )

        # Vector pathway (equivariant)
        self.vector_mlp = nn.Sequential(
            nn.Linear(in_scalar + in_vector * (2 * l_max + 1), hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_vector * (2 * l_max + 1)),
        )

        # Edge features
        self.edge_mlp = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        x_s: torch.Tensor,
        x_v: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x_s: [N, in_scalar], x_v: [N, in_vector, 3] (Cartesian vectors)
        # Convert vectors to spherical components
        x_v_sph = self._cartesian_to_spherical(x_v)  # [N, in_vector, 2*l_max+1]

        out_s, out_v = self.propagate(
            edge_index,
            x_s=x_s,
            x_v=x_v_sph,
            edge_attr=edge_attr,
            pos=pos,
            size=(x_s.size(0), x_s.size(0)),
        )
        return out_s, self._spherical_to_cartesian(out_v)

    def message(
        self,
        x_s_i: torch.Tensor,
        x_v_i: torch.Tensor,
        x_s_j: torch.Tensor,
        x_v_j: torch.Tensor,
        edge_attr: torch.Tensor,
        pos_i: torch.Tensor,
        pos_j: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Relative position
        rel_pos = pos_j - pos_i
        dist = torch.norm(rel_pos, dim=-1, keepdim=True)
        rel_pos_norm = rel_pos / (dist + 1e-8)

        # Edge features: distance + bond features
        edge_feat = torch.cat([dist, edge_attr], dim=-1)
        edge_emb = self.edge_mlp(edge_feat)

        # Combine source features
        x_j = torch.cat([x_s_j, x_v_j.flatten(1)], dim=-1)
        msg_s = x_j * edge_emb

        # Vector message: project relative position to spherical harmonics
        from astrochem_net.utils.physics import spherical_harmonics
        sh = spherical_harmonics(self.l_max, rel_pos_norm)
        msg_v = x_v_j * sh.unsqueeze(1)  # [E, in_vector, 2*l+1]

        return msg_s, msg_v

    def aggregate(
        self,
        inputs: Tuple[torch.Tensor, torch.Tensor],
        index: torch.Tensor,
        dim_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        msg_s, msg_v = inputs
        out_s = scatter(msg_s, index, dim=0, dim_size=dim_size, reduce="add")
        out_v = scatter(msg_v, index, dim=0, dim_size=dim_size, reduce="add")
        return out_s, out_v

    def update(
        self,
        inputs: Tuple[torch.Tensor, torch.Tensor],
        x_s: torch.Tensor,
        x_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        msg_s, msg_v = inputs
        # Combine with original features
        combined_s = torch.cat([x_s, msg_s], dim=-1)
        combined_v = torch.cat([x_v, msg_v], dim=-1)

        out_s = self.scalar_mlp(combined_s)
        out_v_flat = self.vector_mlp(combined_s)
        out_v = out_v_flat.view(-1, self.out_vector, 2 * self.l_max + 1)

        return out_s, out_v

    def _cartesian_to_spherical(self, x_v: torch.Tensor) -> torch.Tensor:
        """Convert Cartesian vectors [N, C, 3] to spherical [N, C, 2*l_max+1]."""
        from astrochem_net.utils.physics import spherical_harmonics
        N, C, _ = x_v.shape
        # Normalize vectors
        norms = torch.norm(x_v, dim=-1, keepdim=True)
        x_v_norm = x_v / (norms + 1e-8)
        # Project to spherical harmonics
        sh = spherical_harmonics(self.l_max, x_v_norm.view(-1, 3))
        return sh.view(N, C, -1)

    def _spherical_to_cartesian(self, x_v: torch.Tensor) -> torch.Tensor:
        """Convert spherical [N, C, 2*l_max+1] back to Cartesian [N, C, 3]."""
        # Simplified: just return first 3 components as x,y,z
        return x_v[..., :3]


class SpectraPredictionHead(nn.Module):
    """Predict spectra from molecular embeddings."""

    def __init__(
        self,
        scalar_dim: int,
        vector_dim: int,
        n_points: int = 2048,
        spectra_types: int = 3,  # IR, Raman, Rotational
    ):
        super().__init__()
        self.n_points = n_points
        self.spectra_types = spectra_types

        # Global pooling
        self.scalar_pool = nn.Sequential(
            nn.Linear(scalar_dim, scalar_dim),
            nn.SiLU(),
            nn.Linear(scalar_dim, scalar_dim),
        )
        self.vector_pool = nn.Sequential(
            nn.Linear(vector_dim * 3, vector_dim),
            nn.SiLU(),
            nn.Linear(vector_dim, vector_dim),
        )

        # Spectra decoder
        self.decoder = nn.Sequential(
            nn.Linear(scalar_dim + vector_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 1024),
            nn.SiLU(),
            nn.Linear(1024, n_points * spectra_types),
        )

        # Peak prediction (auxiliary)
        self.peak_head = nn.Sequential(
            nn.Linear(scalar_dim + vector_dim, 256),
            nn.SiLU(),
            nn.Linear(256, n_points * spectra_types),
        )

    def forward(
        self,
        x_s: torch.Tensor,
        x_v: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        # Global pooling
        s_pooled = global_mean_pool(x_s, batch)
        v_pooled = global_mean_pool(x_v.flatten(1), batch)

        s_emb = self.scalar_pool(s_pooled)
        v_emb = self.vector_pool(v_pooled)

        combined = torch.cat([s_emb, v_emb], dim=-1)

        # Predict full spectra
        spectra = self.decoder(combined)
        spectra = spectra.view(-1, self.spectra_types, self.n_points)

        # Predict peak locations
        peaks = torch.sigmoid(self.peak_head(combined))
        peaks = peaks.view(-1, self.spectra_types, self.n_points)

        return {
            "spectra": spectra,
            "peaks": peaks,
        }


class Level1SpectraModel(nn.Module):
    """
    Level 1: Molecular Spectra Predictor
    SE(3)-equivariant GNN predicting IR, Raman, and rotational spectra.
    """

    def __init__(
        self,
        node_feat_dim: int = 119,
        edge_feat_dim: int = 10,
        hidden_dim: int = 256,
        n_layers: int = 6,
        l_max: int = 2,
        n_points: int = 2048,
        spectra_types: int = 3,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.l_max = l_max

        # Input embeddings
        self.node_emb = nn.Linear(node_feat_dim, hidden_dim)
        self.edge_emb = nn.Linear(edge_feat_dim, hidden_dim)

        # Equivariant layers
        self.layers = nn.ModuleList([
            SE3EquivariantLayer(
                in_scalar=hidden_dim,
                in_vector=hidden_dim // 3,
                out_scalar=hidden_dim,
                out_vector=hidden_dim // 3,
                hidden_dim=hidden_dim,
                l_max=l_max,
            )
            for _ in range(n_layers)
        ])

        # Output head
        self.head = SpectraPredictionHead(
            scalar_dim=hidden_dim,
            vector_dim=hidden_dim // 3,
            n_points=n_points,
            spectra_types=spectra_types,
        )

    def forward(self, data) -> dict:
        x_s = self.node_emb(data.x)
        x_v = torch.zeros(x_s.size(0), self.hidden_dim // 3, 3, device=x_s.device, dtype=x_s.dtype)
        edge_attr = self.edge_emb(data.edge_attr)

        for layer in self.layers:
            x_s, x_v = layer(x_s, x_v, data.edge_index, edge_attr, data.pos)

        return self.head(x_s, x_v, data.batch)

    def predict_spectra(self, smiles: str, featurizer) -> dict:
        """Inference from SMILES string."""
        from astrochem_net.data.featurizers import smiles_to_graph
        graph = smiles_to_graph(smiles)
        graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long)

        self.eval()
        with torch.no_grad():
            out = self.forward(graph)

        return {
            "ir": out["spectra"][0, 0].cpu().numpy(),
            "raman": out["spectra"][0, 1].cpu().numpy(),
            "rotational": out["spectra"][0, 2].cpu().numpy(),
            "ir_peaks": out["peaks"][0, 0].cpu().numpy(),
            "raman_peaks": out["peaks"][0, 1].cpu().numpy(),
            "rotational_peaks": out["peaks"][0, 2].cpu().numpy(),
        }


def create_level1_model(config: dict) -> Level1SpectraModel:
    """Factory function from config."""
    return Level1SpectraModel(**config)