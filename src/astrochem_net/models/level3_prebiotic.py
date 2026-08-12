"""
Level 3: Diffusion Model for Prebiotic Molecule Discovery
Generates novel prebiotic molecules conditioned on astrochemical environment.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import math


class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal position embeddings for diffusion timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb


class ConditionEncoder(nn.Module):
    """Encode astrochemical conditions for conditional generation."""

    def __init__(self, condition_dim: int = 6, hidden_dim: int = 512, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, conditions: torch.Tensor) -> torch.Tensor:
        return self.net(conditions)


class MoleculeDiffusionModel(nn.Module):
    """
    Diffusion model in latent molecular space.
    Operates on SE(3)-equivariant molecular embeddings.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        condition_dim: int = 256,
        hidden_dim: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Condition projection
        self.cond_proj = nn.Linear(condition_dim, hidden_dim)

        # Input projection
        self.input_proj = nn.Linear(latent_dim, hidden_dim)

        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(
        self,
        z_t: torch.Tensor,      # [B, latent_dim] - noisy latent
        t: torch.Tensor,        # [B] - timestep
        condition: torch.Tensor, # [B, condition_dim] - astrochemical conditions
    ) -> torch.Tensor:
        # Embeddings
        t_emb = self.time_embed(t)
        c_emb = self.cond_proj(condition)
        z_emb = self.input_proj(z_t)

        # Combine: [B, 3, hidden_dim]
        x = torch.stack([z_emb, t_emb, c_emb], dim=1)

        # Transform
        x = self.transformer(x)

        # Predict noise (first token)
        noise_pred = self.output_proj(x[:, 0])

        return noise_pred


class PrebioticPropertyPredictor(nn.Module):
    """Predict prebiotic relevance properties from latent."""

    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 6),  # [biogenicity, stability, volatility, detectability, chirality, complexity]
        )

        self.property_names = [
            "biogenicity",      # Likelihood of being prebiotically relevant
            "stability",        # Chemical stability in ISM
            "volatility",       # Gas-phase abundance
            "detectability",    # Spectroscopic detectability
            "chirality",        # Chiral centers count
            "complexity",       # Molecular complexity
        ]

    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        props = self.net(z)
        return {name: props[:, i] for i, name in enumerate(self.property_names)}


class LatentMoleculeDecoder(nn.Module):
    """Decode latent vector to molecular graph (SMILES)."""

    def __init__(
        self,
        latent_dim: int = 256,
        max_atoms: int = 50,
        vocab_size: int = 100,  # Atom/bond types
        hidden_dim: int = 512,
        n_layers: int = 4,
    ):
        super().__init__()
        self.max_atoms = max_atoms
        self.vocab_size = vocab_size

        # Latent to sequence
        self.latent_to_seq = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim * max_atoms),
            nn.Unflatten(1, (max_atoms, hidden_dim)),
        )

        # Graph decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
        )
        self.graph_decoder = nn.TransformerDecoder(decoder_layer, n_layers)

        # Output heads
        self.atom_type_head = nn.Linear(hidden_dim, vocab_size)
        self.bond_type_head = nn.Linear(hidden_dim * 2, 4)  # single, double, triple, aromatic
        self.charge_head = nn.Linear(hidden_dim, 7)  # -3 to +3
        self.chiral_head = nn.Linear(hidden_dim, 3)  # none, R, S

    def forward(self, z: torch.Tensor) -> Dict:
        B = z.size(0)
        seq = self.latent_to_seq(z)  # [B, max_atoms, hidden_dim]

        # Self-attention for graph structure
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(self.max_atoms).to(z.device)
        decoded = self.graph_decoder(seq, seq, tgt_mask=tgt_mask)

        return {
            "atom_types": self.atom_type_head(decoded),
            "bond_types": self.bond_type_head(
                torch.cat([decoded.unsqueeze(2).expand(-1, -1, self.max_atoms, -1),
                          decoded.unsqueeze(1).expand(-1, self.max_atoms, -1, -1)], dim=-1)
            ),
            "charges": self.charge_head(decoded),
            "chirality": self.chiral_head(decoded),
        }


class Level3PrebioticModel(nn.Module):
    """
    Level 3: Prebiotic Molecule Discovery Engine
    Conditional diffusion model for discovering prebiotic molecules in specific regions.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        condition_dim: int = 6,
        hidden_dim: int = 512,
        n_diffusion_steps: int = 1000,
        max_atoms: int = 50,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_diffusion_steps = n_diffusion_steps

        # Condition encoder
        self.condition_encoder = ConditionEncoder(condition_dim, hidden_dim, latent_dim)

        # Diffusion model
        self.diffusion = MoleculeDiffusionModel(
            latent_dim=latent_dim,
            condition_dim=latent_dim,
            hidden_dim=hidden_dim,
        )

        # Property predictor
        self.property_predictor = PrebioticPropertyPredictor(latent_dim, hidden_dim // 2)

        # Decoder
        self.decoder = LatentMoleculeDecoder(
            latent_dim=latent_dim,
            max_atoms=max_atoms,
            hidden_dim=hidden_dim,
        )

        # Noise schedule
        self.register_buffer("betas", self._cosine_beta_schedule(n_diffusion_steps))
        self.register_buffer("alphas", 1.0 - self.betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(self.alphas, dim=0))
        self.register_buffer("alphas_cumprod_prev", F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0))
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(self.alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - self.alphas_cumprod))

    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def q_sample(self, z_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward diffusion: add noise to latent."""
        if noise is None:
            noise = torch.randn_like(z_0)
        sqrt_alphas = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        return sqrt_alphas * z_0 + sqrt_one_minus * noise

    def p_sample(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Reverse diffusion: denoise one step."""
        if noise is None:
            noise = torch.randn_like(z_t)

        # Predict noise
        pred_noise = self.diffusion(z_t, t, condition)

        # Compute posterior mean
        alpha_t = self.alphas[t].view(-1, 1)
        alpha_cumprod_t = self.alphas_cumprod[t].view(-1, 1)
        alpha_cumprod_prev = self.alphas_cumprod_prev[t].view(-1, 1)

        pred_z0 = (z_t - torch.sqrt(1 - alpha_cumprod_t) * pred_noise) / torch.sqrt(alpha_cumprod_t)
        pred_z0 = torch.clamp(pred_z0, -1, 1)

        mean = (
            torch.sqrt(alpha_cumprod_prev) * (1 - alpha_t) / (1 - alpha_cumprod_t) * z_t
            + torch.sqrt(alpha_t) * (1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t) * pred_z0
        )

        if t[0] > 0:
            var = (1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t) * (1 - alpha_t)
            return mean + torch.sqrt(var) * noise
        return mean

    def forward(self, batch: Dict) -> Dict:
        """Training forward pass."""
        z_0 = batch["latent"]  # [B, D] - ground truth latent (from encoder)
        conditions = batch["conditions"]  # [B, 6]

        # Encode conditions
        cond_emb = self.condition_encoder(conditions)

        # Sample timestep
        t = torch.randint(0, self.n_diffusion_steps, (z_0.size(0),), device=z_0.device)

        # Add noise
        noise = torch.randn_like(z_0)
        z_t = self.q_sample(z_0, t, noise)

        # Predict noise
        pred_noise = self.diffusion(z_t, t, cond_emb)

        # Property prediction
        props = self.property_predictor(z_0)

        return {
            "pred_noise": pred_noise,
            "true_noise": noise,
            "properties": props,
        }

    @torch.no_grad()
    def sample(
        self,
        conditions: Dict,
        n_samples: int = 10,
        n_steps: Optional[int] = None,
    ) -> List[Dict]:
        """Generate prebiotic molecules for given conditions."""
        self.eval()
        n_steps = n_steps or self.n_diffusion_steps

        # Encode conditions
        cond_tensor = torch.tensor([list(conditions.values())], dtype=torch.float32).repeat(n_samples, 1)
        cond_emb = self.condition_encoder(cond_tensor.to(next(self.parameters()).device))

        # Start from pure noise
        z = torch.randn(n_samples, self.latent_dim, device=cond_emb.device)

        # Denoise
        for t in reversed(range(n_steps)):
            t_tensor = torch.full((n_samples,), t, device=z.device, dtype=torch.long)
            z = self.p_sample(z, t_tensor, cond_emb)

        # Decode to molecules
        decoded = self.decoder(z)
        properties = self.property_predictor(z)

        results = []
        for i in range(n_samples):
            # Convert decoder output to SMILES (simplified)
            results.append({
                "latent": z[i].cpu(),
                "properties": {k: v[i].item() for k, v in properties.items()},
                "decoded": {k: v[i].cpu() for k, v in decoded.items()},
            })

        return results

    def discover_prebiotic(
        self,
        region: str,
        n_candidates: int = 100,
        min_biogenicity: float = 0.7,
    ) -> List[Dict]:
        """Discover prebiotic molecules in a specific region."""
        from astrochem_net.data.datasets import ASTROCHEMICAL_CONDITIONS
        conditions = ASTROCHEMICAL_CONDITIONS.get(region, ASTROCHEMICAL_CONDITIONS["TMC-1"])

        candidates = self.sample(conditions, n_samples=n_candidates * 2)

        # Filter by biogenicity
        filtered = [c for c in candidates if c["properties"]["biogenicity"] > min_biogenicity]
        filtered.sort(key=lambda x: x["properties"]["biogenicity"], reverse=True)

        return filtered[:n_candidates]


def create_level3_model(config: dict) -> Level3PrebioticModel:
    return Level3PrebioticModel(**config)