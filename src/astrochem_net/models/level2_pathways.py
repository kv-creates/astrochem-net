"""
Level 2: Graph Transformer for Interstellar Formation Pathways
Models reaction networks in molecular clouds.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, global_mean_pool
from typing import Dict, List, Optional, Tuple
import math


class ReactionEncoder(nn.Module):
    """Encode reaction: reactants -> products."""

    def __init__(
        self,
        mol_embed_dim: int = 256,
        condition_dim: int = 6,
        hidden_dim: int = 512,
        n_heads: int = 8,
        n_layers: int = 4,
    ):
        super().__init__()
        self.mol_embed_dim = mol_embed_dim
        self.condition_dim = condition_dim

        # Condition encoder
        self.cond_encoder = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Reaction transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=mol_embed_dim + hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.reaction_transformer = nn.TransformerEncoder(encoder_layer, n_layers)

        # Reactant/product projection
        self.reactant_proj = nn.Linear(mol_embed_dim, mol_embed_dim)
        self.product_proj = nn.Linear(mol_embed_dim, mol_embed_dim)

    def forward(
        self,
        reactant_embeds: torch.Tensor,  # [B, n_reactants, D]
        product_embeds: torch.Tensor,   # [B, n_products, D]
        conditions: torch.Tensor,       # [B, 6]
    ) -> torch.Tensor:
        B = reactant_embeds.size(0)
        cond_emb = self.cond_encoder(conditions).unsqueeze(1)  # [B, 1, D]

        # Project reactants and products
        r_emb = self.reactant_proj(reactant_embeds)
        p_emb = self.product_proj(product_embeds)

        # Concatenate with condition
        r_cond = torch.cat([r_emb, cond_emb.expand(-1, r_emb.size(1), -1)], dim=-1)
        p_cond = torch.cat([p_emb, cond_emb.expand(-1, p_emb.size(1), -1)], dim=-1)

        # Encode reaction sequence
        seq = torch.cat([r_cond, p_cond], dim=1)
        encoded = self.reaction_transformer(seq)

        # Pool to single reaction embedding
        return encoded.mean(dim=1)


class PathwayPredictor(nn.Module):
    """Predict multi-step formation pathways."""

    def __init__(
        self,
        reaction_dim: int = 512,
        max_steps: int = 10,
        hidden_dim: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
    ):
        super().__init__()
        self.max_steps = max_steps
        self.reaction_dim = reaction_dim

        # Start/end token embeddings
        self.start_token = nn.Parameter(torch.randn(reaction_dim))
        self.end_token = nn.Parameter(torch.randn(reaction_dim))

        # Pathway transformer (autoregressive)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=reaction_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.pathway_decoder = nn.TransformerDecoder(decoder_layer, n_layers)

        # Step prediction heads
        self.step_type_head = nn.Linear(reaction_dim, 3)  # formation, destruction, isomerization
        self.reactant_head = nn.Linear(reaction_dim, reaction_dim)
        self.product_head = nn.Linear(reaction_dim, reaction_dim)
        self.rate_head = nn.Linear(reaction_dim, 1)
        self.stop_head = nn.Linear(reaction_dim, 1)

    def forward(
        self,
        target_embedding: torch.Tensor,  # [B, D] - target molecule
        initial_embeddings: torch.Tensor,  # [B, n_init, D] - initial species
        conditions: torch.Tensor,  # [B, 6]
        max_steps: Optional[int] = None,
    ) -> Dict:
        B = target_embedding.size(0)
        max_steps = max_steps or self.max_steps

        # Memory: initial species + target
        memory = torch.cat([initial_embeddings, target_embedding.unsqueeze(1)], dim=1)

        # Autoregressive generation
        pathways = []
        step_emb = self.start_token.expand(B, 1, -1)

        for step in range(max_steps):
            # Decode next step
            step_out = self.pathway_decoder(step_emb, memory)

            # Predict step properties
            step_type = self.step_type_head(step_out)
            reactants = self.reactant_head(step_out)
            products = self.product_head(step_out)
            rate = F.softplus(self.rate_head(step_out))
            stop_prob = torch.sigmoid(self.stop_head(step_out))

            pathways.append({
                "type": step_type,
                "reactants": reactants,
                "products": products,
                "rate": rate,
                "stop_prob": stop_prob,
            })

            # Next step input
            step_emb = torch.cat([step_emb, step_out], dim=1)

            # Early stopping
            if (stop_prob > 0.5).all():
                break

        return {"pathway": pathways, "n_steps": len(pathways)}

    def generate_pathway(
        self,
        target_smiles: str,
        initial_species: List[str],
        conditions: Dict,
        molecule_encoder,
        max_steps: int = 10,
    ) -> List[Dict]:
        """Generate human-readable pathway."""
        self.eval()
        with torch.no_grad():
            # Encode molecules
            target_emb = molecule_encoder(target_smiles)
            init_embs = torch.stack([molecule_encoder(s) for s in initial_species])
            cond_tensor = torch.tensor([list(conditions.values())], dtype=torch.float32)

            out = self.forward(target_emb.unsqueeze(0), init_embs.unsqueeze(0), cond_tensor, max_steps)

        # Decode embeddings back to SMILES (would need a decoder)
        return out["pathway"]


class RatePredictor(nn.Module):
    """Predict reaction rates from reaction embedding + conditions."""

    def __init__(self, reaction_dim: int = 512, condition_dim: int = 6, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(reaction_dim + condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, reaction_emb: torch.Tensor, conditions: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(torch.cat([reaction_emb, conditions], dim=-1)))


class Level2PathwayModel(nn.Module):
    """
    Level 2: Interstellar Formation Pathway Model
    Graph transformer for reaction networks in molecular clouds.
    """

    def __init__(
        self,
        molecule_encoder_dim: int = 256,
        condition_dim: int = 6,
        hidden_dim: int = 512,
        n_heads: int = 8,
        n_encoder_layers: int = 4,
        n_decoder_layers: int = 6,
        max_pathway_steps: int = 10,
    ):
        super().__init__()
        self.molecule_encoder_dim = molecule_encoder_dim

        # Reaction encoder
        self.reaction_encoder = ReactionEncoder(
            mol_embed_dim=molecule_encoder_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_encoder_layers,
        )

        # Pathway predictor
        self.pathway_predictor = PathwayPredictor(
            reaction_dim=hidden_dim,
            max_steps=max_pathway_steps,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_decoder_layers,
        )

        # Rate predictor
        self.rate_predictor = RatePredictor(
            reaction_dim=hidden_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim // 2,
        )

        # Molecule encoder (placeholder - would use Level 1 encoder)
        self.molecule_encoder = nn.Sequential(
            nn.Linear(2048, hidden_dim),  # From spectra or fingerprint
            nn.SiLU(),
            nn.Linear(hidden_dim, molecule_encoder_dim),
        )

    def forward(self, batch: Dict) -> Dict:
        # batch contains: reactants, products, conditions, rates
        reactant_embeds = self.molecule_encoder(batch["reactant_features"])
        product_embeds = self.molecule_encoder(batch["product_features"])

        reaction_emb = self.reaction_encoder(reactant_embeds, product_embeds, batch["conditions"])

        # Predict rates
        pred_rates = self.rate_predictor(reaction_emb, batch["conditions"])

        # Predict pathways to target
        target_emb = self.molecule_encoder(batch["target_features"])
        initial_embs = self.molecule_encoder(batch["initial_features"])

        pathway_out = self.pathway_predictor(target_emb, initial_embs, batch["conditions"])

        return {
            "reaction_embedding": reaction_emb,
            "predicted_rates": pred_rates,
            "pathway": pathway_out,
        }

    def predict_formation(
        self,
        target_smiles: str,
        initial_species: List[str],
        conditions: Dict,
        featurizer,
    ) -> List[Dict]:
        """Predict formation pathway for target molecule."""
        self.eval()
        with torch.no_grad():
            # Featurize molecules
            target_feat = featurizer(target_smiles)
            target_emb = self.molecule_encoder(target_feat)

            init_embs = []
            for s in initial_species:
                feat = featurizer(s)
                init_embs.append(self.molecule_encoder(feat))
            init_embs = torch.stack(init_embs)

            cond_tensor = torch.tensor([list(conditions.values())], dtype=torch.float32)

            out = self.pathway_predictor(
                target_emb.unsqueeze(0),
                init_embs.unsqueeze(0),
                cond_tensor,
            )

        return out["pathway"]


def create_level2_model(config: dict) -> Level2PathwayModel:
    return Level2PathwayModel(**config)