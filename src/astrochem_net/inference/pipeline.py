"""
Unified Inference Pipeline for All Levels
"""

import torch
from typing import Dict, List, Optional, Union
from pathlib import Path

from astrochem_net.models.level1_spectra import Level1SpectraModel
from astrochem_net.models.level2_pathways import Level2PathwayModel
from astrochem_net.models.level3_prebiotic import Level3PrebioticModel
from astrochem_net.models.level4_chirality import ChiralityOriginModel
from astrochem_net.data.featurizers import MolecularFeaturizer, smiles_to_graph
from astrochem_net.data.datasets import AstrochemicalConditions, ASTROCHEMICAL_CONDITIONS


class AstroChemNet:
    """
    Unified interface for all four levels of AstroChem-Net.
    """

    LEVEL_CONFIGS = {
        1: {
            "model_class": Level1SpectraModel,
            "checkpoint": "level1_spectra.pt",
            "default_config": {
                "node_feat_dim": 119,
                "edge_feat_dim": 10,
                "hidden_dim": 256,
                "n_layers": 6,
                "l_max": 2,
                "n_points": 2048,
                "spectra_types": 3,
            },
        },
        2: {
            "model_class": Level2PathwayModel,
            "checkpoint": "level2_pathways.pt",
            "default_config": {
                "molecule_encoder_dim": 256,
                "condition_dim": 6,
                "hidden_dim": 512,
                "n_heads": 8,
                "n_encoder_layers": 4,
                "n_decoder_layers": 6,
                "max_pathway_steps": 10,
            },
        },
        3: {
            "model_class": Level3PrebioticModel,
            "checkpoint": "level3_prebiotic.pt",
            "default_config": {
                "latent_dim": 256,
                "condition_dim": 6,
                "hidden_dim": 512,
                "n_diffusion_steps": 1000,
                "max_atoms": 50,
            },
        },
        4: {
            "model_class": ChiralityOriginModel,
            "checkpoint": "level4_chirality.pt",
            "default_config": {
                "mol_descriptor_dim": 20,
                "stellar_param_dim": 6,
                "grain_param_dim": 5,
                "cloud_param_dim": 7,
                "auto_param_dim": 4,
                "hidden_dim": 512,
                "n_mechanisms": 5,
            },
        },
    }

    def __init__(self, checkpoint_dir: Optional[str] = None, device: str = "auto"):
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.device = torch.device("cuda" if torch.cuda.is_available() and device != "cpu" else "cpu")
        self.models = {}
        self.featurizer = MolecularFeaturizer()
        self.condition_encoder = AstrochemicalConditions()

    def load_level(self, level: int, config: Optional[Dict] = None) -> None:
        """Load a specific level model."""
        if level not in self.LEVEL_CONFIGS:
            raise ValueError(f"Invalid level: {level}. Must be 1-4.")

        level_config = self.LEVEL_CONFIGS[level]
        model_config = config or level_config["default_config"]

        model = level_config["model_class"](**model_config).to(self.device)
        model.eval()

        # Load checkpoint if available
        if self.checkpoint_dir:
            ckpt_path = self.checkpoint_dir / level_config["checkpoint"]
            if ckpt_path.exists():
                state_dict = torch.load(ckpt_path, map_location=self.device)
                model.load_state_dict(state_dict)
                print(f"Loaded Level {level} checkpoint from {ckpt_path}")
            else:
                print(f"Warning: No checkpoint found at {ckpt_path}, using random weights")

        self.models[level] = model

    def get_model(self, level: int):
        """Get loaded model, loading if necessary."""
        if level not in self.models:
            self.load_level(level)
        return self.models[level]

    # ==================== Level 1: Spectra ====================
    def predict_spectra(self, smiles: str) -> Dict:
        """Predict IR, Raman, and rotational spectra from SMILES."""
        model = self.get_model(1)
        graph = smiles_to_graph(smiles)
        graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long, device=self.device)
        graph.x = graph.x.to(self.device)
        graph.edge_index = graph.edge_index.to(self.device)
        graph.edge_attr = graph.edge_attr.to(self.device)
        graph.pos = graph.pos.to(self.device)

        with torch.no_grad():
            out = model(graph)

        wavenumbers = torch.linspace(0, 4000, 2048).cpu().numpy()
        return {
            "smiles": smiles,
            "wavenumbers": wavenumbers,
            "ir": out["spectra"][0, 0].cpu().numpy(),
            "raman": out["spectra"][0, 1].cpu().numpy(),
            "rotational": out["spectra"][0, 2].cpu().numpy(),
            "ir_peaks": out["peaks"][0, 0].cpu().numpy(),
            "raman_peaks": out["peaks"][0, 1].cpu().numpy(),
            "rotational_peaks": out["peaks"][0, 2].cpu().numpy(),
        }

    # ==================== Level 2: Pathways ====================
    def predict_formation(
        self,
        target_smiles: str,
        initial_species: List[str],
        conditions: Union[str, Dict] = "TMC-1",
    ) -> List[Dict]:
        """Predict formation pathway for target molecule."""
        model = self.get_model(2)

        if isinstance(conditions, str):
            conditions = ASTROCHEMICAL_CONDITIONS.get(conditions, ASTROCHEMICAL_CONDITIONS["TMC-1"])

        # Featurize
        target_feat = self.featurizer(target_smiles)
        init_feats = [self.featurizer(s) for s in initial_species]

        # Use Level 1 encoder for molecule embeddings (simplified)
        level1 = self.get_model(1)
        with torch.no_grad():
            target_graph = smiles_to_graph(target_smiles)
            target_graph.batch = torch.zeros(target_graph.x.size(0), dtype=torch.long)
            target_emb = level1.node_emb(target_graph.x.to(self.device)).mean(0, keepdim=True)

            init_embs = []
            for s in initial_species:
                g = smiles_to_graph(s)
                g.batch = torch.zeros(g.x.size(0), dtype=torch.long)
                emb = level1.node_emb(g.x.to(self.device)).mean(0, keepdim=True)
                init_embs.append(emb)
            init_embs = torch.cat(init_embs, dim=0)

        cond_tensor = torch.tensor([list(conditions.values())], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            out = model.pathway_predictor(target_emb, init_embs.unsqueeze(0), cond_tensor)

        return out["pathway"]

    # ==================== Level 3: Prebiotic Discovery ====================
    def discover_prebiotic(
        self,
        region: str = "Sgr B2",
        n_candidates: int = 50,
        min_biogenicity: float = 0.5,
    ) -> List[Dict]:
        """Discover prebiotic molecules in a specific region."""
        model = self.get_model(3)
        return model.discover_prebiotic(region, n_candidates, min_biogenicity)

    # ==================== Level 4: Chirality Origins ====================
    def predict_chirality_origin(
        self,
        molecule: str,
        region: str = "IRAS 16293-2422",
        mechanisms: Optional[List[str]] = None,
    ) -> Dict:
        """Predict enantiomeric excess origin for a chiral molecule in a region."""
        model = self.get_model(4)
        return model.predict_chirality_origin(molecule, region, mechanisms)

    def predict_chirality_batch(
        self,
        molecules: List[str],
        region: str = "IRAS 16293-2422",
    ) -> List[Dict]:
        """Batch chirality prediction."""
        return [self.predict_chirality_origin(mol, region) for mol in molecules]

    # ==================== Unified Analysis ====================
    def full_analysis(
        self,
        molecule: str,
        region: str = "IRAS 16293-2422",
    ) -> Dict:
        """Run all four levels for a molecule."""
        results = {
            "molecule": molecule,
            "region": region,
        }

        # Level 1: Spectra
        try:
            results["spectra"] = self.predict_spectra(molecule)
        except Exception as e:
            results["spectra"] = {"error": str(e)}

        # Level 2: Formation (simplified)
        try:
            results["formation"] = self.predict_formation(
                molecule, ["H", "C", "N", "O", "CO", "H2"], region
            )
        except Exception as e:
            results["formation"] = {"error": str(e)}

        # Level 3: Prebiotic context
        try:
            results["prebiotic_context"] = self.discover_prebiotic(region, n_candidates=10)
        except Exception as e:
            results["prebiotic_context"] = {"error": str(e)}

        # Level 4: Chirality
        try:
            results["chirality"] = self.predict_chirality_origin(molecule, region)
        except Exception as e:
            results["chirality"] = {"error": str(e)}

        return results


def load_astrochem_net(checkpoint_dir: str = None, **kwargs) -> AstroChemNet:
    """Factory function to load the full model."""
    return AstroChemNet(checkpoint_dir=checkpoint_dir, **kwargs)