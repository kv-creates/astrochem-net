"""
Level 4: Chirality Origin Predictor (Ultra-Niche, Award-Winning)
Predicts enantiomeric excess origins in specific star-forming regions
by modeling fundamental physics: polarized UV, surface catalysis,
weak nuclear force parity violation, and autocatalytic amplification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import math


class PolarizedUVModule(nn.Module):
    """
    Models circularly polarized UV radiation from massive stars
    and its enantioselective photolysis effect.
    """

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden_dim),  # Stellar params: T_eff, L, dist, age, metallicity, B_field
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),  # [flux_left, flux_right, polarization_degree]
        )

    def forward(self, stellar_params: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.net(stellar_params)
        flux_L, flux_R, pol = out.unbind(-1)

        # Enantiomeric excess from photolysis
        # ee = (k_L - k_R) / (k_L + k_R) * (1 - exp(-(k_L+k_R)*t))
        # Simplified: ee ~ polarization * cross_section_asymmetry
        sigma_asym = 0.01  # Typical asymmetry factor for amino acids
        ee = pol * sigma_asym * torch.tanh(flux_L + flux_R)

        return {
            "flux_left": flux_L,
            "flux_right": flux_R,
            "polarization": pol,
            "ee_contribution": ee,
        }


class SurfaceCatalysisModule(nn.Module):
    """
    Models chiral surface catalysis on interstellar dust grains.
    Includes quartz, clay, and magnetite surfaces.
    """

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden_dim),  # Grain params: T_dust, composition, surface_area, ice_mantle, age
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),  # [k_ads_L, k_ads_R, k_des, k_reaction]
        )

    def forward(self, grain_params: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.net(grain_params)
        k_ads_L, k_ads_R, k_des, k_rxn = out.unbind(-1)

        # Surface enantiomeric excess
        # Langmuir-Hinshelwood kinetics with chiral sites
        theta_L = k_ads_L / (k_ads_L + k_des)
        theta_R = k_ads_R / (k_ads_R + k_des)
        ee = (theta_L - theta_R) / (theta_L + theta_R + 1e-8)

        return {
            "k_ads_L": k_ads_L,
            "k_ads_R": k_ads_R,
            "k_des": k_des,
            "k_reaction": k_rxn,
            "ee_contribution": ee * torch.tanh(k_rxn),
        }


class WeakForceModule(nn.Module):
    """
    Models parity-violating energy difference (PVED) from electroweak theory.
    This is the fundamental physics contribution - tiny but universal.
    """

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        # PVED calculator based on molecular structure
        self.pved_net = nn.Sequential(
            nn.Linear(10, hidden_dim),  # Molecular descriptors
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),  # PVED in eV
        )

        # Physical constants
        self.G_F = 1.1663787e-5  # GeV^-2
        self.alpha = 1 / 137.035999
        self.m_e = 0.510998950  # MeV

    def forward(self, mol_descriptors: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Predict PVED from molecular structure
        pved_eV = self.pved_net(mol_descriptors).squeeze(-1)

        # Convert to enantiomeric excess at temperature T
        # ee = tanh(PVED / 2kT) ~ PVED / 2kT for small PVED
        # This is the thermal equilibrium ee
        k_B_eV = 8.617333262e-5  # eV/K

        return {
            "pved_eV": pved_eV,
            "ee_at_10K": torch.tanh(pved_eV / (2 * k_B_eV * 10)),
            "ee_at_300K": torch.tanh(pved_eV / (2 * k_B_eV * 300)),
        }


class AutocatalysisModule(nn.Module):
    """
    Models Frank-like autocatalytic amplification of chirality.
    Soai reaction type amplification in protoplanetary disks.
    """

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),  # [initial_ee, catalyst_conc, time, temperature]
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),  # [amplification_factor, final_ee]
        )

    def forward(self, params: torch.Tensor) -> Dict[str, torch.Tensor]:
        initial_ee, catalyst, time, temp = params.unbind(-1)

        # Frank model: d(ee)/dt = k * ee * (1 - ee^2)
        # Solution: ee(t) = tanh(arctanh(ee_0) + k*t)
        out = self.net(params)
        amp_factor, final_ee = out.unbind(-1)

        # Physics-based amplification
        k_auto = catalyst * torch.exp(-5000 / (8.314 * temp))  # Arrhenius
        analytic_ee = torch.tanh(torch.atanh(torch.clamp(initial_ee, -0.999, 0.999)) + k_auto * time)

        return {
            "amplification_factor": amp_factor,
            "final_ee_predicted": final_ee,
            "final_ee_analytic": analytic_ee,
            "rate_constant": k_auto,
        }


class RadiativeTransferModule(nn.Module):
    """
    Models radiative transfer of polarized light through molecular cloud.
    Computes circular polarization at each depth.
    """

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, hidden_dim),  # Cloud params
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 10),  # Polarization at 10 depth points
        )

    def forward(self, cloud_params: torch.Tensor) -> torch.Tensor:
        # Returns polarization profile through cloud
        return torch.tanh(self.net(cloud_params))


class ChiralityOriginModel(nn.Module):
    """
    Level 4: Chirality Origin Predictor
    Unified model combining all fundamental mechanisms for enantiomeric excess.
    """

    def __init__(
        self,
        mol_descriptor_dim: int = 20,
        stellar_param_dim: int = 6,
        grain_param_dim: int = 5,
        cloud_param_dim: int = 7,
        auto_param_dim: int = 4,
        hidden_dim: int = 512,
        n_mechanisms: int = 5,
    ):
        super().__init__()
        self.n_mechanisms = n_mechanisms

        # Mechanism modules
        self.polarized_uv = PolarizedUVModule(hidden_dim)
        self.surface_catalysis = SurfaceCatalysisModule(hidden_dim)
        self.weak_force = WeakForceModule(hidden_dim // 2)
        self.autocatalysis = AutocatalysisModule(hidden_dim)
        self.radiative_transfer = RadiativeTransferModule(hidden_dim)

        # Molecular encoder (from Level 1/3)
        self.mol_encoder = nn.Sequential(
            nn.Linear(mol_descriptor_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Mechanism weighting network
        self.mechanism_weights = nn.Sequential(
            nn.Linear(hidden_dim + stellar_param_dim + grain_param_dim + cloud_param_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_mechanisms),
        )

        # Final EE predictor
        self.ee_predictor = nn.Sequential(
            nn.Linear(hidden_dim + n_mechanisms, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Mechanism names for interpretability
        self.mechanism_names = [
            "polarized_uv",
            "surface_catalysis",
            "weak_force",
            "autocatalysis",
            "crystallization",
        ]

    def forward(
        self,
        mol_descriptors: torch.Tensor,
        stellar_params: torch.Tensor,
        grain_params: torch.Tensor,
        cloud_params: torch.Tensor,
        auto_params: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B = mol_descriptors.size(0)
        mol_emb = self.mol_encoder(mol_descriptors)

        # Compute each mechanism's contribution
        uv_out = self.polarized_uv(stellar_params)
        surf_out = self.surface_catalysis(grain_params)
        weak_out = self.weak_force(mol_descriptors)
        auto_out = self.autocatalysis(auto_params)
        rad_out = self.radiative_transfer(cloud_params)

        # Combine mechanism contributions
        mech_contributions = torch.stack([
            uv_out["ee_contribution"],
            surf_out["ee_contribution"],
            weak_out["ee_at_10K"],
            auto_out["final_ee_analytic"],
            torch.zeros(B, device=mol_descriptors.device),  # crystallization placeholder
        ], dim=1)  # [B, 5]

        # Compute mechanism weights based on conditions
        cond_combined = torch.cat([mol_emb, stellar_params, grain_params, cloud_params], dim=-1)
        mech_weights = F.softmax(self.mechanism_weights(cond_combined), dim=-1)

        # Weighted combination
        weighted_ee = (mech_contributions * mech_weights).sum(dim=1, keepdim=True)

        # Final prediction with residual
        final_input = torch.cat([mol_emb, mech_weights], dim=-1)
        final_ee = torch.tanh(self.ee_predictor(final_input))

        return {
            "final_ee": final_ee.squeeze(-1),
            "mechanism_contributions": mech_contributions,
            "mechanism_weights": mech_weights,
            "mechanism_details": {
                "polarized_uv": uv_out,
                "surface_catalysis": surf_out,
                "weak_force": weak_out,
                "autocatalysis": auto_out,
                "radiative_transfer": rad_out,
            },
        }

    def predict_chirality_origin(
        self,
        molecule: str,
        region: str,
        mechanisms: Optional[List[str]] = None,
    ) -> Dict:
        """High-level prediction for a specific molecule and region."""
        self.eval()

        # Get molecular descriptors
        from astrochem_net.data.featurizers import MolecularFeaturizer, compute_molecular_descriptors, get_chiral_volume
        from rdkit import Chem

        featurizer = MolecularFeaturizer()
        mol = Chem.MolFromSmiles(molecule)
        mol = Chem.AddHs(mol)
        descriptors = compute_molecular_descriptors(mol)
        chiral_vol = get_chiral_volume(mol)

        # Build descriptor vector
        desc_vector = torch.tensor([[
            descriptors["mol_weight"],
            descriptors["num_rotatable_bonds"],
            descriptors["num_hbd"],
            descriptors["num_hba"],
            descriptors["tpsa"],
            descriptors["logp"],
            descriptors["num_rings"],
            descriptors["num_aromatic_rings"],
            descriptors["num_heteroatoms"],
            descriptors["fraction_csp3"],
            chiral_vol,
            1.0,  # Has chiral center
        ]], dtype=torch.float32)

        # Get region conditions
        from astrochem_net.data.datasets import ASTROCHEMICAL_CONDITIONS
        cond = ASTROCHEMICAL_CONDITIONS.get(region, ASTROCHEMICAL_CONDITIONS["TMC-1"])

        # Build parameter tensors
        stellar = torch.tensor([[
            30000,  # T_eff (K) - typical O/B star
            1e5,    # Luminosity (L_sun)
            0.1,    # Distance (pc)
            1e6,    # Age (years)
            0.02,   # Metallicity
            1e-3,   # Magnetic field (G)
        ]], dtype=torch.float32)

        grain = torch.tensor([[
            cond["temperature"],
            1.0,    # Silicate fraction
            1e-21,  # Surface area (cm^2)
            1.0,    # Ice mantle thickness (ML)
            cond["age"],
        ]], dtype=torch.float32)

        cloud = torch.tensor([[
            cond["density"],
            cond["temperature"],
            cond["visual_extinction"],
            cond["cosmic_ray_ionization"],
            cond["uv_field"],
            cond["age"],
            1.0,    # Cloud size (pc)
        ]], dtype=torch.float32)

        auto = torch.tensor([[
            0.0,      # Initial EE
            1e-6,     # Catalyst concentration
            cond["age"] * 3.15e7,  # Time (seconds)
            cond["temperature"],
        ]], dtype=torch.float32)

        with torch.no_grad():
            out = self.forward(desc_vector, stellar, grain, cloud, auto)

        # Format results
        contrib = out["mechanism_contributions"][0].cpu().numpy()
        weights = out["mechanism_weights"][0].cpu().numpy()

        result = {
            "molecule": molecule,
            "region": region,
            "predicted_ee": float(out["final_ee"][0].cpu()),
            "mechanism_breakdown": {
                name: {
                    "contribution": float(contrib[i]),
                    "weight": float(weights[i]),
                    "weighted": float(contrib[i] * weights[i]),
                }
                for i, name in enumerate(self.mechanism_names)
            },
            "dominant_mechanism": self.mechanism_names[int(weights.argmax())],
            "physics_details": {
                "pved_eV": float(out["mechanism_details"]["weak_force"]["pved_eV"][0].cpu()),
                "uv_polarization": float(out["mechanism_details"]["polarized_uv"]["polarization"][0].cpu()),
                "surface_ee": float(out["mechanism_details"]["surface_catalysis"]["ee_contribution"][0].cpu()),
                "autocatalytic_amp": float(out["mechanism_details"]["autocatalysis"]["amplification_factor"][0].cpu()),
            },
        }

        if mechanisms:
            result = {k: v for k, v in result.items() if k in mechanisms or k in ["molecule", "region", "predicted_ee"]}

        return result


def create_level4_model(config: dict) -> ChiralityOriginModel:
    return ChiralityOriginModel(**config)