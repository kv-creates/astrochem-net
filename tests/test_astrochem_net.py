"""
Tests for AstroChem-Net
"""

import pytest
import torch
from rdkit import Chem

from astrochem_net.data.featurizers import (
    smiles_to_graph,
    get_atom_features,
    get_bond_features,
    MolecularFeaturizer,
    compute_molecular_descriptors,
    get_chiral_volume,
)
from astrochem_net.data.datasets import (
    AstrochemicalConditions,
    ASTROCHEMICAL_CONDITIONS,
    ChiralityDataset,
)
from astrochem_net.models.level1_spectra import Level1SpectraModel
from astrochem_net.models.level2_pathways import Level2PathwayModel
from astrochem_net.models.level3_prebiotic import Level3PrebioticModel
from astrochem_net.models.level4_chirality import ChiralityOriginModel
from astrochem_net.utils.physics import (
    PHYSICAL_CONSTANTS,
    wavenumber_to_frequency,
    boltzmann_factor,
    UnitConverter,
    parity_violation_energy,
)
from astrochem_net.utils.symmetry import (
    TensorProduct,
    spherical_harmonics,
    rotate_vectors,
)


class TestFeaturizers:
    """Test molecular featurization."""

    def test_smiles_to_graph(self):
        graph = smiles_to_graph("CC(=O)O")  # Acetic acid
        assert graph.x.shape[0] > 0
        assert graph.edge_index.shape[1] > 0
        assert graph.pos.shape == (graph.x.shape[0], 3)
        assert hasattr(graph, "chirality")

    def test_atom_features(self):
        mol = Chem.MolFromSmiles("C")
        atom = mol.GetAtomWithIdx(0)
        feat = get_atom_features(atom)
        assert feat.shape[0] == 119 + 7 + 7 + 4 + 5 + 5 + 2 + 2  # All feature dims

    def test_bond_features(self):
        mol = Chem.MolFromSmiles("CC")
        bond = mol.GetBondWithIdx(0)
        feat = get_bond_features(bond)
        assert feat.shape[0] == 4 + 5 + 2 + 2

    def test_molecular_featurizer(self):
        featurizer = MolecularFeaturizer()
        result = featurizer("CC(=O)O")
        assert "graph" in result
        assert "descriptors" in result
        assert "chiral_volume" in result

    def test_chiral_volume(self):
        # Alanine has a chiral center
        mol = Chem.MolFromSmiles("NC(C)C(=O)O")
        mol = Chem.AddHs(mol)
        from rdkit.Chem import AllChem
        AllChem.EmbedMolecule(mol)
        vol = get_chiral_volume(mol)
        assert vol > 0

    def test_descriptors(self):
        mol = Chem.MolFromSmiles("CC(=O)O")
        desc = compute_molecular_descriptors(mol)
        assert "mol_weight" in desc
        assert "logp" in desc
        assert desc["mol_weight"] > 0


class TestDatasets:
    """Test dataset classes."""

    def test_astrochemical_conditions(self):
        encoder = AstrochemicalConditions()
        cond = ASTROCHEMICAL_CONDITIONS["TMC-1"]
        encoded = encoder.encode(cond)
        assert encoded.shape == (6,)
        decoded = encoder.decode(encoded)
        assert all(k in decoded for k in cond.keys())

    def test_chirality_dataset(self):
        dataset = ChiralityDataset(n_synthetic=100)
        assert len(dataset) == 100
        item = dataset[0]
        assert "smiles" in item
        assert "ee" in item
        assert "mechanisms" in item
        assert "conditions" in item


class TestPhysicsUtils:
    """Test physics utilities."""

    def test_constants(self):
        assert PHYSICAL_CONSTANTS["c"] == 299792458
        assert PHYSICAL_CONSTANTS["h"] == 6.62607015e-34

    def test_unit_conversions(self):
        converter = UnitConverter()
        T = torch.tensor([300.0])
        eV = converter.kelvin_to_eV(T)
        assert abs(eV.item() - 0.02585) < 0.001

    def test_wavenumber_conversion(self):
        wn = torch.tensor([1000.0])  # cm^-1
        freq = wavenumber_to_frequency(wn)
        expected = 1000 * 299792458 * 100
        assert abs(freq.item() - expected) < 1

    def test_boltzmann(self):
        E = torch.tensor([1.0])  # eV
        T = torch.tensor([300.0])  # K
        bf = boltzmann_factor(E * 1.602e-19, T)
        expected = torch.exp(-1.0 / (8.617e-5 * 300))
        assert abs(bf.item() - expected.item()) < 0.01

    def test_parity_violation(self):
        chiral_vol = torch.tensor([1.0])  # Å^3
        pved = parity_violation_energy(chiral_vol)
        assert pved.item() > 0
        assert pved.item() < 1e-15  # Very small


class TestSymmetryUtils:
    """Test symmetry and equivariance utilities."""

    def test_spherical_harmonics(self):
        vec = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        sh = spherical_harmonics(2, vec)
        assert sh.shape == (3, 9)  # (l=0,1,2) -> 1+3+5=9

    def test_rotate_vectors(self):
        vec = torch.tensor([[1.0, 0.0, 0.0]])
        R = torch.tensor([[
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ]])  # 90 deg around z
        rotated = rotate_vectors(vec, R)
        assert torch.allclose(rotated, torch.tensor([[0.0, 1.0, 0.0]]))

    def test_tensor_product(self):
        tp = TensorProduct(
            irreps_in1=[(1, 0), (1, 1)],
            irreps_in2=[(1, 0), (1, 1)],
            irreps_out=[(1, 0), (1, 1), (1, 2)],
        )
        x1 = torch.randn(2, 4)  # 1*1 + 1*3
        x2 = torch.randn(2, 4)
        out = tp(x1, x2)
        assert out.shape == (2, 9)  # 1*1 + 1*3 + 1*5


class TestModels:
    """Test model forward passes."""

    def test_level1_model(self):
        model = Level1SpectraModel(
            node_feat_dim=119,
            edge_feat_dim=10,
            hidden_dim=64,
            n_layers=2,
            n_points=128,
        )
        from astrochem_net.data.featurizers import smiles_to_graph
        graph = smiles_to_graph("CCO")
        graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long)
        out = model(graph)
        assert "spectra" in out
        assert "peaks" in out
        assert out["spectra"].shape == (1, 3, 128)

    def test_level2_model(self):
        model = Level2PathwayModel(
            molecule_encoder_dim=64,
            hidden_dim=128,
            n_heads=4,
            n_encoder_layers=1,
            n_decoder_layers=1,
        )
        B = 2
        reactant_embeds = torch.randn(B, 2, 64)
        product_embeds = torch.randn(B, 1, 64)
        conditions = torch.randn(B, 6)
        out = model.reaction_encoder(reactant_embeds, product_embeds, conditions)
        assert out.shape == (B, 128)

    def test_level3_model(self):
        model = Level3PrebioticModel(
            latent_dim=64,
            hidden_dim=128,
            n_diffusion_steps=100,
            max_atoms=10,
        )
        B = 2
        z = torch.randn(B, 64)
        t = torch.randint(0, 100, (B,))
        cond = torch.randn(B, 64)
        noise_pred = model.diffusion(z, t, cond)
        assert noise_pred.shape == (B, 64)

    def test_level4_model(self):
        model = ChiralityOriginModel(
            mol_descriptor_dim=20,
            hidden_dim=128,
        )
        B = 2
        mol_desc = torch.randn(B, 20)
        stellar = torch.randn(B, 6)
        grain = torch.randn(B, 5)
        cloud = torch.randn(B, 7)
        auto = torch.randn(B, 4)
        out = model(mol_desc, stellar, grain, cloud, auto)
        assert "final_ee" in out
        assert out["final_ee"].shape == (B,)
        assert "mechanism_weights" in out
        assert out["mechanism_weights"].shape == (B, 5)
        # Weights should sum to 1
        assert torch.allclose(out["mechanism_weights"].sum(-1), torch.ones(B))


class TestInferencePipeline:
    """Test unified inference."""

    def test_astrochem_net_init(self):
        from astrochem_net.inference.pipeline import AstroChemNet
        net = AstroChemNet(device="cpu")
        assert net.device.type == "cpu"
        assert net.featurizer is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])