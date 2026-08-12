# AstroChem-Net

> **Progressive ML for Astrochemistry: From Molecular Spectra to the Origins of Chirality**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-red?logo=pytorch)](https://pytorch.org)
[![PyG](https://img.shields.io/badge/PyTorch_Geometric-2.4%2B-orange)](https://pytorch-geometric.readthedocs.io)
[![Lightning](https://img.shields.io/badge/Lightning-2.1%2B-792ee5?logo=pytorchlightning)](https://lightning.ai)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-Passing-brightgreen)](https://github.com/kv-creates/astrochem-net/actions)
[![Level](https://img.shields.io/badge/Levels-1%20to%204-purple?style=flat-square)]()

![Architecture](https://raw.githubusercontent.com/kv-creates/astrochem-net/main/docs/architecture.svg)

A four-level hierarchical machine learning system that solves increasingly niche problems in astrochemistry, culminating in predicting the origins of molecular chirality in specific star-forming regions — a question at the heart of life's cosmic origins.

## The Progressive Vision

| Level | Problem | Niche | Impact | Status |
|-------|---------|-------|--------|--------|
| **1** | Molecular Spectra Prediction | Broad | Identify molecules in JWST/ALMA | ✅ |
| **2** | Interstellar Formation Pathways | Specialized | Model chemical evolution in clouds | ✅ |
| **3** | Prebiotic Molecule Discovery | Highly Niche | Find life's building blocks | ✅ |
| **4** | **Chirality Origin Prediction** | **Ultra-Niche** | **Solve homochirality** | 🏆 |

## Why This Matters

**Level 4 (Chirality Origins)** addresses one of science's deepest questions: *Why does life use only left-handed amino acids and right-handed sugars?* This homochirality is a universal signature of life, yet its cosmic origin remains unknown.

AstroChem-Net Level 4 predicts enantiomeric excess in specific star-forming regions by modeling:

- 🌟 **Polarized UV radiation** from massive O/B stars
- 🪨 **Chiral surface catalysis** on interstellar dust grains (quartz, clay, magnetite)
- ⚛️ **Parity-violating weak nuclear force** (PVED ~10⁻²⁰ eV)
- 🔄 **Autocatalytic amplification** (Frank/Soai reaction model)
- 💎 **Chiral crystallization** in protoplanetary disks

**This is award-winning territory** — solving homochirality's cosmic origin would be a breakthrough comparable to the discovery of the CMB or ribosomal structure.

## Demo

### Level 1: Spectra Prediction
![Spectra Demo](https://raw.githubusercontent.com/kv-creates/astrochem-net/main/docs/spectra_demo.png)

### Level 4: Chirality Origin Prediction
![Chirality Demo](https://raw.githubusercontent.com/kv-creates/astrochem-net/main/docs/chirality_demo.png)

## Installation

```bash
pip install astrochem-net
# Or for development:
git clone https://github.com/kv-creates/astrochem-net
cd astrochem-net
pip install -e ".[dev]"
```

## Quick Start

```python
from astrochem_net import AstroChemNet

net = AstroChemNet()

# Level 1: Predict IR/Raman/Rotational spectra from SMILES
spectra = net.predict_spectra("CC(=O)O")  # Acetic acid

# Level 2: Formation pathways in TMC-1 conditions
pathways = net.predict_formation(
    target_smiles="CH3CN",
    initial_species=["H", "C", "N", "O", "CO", "H2"],
    conditions="TMC-1"
)

# Level 3: Prebiotic search in Sgr B2
candidates = net.discover_prebiotic(region="Sgr B2", n_candidates=50)

# Level 4: Chirality origin in IRAS 16293 (THE AWARD-WINNING LEVEL)
chirality = net.predict_chirality_origin(
    molecule="NC(C)C(=O)O",  # Alanine
    region="IRAS 16293-2422"
)
print(f"Predicted EE: {chirality['predicted_ee']:.6f}")
print(f"Dominant mechanism: {chirality['dominant_mechanism']}")

# Full analysis pipeline
analysis = net.full_analysis("NC(C)C(=O)O", "IRAS 16293-2422")
```

## Architecture

```
astrochem-net/
├── src/astrochem_net/
│   ├── models/
│   │   ├── level1_spectra.py          # SE(3)-equivariant GNN for spectra
│   │   ├── level2_pathways.py         # Graph transformer for reaction networks
│   │   ├── level3_prebiotic.py        # Conditional diffusion for generation
│   │   └── level4_chirality.py        # Multi-scale physics-informed model
│   ├── data/
│   │   ├── datasets.py                # CDMS, JPL, Splatalogue, KIDA loaders
│   │   ├── featurizers.py             # Molecular graph featurization (RDKit)
│   │   └── astrochem.py               # Astrochemical condition encoders
│   ├── training/
│   │   ├── trainers.py                # Progressive Lightning trainers
│   │   └── losses.py                  # Physics-informed loss functions
│   ├── inference/
│   │   └── pipeline.py                # Unified inference API
│   └── utils/
│       ├── symmetry.py                # SE(3) equivariance, tensor products
│       └── physics.py                 # Physical constants, unit conversion
├── configs/                           # Hydra configs per level
├── scripts/                           # Training/evaluation scripts
├── notebooks/                         # Demo & exploration notebooks
└── tests/                             # Unit & integration tests
```

## Data Sources

- **CDMS** — Cologne Database for Molecular Spectroscopy (rotational spectra)
- **JPL** — Molecular Spectroscopy (vibrational/rotational transitions)
- **Splatalogue** — ALMA spectral line database
- **KIDA** — Kinetic Database for Astrochemistry (reaction networks)
- **NIST Chemistry WebBook** — Thermodynamic data
- **Custom quantum calculations** — CCSD(T)/CBS for chiral molecules

## Progressive Training

Each level builds on the previous:

1. **Level 1** — Trains on 50k+ molecules with experimental/computed spectra (SE(3)-equivariant GNN)
2. **Level 2** — Fine-tunes on KIDA reaction networks + astrochemical simulations (Graph Transformer)
3. **Level 3** — Diffusion on latent space conditioned on astrochemical environments
4. **Level 4** — Incorporates quantum mechanical parity violation + radiative transfer (Physics-informed)

```bash
# Train all levels progressively
python scripts/train.py --progressive

# Or train specific level
python scripts/train.py --level 4
```

## Notebooks

- [`notebooks/demo.ipynb`](notebooks/demo.ipynb) — Full interactive demo
- [`notebooks/level1_spectra.ipynb`](notebooks/level1_spectra.ipynb) — Spectra exploration
- [`notebooks/level4_chirality.ipynb`](notebooks/level4_chirality.ipynb) — Chirality deep dive

## Citation

```bibtex
@software{astrochem_net,
  author = {kv-creates},
  title = {AstroChem-Net: Progressive ML for Astrochemistry},
  year = {2025},
  url = {https://github.com/kv-creates/astrochem-net}
}
```

## License

MIT License — see [LICENSE](LICENSE) for details.

---

**Built for kv-creates** — Progressive • Niche • Award-Winning ML for Science

![Footer](https://raw.githubusercontent.com/kv-creates/astrochem-net/main/docs/footer.svg)