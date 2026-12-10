<div align="center">

<h2>
Bridging Representation and Optimization in Physics-Informed<br>
Neural Networks via Spectrum-Aware Feasible Manifold Learning
</h2>

<h3>
Xinyi Zhang<sup>1</sup> · Yuange Liu<sup>1</sup> · Lincen Yang<sup>2</sup> · Tianrui Hui<sup>1</sup><br>
Yimin Liu<sup>1*</sup> · Qi Zang<sup>1</sup> · Nan Pu<sup>1*</sup> · Wenjing Li<sup>1</sup> · Zhun Zhong<sup>1</sup>
</h3>

<sup>1</sup>Hefei University of Technology &nbsp;&nbsp; <sup>2</sup>Leiden University  
<sup>*</sup>Corresponding authors

![AAAI 2027](https://img.shields.io/badge/AAAI%202027-Accepted-6A5ACD?style=for-the-badge)
[![arXiv](https://img.shields.io/badge/arXiv-2612.14753-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.14753)

### 🎉 Accepted at the 41st AAAI Conference on Artificial Intelligence (AAAI 2027) 🎉

</div>

<p align="center">
  <img src="code/assets/sfml-motivation.png" width="92%" alt="Motivation and main result of SFML">
</p>

<p align="center"><em>Wave-dominated PDEs expose both limited spectral integration and severe optimization conflicts. SFML couples BSR with FMR to bridge representation and optimization.</em></p>

## 🔥 Overview

Physics-Informed Neural Networks (PINNs) often struggle with wave-dominated PDEs: stronger spectral representations do not automatically yield better predictions when initial-condition, boundary-condition, and PDE-residual gradients interfere during optimization.

**Spectrum-Aware Feasible Manifold Learning (SFML)** addresses this representation-optimization mismatch with two complementary, plug-and-play components:

- **Backbone-decoupled Spectral Router (BSR):** routes task-adaptive multiscale Fourier signals through a learnable gate without modifying the native PDE backbone.
- **Feasible Manifold Reparameterization (FMR):** embeds the enhanced prediction into a learnable feasible manifold, satisfying prescribed initial and boundary conditions by construction and removing their penalty-gradient conflicts.

<p align="center">
  <img src="code/assets/sfml-overview.png" width="92%" alt="Overview of the SFML framework">
</p>

<p align="center"><em>SFML combines a backbone-decoupled spectral pathway with a learnable feasible envelope.</em></p>

## 🛠️ Installation

### Option 1: Conda environment (recommended)

```bash
conda env create -f environment/environment.yml
conda activate sfml
```

The reference environment uses Python 3.10, PyTorch 2.1.1, and CUDA 12.1.

### Option 2: pip

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r environment/requirements.txt
```

## 🚀 Quick Start

Run the complete SFML framework on Forced Wave with KAN:

```bash
cd code
python forced_wave.py \
  --model KAN \
  --device cuda:0 \
  --use_hf_branch \
  --use_learnable_hard
```

The two SFML switches are compositional:

| Configuration | Command-line switches |
|:---|:---|
| Original backbone | *(none)* |
| Backbone + BSR | `--use_hf_branch` |
| Backbone + FMR | `--use_learnable_hard` |
| Backbone + SFML | `--use_hf_branch --use_learnable_hard` |

Choose a backbone with `--model {QRes,KAN,PINNsFormer,PINNMamba}`. All main experiments default to the paper's training budget of 1,000 L-BFGS iterations; use `--max_iter` only when intentionally changing that budget.

## 🧪 Reproducing the Benchmarks

### Core wave benchmarks

The following commands reproduce the full SFML configuration. Replace `KAN` with any of the four supported backbones for the backbone-wise comparisons.

```bash
# 1D Wave
python wave1d.py --model KAN --device cuda:0 --use_hf_branch --use_learnable_hard

# Forced Wave
python forced_wave.py --model KAN --device cuda:0 --use_hf_branch --use_learnable_hard

# 2D Wave
python wave2d.py --model KAN --device cuda:0 --use_hf_branch --use_learnable_hard
```

### Five additional PDE benchmarks

The paper evaluates these benchmarks with KAN as the backbone.

```bash
python "Fisher–KPP.py" --model KAN --device cuda:0 --use_hf_branch --use_learnable_hard
python heat.py --model KAN --device cuda:0 --use_hf_branch --use_learnable_hard
python -m KdV.KdV --model KAN --device cuda:0 --use_hf_branch --use_learnable_hard
python "diffusion–sorption.py" --model KAN --device cuda:0 --use_hf_branch --use_learnable_hard
python "advection–diffusion.py" --model KAN --device cuda:0 --use_hf_branch --use_learnable_hard
```

### Ablations and diagnostics

| Study | Entry point | Key options |
|:---|:---|:---|
| Handcrafted vs. learnable constraints | `forced_wave_hard.py` | `--fixed_hard_envelope {polynomial,exponential,trigonometric}` or `--use_learnable_hard` |
| IFeF-RFF spectral baseline | `forced_wave_IPEP.py` | `--use_ifef_fe`, optionally `--ifef_use_gate` |
| Gradient-conflict analysis | `forced_waveconflictplot.py` | `--enable_grad_diagnostics` |
| Deep TFC-style expression | `wave1d.py` | `--use_tfc` |

Example:

```bash
python forced_waveconflictplot.py \
  --model PINNMamba \
  --device cuda:0 \
  --use_hf_branch \
  --enable_grad_diagnostics
```

## 🖥️ Hardware

<p align="center">
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20A40-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA A40 GPU">
</p>

<p align="center"><strong>All reported experiments were conducted on a single NVIDIA A40 GPU.</strong></p>

## 📁 Repository Structure

```text
.
├── code/
│   ├── models/                     # Backbones and the BSR wrapper
│   ├── models1/                    # Latent-feature backbones for the IFeF ablation
│   ├── KdV/                        # KdV experiment and reference data
│   ├── assets/                     # README figures
│   ├── wave1d.py                   # 1D Wave
│   ├── forced_wave.py              # Forced Wave
│   ├── wave2d.py                   # 2D Wave
│   ├── Fisher–KPP.py               # Forced Fisher–KPP
│   ├── heat.py                     # Heat equation
│   ├── diffusion–sorption.py       # Diffusion–sorption
│   ├── advection–diffusion.py      # Advection–diffusion
│   ├── forced_wave_hard.py         # Constraint-formulation ablation
│   ├── forced_wave_IPEP.py         # IFeF-RFF ablation
│   ├── forced_waveconflictplot.py  # Gradient-conflict diagnostics
│   ├── model_dict.py               # Main model registry
│   ├── model_dict1.py              # IFeF model registry
│   └── util.py                     # Shared utilities
├── environment/
│   ├── environment.yml             # Conda environment
│   └── requirements.txt            # pip dependencies
├── .gitignore                      # Git ignore rules
├── README.md                       # Project documentation
└── LICENSE                         # MIT License
```


## 🤝 Acknowledgements

This codebase builds on and adapts components from [PINNMamba](https://github.com/miniHuiHui/PINNMamba), [PINNsFormer](https://github.com/AdityaLab/pinnsformer), [pykan](https://github.com/KindXiaoming/pykan), [QRes](https://github.com/jayroxis/qres), and [mamba.py](https://github.com/alxndrTL/mamba.py). The KdV reference data are from the [PINNs](https://github.com/maziarraissi/PINNs) repository. We thank the authors for making their work publicly available.

## 📄 License

This project is released under the [MIT License](LICENSE).

