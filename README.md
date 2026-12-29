<div align="center">

# SOLAR: Open-Source, Anatomy-Guided Retinal Layer Segmentation Across OCT Devices and Scan Protocols

**Segmentation of OCT Layers via Anatomical Transfer**

[![MICCAI 2026 DA-OCT](https://img.shields.io/badge/MICCAI%202026%20DA--OCT-3rd%20Place%20(0.803)-0072B2?style=for-the-badge&logo=trophy&logoColor=white)](#official-challenge-results)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Pretrained%20Weights-FFD21E?style=for-the-badge)](https://huggingface.co/wusmai/daoct_retinal_seg_pooyak-weights)
[![Preprint](https://img.shields.io/badge/Preprint-Coming%20Soon-64748B?style=for-the-badge&logo=arxiv&logoColor=white)](#citation)
[![TVST Special Issue](https://img.shields.io/badge/TVST-Software%20Paper%20(Invited)-009E73?style=for-the-badge)](#citation)
[![License: BSD-2-Clause](https://img.shields.io/badge/License-BSD%202--Clause-E69F00?style=for-the-badge)](LICENSE)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![MONAI 1.5](https://img.shields.io/badge/MONAI-1.5.1-1A73E8)](requirements.txt)
[![Offline Ready](https://img.shields.io/badge/Runtime-100%25%20Offline-2E7D32)](#quick-start)

<br>

**Pooya Khosravi, MS<sup>1,2,3,\*</sup>**, **Alireza Kamalipour, MD<sup>4</sup>**, **Andrew W. Browne, MD, PhD<sup>2,3,5</sup>**, **Xiaohui Xie, PhD<sup>1</sup>**; **MICCAI 2026 DA-OCT Challenge Group**

<sup>1</sup>Department of Computer Science, University of California, Irvine, CA, USA &nbsp;·&nbsp;
<sup>2</sup>Department of Ophthalmology and Visual Sciences, University of California, Irvine, CA, USA<br>
<sup>3</sup>Brunson Center for Translational Vision Research, University of California, Irvine, CA, USA &nbsp;·&nbsp;
<sup>4</sup>Shiley Eye Institute, University of California, San Diego, CA, USA<br>
<sup>5</sup>Department of Biomedical Engineering, University of California, Irvine, CA, USA<br>
<sup>\*</sup>Correspondence: [pooyak@hs.uci.edu](mailto:pooyak@hs.uci.edu)

</div>

---

<p align="center">
  <img src="docs/figures/fig1_overview.png" alt="SOLAR Overview" width="100%">
  <br>
  <em><b>Figure 1.</b> Overview of SOLAR: single-protocol macular supervision transfers across widefield geometry shift and multivendor appearance shift via paired geometric warping, mean-teacher adaptation, and depth-ordered dynamic programming.</em>
</p>

## Highlights

- **Single-Protocol Supervision → Multi-Device & Widefield Transfer:** Trains from manually annotated B-scans of one macular protocol alongside unlabeled scans from other OCT devices and scan geometries.
- **Compact & Efficient Architecture:** Uses a **1.57M-parameter** 2D SegResNet (~89× fewer parameters than native ResEnc-M nnU-Net), training in ~70 min on a single RTX 4090 and running inference at **0.32 s / B-scan** (161 MB peak GPU memory, with automatic CPU fallback).
- **Mechanistic Clarity:** Controlled three-seed ablations demonstrate that **paired geometric augmentation (+5.3 Retinal Dice points)** is the primary driver of widefield transfer, while **depth-ordered dynamic programming** lifts boundary-sensitive composite scores primarily by eliminating stray background inversions.
- **Public Pretrained Weights & Reproducible CLI / Agent Workflows:** Preserves the exact 24-file challenge submission byte-for-byte (CI-verified), hosts trained checkpoints on [Hugging Face](https://huggingface.co/wusmai/daoct_retinal_seg_pooyak-weights), and ships with [`AGENTS.md`](AGENTS.md) for safe agent-assisted execution.

---

## Software Overview

| Attribute | Specification |
|---|---|
| **Software Name** | **SOLAR** (*Segmentation of OCT Layers via Anatomical Transfer*) |
| **Language & Stack** | Python 3.12 · PyTorch 2.5.1 · MONAI 1.5.1 · NumPy · Pillow · SciPy |
| **License** | BSD 2-Clause (project-owned code; see [`LICENSE`](LICENSE)) |
| **Pretrained Weights** | [🤗 `wusmai/daoct_retinal_seg_pooyak-weights`](https://huggingface.co/wusmai/daoct_retinal_seg_pooyak-weights) (`model.pt`, `model_meta.json`, `unet_maestro2_anchor.pth`) |
| **Workflow Interfaces** | Command-line scripts (`submission/`) & structured coding-agent guide ([`AGENTS.md`](AGENTS.md)) |
| **Input / Output** | Grayscale 2D OCT B-scans (`*-image.png`) → Native-size 8-bit integer masks (`0–9`) |
| **Network Size** | `1,574,212` parameters (2D multi-head SegResNet; auxiliary heads unused at inference) |
| **Local Runtime** | ~70 min full training (RTX 4090) · `0.32 s / B-scan` inference (`161 MB` GPU; CPU fallback) |
| **Offline Operation** | 100% offline once dependencies are installed (no runtime weight downloads) |
| **Intended Use** | Retinal OCT segmentation research (*not a clinically validated diagnostic device*) |

---

## Method & Architecture

<p align="center">
  <img src="docs/figures/fig2_architecture.png" alt="SOLAR Architecture and Validation-Gated Training" width="100%">
  <br>
  <em><b>Figure 2.</b> Compact 2D SegResNet backbone (1.57M parameters), dual-branch student–teacher step, and three-stage source-validation-gated schedule.</em>
</p>

| Stage | Updates | Initial LR | Training Data | Key Mechanism & Validation Gate |
|---|---:|---:|---|---|
| **1. Initial Adaptation** | 8,000 | `6.0e-4` | Labeled source + Unlabeled target | Paired geometry warps, intensity shifts, Stage 1 FDA (`β = 0.01`), EMA teacher consistency (`τ = 0.70`). Best student kept as reference. |
| **2. Confident Refinement** | 500 | `1.5e-4` | Labeled source + Unlabeled target | Reduced warps (no FDA), class-balanced + 3× axial-interface pseudo-label CE (`τ = 0.85`). Promoted only if `max(S, T) ≥ Stage 1`. |
| **3. FOV Continuation** | 250 | `7.5e-5` | Labeled source only | Conditional on Stage 2; adds continuous optic-disc & axial FOV-exit warps. Blended `0.5/0.5` with Stage 2 if source drop `≤ 0.01` (pre-Stage-3 saved as optional fallback anchor). |

At inference, SOLAR averages softmax probabilities across three views (original, horizontal flip, and `1.15×` lateral expansion) and decodes each A-scan column independently via **depth-ordered dynamic programming** (`j ≤ c`, allowing zero-thickness skips while forbidding anatomical inversions), followed by lateral despiking, 9-column median smoothing, and nearest-neighbor restoration to original scan dimensions.

<p align="center">
  <img src="docs/figures/figS1_ordering.png" alt="Depth-Ordered Dynamic Programming Transitions" width="90%">
  <br>
  <em><b>Figure S1.</b> Depth-ordered transitions permitted by dynamic programming: complete stacks, thinned/absent layers, fluid displacement, and optic nerve head termination (<code>0 → 1 → 9</code>) are allowed, while decreasing class jumps are removed.</em>
</p>

See [`docs/METHOD.md`](docs/METHOD.md) for full technical documentation.

---

## Results

### Official Challenge Results

Evaluated offline by organizers on the hidden multivendor **MICCAI 2026 DA-OCT Challenge** test set (healthy and diseased macular + widefield OCT):

| Metric | Official Score | Placement |
|---|---:|---|
| **Overall Composite** | **0.803** (`0.803378`) | **3rd Place Overall** |
| **Macular Composite** | **0.840** (`0.840268`) | — |
| **Widefield Composite** | **0.766** (`0.766489`) | — |

### Retrospective Local Benchmark (AI-READI v3, 3 Seeds)

Three-seed participant-disjoint evaluation across 5 acquisition domains (`14` participants, `23` volumes, `270` manually corrected B-scans; cross-vendor subsets have `n = 2` participants each and are exploratory):

| Acquisition Setting | P / V / B | SegResNet *(Dice / Comp)* | **SOLAR (1.57M)** *(Dice / Comp)* | Native nnU-Net (139.5M) *(Dice / Comp)* |
|---|:---:|:---:|:---:|:---:|
| **Maestro2 Macula** *(in-domain)* | 6 / 7 / 78 | `83.0 ± 0.3` / `0.900` | `84.3 ± 0.2` / `0.908` | **`86.6 ± 0.1`** / **`0.919`** |
| **Maestro2 Widefield** *(geometry shift)* | 9 / 10 / 96 | `65.4 ± 0.8` / `0.760` | `71.1 ± 0.5` / **`0.823`** | **`71.2 ± 0.3`** / `0.784` |
| **Cirrus Macula** *(exploratory)* | 2 / 2 / 32 | `75.4 ± 0.2` / `0.848` | `76.9 ± 0.3` / **`0.856`** | **`77.2 ± 0.1`** / `0.804` |
| **Spectralis Macula** *(exploratory)* | 2 / 2 / 32 | `71.8 ± 1.9` / `0.793` | **`73.2 ± 0.6`** / **`0.803`** | `64.8 ± 1.0` / `0.735` |
| **Triton 6×6** *(exploratory)* | 2 / 2 / 32 | `78.9 ± 0.2` / `0.880` | **`80.9 ± 0.2`** / **`0.892`** | `79.6 ± 0.1` / `0.882` |

<p align="center">
  <img src="docs/figures/fig3_benchmarks.png" alt="Local Cross-Device Benchmarks" width="95%">
</p>

### Key Component Ablations (Widefield Retinal Dice)

| Component (Stage-Matched Control) | Widefield Δ Dice (pt) | Key Takeaway |
|---|---:|---|
| **Paired geometric augmentation** | **+5.3 ± 0.6** *(95% CI 3.4 to 7.2)* | Primary driver of widefield transfer |
| **Appearance augmentation** | **+3.2 ± 3.0** | Secondary gain with wider seed variance |
| **Stage 2 target pseudo-label refinement** | **+1.6 ± 0.2** *(95% CI 1.1 to 2.0)* | Consistent refinement; class weighting adds `+1.0` |
| **Stage 1 teacher consistency + FDA** | **+1.6 ± 1.2** | Teacher consistency alone: `+0.7` widefield, `+2.1` Spectralis |
| **Depth-ordered DP decoding** | *Composite **+0.016*** *(Retinal Dice `< 0.001`)* | Cuts upper-BG MASD `7.83 → 0.78 px` & lower-BG `3.38 → 1.30 px` |

<p align="center">
  <img src="docs/figures/fig4_mechanisms.png" alt="Ablations and Depth-Ordered Decoding Decomposition" width="95%">
</p>

---

## Pretrained Weights

Trained SOLAR checkpoints, model metadata, and the optional pre-Stage-3 fallback anchor are hosted publicly on Hugging Face:

👉 **[https://huggingface.co/wusmai/daoct_retinal_seg_pooyak-weights](https://huggingface.co/wusmai/daoct_retinal_seg_pooyak-weights)**

Download directly via Python (`huggingface_hub`):

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="wusmai/daoct_retinal_seg_pooyak-weights",
    allow_patterns=["models/*"],
    local_dir="submission/checkpoints_hf",
)
```

Keep `model.pt` (or `unet_maestro2_semi.pth`), `model_meta.json`, and `unet_maestro2_anchor.pth` together in the same directory when running inference.

---

## Quick Start

### 1. Environment Installation

Install a CUDA-compatible PyTorch build (e.g., `torch==2.5.1+cu124`) followed by the tested dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** The model registry imports `MedNeXt` from MONAI even when running SegResNet, so use `monai==1.5.1` (or another MONAI build exposing that symbol). See [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md).

### 2. Verify Installation (No GPU or Patient Data Required)

From the repository root:

```bash
# Verify byte-for-byte integrity and syntax of all 24 submitted files
python tools/verify_submission.py

# Run a synthetic 64x64 CPU forward/backward smoke check
python tools/smoke_model.py
```

### 3. Generate a Synthetic Demo B-Scan (Optional)

To test the exact image/mask directory contract without external datasets:

```bash
python examples/generate_synthetic_demo.py --out_dir examples/demo_data
```

### 4. Training

Organize grayscale 2D PNG B-scans (vitreous-to-choroid orientation) with labeled source scans in `Topcon_Maestro2/` and unlabeled target scans in sibling directories:

```text
train/
├── Topcon_Maestro2/          # Labeled source protocol only (image + mask pairs, IDs 0-9)
│   └── Healthy/
│       ├── 001-image.png
│       └── 001-mask.png
├── Topcon_Maestro2_widefield/ # Unlabeled target scans (images only)
│   └── 002-image.png
└── Heidelberg_Spectralis/     # Additional unlabeled scanner directories
    └── 003-image.png
```

From a clean, writable copy of `submission/`:

```bash
cd submission
python train_test_monai_semi.py --data_root /path/to/train
```

Outputs are written to `submission/checkpoints/` (`unet_maestro2_semi.pth`, `model_meta.json`, and optional `unet_maestro2_anchor.pth`). For studies with multiple scans per subject, supply a participant-disjoint validation split.

### 5. Inference

```bash
cd submission
python infer_test_monai.py \
  --input_dir /path/to/images \
  --output_dir /path/to/predictions \
  --model_path checkpoints_hf/models/model.pt
```

Predicted masks (`<identifier>-mask.png`) are unsigned 8-bit PNGs restored to each input B-scan's original pixel dimensions.

### 6. Automated / Agent-Assisted Workflows

SOLAR ships with [`AGENTS.md`](AGENTS.md), which documents the complete repository map, data-isolation rules, verification commands, and safe modification boundaries for coding agents and reproducible automated experimentation.

---

## Repository Structure

```text
daoct/
├── AGENTS.md                   # Contributor & coding-agent workflow guide
├── CITATION.cff                # Machine-readable citation metadata
├── LICENSE                     # BSD 2-Clause license
├── README.md                   # Project overview & quick start
├── requirements.txt            # Tested Python dependency versions
├── docs/
│   ├── ENVIRONMENT.md          # Verified runtime environment & hardware notes
│   ├── METHOD.md               # Technical architecture, stages & inference notes
│   ├── PROVENANCE.md           # Original challenge archive hashes & provenance
│   ├── RELEASE.md              # Release checklist & governance notes
│   ├── submission_manifest.json# SHA-256 manifest for the 24 preserved files
│   └── figures/                # Manuscript overview, architecture & benchmark figures
├── examples/
│   └── generate_synthetic_demo.py # Zero-PHI synthetic B-scan generator
├── submission/                 # Exact 24-file challenge implementation (byte-preserved)
│   ├── train_test_monai_semi.py
│   ├── infer_test_monai.py
│   ├── main.py & entrypoint.sh
│   └── daoct/                  # Modular data, models, losses, da, engine, eval
└── tools/
    ├── verify_submission.py    # Dependency-free SHA-256 & syntax check
    └── smoke_model.py          # Synthetic 64x64 CPU forward/backward check
```

---

## Citation

If you use SOLAR in your research, please cite our TVST Software Paper (machine-readable metadata also available in [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{khosravi2026solar,
  title     = {SOLAR: Open-Source, Anatomy-Guided Retinal Layer Segmentation Across OCT Devices and Scan Protocols},
  author    = {Khosravi, Pooya and Kamalipour, Alireza and Browne, Andrew W. and Xie, Xiaohui and {MICCAI 2026 DA-OCT Challenge Group}},
  journal   = {Translational Vision Science \& Technology},
  year      = {2026},
  note      = {MICCAI 2026 DA-OCT Challenge Special Issue. Preprint link coming soon},
  url       = {https://github.com/pooyakhosravi/daoct}
}
```

---

## Governance & License

- **Research Use Only:** SOLAR is open-source research software and is **not** a clinically validated medical device. It does not output dedicated fluid or lesion classes, and physical thickness conversion requires verified scanner pixel spacing and study-specific anatomical boundary definitions.
- **No Patient Data Bundled:** No clinical images, DICOM metadata, or hidden challenge test figures are distributed in this repository.
- **License:** Project-owned source code is distributed under the **BSD 2-Clause License** ([`LICENSE`](LICENSE)). Third-party libraries, datasets, and hosted weights remain governed by their respective terms.
