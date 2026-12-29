# Environment and Runtime Notes

SOLAR requires Python 3.12 with PyTorch, MONAI, NumPy, Pillow, and SciPy. Some
optional utilities also support OpenCV. Because the model registry imports
`MedNeXt` from MONAI even when SegResNet is selected, install `monai==1.5.1`
(or another MONAI build that exports `MedNeXt`).

## Tested Local Environment

Verified across 66 controlled training runs, full 2,002-scan inference
benchmarking, and CPU synthetic smoke tests on an NVIDIA GeForce RTX 4090:

| Component | Version |
|---|---|
| Python | `3.12.3` |
| PyTorch | `2.5.1+cu124` |
| MONAI | `1.5.1` |
| NumPy | `2.2.3` |
| Pillow | `11.3.0` |
| SciPy | `1.14.1` |

See [`../requirements.txt`](../requirements.txt) for pip installation.

## Measured Local Runtime (NVIDIA RTX 4090)

| Stage / Operation | Mean Time | Peak Allocated GPU Memory |
|---|---:|---:|
| Stage 1 (8,000 updates) | 65.4 min | 11.9 GB |
| Stage 2 (500 updates) | 3.9 min | 11.7 GB |
| Stage 3 (250 updates) | 1.0 min | 6.7 GB |
| Three-view inference + DP decoding + PNG export | 0.32 s / B-scan | 161 MB (CPU fallback supported) |

## Verification Commands

Run both checks from the repository root:

```bash
python tools/verify_submission.py
python tools/smoke_model.py
```

1. `tools/verify_submission.py` verifies SHA-256 hashes, Python syntax, and local
   imports for all 24 preserved files in `submission/`.
2. `tools/smoke_model.py` constructs the 1,574,212-parameter SegResNet and
   checks forward output shapes and finite gradients on a synthetic 64 × 64 CPU
   input.

Once dependencies are installed, training and inference run completely offline
without runtime downloads.
