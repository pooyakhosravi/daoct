"""Generate a synthetic, zero-PHI 10-class OCT-like B-scan and depth-ordered mask.

Useful for testing SOLAR's directory contract and inference pipeline without
requiring external clinical datasets.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image


def make_synthetic_bscan(height: int = 256, width: int = 512, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.linspace(-1.0, 1.0, width)
    # Curved retina with a gentle central foveal dip
    center = 0.42 * height + 0.14 * height * (x ** 2) + 0.04 * height * np.exp(-((x / 0.18) ** 2))
    thicknesses = np.array([10, 12, 10, 11, 8, 16, 8, 10], dtype=np.float32)

    mask = np.zeros((height, width), dtype=np.uint8)
    img = rng.normal(loc=28.0, scale=8.0, size=(height, width)).astype(np.float32)
    layer_intensities = [165, 130, 150, 105, 145, 90, 195, 175]

    rows = np.arange(height, dtype=np.float32)[:, None]
    y_top = center[None, :]
    for cls_idx, (thick, inten) in enumerate(zip(thicknesses, layer_intensities), start=1):
        # Thin inner layers smoothly in the foveal pit
        mod = 1.0 - 0.55 * np.exp(-((x / 0.15) ** 2)) if cls_idx <= 4 else np.ones_like(x)
        y_bot = y_top + thick * mod[None, :]
        region = (rows >= y_top) & (rows < y_bot)
        mask[region] = cls_idx
        img[region] = inten + rng.normal(0.0, 14.0, size=region.sum())
        y_top = y_bot

    lower = rows >= y_top
    mask[lower] = 9
    img[lower] = 65.0 + rng.normal(0.0, 14.0, size=lower.sum())
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a synthetic SOLAR demo dataset.")
    parser.add_argument("--out_dir", type=Path, default=Path("examples/demo_data"))
    args = parser.parse_args()

    src_dir = args.out_dir / "train" / "Topcon_Maestro2" / "Synthetic"
    tgt_dir = args.out_dir / "train" / "Target_Device" / "Synthetic"
    src_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)

    img, mask = make_synthetic_bscan(seed=42)
    Image.fromarray(img, mode="L").save(src_dir / "001-image.png")
    Image.fromarray(mask, mode="L").save(src_dir / "001-mask.png")

    tgt_img, _ = make_synthetic_bscan(seed=99)
    Image.fromarray(tgt_img, mode="L").save(tgt_dir / "002-image.png")
    print(f"Wrote synthetic SOLAR demo pair and unlabeled target scan to {args.out_dir}")


if __name__ == "__main__":
    main()
