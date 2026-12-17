#!/usr/bin/env python3
"""Compare a recovered atlas with a reference volume.

Prints the normalised cross-correlation and SSIM of the two volumes, and exits with an error
when the correlation is below --min_ncc. Recovery repeated on one machine is bit-identical.
Across GPU models, CUDA versions and seeds the atlas changes slightly, so compare with a
tolerance, not byte for byte.

    python scripts/compare.py outputs/t1_brain.nii.gz reference/t1_brain_offtheshelf.nii.gz
"""
import argparse, sys
import numpy as np, nibabel as nib


def ssim3d(a, b, win=7):
    """Mean SSIM with a uniform window (Wang et al. 2004 constants), data range from `b`."""
    from scipy.ndimage import uniform_filter as f
    L = float(b.max() - b.min()); c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    ma, mb = f(a, win), f(b, win)
    va, vb, cab = f(a * a, win) - ma ** 2, f(b * b, win) - mb ** 2, f(a * b, win) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("volume"); ap.add_argument("reference")
    ap.add_argument("--min_ncc", type=float, default=0.98)
    a = ap.parse_args()
    x = np.asarray(nib.load(a.volume).dataobj, dtype=np.float64)
    y = np.asarray(nib.load(a.reference).dataobj, dtype=np.float64)
    if x.shape != y.shape:
        sys.exit(f"shape mismatch: {x.shape} vs {y.shape}")
    u, v = x - x.mean(), y - y.mean()
    ncc = float((u * v).sum() / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
    print(f"NCC {ncc:.4f}   SSIM {ssim3d(x, y):.4f}   max|diff| {np.abs(x - y).max():.4f}   identical {np.array_equal(x, y)}")
    if ncc < a.min_ncc:
        sys.exit(f"NCC below {a.min_ncc}")


if __name__ == "__main__":
    main()
