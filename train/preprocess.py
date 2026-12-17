#!/usr/bin/env python3
"""Bring a skull-stripped T1 brain into the generator's canonical space.

The scan is affinely registered (ANTs) to a T1 atlas recovered from the released generator,
which defines the model's field of view, orientation and 192^3 grid at 1 mm. Intensities are
then rescaled to [0, 1] between the 1st and 99th percentiles of the brain, background at 0.

Skull stripping is not done here; the paper used HD-BET.

Usage: python train/preprocess.py --target outputs/t1_brain.nii.gz stripped.nii.gz out_prep.nii.gz
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="T1 atlas from `python recover.py` (defines the grid)")
    ap.add_argument("inp"); ap.add_argument("out")
    a = ap.parse_args()
    import ants
    fixed = ants.image_read(a.target); moving = ants.image_read(a.inp)
    reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="Affine")
    warped = ants.apply_transforms(fixed=fixed, moving=moving, transformlist=reg["fwdtransforms"],
                                   interpolator="linear")
    v = warped.numpy().astype(np.float32)
    fg = v > 0
    lo, hi = np.percentile(v[fg], [1, 99]) if fg.any() else (v.min(), v.max())
    v = np.clip((v - lo) / (hi - lo + 1e-8), 0, 1); v[~fg] = 0.0
    ants.from_numpy(v, origin=fixed.origin, spacing=fixed.spacing, direction=fixed.direction).to_file(a.out)
    print(f"saved {a.out}  shape={v.shape}")


if __name__ == "__main__":
    main()
