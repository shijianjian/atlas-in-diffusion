#!/usr/bin/env python3
"""Encode preprocessed T1 volumes into the latents the generator is trained on.

Follows 3D-MedDiffusion's own latent preparation: a [0, 1] volume is mapped to [-1, 1],
encoded patch-wise (64^3 patches) by the frozen autoencoder, and the 8-channel 48^3 latent is
rescaled to [-1, 1] by the codebook's minimum and maximum.

Usage: python train/encode_latents.py --prep PREP_DIR --out LATENT_DIR
       (PREP_DIR holds *_prep.nii.gz from train/preprocess.py)
"""
import argparse, glob, os
import _paths  # noqa: F401
import torch, torchio as tio
from atlas import hf, pipeline as P  # noqa: F401  (sets up the bundled model code)
from AutoEncoder.model.PatchVolume import patchvolumeAE


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    ae = patchvolumeAE.load_from_checkpoint(hf.autoencoder()).to(P.DEVICE).eval()
    emn, emx = ae.codebook.embeddings.min(), ae.codebook.embeddings.max()
    files = sorted(glob.glob(os.path.join(a.prep, "*_prep.nii.gz")))
    print(f"encoding {len(files)} volumes -> {a.out}", flush=True)
    for n, f in enumerate(files, 1):
        out = os.path.join(a.out, os.path.basename(f).replace("_prep.nii.gz", "_latent.nii.gz"))
        if os.path.exists(out):
            continue
        x = tio.ScalarImage(f).data.to(torch.float32)                    # (1, 192, 192, 192) in [0, 1]
        x = (x * 2 - 1).transpose(1, 3).transpose(2, 3).unsqueeze(0).to(P.DEVICE)
        with torch.no_grad():
            z = ae.patch_encode(x, patch_size=64)                        # (1, 8, 48, 48, 48)
            z = ((z - emn) / (emx - emn)) * 2.0 - 1.0
        tio.ScalarImage(tensor=z[0].cpu()).save(out)
        if n % 50 == 0:
            print(f"  {n}/{len(files)}", flush=True)
    print(f"done: {len(glob.glob(os.path.join(a.out, '*_latent.nii.gz')))} latents")


if __name__ == "__main__":
    main()
