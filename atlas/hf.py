"""Checkpoint resolution.

Every checkpoint is looked up in the local weights folder first (the repo's weights/, or
ATLAS_WEIGHTS_DIR). The checkpoints of this work are then fetched from our Hugging Face repo;
the 3D-MedDiffusion checkpoints are not re-hosted by the code and must be placed there by hand.

  This work (https://huggingface.co/shijianjian/Atlas-In-Diffusion)
    age_cond_mixjit.pt          fine-tuned, age-conditioned generator: 899 IXI + OASIS-1 scans.
                                "Ours (fine-tuned)" and the age-conditioned family of the paper.
    age_cond_mixjit_holdout.pt  same recipe on 773 scans (the 126 evaluation subjects held out).
    age_cond.pt                 earlier fine-tune (legacy; kept for the CSF-versus-age figure).
    ddpm2d_chestxray_128.pt     2D pixel-space DDPM, chest X-ray.

  3D-MedDiffusion (https://drive.google.com/drive/folders/1h1Ina5iUkjfSAyvM5rUs4n1iqg33zB-J)
    PatchVolume4x_s2.ckpt       frozen 4x VQ autoencoder (needed for every 3D atlas)
    BiFlowNet_4x.pt             released generator ("Ours (off-the-shelf)")
"""
import os

HF_REPO = os.environ.get("ATLAS_HF_REPO", "shijianjian/Atlas-In-Diffusion")
DRIVE_URL = "https://drive.google.com/drive/folders/1h1Ina5iUkjfSAyvM5rUs4n1iqg33zB-J"
# anchored to the repo root so it resolves the same wherever recover.py is run from
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_DIR = os.environ.get("ATLAS_WEIGHTS_DIR", os.path.join(_REPO_ROOT, "weights"))

AUTOENCODER = "PatchVolume4x_s2.ckpt"
BASE_GENERATOR = "BiFlowNet_4x.pt"
FINETUNED = "age_cond_mixjit.pt"
FINETUNED_HOLDOUT = "age_cond_mixjit_holdout.pt"
LEGACY_AGE = "age_cond.pt"
DOMAIN_2D_FILES = {"chestxray": "ddpm2d_chestxray_128.pt"}


def _local(fname):
    path = os.path.join(WEIGHTS_DIR, fname)
    return path if os.path.exists(path) else None


def _upstream(fname):
    """A 3D-MedDiffusion checkpoint: local only, with instructions when it is missing."""
    path = _local(fname)
    if path:
        return path
    raise SystemExit(
        f"\nMissing 3D-MedDiffusion checkpoint: {fname}\n"
        f"Download it from the 3D-MedDiffusion release (Google Drive):\n"
        f"    {DRIVE_URL}\n"
        f"and place it in {WEIGHTS_DIR}/  (or set ATLAS_WEIGHTS_DIR to its folder).\n")


def _ours(fname):
    """A checkpoint of this work: local copy if present, otherwise Hugging Face."""
    path = _local(fname)
    if path:
        return path
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(HF_REPO, fname)
    except Exception as e:                                   # offline, or file not published
        raise SystemExit(
            f"\nCould not obtain {fname} from https://huggingface.co/{HF_REPO} ({type(e).__name__}).\n"
            f"Place the file in {WEIGHTS_DIR}/ (or set ATLAS_WEIGHTS_DIR), or pass --weights PATH.\n")


def autoencoder():
    return _upstream(AUTOENCODER)


def base_generator():
    return _upstream(BASE_GENERATOR)


def finetuned_generator(name=FINETUNED):
    return _ours(name)


def domain_2d(name):
    return _ours(DOMAIN_2D_FILES[name])
