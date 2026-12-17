"""Atlas recovery from the 3D latent diffusion model.

The intrinsic atlas is the endpoint of the posterior-mean iteration: starting from
x_T ~ N(0, I), repeat x_{t-1} = mu_theta(x_t, t) down to the stopping time t*, then decode the
latent through the frozen autoencoder. No registration, no optimisation, no atlas-specific
training.

Three read-outs, matching the paper:
  base       released 3D-MedDiffusion generator            "Ours (off-the-shelf)"
  finetuned  fine-tuned generator, null age token           "Ours (fine-tuned)"
  age        fine-tuned generator, a given age in years     age-conditioned family
"""
import os
import numpy as np
import torch
import torchio as tio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import hf                       # also triggers the _vendor path setup via the package __init__
from ddpm.BiFlowNet import BiFlowNet
from ddpm.trajectory import Trajectory
from AutoEncoder.model.PatchVolume import patchvolumeAE

# --- constants that must match the released checkpoints -------------------------------------
BIFLOWNET_KWARGS = dict(
    dim=72, dim_mults=[1, 1, 2, 4, 8], channels=8, init_kernel_size=3,
    cond_classes=7, learn_sigma=False, use_sparse_linear_attn=[0, 0, 0, 1, 1],
    vq_size=64, num_mid_DiT=1, patch_size=2,
)
CLASS_BRAIN_T1 = 3
# The seven anatomy classes of the released model, each with its own latent resolution.
CLASS_RES = {0: (64, 64, 64), 1: (64, 64, 64), 2: (64, 64, 64),
             3: (48, 48, 48), 4: (48, 48, 48), 5: (32, 64, 64), 6: (16, 80, 80)}
CLASS_NAME = {0: "headneck_ct", 1: "chestabdomen_ct", 2: "leg_ct", 3: "t1_brain",
              4: "t2_brain", 5: "abdomen_mr", 6: "knee_mr"}
TIMESTEPS = 1000
TSTAR = 99                       # stopping time used throughout the paper
NULL_AGE = -1.0                  # classifier-free "no age" token of the fine-tuned model
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def enable_determinism(seed=0):
    """Make recovery repeatable on a given machine. The model's 3D convolutions are otherwise
    nondeterministic under cuDNN, which compounds over ~900 denoiser calls into visible
    run-to-run drift. Set ATLAS_NONDETERMINISTIC=1 to opt out (faster)."""
    if os.environ.get("ATLAS_NONDETERMINISTIC") == "1":
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_state_dict_checked(model, state_dict):
    """Load weights and refuse a silent architecture mismatch.

    `strict=False` alone would leave any parameter absent from the checkpoint at its random
    initialisation, and the atlas would then depend on that initialisation. The only keys
    allowed to be missing are the per-block `age_film` layers, which the legacy `age_cond.pt`
    predates. They are set to zero, which makes them inactive and restores exactly the
    architecture that checkpoint was trained with.
    """
    result = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in result.missing_keys if "age_film" not in k]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"checkpoint does not match the model: {len(missing)} missing, "
            f"{len(result.unexpected_keys)} unexpected keys "
            f"(e.g. {(missing or list(result.unexpected_keys))[:3]})")
    if result.missing_keys:
        params = dict(model.named_parameters())
        with torch.no_grad():
            for k in result.missing_keys:
                params[k].zero_()
    return result


def load_models(finetuned=False, weights=None):
    """Return (generator, diffusion, autoencoder).

    finetuned=False  released 3D-MedDiffusion generator
    finetuned=True   our fine-tuned, age-conditioned generator
    weights          optional path to a generator checkpoint, overriding the default
    """
    if weights is None:
        weights = hf.finetuned_generator() if finetuned else hf.base_generator()
    elif not os.path.exists(weights):
        weights = hf.finetuned_generator(os.path.basename(weights))   # a file name of our Hugging Face repository
    model = BiFlowNet(**BIFLOWNET_KWARGS, age_condition=finetuned).to(DEVICE)
    sd = torch.load(weights, map_location="cpu")
    load_state_dict_checked(model, sd.get("ema", sd))
    # The released sampler of 3D-MedDiffusion runs the denoiser in train() mode, and every
    # atlas in the paper was recovered that way. The model has no dropout, and its
    # normalisation layers hold no running statistics, so this does not add randomness.
    model.train()
    diff = Trajectory(channels=8, timesteps=TIMESTEPS, loss_type="l1").to(DEVICE)
    ae = patchvolumeAE.load_from_checkpoint(hf.autoencoder()).to(DEVICE).eval()
    return model, diff, ae


def _decode(ae, latent):
    emn, emx = ae.codebook.embeddings.min(), ae.codebook.embeddings.max()
    sc = (((latent + 1.0) / 2.0) * (emx - emn)) + emn
    v = ae.decode(sc, quantize=True).detach().squeeze(0).cpu().float()
    return v.transpose(1, 3).transpose(1, 2)       # (1, D, H, W)


def recover_latent(model, diff, *, age=None, cls=CLASS_BRAIN_T1, tstar=TSTAR, seed=0,
                   cfg_scale=1.0):
    """Posterior-mean iteration in latent space; returns the latent atlas (1, 8, d, h, w).

    age : None for a model without age conditioning (the released generator);
          NULL_AGE for the unconditioned read-out of the fine-tuned generator;
          an age in years for an age-specific atlas.
    """
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    if age is not None and not model.age_condition:
        raise ValueError("this generator has no age conditioning; load it with finetuned=True")
    if age is None and model.age_condition:
        age = NULL_AGE
    res_shape = (48, 48, 48) if age is not None else CLASS_RES.get(cls, (48, 48, 48))
    y = torch.tensor([cls], device=DEVICE)
    res = (torch.tensor([float(r) for r in res_shape]) / 64.0).unsqueeze(0).to(DEVICE)
    if age is None:
        age_t = None
    else:
        age_t = torch.tensor([NULL_AGE if age == NULL_AGE else age / 100.0], device=DEVICE)
    timesteps = list(range(TIMESTEPS - 1, tstar, -1))
    if not timesteps:
        raise ValueError(f"tstar={tstar} yields 0 reverse steps; use tstar < {TIMESTEPS - 1} "
                         f"(the paper uses {TSTAR}).")

    def denoise(x, t, y=None, res=None, **kw):
        if age_t is None:
            return model(x, t, y=y, res=res, age=None)
        a = age_t.expand(x.shape[0])
        cond = model(x, t, y=y, res=res, age=a)
        if cfg_scale == 1.0:
            return cond
        null = model(x, t, y=y, res=res, age=torch.full_like(a, NULL_AGE))
        return null + cfg_scale * (cond - null)

    with torch.no_grad():
        x_T = torch.randn(1, 8, *res_shape, device=DEVICE)
        return diff.posterior_mean_iteration(denoise, x_T, y=y, res=res, timesteps=timesteps)


def recover(model, diff, ae, **kwargs):
    """Recover one atlas volume, (1, D, H, W) with intensities in about [-1, 1].
    Keyword arguments as in `recover_latent`."""
    with torch.no_grad():
        return _decode(ae, recover_latent(model, diff, **kwargs))


def save(volume, stem):
    """Write <stem>.nii.gz and a <stem>.png preview of the middle slice."""
    os.makedirs(os.path.dirname(os.path.abspath(stem)) or ".", exist_ok=True)
    tio.ScalarImage(tensor=volume.reshape(1, *volume.shape[-3:])).save(stem + ".nii.gz")
    mid = volume.reshape(*volume.shape[-3:]).numpy()
    mid = mid[mid.shape[0] // 2]
    lo, hi = np.percentile(mid, (1, 99))
    plt.imsave(stem + ".png", np.rot90(np.clip((mid - lo) / (hi - lo + 1e-8), 0, 1)), cmap="gray")
    return stem + ".nii.gz"
