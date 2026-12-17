"""Posterior-mean iteration for the 3D latent diffusion model (this work).

The reverse process of a DDPM draws x_{t-1} ~ N(mu_theta(x_t, t), sigma_t^2 I). Dropping the
noise term and iterating x_{t-1} = mu_theta(x_t, t) from x_T ~ N(0, I) down to an early stopping
time t* converges, from every seed, to the intrinsic atlas of the population the model was
trained on.
"""
import torch
from .BiFlowNet import GaussianDiffusion


class Trajectory(GaussianDiffusion):

    @torch.no_grad()
    def posterior_mean_iteration(self, denoise_fn, x_T, y, res, timesteps):
        """Iterate x_{t-1} = mu_theta(x_t, t) over `timesteps` (descending) and return the endpoint.

        denoise_fn : callable(x, t, y=..., res=...) -> predicted noise
        x_T        : starting latent, (B, C, D, H, W)
        y, res     : class and resolution conditioning of the 3D-MedDiffusion denoiser
        timesteps  : iterable of integer timesteps, e.g. range(999, 99, -1)
        """
        xt = x_T.clone()
        for t in timesteps:
            batched_t = torch.full((xt.shape[0],), t, device=xt.device, dtype=torch.long)
            model_mean, _, _ = self.p_mean_variance(
                denoise_fn=denoise_fn, x=xt, y=y, res=res, t=batched_t, clip_denoised=True)
            xt = model_mean                       # no noise term: the posterior mean is the next state
        return xt
