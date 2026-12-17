"""Posterior-mean iteration for the 2D pixel-space DDPM (this work). See ddpm/trajectory.py."""
import torch
from .model import GaussianDiffusion


class Trajectory(GaussianDiffusion):

    @torch.no_grad()
    def posterior_mean_iteration(self, x_T, timesteps):
        """Iterate x_{t-1} = mu_theta(x_t, t) over `timesteps` (descending) and return the endpoint."""
        xt = x_T.clone()
        for t in timesteps:
            batched_t = torch.full((xt.shape[0],), t, device=xt.device, dtype=torch.long)
            model_mean, _, _, _ = self.p_mean_variance(x=xt, t=batched_t, clip_denoised=True)
            xt = model_mean
        return xt
