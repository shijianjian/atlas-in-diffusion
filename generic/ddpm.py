"""Small pixel- and voxel-space DDPMs for populations outside medical imaging.

These are the from-scratch generators of the paper's faces, butterflies, glyphs and 3D shapes:
a three-level U-Net with epsilon prediction and T = 1000. `recover` runs the same
posterior-mean iteration as the medical pipeline, plus the two controls reported in the paper
(ordinary stochastic sampling and deterministic DDIM).
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F

T = 1000


def linear_betas():
    return torch.linspace(1e-4, 0.02, T)


def cosine_betas(s=0.008):
    x = torch.linspace(0, T, T + 1, dtype=torch.float64)
    ac = torch.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
    ac = ac / ac[0]
    return torch.clip(1 - ac[1:] / ac[:-1], 0, 0.9999).float()


def schedule(kind, dev):
    """Returns (betas, alphas, cumulative alphas) on `dev`."""
    b = (linear_betas() if kind == "linear" else cosine_betas()).to(dev)
    a = 1 - b
    return b, a, torch.cumprod(a, 0)


def _temb(t, d):
    half = d // 2
    f = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
    a = t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class _Block(nn.Module):
    def __init__(self, i, o, td, conv):
        super().__init__()
        self.c1 = conv(i, o, 3, 1, 1); self.c2 = conv(o, o, 3, 1, 1)
        self.e = nn.Linear(td, o); self.n1 = nn.GroupNorm(8, o); self.n2 = nn.GroupNorm(8, o)
        self.sk = conv(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, t):
        h = F.silu(self.n1(self.c1(x))) + self.e(t)[(...,) + (None,) * (x.dim() - 2)]
        h = F.silu(self.n2(self.c2(h)))
        return h + self.sk(x)


class UNet(nn.Module):
    """dims=2: images (B, C, H, W); dims=3: volumes (B, C, D, H, W). Sides must be divisible by 8."""

    def __init__(self, dims=2, channels=3, ch=128, td=256):
        super().__init__()
        conv = nn.Conv2d if dims == 2 else nn.Conv3d
        self.td = td
        self.tm = nn.Sequential(nn.Linear(td, td), nn.SiLU(), nn.Linear(td, td))
        self.i = conv(channels, ch, 3, 1, 1)
        self.d1, self.d2, self.d3 = _Block(ch, ch, td, conv), _Block(ch, ch * 2, td, conv), _Block(ch * 2, ch * 4, td, conv)
        self.m = _Block(ch * 4, ch * 4, td, conv)
        self.u3, self.u2, self.u1 = _Block(ch * 8, ch * 2, td, conv), _Block(ch * 4, ch, td, conv), _Block(ch * 2, ch, td, conv)
        self.o = conv(ch, channels, 3, 1, 1)
        self.dn = nn.AvgPool2d(2) if dims == 2 else nn.AvgPool3d(2)

    def forward(self, x, t):
        t = self.tm(_temb(t, self.td)); x0 = self.i(x)
        a = self.d1(x0, t); b = self.d2(self.dn(a), t); c = self.d3(self.dn(b), t)
        m = self.m(self.dn(c), t)
        up = lambda z: F.interpolate(z, scale_factor=2, mode="nearest")
        h = self.u3(torch.cat([up(m), c], 1), t)
        h = self.u2(torch.cat([up(h), b], 1), t)
        h = self.u1(torch.cat([up(h), a], 1), t)
        return self.o(h)


@torch.no_grad()
def recover(net, sched, shape, seed, mode="mean", tstar=99, readout="state"):
    """Run the reverse process from x_T ~ N(0, I) down to t*.

    mode     "mean"   posterior-mean iteration x_{t-1} = mu_theta(x_t, t)   (the atlas)
             "stoch"  ancestral sampling                                    (control)
             "ddim0"  deterministic DDIM, eta = 0                           (control)
    readout  "state"  the iterate x_{t*};  "x0"  the denoised estimate at the last step
    shape    (C, H, W) or (C, D, H, W). Returns a tensor of that shape in about [-1, 1].
    """
    b, a, ac = sched
    dev = b.device
    torch.manual_seed(seed)
    x = torch.randn(1, *shape, device=dev)
    x0 = x
    for ti in range(T - 1, tstar, -1):
        tb = torch.full((1,), ti, device=dev, dtype=torch.long)
        eps = net(x, tb)
        at, ab, abp = a[ti], ac[ti], ac[ti - 1]
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
        if mode == "ddim0":
            x = abp.sqrt() * x0 + (1 - abp).sqrt() * eps
        else:
            mean = (abp.sqrt() * b[ti] / (1 - ab)) * x0 + (at.sqrt() * (1 - abp) / (1 - ab)) * x
            var = b[ti] * (1 - abp) / (1 - ab)
            x = mean + (var.sqrt() * torch.randn_like(x) if mode == "stoch" else 0)
    return (x0 if readout == "x0" else x).squeeze(0)
