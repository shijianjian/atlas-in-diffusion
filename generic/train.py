#!/usr/bin/env python3
"""Train a small DDPM on your own population, to recover its atlas with generic/recover.py.

Data: one .npy or .npz array (first array in the file).
  images   (N, H, W, 3) or (N, H, W), uint8
  volumes  (N, D, H, W), uint8 or float in [0, 1]
Sides must be divisible by 8. The atlas is only as coherent as the population: crop and align
the objects the way you want the atlas to look.

Defaults follow the paper. Images: width 128, linear schedule, batch 128, 50k steps, horizontal
flips. Volumes: width 48, cosine schedule, batch 16, 30k steps, mirror flips.

    python generic/train.py --data faces.npy --out runs/faces
    python generic/train.py --data chairs.npy --out runs/chairs --dims 3
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, torch.nn.functional as F
from generic.ddpm import UNet, schedule, T


def load_population(path, dims):
    arr = np.load(path)
    if hasattr(arr, "files"):
        arr = arr[arr.files[0]]
    if dims == 2:
        x = torch.from_numpy(arr)
        x = x[..., None] if x.dim() == 3 else x
        return x.permute(0, 3, 1, 2).contiguous()              # (N, C, H, W), uint8
    return torch.from_numpy(np.ascontiguousarray(arr))[:, None]  # (N, 1, D, H, W)


def to_unit(x):
    """Batch on the GPU -> float in [-1, 1]."""
    return x.float().div(127.5).sub(1.0) if x.dtype == torch.uint8 else x.float().mul(2).sub(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--dims", type=int, default=2, choices=[2, 3])
    ap.add_argument("--steps", type=int, default=None); ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--ch", type=int, default=None, help="base width of the U-Net")
    ap.add_argument("--schedule", default=None, choices=["linear", "cosine"])
    ap.add_argument("--loss", default="mse", choices=["mse", "l1"])
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--no_flip", action="store_true", help="disable mirror augmentation")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d2 = a.dims == 2
    cfg = dict(dims=a.dims, steps=a.steps or (50000 if d2 else 30000), bs=a.bs or (128 if d2 else 16),
               ch=a.ch or (128 if d2 else 48), td=256 if d2 else 192,
               schedule=a.schedule or ("linear" if d2 else "cosine"), loss=a.loss, lr=a.lr,
               flip=not a.no_flip, seed=a.seed, data=os.path.abspath(a.data))
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    X = load_population(a.data, a.dims).to(dev)
    cfg.update(channels=X.shape[1], shape=list(X.shape[1:]), n=len(X))
    net = UNet(dims=a.dims, channels=cfg["channels"], ch=cfg["ch"], td=cfg["td"]).to(dev)
    opt = torch.optim.Adam(net.parameters(), a.lr)
    b, al, ac = schedule(cfg["schedule"], dev)
    start, ck = 0, os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev); net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); start = s["step"] + 1
        print(f"resumed from step {start}", flush=True)
    print(f"population {tuple(X.shape)}, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, "
          f"{cfg['steps']} steps on {dev}", flush=True)
    ex = (slice(None),) + (None,) * (X.dim() - 1)             # broadcast per-sample scalars
    flip_axis = -1 if d2 else 2
    t0 = time.time(); losses = []
    for s in range(start, cfg["steps"]):
        x = to_unit(X[torch.randint(0, len(X), (cfg["bs"],), device=dev)])
        if cfg["flip"]:
            f = torch.rand(cfg["bs"], device=dev) < 0.5
            x = torch.where(f[ex], x.flip(flip_axis), x)
        tt = torch.randint(0, T, (cfg["bs"],), device=dev); noise = torch.randn_like(x)
        xt = ac[tt].sqrt()[ex] * x + (1 - ac[tt]).sqrt()[ex] * noise
        pred = net(xt, tt)
        loss = F.l1_loss(pred, noise) if a.loss == "l1" else F.mse_loss(pred, noise)
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 2500 == 0 or s == cfg["steps"] - 1:
            losses.append((s, float(loss))); print(f"step {s}  loss {loss:.4f}  {time.time() - t0:.0f} s", flush=True)
        if s % 5000 == 0 and s > 0:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=s), ck)
    torch.save(net.state_dict(), os.path.join(a.out, "ddpm.pt"))
    mean = torch.stack([to_unit(X[i:i + 256]).sum(0) for i in range(0, len(X), 256)]).sum(0) / len(X)
    np.save(os.path.join(a.out, "mean.npy"), mean.cpu().numpy())      # voxel/pixel mean in [-1, 1], (C, ...)
    json.dump(dict(cfg, losses=losses, seconds=time.time() - t0), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    print(f"done: {a.out}/ddpm.pt")


if __name__ == "__main__":
    main()
