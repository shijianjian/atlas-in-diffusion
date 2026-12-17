#!/usr/bin/env python3
"""Recover the intrinsic atlas of a DDPM trained with generic/train.py, with the paper's controls.

Runs the posterior-mean iteration from K seeds, and as controls ordinary stochastic sampling
and deterministic DDIM. Reports how well seeds agree (normalised cross-correlation) and how
sharp the atlas is against the population mean. A coherent population gives a cross-seed NCC
near 1 for the posterior-mean iteration and a much lower one for stochastic sampling.

    python generic/recover.py --run runs/faces

Writes atlas.npy (seed 0, shape (C, ...), values in [-1, 1]), recovered.npz, recovered.json
and, for images, recovered.png.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from scipy.ndimage import laplace
from generic.ddpm import UNet, schedule, recover


def ncc(u, v):
    u = u.ravel() - u.mean(); v = v.ravel() - v.mean()
    return float((u * v).sum() / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-8))


def sharpness(v):
    return float(laplace(v.mean(0)).var())                    # variance of the Laplacian, channel mean


def pairs(L):
    return [ncc(L[i], L[j]) for i in range(len(L)) for j in range(i + 1, len(L))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="folder written by generic/train.py")
    ap.add_argument("--K", type=int, default=10, help="seeds per mode")
    ap.add_argument("--n_stoch", type=int, default=None, help="stochastic samples to average (default 50 images, 30 volumes)")
    ap.add_argument("--tstar", type=int, default=99)
    ap.add_argument("--readout", default=None, choices=["state", "x0"],
                    help="default: state for images, x0 for volumes, as in the paper")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = UNet(dims=cfg["dims"], channels=cfg["channels"], ch=cfg["ch"], td=cfg["td"]).to(dev)
    net.load_state_dict(torch.load(os.path.join(a.run, "ddpm.pt"), map_location=dev)); net.eval()
    sched = schedule(cfg["schedule"], dev)
    readout = a.readout or ("state" if cfg["dims"] == 2 else "x0")
    n_stoch = a.n_stoch or (50 if cfg["dims"] == 2 else 30)
    run = lambda seed, mode: recover(net, sched, cfg["shape"], seed, mode, a.tstar, readout).cpu().numpy()

    det = [run(s, "mean") for s in range(a.K)]
    sto = [run(100 + s, "stoch") for s in range(max(n_stoch, a.K))]
    ddim = [run(200 + s, "ddim0") for s in range(a.K)]
    mean = np.load(os.path.join(a.run, "mean.npy")); stomean = np.mean(sto, 0)
    R = dict(K=a.K, tstar=a.tstar, readout=readout,
             atlas_crossseed_ncc=float(np.mean(pairs(det))), stochastic_crossseed_ncc=float(np.mean(pairs(sto[:a.K]))),
             ddim_crossseed_ncc=float(np.mean(pairs(ddim))),
             atlas_sharpness=float(np.mean([sharpness(d) for d in det])), population_mean_sharpness=sharpness(mean),
             stochastic_mean_sharpness=sharpness(stomean),
             atlas_vs_population_mean_ncc=float(np.mean([ncc(d, mean) for d in det])))
    np.save(os.path.join(a.run, "atlas.npy"), det[0])
    np.savez_compressed(os.path.join(a.run, "recovered.npz"), atlas=np.stack(det), stochastic=np.stack(sto),
                        ddim=np.stack(ddim), population_mean=mean)
    json.dump(R, open(os.path.join(a.run, "recovered.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))

    if cfg["dims"] == 2:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        show = lambda v: np.clip((np.moveaxis(v, 0, -1) + 1) / 2, 0, 1).squeeze()
        n = min(6, a.K); fig, ax = plt.subplots(3, n, figsize=(2.2 * n, 6.8), squeeze=False)
        for c in range(n):
            ax[0, c].imshow(show(det[c]), cmap="gray"); ax[0, c].set_title(f"atlas, seed {c}", fontsize=9)
            ax[1, c].imshow(show(sto[c]), cmap="gray"); ax[1, c].set_title(f"stochastic sample {c}", fontsize=9)
        extra = [(mean, "population mean"), (stomean, f"mean of {len(sto)} samples"), (ddim[0], "DDIM, seed 0")]
        for c in range(n):
            if c < len(extra):
                ax[2, c].imshow(show(extra[c][0]), cmap="gray"); ax[2, c].set_title(extra[c][1], fontsize=9)
        for A in ax.ravel():
            A.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(a.run, "recovered.png"), dpi=130)


if __name__ == "__main__":
    main()
