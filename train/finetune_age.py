#!/usr/bin/env python3
"""Fine-tune the released 3D-MedDiffusion generator into an age-conditioned T1 brain generator.

This is the recipe of the paper's fine-tuned model (899 IXI and OASIS-1 scans): the released
weights are loaded, an age embedding is added, and training continues in latent space with the
original L1 noise-prediction loss. With probability --cfg_drop the age is replaced by a null
token, which gives the unconditioned read-out used for "Ours (fine-tuned)".

The table is a CSV with the columns `latent` (path from train/encode_latents.py) and `age`
(years). Integer ages get uniform jitter in [0, --jitter) so that cohorts with rounded ages
(OASIS-1) do not form spikes next to cohorts with exact ages (IXI).

Paper setting (the defaults): 80,000 steps, batch 2, one GPU; about 4 h on an A100 or 8 h on a V100.

    python train/finetune_age.py --table table.csv --out checkpoints/age_cond
"""
import argparse, copy, csv, os, time
import _paths  # noqa: F401
import numpy as np, torch, torchio as tio
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from atlas import hf, pipeline as P
from ddpm.BiFlowNet import BiFlowNet, GaussianDiffusion, EMA

RES = torch.tensor([48., 48., 48.]) / 64.0          # resolution token of the T1 brain latent


class AgeLatentDataset(Dataset):
    def __init__(self, table_csv, jitter=0.0):
        self.jitter = jitter
        self.rows = [(r["latent"], float(r["age"])) for r in csv.DictReader(open(table_csv))
                     if os.path.exists(r["latent"])]
        if not self.rows:
            raise SystemExit(f"no latent listed in {table_csv} exists on disk")
        self.ages = [a for _, a in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, age = self.rows[i]
        if self.jitter > 0 and float(age).is_integer():         # de-quantise integer labels only
            age = age + float(np.random.uniform(0.0, self.jitter))
        z = tio.ScalarImage(path).data.to(torch.float32)        # (8, 48, 48, 48), already in [-1, 1]
        return z, torch.tensor(age / 100.0, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pretrained", default=None, help="released generator (default: weights/BiFlowNet_4x.pt)")
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5, help="learning rate of the pretrained body")
    ap.add_argument("--age_lr", type=float, default=1e-3, help="learning rate of the new age layers")
    ap.add_argument("--cfg_drop", type=float, default=0.05, help="probability of the null age token")
    ap.add_argument("--jitter", type=float, default=1.0, help="uniform jitter (years) for integer ages")
    ap.add_argument("--balance_bin", type=float, default=10.0, help="age bin width for balanced sampling; 0 disables")
    ap.add_argument("--balance_cap", type=float, default=3.0, help="cap on the sampling-weight ratio")
    ap.add_argument("--save_every", type=int, default=10000)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(P.DEVICE)

    model = BiFlowNet(**P.BIFLOWNET_KWARGS, age_condition=True).to(dev)
    sd = torch.load(args.pretrained or hf.base_generator(), map_location="cpu")["ema"]
    miss, unexp = model.load_state_dict(sd, strict=False)
    other = [k for k in miss if "age" not in k]
    if other or unexp:
        raise SystemExit(f"pretrained weights do not match the model: missing {other[:3]}, unexpected {list(unexp)[:3]}")
    print(f"loaded {len(sd)} pretrained tensors; {len(miss)} new age tensors start from their initialisation", flush=True)

    diffusion = GaussianDiffusion(channels=8, timesteps=P.TIMESTEPS, loss_type="l1").to(dev)
    model.train()
    age_p = [p for n, p in model.named_parameters() if "age" in n]
    body_p = [p for n, p in model.named_parameters() if "age" not in n]
    opt = torch.optim.Adam([{"params": body_p, "lr": args.lr}, {"params": age_p, "lr": args.age_lr}])
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
    ema = EMA(0.995); ema_model = copy.deepcopy(model); ema_model.eval()

    ds = AgeLatentDataset(args.table, jitter=args.jitter)
    sampler = None
    if args.balance_bin > 0:                         # inverse-frequency weights over age bins, capped
        bins = np.floor(np.array(ds.ages) / args.balance_bin).astype(int)
        freq = {b: (bins == b).sum() for b in np.unique(bins)}
        w = np.array([1.0 / freq[b] for b in bins]); w = w / w.mean()
        w = np.clip(w, 1.0 / args.balance_cap, args.balance_cap)
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(ds), replacement=True)
    def seed_worker(_):                              # give every loader worker its own jitter stream
        np.random.seed(torch.initial_seed() % 2 ** 32)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=(sampler is None), sampler=sampler,
                    num_workers=args.workers, drop_last=True, pin_memory=True, worker_init_fn=seed_worker)
    print(f"{len(ds)} latents, ages {min(ds.ages):.0f}-{max(ds.ages):.0f}, batch {args.bs}, {args.steps} steps", flush=True)

    step, running, t0 = 0, 0.0, time.time()
    while step < args.steps:
        for z, age in dl:
            z = z.to(dev, non_blocking=True); age = age.to(dev)
            age = torch.where(torch.rand_like(age) < args.cfg_drop, torch.full_like(age, P.NULL_AGE), age)
            y = torch.full((z.shape[0],), P.CLASS_BRAIN_T1, device=dev, dtype=torch.long)
            res = RES.to(dev).unsqueeze(0).repeat(z.shape[0], 1)
            t = torch.randint(0, diffusion.num_timesteps, (z.shape[0],), device=dev)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=dev.type == "cuda"):
                loss = diffusion.p_losses(model, z, t, y=y, res=res, age=age)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if step < 2000:
                ema_model.load_state_dict(model.state_dict(), strict=True)
            elif step % 10 == 0:
                ema.update_model_average(ema_model, model)
            running += loss.item(); step += 1
            if step % args.log_every == 0:
                print(f"step {step:6d}/{args.steps}  loss {running / args.log_every:.4f}  "
                      f"{args.log_every / (time.time() - t0):.2f} it/s", flush=True)
                running, t0 = 0.0, time.time()
            if step % args.save_every == 0 and step < args.steps:
                torch.save({"step": step, "ema": ema_model.state_dict(), "model": model.state_dict(),
                            "opt": opt.state_dict()}, os.path.join(args.out, f"ckpt_{step}.pt"))
            if step >= args.steps:
                break
    final = os.path.join(args.out, "ckpt_final.pt")
    torch.save({"step": step, "ema": ema_model.state_dict(), "model": model.state_dict()}, final)
    print(f"done: {final}\nrecover with: python recover.py --weights {final} --age 50")


if __name__ == "__main__":
    main()
