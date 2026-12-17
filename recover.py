#!/usr/bin/env python3
"""Recover a population atlas from a pretrained diffusion model.

    python recover.py                      # T1 brain, released generator   -> outputs/t1_brain.nii.gz
    python recover.py --class 4            # another anatomy class of the released generator
    python recover.py --finetuned          # T1 brain, our fine-tuned generator -> outputs/t1_brain_finetuned.nii.gz
    python recover.py --age 70             # age-specific atlas             -> outputs/age70.nii.gz
    python recover.py --ages 20,40,60      # a family of age-specific atlases
    python recover.py --domain chestxray   # 2D chest X-ray atlas           -> outputs/chestxray.png

3D atlases are written as NIfTI with a PNG preview, 2D atlases as PNG. Recovery is seeded and
deterministic by default, so repeated runs on one machine give the same file.
"""
import argparse
import time


def run_2d(args):
    from atlas import pipeline as P, pipeline2d as P2
    P.enable_determinism(args.seed)
    print(f"device: {P.DEVICE}\nloading the 2D '{args.domain}' model ...", flush=True)
    diff = P2.load_model(args.domain)
    tstar = P2.TSTAR_2D if args.tstar is None else args.tstar
    img = P2.recover(diff, tstar=tstar, seed=args.seed)
    print(f"saved {P2.save(img, f'{args.out}/{args.domain}')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--age", type=float, help="age in years (fine-tuned generator)")
    g.add_argument("--ages", help="comma-separated ages, e.g. 20,40,60,80 (fine-tuned generator)")
    g.add_argument("--finetuned", action="store_true",
                   help="unconditioned atlas of the fine-tuned generator (null age token)")
    ap.add_argument("--domain", default="brain", help="brain (3D, default) or chestxray (2D)")
    ap.add_argument("--class", dest="cls", type=int, default=3,
                    help="anatomy class of the released generator: 0 head-neck CT, 1 chest-abdomen CT, "
                         "2 leg CT, 3 T1 brain (default), 4 T2 brain, 5 abdomen MR, 6 knee MR")
    ap.add_argument("--weights", help="fine-tuned generator checkpoint: a path, or a file name of our Hugging Face repository")
    ap.add_argument("--out", default="outputs", help="output directory (default: outputs/)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the starting noise x_T (default 0)")
    ap.add_argument("--tstar", type=int, default=None,
                    help="stopping time t* (default 99 for 3D, 0 for 2D)")
    ap.add_argument("--cfg", type=float, default=1.0, help="age guidance scale (default 1.0 = none)")
    args = ap.parse_args()

    if args.domain != "brain":
        return run_2d(args)

    from atlas import pipeline as P
    finetuned = args.finetuned or args.age is not None or args.ages is not None or bool(args.weights)
    if finetuned and args.cls != P.CLASS_BRAIN_T1:
        ap.error("the fine-tuned generator covers T1 brain only; drop --class")
    if args.ages:
        ages = [float(a) for a in args.ages.split(",")]
    elif args.age is not None:
        ages = [args.age]
    else:
        ages = [None]

    print(f"device: {P.DEVICE}")
    if P.DEVICE == "cpu":
        print("  no GPU found: recovery on CPU takes hours")
    P.enable_determinism(args.seed)
    print(f"loading the {'fine-tuned' if finetuned else 'released'} generator and the autoencoder ...",
          flush=True)
    model, diff, ae = P.load_models(finetuned=finetuned, weights=args.weights)
    tstar = P.TSTAR if args.tstar is None else args.tstar

    for age in ages:
        if age is not None:
            tag = f"age{age:g}"
        elif finetuned:
            tag = "t1_brain_finetuned"
        else:
            tag = P.CLASS_NAME.get(args.cls, f"class{args.cls}")
        t0 = time.time()
        vol = P.recover(model, diff, ae, age=age, cls=args.cls, tstar=tstar, seed=args.seed,
                        cfg_scale=args.cfg)
        path = P.save(vol, f"{args.out}/{tag}")
        print(f"saved {path}  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
