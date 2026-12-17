#!/usr/bin/env python3
"""Evaluate a T1 brain template as a registration target (Table 1 of the paper).

Every subject of a held-out cohort is registered to the template with ANTs
(`antsRegistrationSyNQuick[b]`: rigid + affine + B-spline SyN). The same call is used for every
template, so differences between rows come from the template alone. Reported:

  Dice        mean pairwise overlap of the subjects' anatomical labels after warping them into
              template space (nearest neighbour). It measures anatomical correspondence.
  centrality  mean over brain voxels of the norm of the MEAN displacement field (mm). A template
              at the centre of the cohort has opposing fields that cancel.
  |u|         mean displacement magnitude inside the brain (mm), averaged over subjects.
  SDlogJ      Learn2Reg standard deviation of the log Jacobian determinant inside the brain.

Cohorts (place each under --data_root, see eval/README.md):
  ibsr18         IBSR_v2.0/IBSR_*/IBSR_*_ana_strip.nii.gz, labels IBSR_*_segTRI_ana.nii.gz
                 Dice over CSF, grey matter, white matter.
  mindboggle101  Mindboggle101/*_volumes/*/t1weighted_brain.nii.gz, labels labels.DKT31.manual.nii.gz
                 OASIS-TRT subjects excluded; Dice over seven merged cortical regions.
  abide          abide/nii/<id>/brain.nii.gz, labels aparc+aseg.nii.gz (see eval/prepare_abide.py)
                 Dice over the same seven cortical regions plus eight subcortical structures.

Usage: python eval/brain_eval.py --template atlas.nii.gz --dataset ibsr18 --data_root DATA --out results/
ANTs draws random sampling points, so repeated runs differ in the fourth decimal of Dice; the
paper reports the mean of three runs.
"""
import argparse, csv, glob, itertools, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.metrics import (ants_warp_to_index_frame, l2r_sdlogj_and_folds, mean_abs_displacement,
                          CentralityAccumulator, brain_mask)

# Mindboggle101 DKT31 (FreeSurfer 1000+/2000+ numbering) merged into seven cortical regions.
CORTICAL = {
    1: ("Frontal", [1003, 1012, 1014, 1017, 1018, 1019, 1020, 1024, 1027, 1028,
                    2003, 2012, 2014, 2017, 2018, 2019, 2020, 2024, 2027, 2028]),
    2: ("Parietal", [1008, 1022, 1025, 1029, 1031, 2008, 2022, 2025, 2029, 2031]),
    3: ("Temporal", [1007, 1009, 1015, 1030, 1034, 2007, 2009, 2015, 2030, 2034]),
    4: ("Occipital", [1005, 1011, 1013, 1021, 2005, 2011, 2013, 2021]),
    5: ("Cingulate", [1002, 1010, 1023, 1026, 2002, 2010, 2023, 2026]),
    6: ("Medial_Temporal", [1006, 1016, 2006, 2016]),
    7: ("Insula", [1035, 2035]),
}
# FreeSurfer aseg numbering, left/right merged.
SUBCORTICAL = {
    8: ("Thalamus", [10, 49]), 9: ("Caudate", [11, 50]), 10: ("Putamen", [12, 51]),
    11: ("Pallidum", [13, 52]), 12: ("Hippocampus", [17, 53]), 13: ("Amygdala", [18, 54]),
    14: ("Cerebellum", [7, 8, 46, 47]), 15: ("Brainstem", [16]),
}
TISSUE = {1: ("CSF", [1]), 2: ("GM", [2]), 3: ("WM", [3])}
READOUT = {"ibsr18": TISSUE, "mindboggle101": CORTICAL, "abide": {**CORTICAL, **SUBCORTICAL}}


def load_subjects(dataset, root):
    """List of dicts(id, image, label), sorted by image path."""
    if dataset == "ibsr18":
        imgs = sorted(glob.glob(os.path.join(root, "IBSR_v2.0", "IBSR_*", "IBSR_*_ana_strip.nii.gz")))
        pairs = [(re.search(r"IBSR_(\d+)", p).group(1), p, p.replace("_ana_strip.nii.gz", "_segTRI_ana.nii.gz"))
                 for p in imgs]
    elif dataset == "mindboggle101":
        imgs = sorted(glob.glob(os.path.join(root, "Mindboggle101", "*_volumes", "*", "t1weighted_brain.nii.gz")))
        imgs = [p for p in imgs if "OASIS-TRT" not in p]          # OASIS subjects overlap our training source
        pairs = [(os.path.basename(os.path.dirname(p)), p,
                  p.replace("t1weighted_brain.nii.gz", "labels.DKT31.manual.nii.gz")) for p in imgs]
    elif dataset == "abide":
        imgs = sorted(glob.glob(os.path.join(root, "abide", "nii", "*", "brain.nii.gz")))
        pairs = [(os.path.basename(os.path.dirname(p)), p, p.replace("brain.nii.gz", "aparc+aseg.nii.gz"))
                 for p in imgs]
    else:
        raise ValueError(dataset)
    subs = [dict(id=i, image=im, label=lb) for i, im, lb in pairs if os.path.exists(lb)]
    if not subs:
        raise SystemExit(f"no subjects found for {dataset} under {root}; see eval/README.md for the layout")
    return subs


def merge_labels(seg, groups):
    out = np.zeros_like(seg)
    for new, (_, olds) in groups.items():
        for o in olds:
            out[seg == o] = new
    return out


def pairwise_dice(labels, cats):
    """Mean over subject pairs of the mean Dice over categories present in the pair."""
    K = max(cats) + 1
    flat = [l.ravel().astype(np.int16) for l in labels]
    per = {c: [] for c in cats}; means = []
    for i, j in itertools.combinations(range(len(flat)), 2):
        conf = np.bincount(flat[i] * K + flat[j], minlength=K * K).reshape(K, K)
        sa, sb = conf.sum(1), conf.sum(0); dd = []
        for c in cats:
            if sa[c] + sb[c] > 0:
                d = 2.0 * conf[c, c] / (sa[c] + sb[c]); per[c].append(d); dd.append(d)
        if dd:
            means.append(np.mean(dd))
    return float(np.mean(means)), float(np.std(means)), len(means), {c: float(np.mean(v)) for c, v in per.items() if v}


def ncc(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64); a -= a.mean(); b -= b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", required=True, help="template NIfTI")
    ap.add_argument("--dataset", required=True, choices=sorted(READOUT))
    ap.add_argument("--data_root", required=True, help="folder holding IBSR_v2.0/, Mindboggle101/, abide/")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--tag", default=None, help="name used in output files (default: template file name)")
    ap.add_argument("--max_subjects", type=int, default=0, help="evaluate only the first N subjects (smoke test)")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", str(a.threads))
    import ants

    tag = a.tag or os.path.basename(a.template).replace(".nii.gz", "").replace(".nii", "")
    os.makedirs(a.out, exist_ok=True)
    fix = ants.image_read(a.template)
    mask, bg = brain_mask(fix.numpy())
    subs = load_subjects(a.dataset, a.data_root)
    if a.max_subjects:
        subs = subs[:a.max_subjects]
    print(f"[{tag}/{a.dataset}] template {fix.shape} spacing {fix.spacing}, brain fraction {mask.mean():.3f}, "
          f"{len(subs)} subjects", flush=True)

    groups = READOUT[a.dataset]; rows, warped = [], []
    centre = CentralityAccumulator()
    for s in subs:
        mov = ants.image_read(s["image"])
        reg = ants.registration(fixed=fix, moving=mov, type_of_transform="antsRegistrationSyNQuick[b]", verbose=False)
        warp = [f for f in reg["fwdtransforms"] if f.endswith((".nii.gz", ".nii"))][0]
        field = ants.image_read(warp)
        u = field.numpy().astype(np.float64)                         # (H, W, D, 3), millimetres
        jac = l2r_sdlogj_and_folds(ants_warp_to_index_frame(field), mask=mask.astype(np.float64))
        centre.add(u)
        lab = ants.apply_transforms(fixed=fix, moving=ants.image_read(s["label"]),
                                    transformlist=reg["fwdtransforms"], interpolator="nearestNeighbor")
        warped.append(merge_labels(lab.numpy().astype(np.int32), groups))
        rows.append(dict(id=s["id"], ncc=ncc(reg["warpedmovout"].numpy(), fix.numpy()),
                         disp_mm=mean_abs_displacement(u, mask), sdlogj=jac["sdlogj_l2r"],
                         folds=jac["folds_raw_brain"]))
        print(f"  {s['id']}: |u|={rows[-1]['disp_mm']:.3f} mm  SDlogJ={rows[-1]['sdlogj']:.4f}  "
              f"folds={rows[-1]['folds']:.0f}", flush=True)

    names = {k: v[0] for k, v in groups.items()}
    dice, dice_sd, n_pairs, per = pairwise_dice(warped, sorted(groups)) if len(warped) > 1 else (float("nan"), float("nan"), 0, {})
    summary = dict(tag=tag, dataset=a.dataset, template=os.path.abspath(a.template), n_subjects=len(rows),
                   dice=dice, dice_pair_sd=dice_sd, n_pairs=n_pairs,
                   dice_per_region={names[c]: v for c, v in per.items()},
                   centrality_mm=centre.result(mask)["mean_mag_brain_mm"],
                   disp_mm=float(np.mean([r["disp_mm"] for r in rows])),
                   sdlogj=float(np.mean([r["sdlogj"] for r in rows])),
                   folds_per_subject=float(np.mean([r["folds"] for r in rows])))
    with open(os.path.join(a.out, f"{tag}_{a.dataset}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(summary, open(os.path.join(a.out, f"{tag}_{a.dataset}.json"), "w"), indent=1)
    print(f"\n[{tag}/{a.dataset}] n={len(rows)}  Dice {dice:.3f}  centrality {summary['centrality_mm']:.2f} mm  "
          f"|u| {summary['disp_mm']:.2f} mm  SDlogJ {summary['sdlogj']:.3f}  folds/subject {summary['folds_per_subject']:.1f}")


if __name__ == "__main__":
    main()
