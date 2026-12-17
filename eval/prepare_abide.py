#!/usr/bin/env python3
"""Download and convert the ABIDE-I evaluation cohort (163 adult typical controls).

For every id in eval/abide_subjects.txt this fetches the FreeSurfer 5.1 `brain.mgz`
(skull-stripped, 1 mm conformed) and `aparc+aseg.mgz` from the public FCP-INDI bucket and writes
them as NIfTI with the original affine, so image and labels share one physical frame:

    <data_root>/abide/nii/<id>/brain.nii.gz
    <data_root>/abide/nii/<id>/aparc+aseg.nii.gz

Usage: python eval/prepare_abide.py --data_root DATA
"""
import argparse, os, urllib.request
import numpy as np, nibabel as nib

BASE = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs/freesurfer/5.1"
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--subjects", default=os.path.join(HERE, "abide_subjects.txt"))
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.subjects) if l.strip()]
    ok, bad = 0, []
    for n, sid in enumerate(ids, 1):
        fs = os.path.join(a.data_root, "abide", "fs", sid); out = os.path.join(a.data_root, "abide", "nii", sid)
        if os.path.exists(os.path.join(out, "brain.nii.gz")) and os.path.exists(os.path.join(out, "aparc+aseg.nii.gz")):
            ok += 1; continue
        os.makedirs(fs, exist_ok=True)
        try:
            for f in ("brain.mgz", "aparc+aseg.mgz"):
                dst = os.path.join(fs, f)
                if not os.path.exists(dst) or os.path.getsize(dst) == 0:
                    urllib.request.urlretrieve(f"{BASE}/{sid}/mri/{f.replace('+', '%2B')}", dst)
            b = nib.load(os.path.join(fs, "brain.mgz")); l = nib.load(os.path.join(fs, "aparc+aseg.mgz"))
            ba = np.asanyarray(b.dataobj).astype(np.float32); la = np.asanyarray(l.dataobj).astype(np.int32)
            if ba.shape != la.shape or (la >= 1000).sum() < 1000 or (ba > 0).mean() < 0.02:
                raise ValueError(f"unusable volumes {ba.shape} {la.shape}")
            os.makedirs(out, exist_ok=True)
            nib.save(nib.Nifti1Image(ba, b.affine), os.path.join(out, "brain.nii.gz"))
            nib.save(nib.Nifti1Image(la, l.affine), os.path.join(out, "aparc+aseg.nii.gz"))
            ok += 1
        except Exception as e:
            bad.append((sid, str(e)[:100]))
        print(f"{n}/{len(ids)} {sid}", flush=True)
    print(f"ready: {ok} of {len(ids)} subjects")
    for sid, e in bad:
        print(f"  failed {sid}: {e}")


if __name__ == "__main__":
    main()
