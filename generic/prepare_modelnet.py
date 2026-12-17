#!/usr/bin/env python3
"""Build the aligned ModelNet40 population used for the 3D shape atlases of the paper.

Reads the point-cloud release of ModelNet40 on the Hugging Face Hub (dataset `jxie/modelnet40`,
8192 points per shape in [-1, 1], parquet files), keeps one category, brings every shape to a
common orientation, and voxelises it to a soft-occupancy volume. The result is a `.npy` array
(N, R, R, R) in [0, 1] that `generic/train.py --dims 3` reads directly.

    huggingface-cli download jxie/modelnet40 --repo-type dataset --local-dir modelnet40
    python generic/prepare_modelnet.py --raw modelnet40/data --category airplane --out airplane.npy
    python generic/train.py --data airplane.npy --out runs/airplane --dims 3
    python generic/recover.py --run runs/airplane

The paper uses the defaults (32^3, surface occupancy) for airplane and chair. Needs `pyarrow`.
"""
import argparse, json, os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_fill_holes, binary_closing, binary_dilation

LABELS = {"airplane": 0, "car": 7, "chair": 8, "guitar": 17, "person": 24}
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--raw", required=True, help="folder with the ModelNet40 parquet files")
ap.add_argument("--category", default="airplane", choices=sorted(LABELS))
ap.add_argument("--out", required=True, help="output .npy file")
ap.add_argument("--res", type=int, default=32, help="grid size")
ap.add_argument("--up", type=int, default=1, help="index of the up axis in the raw data")
ap.add_argument("--solid", action="store_true", help="fill the interior instead of keeping the surface")
ap.add_argument("--montage", action="store_true", help="also write top- and side-view montages next to the output")
a = ap.parse_args()
CAT, RES, UP, SOLID = a.category, a.res, a.up, a.solid

import pyarrow.parquet as pq
P = []
for p in sorted(os.path.join(a.raw, f) for f in os.listdir(a.raw) if f.endswith(".parquet")):
    T = pq.read_table(p); idx = np.nonzero(T.column("label").to_numpy() == LABELS[CAT])[0]
    col = T.column("inputs")
    for i in idx: P.append(np.array(col[int(i)].as_py(), np.float32))
print(CAT, "shapes:", len(P), flush=True)
if not P: raise SystemExit(f"no shapes of category {CAT} found in {a.raw}")

def proj(pts, a, b, n=48):   # 2D max-projection image of a point cloud onto axes (a,b)
    im = np.zeros((n, n), np.float32); u = ((pts[:, a] + 1) / 2 * (n - 1)).astype(int).clip(0, n - 1); v = ((pts[:, b] + 1) / 2 * (n - 1)).astype(int).clip(0, n - 1)
    np.add.at(im, (n - 1 - v, u), 1); return np.clip(im / max(im.max(), 1) * 3, 0, 1)
def montage(shapes, a, b, path, k=64):
    tiles = [proj(s, a, b) for s in shapes[:k]]; rows = [np.concatenate(tiles[r*8:(r+1)*8], 1) for r in range(len(tiles)//8)]
    Image.fromarray((np.concatenate(rows, 0) * 255).astype(np.uint8)).resize((768, 768), Image.NEAREST).save(path)
def pca_axes(pts):
    c = pts - pts.mean(0); w, v = np.linalg.eigh(np.cov(c.T)); return w[::-1], v[:, ::-1]   # descending variance

def align(pts):
    # 1) up axis fixed by the dataset's convention (index UP) -> new z; in-plane axes -> PCA on the horizontal plane
    h = [i for i in range(3) if i != UP]; q = pts[:, h]; z = pts[:, UP]
    c = q - q.mean(0); w, v = np.linalg.eigh(np.cov(c.T)); v = v[:, ::-1]
    a1 = c @ v[:, 0]; a2 = c @ v[:, 1]                       # a1: longest horizontal axis
    if CAT == "airplane":
        # fuselage = axis along which the tail fin (highest points) sits far from the center; wingspan axis has the fin near 0
        # the fuselage is a dense tube on the centerline: the marginal along the WINGSPAN axis is sharply peaked at 0,
        # the marginal along the FUSELAGE axis is flat -> fuselage = axis with the lower peak fraction
        def peak(v): h, _ = np.histogram(v, bins=24); return h.max() / len(v)
        if peak(a1) > peak(a2): a1, a2 = a2, a1
        top = z > np.percentile(z, 92)
        # nose forward (+x): the fin marks the tail -> put the tail at -x
        if a1[top].mean() > 0: a1 = -a1
    elif CAT in ("car", "person", "guitar"):
        # longest horizontal axis -> x (car length, person shoulders); front/back decided by the template step below
        pass
    else:  # chair: backrest is the tallest part; put it at -y; longest horizontal axis irrelevant
        top = z > np.percentile(z, 70)
        d = np.array([a1[top].mean(), a2[top].mean()]); ang = np.arctan2(d[1], d[0])
        rot = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]]); a12 = np.stack([a1, a2], 1) @ rot.T
        a1, a2 = -a12[:, 1], a12[:, 0]   # backrest direction -> -y; x = to the right
    out = np.stack([a1, a2, z - z.mean()], 1)
    out /= np.abs(out).max() * 1.08   # fit in [-1,1] with margin
    return out.astype(np.float32)
A = [align(s) for s in P]
# --- template refinement: choose, per shape, the rigid yaw/mirror candidate that best matches the population mean projections
def cands(pts):
    out = []
    for k in ((0, 2) if CAT in ("airplane", "car", "person", "guitar") else (0,)):
        th = k * np.pi / 2; Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]], np.float32)
        q = pts @ Rz.T; out.append(q); out.append(q * np.array([1, -1, 1], np.float32))
    return out
def nccv(u, v): u = u.ravel() - u.mean(); v = v.ravel() - v.mean(); return float((u * v).sum() / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-8))
for rnd in range(3):
    tmpl_top = np.mean([proj(s, 0, 1) for s in A], 0); tmpl_side = np.mean([proj(s, 0, 2) for s in A], 0)
    new, changed = [], 0
    for s in A:
        cs = cands(s); sc = [nccv(proj(c, 0, 1), tmpl_top) + nccv(proj(c, 0, 2), tmpl_side) for c in cs]; j = int(np.argmax(sc))
        new.append(cs[j]); changed += int(j != 0)
    A = new; print(f"refine round {rnd}: {changed} shapes re-oriented", flush=True)
# soft occupancy: Gaussian splat of points on RxRxR grid
V = np.zeros((len(A), RES, RES, RES), np.float32)
for k, s in enumerate(A):
    ijk = ((s + 1) / 2 * (RES - 1)).round().astype(int).clip(0, RES - 1); g = np.zeros((RES, RES, RES), np.float32)
    np.add.at(g, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1.0)
    if SOLID:
        m = g > 0; m = binary_closing(binary_dilation(m, iterations=1), iterations=3)
        f3 = binary_fill_holes(m)                                    # 3D fill (fails where the shell has gaps)
        f2 = np.zeros_like(m)                                        # per-slice 2D fills along each axis, OR-ed
        for ax in range(3):
            mm = np.moveaxis(m, ax, 0); ff = np.stack([binary_fill_holes(sl) for sl in mm]); f2 |= np.moveaxis(ff, 0, ax)
        m = f3 | f2
        V[k] = np.clip(gaussian_filter(m.astype(np.float32), 0.7) * 1.15, 0, 1)
    else:
        g = gaussian_filter(g, 0.8); V[k] = np.clip(g / (g.max() + 1e-8) * 2.0, 0, 1)

if a.montage:
    stem = os.path.splitext(a.out)[0]
    montage(A, 0, 1, stem + "_top.png"); montage(A, 0, 2, stem + "_side.png")
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.save(a.out, V)
json.dump(dict(category=CAT, n=len(A), res=RES, up_axis=UP, solid=SOLID), open(os.path.splitext(a.out)[0] + ".json", "w"))
print(f"saved {a.out}  n={len(A)} res={RES} solid={SOLID}", flush=True)
