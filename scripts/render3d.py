#!/usr/bin/env python3
"""Render a recovered 3D atlas as a rotating surface (GIF) and as three orthogonal slices (PNG).

    python scripts/render3d.py outputs/t1_brain.nii.gz --out examples/3d/t1_brain
    python scripts/render3d.py runs/airplane/atlas.npy --out examples/3d/airplane --level 0.5 --no_slices

Writes <out>.gif and, unless --no_slices is given, <out>_slices.png. Needs scikit-image.
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
from skimage.measure import marching_cubes


def load(path):
    """Volume as float in [0, 1], axes (x, y, z) with z up."""
    if path.endswith((".nii", ".nii.gz")):
        import nibabel as nib
        v = np.asarray(nib.as_closest_canonical(nib.load(path)).dataobj, np.float32)
    else:
        v = np.load(path)
        v = v[v.files[0]] if hasattr(v, "files") else v
        v = np.squeeze(np.asarray(v, np.float32))
    lo, hi = float(v.min()), float(v.max())
    return (v - lo) / (hi - lo + 1e-8)


def surface(v, level, max_size, smooth):
    f = min(1.0, max_size / max(v.shape))
    if f < 1.0:
        v = zoom(v, f, order=1)
    if smooth > 0:
        v = gaussian_filter(v, smooth)
    v = np.pad(v, 1)                                    # close surfaces that touch the border
    verts, faces, _, _ = marching_cubes(v, level)
    return verts - (np.array(v.shape) - 1) / 2.0, faces, max(v.shape) / 2.0


def frame(verts, faces, half, azim, elev, px, color, zoom_by=1.0):
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-8
    a, e = np.deg2rad(azim), np.deg2rad(elev)
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    key = view + np.array([0.0, 0.0, 0.6]); key /= np.linalg.norm(key)   # light travels with the camera
    shade = 0.25 + 0.75 * np.abs(n @ key)
    fig = plt.figure(figsize=(px / 100, px / 100), dpi=100, facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1], projection="3d", facecolor="black")
    ax.add_collection3d(Poly3DCollection(tri, facecolors=np.outer(shade, color), edgecolors="none"))
    r = half * 0.82 / zoom_by
    ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=elev, azim=azim); ax.set_axis_off()
    fig.canvas.draw()
    im = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return Image.fromarray(im)


def slices(v, path):
    c = [s // 2 for s in v.shape]
    views = [np.rot90(v[c[0]]), np.rot90(v[:, c[1]]), np.rot90(v[:, :, c[2]])]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), facecolor="black")
    for ax, im, name in zip(axes, views, ["sagittal", "coronal", "axial"]):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1); ax.set_axis_off()
        ax.set_title(name, color="white", fontsize=10)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0.02)
    fig.savefig(path, dpi=110, facecolor="black"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("volume", help=".nii.gz or .npy volume")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--level", type=float, default=0.15, help="iso-level in [0, 1] after min-max scaling")
    ap.add_argument("--max_size", type=int, default=96, help="resample so that the longest side is at most this")
    ap.add_argument("--smooth", type=float, default=0.8, help="Gaussian sigma (voxels) before meshing")
    ap.add_argument("--frames", type=int, default=36); ap.add_argument("--elev", type=float, default=18)
    ap.add_argument("--px", type=int, default=260); ap.add_argument("--ms", type=int, default=90, help="time per frame")
    ap.add_argument("--color", default="0.86,0.84,0.80", help="surface colour, r,g,b in [0, 1]")
    ap.add_argument("--zoom", type=float, default=1.0, help="enlarge the object in the frame")
    ap.add_argument("--no_slices", action="store_true")
    a = ap.parse_args()

    v = load(a.volume)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if not a.no_slices:
        slices(v, a.out + "_slices.png")
    verts, faces, half = surface(v, a.level, a.max_size, a.smooth)
    color = np.array([float(c) for c in a.color.split(",")])
    ims = [frame(verts, faces, half, 360.0 * k / a.frames, a.elev, a.px, color, a.zoom) for k in range(a.frames)]
    pal = ims[0].quantize(64)
    ims = [im.quantize(palette=pal) for im in ims]
    ims[0].save(a.out + ".gif", save_all=True, append_images=ims[1:], duration=a.ms, loop=0, optimize=True)
    print(f"saved {a.out}.gif  ({len(faces)} triangles)")
