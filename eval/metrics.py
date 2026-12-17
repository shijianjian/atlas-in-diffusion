"""Registration metrics used in the paper, ported from public evaluation code.

  l2r_jacobian_determinant, l2r_sdlogj_and_folds, l2r_compute_dice
        Learn2Reg, MDL-UzL/L2R  evaluation/utils.py and evaluation/evaluation.py  (commit 88475095)
  vxm_jacobian_determinant, vxm_dice
        VoxelMorph, voxelmorph/voxelmorph  voxelmorph/py/utils.py                  (commit c4155e1b)
  mean_abs_displacement, CentralityAccumulator, brain_mask, ants_warp_to_index_frame
        this work; verified by the analytic cases of tests/test_metrics.py

The ported functions are kept line for line: tests/test_metrics.py compares their syntax trees
with the pinned upstream source and their outputs with the upstream functions themselves.

Conventions preserved exactly:
  * L2R: displacement as (1, 3, H, W, D), central differences [-0.5, 0, 0.5] via
    scipy.ndimage.correlate (constant padding), J = grad + I, 2-voxel crop on every side.
    SDlogJ = std(log(clip(det J + 3, 1e-9, 1e9))), masked when a mask is given;
    num_foldings = count(det J + 3 <= 0). The "+3" is in the official challenge code and is
    what "Learn2Reg SDlogJ" numerically means. The plain std(log det J) inside the mask is
    reported alongside, clearly labelled, because the offset compresses the quantity.
  * VoxelMorph: np.gradient of (disp + identity grid), no crop.
  * Displacements must be in VOXEL units in the ARRAY-INDEX frame. ANTs warps are in physical
    millimetres along the physical axes; `ants_warp_to_index_frame` converts them.
"""
import numpy as np
import scipy.ndimage


# ----------------------------------------------------------------------------- Learn2Reg (verbatim)
def l2r_jacobian_determinant(disp):
    _, _, H, W, D = disp.shape
    gradx = np.array([-0.5, 0, 0.5]).reshape(1, 3, 1, 1)
    grady = np.array([-0.5, 0, 0.5]).reshape(1, 1, 3, 1)
    gradz = np.array([-0.5, 0, 0.5]).reshape(1, 1, 1, 3)
    gradx_disp = np.stack([scipy.ndimage.correlate(disp[:, 0, :, :, :], gradx, mode='constant', cval=0.0),
                           scipy.ndimage.correlate(disp[:, 1, :, :, :], gradx, mode='constant', cval=0.0),
                           scipy.ndimage.correlate(disp[:, 2, :, :, :], gradx, mode='constant', cval=0.0)], axis=1)
    grady_disp = np.stack([scipy.ndimage.correlate(disp[:, 0, :, :, :], grady, mode='constant', cval=0.0),
                           scipy.ndimage.correlate(disp[:, 1, :, :, :], grady, mode='constant', cval=0.0),
                           scipy.ndimage.correlate(disp[:, 2, :, :, :], grady, mode='constant', cval=0.0)], axis=1)
    gradz_disp = np.stack([scipy.ndimage.correlate(disp[:, 0, :, :, :], gradz, mode='constant', cval=0.0),
                           scipy.ndimage.correlate(disp[:, 1, :, :, :], gradz, mode='constant', cval=0.0),
                           scipy.ndimage.correlate(disp[:, 2, :, :, :], gradz, mode='constant', cval=0.0)], axis=1)
    grad_disp = np.concatenate([gradx_disp, grady_disp, gradz_disp], 0)
    jacobian = grad_disp + np.eye(3, 3).reshape(3, 3, 1, 1, 1)
    jacobian = jacobian[:, :, 2:-2, 2:-2, 2:-2]
    jacdet = jacobian[0, 0, :, :, :] * (jacobian[1, 1, :, :, :] * jacobian[2, 2, :, :, :] - jacobian[1, 2, :, :, :] * jacobian[2, 1, :, :, :]) - \
             jacobian[1, 0, :, :, :] * (jacobian[0, 1, :, :, :] * jacobian[2, 2, :, :, :] - jacobian[0, 2, :, :, :] * jacobian[2, 1, :, :, :]) + \
             jacobian[2, 0, :, :, :] * (jacobian[0, 1, :, :, :] * jacobian[1, 2, :, :, :] - jacobian[0, 2, :, :, :] * jacobian[1, 1, :, :, :])
    return jacdet


def l2r_sdlogj_and_folds(disp_hwd3, mask=None):
    """disp_hwd3: (H, W, D, 3) in voxel units, index frame. Returns dict exactly as evaluation.py computes it,
    plus the plain (no +3) masked std(log det J) and the ANTs-style fold count on the raw det for reference."""
    jd_raw = l2r_jacobian_determinant(disp_hwd3[np.newaxis].transpose((0, 4, 1, 2, 3)))
    jac_det = (jd_raw + 3).clip(0.000000001, 1000000000)          # verbatim
    log_jac_det = np.log(jac_det)
    if mask is not None:
        sdlogj = float(np.ma.MaskedArray(log_jac_det, 1-mask[2:-2, 2:-2, 2:-2]).std())   # verbatim (evaluation.py)
    else:
        sdlogj = float(log_jac_det.std())
    num_foldings = float((jac_det <= 0).astype(float).sum())          # verbatim (on the +3-shifted det)
    out = dict(sdlogj_l2r=sdlogj, num_foldings_l2r=num_foldings)
    # reference-only extras (NOT L2R): plain log det J within mask, and raw fold count
    pos = jd_raw > 0
    if mask is not None:
        m = mask[2:-2, 2:-2, 2:-2].astype(bool); sel = pos & m
        out["sdlogj_plain_brain"] = float(np.log(jd_raw[sel]).std()) if sel.any() else np.nan
        out["folds_raw_brain"] = float(((jd_raw <= 0) & m).sum())
    out["sdlogj_plain_whole"] = float(np.log(jd_raw[pos]).std()) if pos.any() else np.nan
    out["folds_raw_whole"] = float((jd_raw <= 0).sum())
    return out


def l2r_compute_dice(fixed, moving, moving_warped, labels):
    from_scratch = []
    for i in labels:
        if ((fixed == i).sum() == 0) or ((moving == i).sum() == 0):
            from_scratch.append(np.nan)
        else:
            a, b = (fixed == i), (moving_warped == i)
            from_scratch.append(2.0 * np.logical_and(a, b).sum() / (a.sum() + b.sum()))
    return float(np.nanmean(from_scratch)), from_scratch


# ----------------------------------------------------------------------------- VoxelMorph (verbatim)
class _nd:
    """Shim for `pystrum.pynd.ndutils` (imported as `nd` in upstream voxelmorph) so the function below can stay verbatim."""
    @staticmethod
    def volsize2ndgrid(volshape):
        return np.meshgrid(*[np.arange(s) for s in volshape], indexing='ij')
nd = _nd


def vxm_jacobian_determinant(disp):
    """
    jacobian determinant of a displacement field.
    NB: to compute the spatial gradients, we use np.gradient.

    Parameters:
        disp: 2D or 3D displacement field of size [*vol_shape, nb_dims],
              where vol_shape is of len nb_dims

    Returns:
        jacobian determinant (scalar)
    """

    # check inputs
    volshape = disp.shape[:-1]
    nb_dims = len(volshape)
    assert len(volshape) in (2, 3), 'flow has to be 2D or 3D'

    # compute grid
    grid_lst = nd.volsize2ndgrid(volshape)
    grid = np.stack(grid_lst, len(volshape))

    # compute gradients
    J = np.gradient(disp + grid)

    # 3D glow
    if nb_dims == 3:
        dx = J[0]
        dy = J[1]
        dz = J[2]

        # compute jacobian components
        Jdet0 = dx[..., 0] * (dy[..., 1] * dz[..., 2] - dy[..., 2] * dz[..., 1])
        Jdet1 = dx[..., 1] * (dy[..., 0] * dz[..., 2] - dy[..., 2] * dz[..., 0])
        Jdet2 = dx[..., 2] * (dy[..., 0] * dz[..., 1] - dy[..., 1] * dz[..., 0])

        return Jdet0 - Jdet1 + Jdet2

    else:  # must be 2

        dfdx = J[0]
        dfdy = J[1]

        return dfdx[..., 0] * dfdy[..., 1] - dfdy[..., 0] * dfdx[..., 1]


def vxm_dice(array1, array2, labels=None, include_zero=False):
    if labels is None:
        labels = np.concatenate([np.unique(a) for a in [array1, array2]])
        labels = np.sort(np.unique(labels))
    if not include_zero:
        labels = np.delete(labels, np.argwhere(labels == 0))
    dicem = np.zeros(len(labels))
    for idx, label in enumerate(labels):
        top = 2 * np.sum(np.logical_and(array1 == label, array2 == label))
        bottom = np.sum(array1 == label) + np.sum(array2 == label)
        bottom = np.maximum(bottom, np.finfo(float).eps)
        dicem[idx] = top / bottom
    return dicem


# ----------------------------------------------------------------------------- displacement magnitude & centrality (ours)
# No public reference implementation exists for these two (MultiMorph ships no evaluation code; Dalca 2019 none).
# They follow the papers' stated definitions and are verified by the analytic cases in tests/test_metrics.py, section E.
#   mean_abs_displacement : Dalca 2019 "average displacement size"   = mean over masked voxels of |u(x)|, one subject
#   CentralityAccumulator : MultiMorph / Dalca "‖ū‖₂"                  = norm of the MEAN forward field over subjects
# Units are whatever the input fields are in (ANTs warps: mm). Nothing here rescales by spacing.
def mean_abs_displacement(u, mask):
    """u: (H, W, D, 3); mask: bool (H, W, D). Returns mean |u| inside the mask (nan for an empty mask)."""
    mag = np.sqrt((np.asarray(u, dtype=np.float64) ** 2).sum(-1)); m = np.asarray(mask, bool)
    return float(mag[m].mean()) if m.any() else float("nan")


class CentralityAccumulator:
    """Running mean of forward displacement fields, accumulated subject by subject."""
    def __init__(self): self.usum, self.n = None, 0
    def add(self, u):
        u = np.asarray(u, dtype=np.float64); self.usum = u.copy() if self.usum is None else self.usum + u; self.n += 1
    def mean_field(self): return None if self.n == 0 else self.usum / self.n
    def result(self, mask):
        if self.n == 0: return None
        ubar = self.mean_field(); mag = np.sqrt((ubar ** 2).sum(-1)); m = np.asarray(mask, bool)
        return dict(mean_mag_brain_mm=float(mag[m].mean()) if m.any() else float("nan"),
                    rms_brain_mm=float(np.sqrt((mag[m] ** 2).mean())) if m.any() else float("nan"),
                    l2_norm_whole=float(np.sqrt((ubar ** 2).sum())), n_fields=self.n)


def brain_mask(arr, frac=0.10):
    """Background-aware foreground mask: background = median of the 8 corner
    blocks, foreground = voxels differing from it by > frac of the intensity range. Works for 0- and negative-
    background templates alike."""
    c = 8
    corners = np.concatenate([arr[:c, :c, :c].ravel(), arr[-c:, :c, :c].ravel(), arr[:c, -c:, :c].ravel(),
                              arr[:c, :c, -c:].ravel(), arr[-c:, -c:, :c].ravel(), arr[-c:, :c, -c:].ravel(),
                              arr[:c, -c:, -c:].ravel(), arr[-c:, -c:, -c:].ravel()])
    bg = float(np.median(corners)); rng = float(arr.max() - arr.min())
    return np.abs(arr - bg) > frac * rng, bg


# ----------------------------------------------------------------------------- frame conversion
def ants_warp_to_index_frame(warp_img):
    """ANTs displacement image (vector, physical mm along ITK physical axes) -> (H, W, D, 3) in VOXELS along the
    array index axes, which is what L2R and VoxelMorph assume. u_index = D^-1 u_phys / spacing."""
    u = warp_img.numpy().astype(np.float64)                        # (H, W, D, 3), physical mm
    D = np.array(warp_img.direction, dtype=np.float64).reshape(3, 3)
    sp = np.array(warp_img.spacing[:3], dtype=np.float64)
    u_idx = u @ np.linalg.inv(D).T                                 # rotate components into index axes
    return u_idx / sp
