#!/usr/bin/env python3
"""Verification of eval/metrics.py. Run `pytest tests/test_metrics.py` or `python tests/test_metrics.py`.

A. VERBATIM          each ported function has the same syntax tree as the upstream function at the
                     pinned commit (comments and whitespace ignored; any semantic edit fails).
B. UPSTREAM EXECUTED the upstream source itself is executed and must return the same arrays as the port.
C. ANALYTIC          inputs with hand-computable answers for det J, SDlogJ, folds, Dice, centrality.
D. FRAME             ANTs image with direction diag(-1,-1,1): components flip, det J is invariant.
E. EDGE CASES        centrality, displacement magnitude and the brain mask.

A and B need network access to fetch the two upstream repositories at their pinned commits
(cached in tests/_refclones, or the directory named by REFCLONES). D needs antspyx. A section
whose requirement is missing is reported as skipped, never as passed.
"""
import ast, os, subprocess, sys, textwrap, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
from eval import metrics as R
METRICS_PY = os.path.join(ROOT, "eval", "metrics.py")
CLONES = os.environ.get("REFCLONES", os.path.join(HERE, "_refclones"))
UP = {"L2R": ("https://github.com/MDL-UzL/L2R.git", "evaluation/utils.py", "88475095e35442087a24439ff34ec09f54bc7dac"),
      "voxelmorph": ("https://github.com/voxelmorph/voxelmorph.git", "voxelmorph/py/utils.py", "c4155e1baf04bc8f1774775b23a6027b58b37e00")}


def fetch_pinned():
    """Check out both upstream repositories at their pinned commits. Returns an error string or None."""
    os.makedirs(CLONES, exist_ok=True)
    for k, (url, _, sha) in UP.items():
        d = os.path.join(CLONES, k)
        git = lambda *a: subprocess.run(["git", "-C", d, *a], capture_output=True, text=True)
        if not os.path.isdir(os.path.join(d, ".git")):
            os.makedirs(d, exist_ok=True)
            if git("init", "-q").returncode or git("remote", "add", "origin", url).returncode:
                return f"cannot initialise {d}"
        if git("rev-parse", "HEAD").stdout.strip() != sha:
            if git("fetch", "-q", "--depth", "1", "origin", sha).returncode or git("checkout", "-q", "FETCH_HEAD").returncode:
                return f"cannot fetch {k} at {sha[:8]} (no network?)"
        if git("rev-parse", "HEAD").stdout.strip() != sha:
            return f"{k} is not at the pinned commit {sha[:8]}"
    return None


def func_src(path, name):
    tree = ast.parse(open(path).read())
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == name: return ast.get_source_segment(open(path).read(), n)
    raise KeyError(name)
def norm(src):   # semantic comparison: strip docstrings/comments/blank lines, normalise whitespace
    t = ast.parse(textwrap.dedent(src)); f = t.body[0]
    if f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant): f.body = f.body[1:]
    return ast.dump(t, annotate_fields=False)



def run_checks():
    """Run every check. Returns (results, skipped): results is a list of (name, passed, detail)."""
    results, skipped = [], []
    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    from scipy.ndimage import gaussian_filter
    rng = np.random.RandomState(0); S = (40, 44, 36)
    u = np.stack([gaussian_filter(rng.randn(*S), 3) * 4 for _ in range(3)], -1)
    a = rng.randint(0, 4, S); b = rng.randint(0, 4, S)

    err = fetch_pinned()
    if err:
        skipped.append(f"A verbatim and B upstream-executed ({err})")
    else:
        ours_src = open(METRICS_PY).read()
        # ---------------------------------------------------------------- A. verbatim
        pairs = [("L2R", "jacobian_determinant", "l2r_jacobian_determinant"), ("voxelmorph", "jacobian_determinant", "vxm_jacobian_determinant"),
                 ("voxelmorph", "dice", "vxm_dice")]
        for repo, up_name, our_name in pairs:
            up = func_src(os.path.join(CLONES, repo, UP[repo][1]), up_name)
            mine = func_src(METRICS_PY, our_name).replace(f"def {our_name}", f"def {up_name}", 1)
            same = norm(up) == norm(mine)
            check(f"A verbatim {repo}.{up_name} == eval.metrics.{our_name} (AST-identical)", same)
        # L2R SDlogJ / num_foldings lines from evaluation.py, compared literally
        ev = open(os.path.join(CLONES, "L2R", "evaluation/evaluation.py")).read()
        for frag in ["+ 3).clip(0.000000001, 1000000000)", "np.log(jac_det)", "(jac_det <= 0).astype(float).sum()", "1-mask[2:-2, 2:-2, 2:-2]).std()"]:
            check(f"A L2R evaluation.py fragment reproduced: {frag}", frag in ev and frag.replace(" ", "") in ours_src.replace(" ", ""))

        # ---------------------------------------------------------------- B. upstream executed directly
        ns_l2r = {"np": np, "scipy": __import__("scipy.ndimage")}; exec(func_src(os.path.join(CLONES, "L2R", UP["L2R"][1]), "jacobian_determinant"), ns_l2r)
        ns_vxm = {"np": np}
        class _nd:   # minimal stand-in for pystrum.pynd.ndutils.volsize2ndgrid used by upstream voxelmorph
            @staticmethod
            def volsize2ndgrid(volshape): return np.meshgrid(*[np.arange(s) for s in volshape], indexing="ij")
        ns_vxm["nd"] = _nd; exec(func_src(os.path.join(CLONES, "voxelmorph", UP["voxelmorph"][1]), "jacobian_determinant"), ns_vxm)
        exec(func_src(os.path.join(CLONES, "voxelmorph", UP["voxelmorph"][1]), "dice"), ns_vxm)
        jl_up = ns_l2r["jacobian_determinant"](u[np.newaxis].transpose(0, 4, 1, 2, 3)); jl_me = R.l2r_jacobian_determinant(u[np.newaxis].transpose(0, 4, 1, 2, 3))
        check("B upstream L2R jacobian == port (random smooth field)", np.array_equal(jl_up, jl_me), f"max|diff|={np.abs(jl_up-jl_me).max():.2e}")
        jv_up = ns_vxm["jacobian_determinant"](u); jv_me = R.vxm_jacobian_determinant(u)
        check("B upstream VoxelMorph jacobian == port", np.allclose(jv_up, jv_me, atol=1e-12), f"max|diff|={np.abs(jv_up-jv_me).max():.2e}")
        check("B L2R and VoxelMorph agree in the interior (same central differences)", np.allclose(jl_up, jv_up[2:-2, 2:-2, 2:-2], atol=1e-9))
        check("B upstream VoxelMorph dice == port", np.allclose(ns_vxm["dice"](a, b, [1, 2, 3]), R.vxm_dice(a, b, [1, 2, 3])))

    # ---------------------------------------------------------------- C. analytic
    z = np.zeros(S + (3,))
    jz = R.l2r_jacobian_determinant(z[np.newaxis].transpose(0, 4, 1, 2, 3))
    check("C identity field: det J == 1 everywhere", np.allclose(jz, 1.0))
    m = np.ones(S); r = R.l2r_sdlogj_and_folds(z, mask=m)
    check("C identity: L2R SDlogJ == 0, folds == 0", abs(r["sdlogj_l2r"]) < 1e-12 and r["num_foldings_l2r"] == 0 and abs(r["sdlogj_plain_brain"]) < 1e-12 and r["folds_raw_brain"] == 0)
    s = 1.3; g = np.stack(np.meshgrid(*[np.arange(n, dtype=float) for n in S], indexing="ij"), -1); us = (s - 1) * g
    js = R.l2r_jacobian_determinant(us[np.newaxis].transpose(0, 4, 1, 2, 3))
    check(f"C uniform scale {s}: det J == {s**3:.4f} in interior", np.allclose(js, s ** 3, atol=1e-9), f"mean={js.mean():.6f}")
    uinv = np.zeros(S + (3,)); uinv[..., 0] = -2 * g[..., 0]      # x -> -x : det J = -1
    ji = R.l2r_jacobian_determinant(uinv[np.newaxis].transpose(0, 4, 1, 2, 3)); rf = R.l2r_sdlogj_and_folds(uinv, mask=m)
    check("C inversion x->-x: det J == -1, raw folds == all interior voxels", np.allclose(ji, -1.0) and rf["folds_raw_brain"] == ji.size,
          f"folds_raw={rf['folds_raw_brain']:.0f} interior={ji.size}; L2R(+3) folds={rf['num_foldings_l2r']:.0f} (expected 0: det+3=2>0 -- documents the +3 quirk)")
    A = np.zeros((10, 10, 10), int); B = np.zeros((10, 10, 10), int); A[:6] = 1; B[2:8] = 1    # |A|=600 |B|=600 |A∩B|=400 -> 800/1200
    check("C Dice hand-computed 2*400/(600+600)", np.isclose(R.vxm_dice(A, B, [1])[0], 800 / 1200) and np.isclose(R.l2r_compute_dice(A, B, B, [1])[0], 800 / 1200))
    v = np.zeros(S + (3,)); v[..., 1] = 2.5
    fields = [v, -v, v, -v]; ubar = np.mean(fields, 0); magmean = np.mean([np.sqrt((f ** 2).sum(-1)).mean() for f in fields])
    check("C centrality: cancelling fields -> ‖ū‖ == 0 while mean|u| == 2.5", np.allclose(np.sqrt((ubar ** 2).sum(-1)), 0) and np.isclose(magmean, 2.5))
    ubar2 = np.mean([v, v, v], 0); check("C centrality: identical fields -> ‖ū‖ == |v| == 2.5", np.allclose(np.sqrt((ubar2 ** 2).sum(-1)), 2.5))

    # ---------------------------------------------------------------- D. frame conversion (needs ANTs)
    try:
        import ants
        img = ants.from_numpy(np.zeros(S, np.float32), spacing=(1.0, 1.0, 1.0), direction=np.diag([-1.0, -1.0, 1.0]))
        uphys = np.zeros(S + (3,), np.float32); uphys[..., 0] = 1.0; uphys[..., 1] = -2.0; uphys[..., 2] = 3.0
        w = ants.from_numpy(uphys, spacing=(1.0, 1.0, 1.0), direction=np.diag([-1.0, -1.0, 1.0]), has_components=True)
        ui = R.ants_warp_to_index_frame(w)
        check("D direction diag(-1,-1,1): components (1,-2,3) phys -> (-1,2,3) index", np.allclose(ui[0, 0, 0], [-1, 2, 3]))
        # det J invariance under the frame change for a random field
        wr = ants.from_numpy((u * 0.5).astype(np.float32), spacing=(1.0, 1.0, 1.0), direction=np.diag([-1.0, -1.0, 1.0]), has_components=True)
        ja = R.l2r_jacobian_determinant(R.ants_warp_to_index_frame(wr)[np.newaxis].transpose(0, 4, 1, 2, 3))
        jb = R.l2r_jacobian_determinant((u * 0.5)[np.newaxis].transpose(0, 4, 1, 2, 3))
        # Real invariance check. With direction D (here diag(-1,-1,1)) physical axes are x_phys = D @ (index * spacing).
        # det J is a similarity invariant, so det(I + d u_phys / d x_phys) computed with PHYSICAL-axis derivatives must equal
        # det(I + d u_idx / d index) computed by the reference code on the converted field. Physical derivative along axis k
        # is (1/D_kk) * d/d index_k for a diagonal D (sign flip for -1 entries).
        Dm = np.diag([-1.0, -1.0, 1.0]); up = (u * 0.5)
        Gp = np.stack([np.gradient(up, axis=k) / Dm[k, k] for k in range(3)], -2)     # (...,3 axes, 3 comps): d u_c / d x_phys_k
        Jp = np.eye(3) + Gp.transpose(0, 1, 2, 4, 3)                                  # J[c,k] = δ_ck + d u_c/d x_k
        det_phys = np.linalg.det(Jp)[2:-2, 2:-2, 2:-2]
        check("D det J from converted field == det J from physical field with physical-axis derivatives",
              np.allclose(ja, det_phys, atol=1e-9), f"max|diff|={np.abs(ja-det_phys).max():.2e}")
        check("D converting a field with NO direction flip is the identity", np.allclose(R.ants_warp_to_index_frame(
              ants.from_numpy(up.astype(np.float32), spacing=(1.0, 1.0, 1.0), direction=np.eye(3), has_components=True)), up, atol=1e-6))
        sp2 = ants.from_numpy(uphys, spacing=(2.0, 2.0, 2.0), direction=np.diag([-1.0, -1.0, 1.0]), has_components=True)
        check("D spacing 2 mm: 1 mm displacement -> 0.5 voxel", np.allclose(R.ants_warp_to_index_frame(sp2)[0, 0, 0], [-0.5, 1.0, 1.5]))
    except ImportError:
        skipped.append("D frame conversion (antspyx not installed)")

    # ---------------------------------------------------------------- E. edge cases for centrality / displacement / mask
    # These test the exact functions eval/brain_eval.py calls.
    mad, CA, bm = R.mean_abs_displacement, R.CentralityAccumulator, R.brain_mask
    E = (12, 14, 10); mE = np.zeros(E, bool); mE[3:9, 4:10, 2:8] = True; nvox = E[0] * E[1] * E[2]
    def cen(fields, mask=mE):
        c = CA(); [c.add(f) for f in fields]; return c.result(mask)
    zero = np.zeros(E + (3,))
    r = cen([zero, zero, zero]); check("E1 all-zero fields: ‖ū‖=0, mean|u|=0, rms=0, l2=0", r["mean_mag_brain_mm"] == 0 and r["rms_brain_mm"] == 0 and r["l2_norm_whole"] == 0 and mad(zero, mE) == 0)
    rng = np.random.RandomState(1); f1 = rng.randn(*E, 3)
    r = cen([f1]); check("E2 single field: centrality mean_mag == mean|u| of that field; rms >= mean", np.isclose(r["mean_mag_brain_mm"], mad(f1, mE)) and r["rms_brain_mm"] >= r["mean_mag_brain_mm"] - 1e-12)
    v = np.zeros(E + (3,)); v[..., 0], v[..., 1], v[..., 2] = 3.0, -4.0, 0.0        # |v| = 5
    r = cen([v, -v]); check("E3 opposite fields ±v: ‖ū‖=0 while mean|u|=5", r["mean_mag_brain_mm"] == 0 and mad(v, mE) == 5.0 and mad(-v, mE) == 5.0)
    r = cen([v] * 7); check("E4 constant translation over 7 subjects: ‖ū‖ mean=5, rms=5, l2=5*sqrt(Nvox)", np.isclose(r["mean_mag_brain_mm"], 5) and np.isclose(r["rms_brain_mm"], 5) and np.isclose(r["l2_norm_whole"], 5 * np.sqrt(nvox)))
    noise = rng.randn(*E, 3) * 2.0; r = cen([v + noise, v - noise, v + 0.5 * noise, v - 0.5 * noise])
    check("E5 common component + symmetric ±noise: ‖ū‖ == |common| exactly", np.isclose(r["mean_mag_brain_mm"], 5, atol=1e-12))
    fs = [rng.randn(*E, 3) for _ in range(9)]; ubar = np.mean(fs, 0); ubar_mag = np.sqrt((ubar ** 2).sum(-1)); mean_mag = np.mean([np.sqrt((f ** 2).sum(-1)) for f in fs], 0)
    check("E6 triangle inequality: |ū(x)| <= mean_i|u_i(x)| at every voxel", np.all(ubar_mag <= mean_mag + 1e-12))
    r_in = cen(fs); fs_out = [f.copy() for f in fs]
    for f in fs_out: f[~mE] = 1e6 * rng.randn(*f[~mE].shape)
    r_out = cen(fs_out); check("E7 mask locality: garbage outside the mask changes nothing inside", np.isclose(r_in["mean_mag_brain_mm"], r_out["mean_mag_brain_mm"]) and np.isclose(r_in["rms_brain_mm"], r_out["rms_brain_mm"]) and np.isclose(mad(fs[0], mE), mad(fs_out[0], mE)))
    check("E7b l2_norm_whole is NOT masked (documented): it does change", not np.isclose(r_in["l2_norm_whole"], r_out["l2_norm_whole"]))
    rk = cen([2.5 * f for f in fs]); check("E8 homogeneity: scaling fields by 2.5 scales ‖ū‖ and mean|u| by 2.5", np.isclose(rk["mean_mag_brain_mm"], 2.5 * r_in["mean_mag_brain_mm"]) and np.isclose(mad(2.5 * fs[0], mE), 2.5 * mad(fs[0], mE)))
    rp = cen(fs[::-1]); check("E9 permutation invariance of subject order", np.isclose(rp["mean_mag_brain_mm"], r_in["mean_mag_brain_mm"], atol=1e-12))
    c = CA(); [c.add(f) for f in fs]; check("E10 accumulator mean == np.mean over the stack", np.allclose(c.mean_field(), np.mean(fs, 0), atol=1e-12))
    rs = cen([-f for f in fs]); check("E11 sign flip of all fields: invariant", np.isclose(rs["mean_mag_brain_mm"], r_in["mean_mag_brain_mm"]) and np.isclose(mad(-fs[0], mE), mad(fs[0], mE)))
    th = 0.7; Rm = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]); rr = cen([f @ Rm.T for f in fs])
    check("E12 global rotation of all vectors: invariant (norms preserved)", np.isclose(rr["mean_mag_brain_mm"], r_in["mean_mag_brain_mm"]) and np.isclose(mad(fs[0] @ Rm.T, mE), mad(fs[0], mE)))
    re = cen(fs, mask=np.zeros(E, bool)); check("E13 empty mask -> NaN, no exception; zero subjects -> None", np.isnan(re["mean_mag_brain_mm"]) and np.isnan(mad(fs[0], np.zeros(E, bool))) and CA().result(mE) is None)
    d = np.zeros(E + (3,)); d[5, 6, 4, :] = [0, 0, 9.0]; nm = mE.sum()
    check("E14 single in-mask voxel outlier: mean|u| = 9/N_mask; ‖ū‖ over 3 subjects (others zero) = 9/(3 N_mask)", np.isclose(mad(d, mE), 9.0 / nm) and np.isclose(cen([d, zero, zero])["mean_mag_brain_mm"], 9.0 / (3 * nm)))
    import inspect; check("E15 no spacing parameter: units are the input's (mm from ANTs); nothing rescales", "spacing" not in inspect.signature(mad).parameters and "spacing" not in inspect.signature(CA.result).parameters)
    tpl = np.full(E, -0.98); tpl[3:9, 4:10, 2:8] = 1.0; m_neg, bg_neg = bm(tpl); tpl0 = np.zeros(E); tpl0[3:9, 4:10, 2:8] = 1.0; m_zero, bg_zero = bm(tpl0)
    check("E16 brain_mask: negative-background and zero-background templates give the identical mask; bg estimated from corners", np.array_equal(m_neg, mE) and np.array_equal(m_zero, mE) and np.isclose(bg_neg, -0.98) and bg_zero == 0)
    tpl_thr = np.zeros(E); tpl_thr[3:9, 4:10, 2:8] = 1.0; tpl_thr[0, 0, 0] = 0.0999; tpl_thr[1, 1, 1] = 0.1001   # range 1.0, frac 0.10
    m_thr, _ = bm(tpl_thr); check("E16b brain_mask threshold: 0.0999 excluded, 0.1001 included (strict >)", (not m_thr[0, 0, 0]) and m_thr[1, 1, 1])
    check("E17 float32 input == float64 within 1e-6", np.isclose(mad(fs[0].astype(np.float32), mE), mad(fs[0], mE), atol=1e-6) and np.isclose(cen([f.astype(np.float32) for f in fs])["mean_mag_brain_mm"], r_in["mean_mag_brain_mm"], atol=1e-6))

    return results, skipped


RESULTS, SKIPPED = run_checks()

try:
    import pytest

    @pytest.mark.parametrize("name,ok,detail", RESULTS, ids=[r[0][:70] for r in RESULTS])
    def test_metric(name, ok, detail):
        assert ok, f"{name} [{detail}]"

    @pytest.mark.parametrize("reason", SKIPPED or ["nothing skipped"])
    def test_section_available(reason):
        if SKIPPED:
            pytest.skip(reason)
except ImportError:
    pass

if __name__ == "__main__":
    for name, ok, detail in RESULTS:
        print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    for s in SKIPPED:
        print("SKIP " + s)
    fails = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(fails)} passed, {len(fails)} failed, {len(SKIPPED)} section(s) skipped")
    sys.exit(1 if fails else 0)
