"""Make warps with an energy term and measure them. Used by screen.py.

The baseline path reproduces production exactly: same image loading (224 x 224,
bicubic), same detector, same per-image seed (variant_seed), same weight draw,
the exact fast solver (fastsolve/, bit-identical to solver/), same protection
blend and revert rule, same warp. A term changes only the step its hook covers.
"""

import os
import sys
import time
from types import SimpleNamespace

_HERE = os.path.dirname(os.path.abspath(__file__))
for _sub in ("solver", "augment", "fastsolve"):
    _p = os.path.abspath(os.path.join(_HERE, os.pardir, _sub))
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np                                                    # noqa: E402
from PIL import Image                                                 # noqa: E402
from scipy.ndimage import (binary_dilation, binary_erosion,           # noqa: E402
                           gaussian_filter, map_coordinates, zoom)

from fast_solver import FastBrackbillSaltzman                         # noqa: E402
from fast_augment import FastLesionPreservingAugmentor                # noqa: E402
from lesion_preserving_augment import variant_seed                    # noqa: E402
from terms import make_term                                           # noqa: E402

W_MIN = 1e-3          # the volume term needs w > 0; a term that drives w below is clipped


# ------------------------------------------------------------------ solver hook

class HookedSolver(FastBrackbillSaltzman):
    """Fast solver plus a term's extra residual. Used only when the term has a
    solver hook; otherwise the unmodified fast solver runs. The sweep below is
    the paper solver's iterate() (solver/brackbill_saltzman_paper.py) with one
    added line per residual, kept in plain form so it is easy to read."""

    def __init__(self, term, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.term = term

    def iterate(self, need_step=True):
        if hasattr(self.term, "side_edges"):                 # left and right edges may slide
            s = np.linspace(0.0, self.L, self.n)
            self.y[0, :], self.y[-1, :] = self.term.side_edges(s, self.L)
        x, y = self.x, self.y
        eps = self.jacobian_floor

        x_xi = 0.5 * (x[2:, 1:-1] - x[:-2, 1:-1])
        x_eta = 0.5 * (x[1:-1, 2:] - x[1:-1, :-2])
        y_xi = 0.5 * (y[2:, 1:-1] - y[:-2, 1:-1])
        y_eta = 0.5 * (y[1:-1, 2:] - y[1:-1, :-2])
        x_xixi = x[2:, 1:-1] - 2 * x[1:-1, 1:-1] + x[:-2, 1:-1]
        x_etaeta = x[1:-1, 2:] - 2 * x[1:-1, 1:-1] + x[1:-1, :-2]
        x_xieta = 0.25 * (x[2:, 2:] - x[2:, :-2] - x[:-2, 2:] + x[:-2, :-2])
        y_xixi = y[2:, 1:-1] - 2 * y[1:-1, 1:-1] + y[:-2, 1:-1]
        y_etaeta = y[1:-1, 2:] - 2 * y[1:-1, 1:-1] + y[1:-1, :-2]
        y_xieta = 0.25 * (y[2:, 2:] - y[2:, :-2] - y[:-2, 2:] + y[:-2, :-2])

        J = x_xi * y_eta - x_eta * y_xi
        J = np.where(np.abs(J) < eps, np.sign(J + eps) * eps, J)
        J2 = J * J

        # smoothness (Eqs. 9-13)
        A = x_xi * y_xi + x_eta * y_eta
        B = y_xi ** 2 + y_eta ** 2
        C = x_xi ** 2 + x_eta ** 2
        alpha = (x_eta ** 2 + y_eta ** 2) / J2
        beta = (x_xi * x_eta + y_xi * y_eta) / J2
        gamma = (x_xi ** 2 + y_xi ** 2) / J2
        as1, bs1, cs1 = -A * alpha, B * alpha, C * alpha
        as2, bs2, cs2 = 2 * A * beta, -2 * B * beta, -2 * C * beta
        as3, bs3, cs3 = -A * gamma, B * gamma, C * gamma
        Rsx = bs1 * x_xixi + bs2 * x_xieta + bs3 * x_etaeta + as1 * y_xixi + as2 * y_xieta + as3 * y_etaeta
        Rsy = as1 * x_xixi + as2 * x_xieta + as3 * x_etaeta + cs1 * y_xixi + cs2 * y_xieta + cs3 * y_etaeta

        # weighted volume (Eqs. 16-17)
        av1, bv1, cv1 = -x_eta * y_eta, y_eta ** 2, x_eta ** 2
        av2, bv2, cv2 = x_xi * y_eta + x_eta * y_xi, -2 * y_xi * y_eta, -2 * x_xi * x_eta
        av3, bv3, cv3 = -x_xi * y_xi, y_xi ** 2, x_xi ** 2
        xp, yp = x[1:-1, 1:-1], y[1:-1, 1:-1]
        w, wx, wy = self._weight_fields(xp, yp)
        Rvx = 2 * w * (bv1 * x_xixi + bv2 * x_xieta + bv3 * x_etaeta
                       + av1 * y_xixi + av2 * y_xieta + av3 * y_etaeta) + J2 * wx
        Rvy = 2 * w * (av1 * x_xixi + av2 * x_xieta + av3 * x_etaeta
                       + cv1 * y_xixi + cv2 * y_xieta + cv3 * y_etaeta) + J2 * wy

        twv = self.lambda_v * 2.0 * w
        Rx = Rsx + self.lambda_v * Rvx
        Ry = Rsy + self.lambda_v * Rvy
        Rxx = -2.0 * ((bs1 + twv * bv1) + (bs3 + twv * bv3))
        Rxy = -2.0 * ((as1 + twv * av1) + (as3 + twv * av3))
        Ryy = -2.0 * ((cs1 + twv * cv1) + (cs3 + twv * cv3))

        # the term's extra residual
        d = dict(x_xi=x_xi, x_eta=x_eta, y_xi=y_xi, y_eta=y_eta, x_xixi=x_xixi,
                 x_etaeta=x_etaeta, x_xieta=x_xieta, y_xixi=y_xixi, y_etaeta=y_etaeta,
                 y_xieta=y_xieta, J=J, xp=xp, yp=yp, L=self.L)
        extra = self.term.solver(d) or {}
        Rx = Rx + extra.get("Rx", 0.0)
        Ry = Ry + extra.get("Ry", 0.0)
        Rxx = Rxx + extra.get("Rxx", 0.0)
        Rxy = Rxy + extra.get("Rxy", 0.0)
        Ryy = Ryy + extra.get("Ryy", 0.0)

        DD = Rxx * Ryy - Rxy ** 2
        DD = np.where(np.abs(DD) < eps, np.sign(DD + eps) * eps, DD)
        dx = (Rxy * Ry - Ryy * Rx) / DD
        dy = (Rxy * Rx - Rxx * Ry) / DD
        self.x[1:-1, 1:-1] += self.tau * dx
        self.y[1:-1, 1:-1] += self.tau * dy
        if not need_step:
            return None
        return float(np.max(np.abs(dx)) + np.max(np.abs(dy)))


# ------------------------------------------------------------------ data

def load_image(data_dir, stem):
    rgb = np.array(Image.open(os.path.join(data_dir, "images", stem + ".png")).convert("RGB"))
    gray = np.array(Image.open(os.path.join(data_dir, "gray", stem + ".png")).convert("L"), float) / 255.0
    mp = os.path.join(data_dir, "masks", stem + ".png")
    mask = (np.array(Image.open(mp).convert("L")) > 127) if os.path.exists(mp) else np.zeros(gray.shape, bool)
    return rgb, gray, mask


def detect(aug, gray, cls):
    """Production class gating: normal images get no detection and no damping."""
    H, W = gray.shape
    if cls == "normal":
        return {"cx": W // 2, "cy": H // 2, "r_px": 0.12 * min(H, W), "conf": 0.0}
    return aug.detect_lesion(gray)


def source_coords(gen, H, W):
    """The reverse map of LesionPreservingAugmentor.warp: output pixel -> source (row, col)."""
    Xf = zoom((gen.x / gen.L).T, (H / gen.n, W / gen.n), order=1)
    Yf = zoom((gen.y / gen.L).T, (H / gen.n, W / gen.n), order=1)
    return np.clip(Yf * (H - 1), 0, H - 1), np.clip(Xf * (W - 1), 0, W - 1)


# ------------------------------------------------------------------ one warp

def make_warp(term, aug, rgb, gray, mask, det, cls, stem, v, seed_base, previous, n_iter,
              data_dir=os.path.join(_HERE, "data")):
    H, W = gray.shape
    L = aug.L
    seed = variant_seed(stem + ".png", v, seed_base)          # production seeding
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    Wf, gWx, gWy = aug.build_weight(gray, det, rng)           # production draw, shared by all terms
    term_rng = np.random.default_rng([seed % (2 ** 63), 7919])
    ctx = SimpleNamespace(gray=gray, mask=mask, det=det, cls=cls, stem=stem, variant=v, rng=term_rng,
                          previous=previous, L=L, n=aug.grid_dim, W=W, H=H, data_dir=data_dir,
                          soft_mask=lambda d: aug.soft_mask_nodes(d, W, H),
                          draw_weight=lambda: aug.build_weight(gray, det, term_rng)[0])
    clipped = False
    if hasattr(term, "weight"):
        Wf = np.asarray(term.weight(ctx, Wf), float)
        clipped = bool((Wf < W_MIN).any())
        Wf = np.maximum(Wf, W_MIN)
        gWx, gWy = np.gradient(Wf, np.linspace(0, L, W), np.linspace(0, L, H))

    kw = dict(grid_dim=aug.grid_dim, lambda_v=aug.lambda_v, lambda_o=aug.lambda_o,
              tau=aug.tau, opt=aug.opt)
    gen = HookedSolver(term, **kw) if hasattr(term, "solver") else FastBrackbillSaltzman(**kw)
    gen.attach_fields(Wf, gWx, gWy, W, H)
    lam0 = gen.lambda_v
    gen.generate(n_iter=n_iter, verbose=False)
    valve_fired = gen.lambda_v < lam0
    folded_solve = gen.Sjmin <= 0.0

    m = aug.soft_mask_nodes(det, W, H)
    if hasattr(term, "protection"):
        m = np.asarray(term.protection(ctx, m), float)
    reverted = False
    if m.min() < 0.999:                                       # production blend and revert rule
        xs, ys = gen.x.copy(), gen.y.copy()
        s = np.linspace(0, gen.L, gen.n)
        X0, Y0 = np.meshgrid(s, s, indexing="ij")
        gen.x = X0 + m * (gen.x - X0)
        gen.y = Y0 + m * (gen.y - Y0)
        gen.grid_qual()
        if gen.Sjmin <= 0.0:
            gen.x, gen.y = xs, ys
            gen.grid_qual()
            reverted = True
    seconds = time.perf_counter() - t0

    warped = aug.warp(rgb, gen)
    rows, cols = source_coords(gen, H, W)
    wmask = map_coordinates(mask.astype(float), [rows, cols], order=0, mode="nearest") > 0.5
    wgray = map_coordinates(gray, [rows, cols], order=1, mode="reflect")
    info = dict(seed=seed, seconds=seconds, valve_fired=bool(valve_fired),
                folded_solve=bool(folded_solve), blend_reverted=reverted,
                weight_clipped=clipped, Sjmin=float(gen.Sjmin))
    info.update(term.info() if hasattr(term, "info") else {"tumour": "", "probe": "", "borrowed_from": ""})
    return gen, warped, wgray, wmask, rows, cols, info


# ------------------------------------------------------------------ metrics

def folded_cells(gen):
    x, y = gen.x, gen.y
    x1, x2, x3, x4 = x[:-1, :-1], x[:-1, 1:], x[1:, 1:], x[1:, :-1]
    y1, y2, y3, y4 = y[:-1, :-1], y[:-1, 1:], y[1:, 1:], y[1:, :-1]
    s = np.minimum.reduce([(x4 - x1) * (y2 - y1) - (y4 - y1) * (x2 - x1),
                           (x1 - x2) * (y3 - y2) - (y1 - y2) * (x3 - x2),
                           (x2 - x3) * (y4 - y3) - (y2 - y3) * (x4 - x3),
                           (x3 - x4) * (y1 - y4) - (y3 - y4) * (x1 - x4)])
    return int((s <= 0).sum())


def _fwhm(acf):
    """Full width at half maximum of a 1-D autocorrelation, lag 0 first."""
    below = np.nonzero(acf < 0.5)[0]
    if len(below) == 0:
        return float("nan")
    k = below[0]
    a, b = acf[k - 1], acf[k]
    return 2.0 * ((k - 1) + (a - 0.5) / (a - b))


def speckle_size(img, valid):
    """Speckle grain size (px) along depth and across, from the autocorrelation
    of the high-passed image over `valid` pixels."""
    hp = img - gaussian_filter(img, 3.0)
    hp = np.where(valid, hp - hp[valid].mean(), 0.0)
    H, W = hp.shape
    F = np.fft.rfft2(hp, s=(2 * H, 2 * W))
    ac = np.fft.irfft2(F * np.conj(F), s=(2 * H, 2 * W))
    if ac[0, 0] <= 0:
        return float("nan"), float("nan")
    ac = ac / ac[0, 0]
    return _fwhm(ac[:H // 4, 0]), _fwhm(ac[0, :W // 4])


def bbox_aspect(m):
    r, c = np.nonzero(m)
    return (r.max() - r.min() + 1) / (c.max() - c.min() + 1)


def margin_contrast(img, m):
    """Mean gradient magnitude on the mask boundary (smoothed image)."""
    g = gaussian_filter(img, 1.0)
    gy, gx = np.gradient(g)
    edge = m & ~binary_erosion(m)
    return float(np.hypot(gx, gy)[edge].mean()) if edge.any() else float("nan")


def measure(gen, gray, wgray, mask, wmask, rows, cols):
    H, W = gray.shape
    r0, c0 = np.mgrid[0:H, 0:W].astype(float)
    dr, dc = rows - r0, cols - c0
    disp = np.hypot(dr, dc)
    band = max(1, H // 10)

    drr, drc = np.gradient(rows)
    dcr, dcc = np.gradient(cols)
    J = drr * dcc - drc * dcr
    lesion_zone = binary_dilation(wmask | mask, iterations=5)
    out = {
        "mean_disp_px": float(disp.mean()),
        "max_disp_px": float(disp.max()),
        "lateral_share": float(np.abs(dc).mean() / (np.abs(dc).mean() + np.abs(dr).mean() + 1e-12)),
        "near_field_disp_px": float(disp[:band].mean()),
        "deep_disp_px": float(disp[-band:].mean()),
        "near_share": float(disp[:band].mean() / (disp.mean() + 1e-12)),
        "deep_share": float(disp[int(0.65 * H):int(0.85 * H)].mean() / (disp.mean() + 1e-12)),
        "strain_out": float(np.abs(J - 1)[~lesion_zone].mean()),
        "folded_cells": folded_cells(gen),
        "image_change": float(np.abs(wgray - gray).mean() * 255),
        "column_tilt_all_deg": float(np.median(np.degrees(np.arctan2(np.abs(dcr), np.abs(dcc) + 1e-12)))),
    }

    # dark against bright tissue AT THE SAME DEPTH, outside the lesion: the darkest
    # and brightest third are picked inside each of 8 depth bands, then averaged
    smooth = gaussian_filter(gray, 6.0)
    pairs = []
    for rows_band in np.array_split(np.arange(H), 8):
        ok = ~lesion_zone[rows_band]
        if ok.sum() < 100:
            continue
        s, u = smooth[rows_band][ok], disp[rows_band][ok]
        lo, hi = np.percentile(s, [33, 67])
        pairs.append((u[s <= lo].mean(), u[s >= hi].mean()))
    dark, bright = (float(v) for v in np.mean(pairs, axis=0)) if pairs else (float("nan"),) * 2
    out["dark_disp_px"], out["bright_disp_px"] = dark, bright
    out["dark_bright_ratio"] = dark / (bright + 1e-12)

    bg = ~lesion_zone
    bg[:8], bg[-8:], bg[:, :8], bg[:, -8:] = False, False, False, False
    a0, l0 = speckle_size(gray, bg)
    a1, l1 = speckle_size(wgray, bg)
    out["speckle_axial_ratio"] = a1 / a0 if a0 else float("nan")
    out["speckle_lateral_ratio"] = l1 / l0 if l0 else float("nan")

    nan = float("nan")
    lesion = dict(lesion_dice=nan, lesion_shift_px=nan, lesion_area_ratio=nan, aspect_change=nan,
                  tall_flip=nan, margin_ratio=nan, strain_in=nan, lesion_strain_ratio=nan, posterior_tilt_deg=nan)
    if mask.any() and wmask.any():
        inter = (mask & wmask).sum()
        lesion["lesion_dice"] = float(2 * inter / (mask.sum() + wmask.sum()))
        rm, cm = np.nonzero(mask)
        rw, cw = np.nonzero(wmask)
        lesion["lesion_shift_px"] = float(np.hypot(rw.mean() - rm.mean(), cw.mean() - cm.mean()))
        lesion["lesion_area_ratio"] = float(wmask.sum() / mask.sum())
        a_o, a_w = bbox_aspect(mask), bbox_aspect(wmask)
        lesion["aspect_change"] = float(abs(np.log(a_w / a_o)))
        lesion["tall_flip"] = float((a_o > 1) != (a_w > 1))
        mo, mw = margin_contrast(gray, mask), margin_contrast(wgray, wmask)
        lesion["margin_ratio"] = mw / mo if mo else nan
        lesion["strain_in"] = float(np.abs(J - 1)[wmask].mean())
        lesion["lesion_strain_ratio"] = lesion["strain_in"] / (out["strain_out"] + 1e-12)
        # Posterior column: output pixels whose source lies below the lesion, within
        # its width. Tilt of the displayed scan line = angle of constant source column.
        post = (rows > rm.max()) & (cols >= cm.min()) & (cols <= cm.max())
        if post.sum() > 20:
            tilt = np.degrees(np.arctan2(np.abs(dcr), np.abs(dcc) + 1e-12))
            lesion["posterior_tilt_deg"] = float(np.median(tilt[post]))
    out.update(lesion)
    return out


# ------------------------------------------------------------------ one image, all warps

def run_image(task):
    """Worker entry point: one image, one term, n_warps warps. Returns rows of metrics
    plus a few arrays for figures."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    term = make_term(task["term"])
    aug = FastLesionPreservingAugmentor()
    rgb, gray, mask = load_image(task["data_dir"], task["stem"])
    det = detect(aug, gray, task["cls"])
    rows_out, previous, fields, keep = [], [], [], []
    for v in range(task["n_warps"]):
        gen, warped, wgray, wmask, rows, cols, info = make_warp(
            term, aug, rgb, gray, mask, det, task["cls"], task["stem"], v,
            task["seed_base"], previous, task["n_iter"], task["data_dir"])
        previous.append((gen.x.copy(), gen.y.copy()))
        H, W = gray.shape
        r0, c0 = np.mgrid[0:H, 0:W].astype(float)
        fields.append(np.stack([rows - r0, cols - c0]))
        row = {"term": term.label, "stem": task["stem"], "class": task["cls"], "variant": v}
        row.update(info)
        row.update(measure(gen, gray, wgray, mask, wmask, rows, cols))
        rows_out.append(row)
        if v < task.get("keep", 3):
            keep.append({"warped": warped, "wmask": wmask, "x": gen.x.copy(), "y": gen.y.copy()})
    div = [float(np.sqrt(((fields[i] - fields[j]) ** 2).sum(0).mean()))
           for i in range(len(fields)) for j in range(i + 1, len(fields))]
    per_image = {"term": term.label, "stem": task["stem"], "class": task["cls"],
                 "diversity_px": float(np.mean(div)) if div else float("nan"),
                 "det_conf": det["conf"]}
    return {"rows": rows_out, "image": per_image, "keep": keep, "rgb": rgb, "mask": mask,
            "L": aug.L, "n": aug.grid_dim, "term": term.label, "stem": task["stem"]}
