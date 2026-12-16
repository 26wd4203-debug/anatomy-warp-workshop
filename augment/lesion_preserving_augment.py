"""
Lesion-preserving augmentation for breast ultrasound images.

1. Solve a grid from random bumps with the Brackbill-Saltzman solver.
2. Reduce the displacement around the lesion:

       grid = identity + m * (solved_grid - identity)

   m is small at the lesion centre and rises smoothly to 1 far away.

A simple detector finds the lesion centre and size. Normal images skip it.
In the workshop tool, the two new terms replace the random bumps.
"""

import hashlib
import os
import sys
import numpy as np
from scipy.ndimage import (gaussian_filter, gaussian_laplace,
                           map_coordinates, zoom)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "solver"))
from brackbill_saltzman_paper import BrackbillSaltzman


# ============================== TUNABLE PARAMETERS ==============================
# Every knob lives here and is also a constructor argument, so you can override it
# per run without editing this block.
#
# Grid / solver (forwarded to BrackbillSaltzman):
GRID_DIM   = 72          # nodes per side of the deformation grid
LAMBDA_V   = 8.0         # adaptivity strength (volume penalty); higher = stronger warp
LAMBDA_O   = 0.0         # orthogonality penalty; 0 = off
TAU        = 0.4         # Newton under-relaxation; lower = stabler
N_ITER     = 5000        # solver sweeps per grid
#
# Surround deformation (what actually augments the tissue):
N_BUMPS         = (9, 15)                # random Gaussian bumps per variant (min, max) -> variety.
BUMP_AMP        = (0.7, 1.6)             # bump size range (sign drawn separately)
BUMP_NEG_FRAC   = 0.4                    # fraction of bumps that are WELLS (w<1) not peaks.
BUMP_SIGMA_FRAC = (0.12, 0.26)          # bump width as a fraction of the grid extent L
W_FLOOR         = 0.5                    # lowest allowed weight
#
# Soft lesion damping (the "Option C" dial):
CORE_DAMP     = 0.15     # amplitude multiplier at the lesion centre (0 = freeze-like, 1 = no damping)
PROTECT_SCALE = 1.8      # Gaussian sigma of the damping well = PROTECT_SCALE * lesion radius.
PROTECT_CAP   = 0.60     # upper limit for sigma, as a fraction of L
CONF_LO       = 0.20     # below this detector confidence -> no damping (graceful fallback to Option B)
CONF_HI       = 0.50     # at/above this confidence -> full damping (floor = CORE_DAMP)
#
# Detector (cheap, training-free, hypoechoic multi-scale Laplacian-of-Gaussian):
DETECT_SCALES   = (5, 8, 12, 17, 24, 33)  # LoG scales (px) swept for the blob response
DESPECKLE_SIGMA = 2.0                     # pre-smoothing before detection
BORDER_FRAC     = 0.06                    # ignore lesions this close to the frame edge
WEIGHT_SMOOTH   = 1.5                     # final smoothing of the weight field
#
# Radius estimate. r = R_GAIN * sqrt(2) * sigma_LoG, clipped to [R_MIN, R_MAX] * min(H, W).
# For a Gaussian blob the LoG response peaks at sigma = r/sqrt(2), so sqrt(2)*sigma is the
# textbook estimate, and R_GAIN corrects it.
R_GAIN     = 1.55        # correction factor for the radius
R_MIN_FRAC = 0.05        # smallest radius, as a fraction of min(H, W)
R_MAX_FRAC = 0.35        # largest radius, as a fraction of min(H, W)
# ===============================================================================


def infer_class(path):
    """benign / malignant / normal from a filename or folder, else None."""
    s = os.path.basename(path).lower()
    for c in ("benign", "malignant", "normal"):
        if c in s or (os.sep + c) in path.lower().replace("/", os.sep):
            return c
    return None


def variant_seed(path, variant, seed_base=0):
    """A fixed random seed for one (image, variant) pair, made from the image name.

    Uses blake2b, because Python's hash() changes between runs."""
    key = int.from_bytes(
        hashlib.blake2b(os.path.basename(path).lower().encode(), digest_size=8).digest(),
        "big")
    ss = np.random.SeedSequence([key, int(seed_base), int(variant)])
    return int(ss.generate_state(1, dtype=np.uint64)[0])


class LesionPreservingAugmentor:
    """Lesion-preserving augmentation generator (the "Option C" soft-dial design).

    Typical use:
        aug = LesionPreservingAugmentor()
        variants = aug.augment("benign1.png", n_variants=3)   # list of warped RGB arrays
    """

    def __init__(self, grid_dim=GRID_DIM, lambda_v=LAMBDA_V, lambda_o=LAMBDA_O,
                 tau=TAU, n_iter=N_ITER,
                 n_bumps=N_BUMPS, bump_amp=BUMP_AMP, bump_sigma_frac=BUMP_SIGMA_FRAC,
                 bump_neg_frac=BUMP_NEG_FRAC, w_floor=W_FLOOR,
                 core_damp=CORE_DAMP, protect_scale=PROTECT_SCALE,
                 protect_cap=PROTECT_CAP,
                 conf_lo=CONF_LO, conf_hi=CONF_HI,
                 detect_scales=DETECT_SCALES, despeckle_sigma=DESPECKLE_SIGMA,
                 border_frac=BORDER_FRAC, weight_smooth=WEIGHT_SMOOTH,
                 r_gain=R_GAIN, r_min_frac=R_MIN_FRAC, r_max_frac=R_MAX_FRAC):
        self.grid_dim = grid_dim
        self.lambda_v = lambda_v
        self.lambda_o = lambda_o
        self.tau = tau
        self.n_iter = n_iter
        self.n_bumps = n_bumps
        self.bump_amp = bump_amp
        self.bump_sigma_frac = bump_sigma_frac
        self.bump_neg_frac = bump_neg_frac
        self.w_floor = w_floor
        self.core_damp = core_damp
        self.protect_scale = protect_scale
        self.protect_cap = protect_cap
        self.conf_lo = conf_lo
        self.conf_hi = conf_hi
        self.detect_scales = detect_scales
        self.despeckle_sigma = despeckle_sigma
        self.border_frac = border_frac
        self.weight_smooth = weight_smooth
        self.r_gain = r_gain
        self.r_min_frac = r_min_frac
        self.r_max_frac = r_max_frac
        self.L = grid_dim - 1            # grid lives on [0, L]^2, matching the solver

    # ------------------------------------------------------------- detection
    def detect_lesion(self, gray):
        """Cheap hypoechoic-blob detector. gray in [0,1], shape (H, W).

        Returns dict(cx, cy, r_px, conf). ``conf`` in [0,1] is how dark the found
        blob is relative to the median -- a hypoechoic (dark) lesion scores high,
        so a weak/absent blob gives low confidence and hence little damping.

        The radius comes from the SCALE at which the blob response peaks, not from
        segmenting the lesion (see _radius_from_scale).
        """
        H, W = gray.shape
        b = max(1, int(self.border_frac * min(H, W)))
        margin = np.ones((H, W)); margin[:b] = margin[-b:] = 0
        margin[:, :b] = margin[:, -b:] = 0
        margin = gaussian_filter(margin, b)                  # soft edge suppression

        g = gaussian_filter(gray, self.despeckle_sigma)      # despeckle before detection
        resp = []
        best = (-1e9, W / 2, H / 2, 0)
        for k, sig in enumerate(self.detect_scales):         # multi-scale LoG (dark-blob) peak
            lap = (sig ** 2) * gaussian_laplace(g, sig) * margin
            cy, cx = np.unravel_index(np.argmax(lap), lap.shape)
            resp.append(float(lap[cy, cx]))                  # this scale's best response
            if lap[cy, cx] > best[0]:
                best = (lap[cy, cx], cx, cy, k)
        _, cx, cy, ki = best

        r = self._radius_from_scale(resp, ki, min(H, W))

        med = float(np.median(g))                            # confidence = darkness contrast
        conf = float(np.clip((med - g[cy, cx]) / (med + 1e-9), 0.0, 1.0))
        return {"cx": int(cx), "cy": int(cy), "r_px": r, "conf": conf}

    def _radius_from_scale(self, resp, ki, m):
        """Lesion radius from the SCALE the LoG response peaked at, refined by a
        parabolic fit across the three scales bracketing the peak (the scales are
        only ~1.4x apart, so without interpolation r is quantised to six values).

        The fit is in log-scale space, where the sweep is near-uniform. It is only
        applied at an interior scale and only when the three samples are concave,
        i.e. actually bracket a maximum; the offset is clipped to +-1 scale step so
        a flat or noisy response can never extrapolate outside the swept range.
        """
        s = np.log(np.asarray(self.detect_scales, float))
        a, c = (resp[ki - 1], resp[ki + 1]) if 0 < ki < len(s) - 1 else (0.0, 0.0)
        den = a - 2.0 * resp[ki] + c
        if 0 < ki < len(s) - 1 and den < -1e-12:             # concave -> a real peak
            d = float(np.clip((a - c) / (2.0 * den), -1.0, 1.0))
            sig = float(np.exp(s[ki] + d * (s[ki + 1] - s[ki])))
        else:
            sig = float(self.detect_scales[ki])
        return float(np.clip(self.r_gain * np.sqrt(2.0) * sig,
                             self.r_min_frac * m, self.r_max_frac * m))

    # ------------------------------------------------------------- weight field
    def protect_sigma_grid(self, det, W, H):
        """Gaussian SIGMA (in grid units) of the damping well. This is a length
        scale, not a boundary: the well decays smoothly forever, so nothing in the
        pipeline has an edge at this distance. Capped at PROTECT_CAP*L so the well
        can never swallow the whole frame -- there must always be a surround to
        augment -- and floored at 0.12*L so a tiny detection still damps something."""
        r_grid = det["r_px"] / ((W + H) / 2) * self.L
        rt = max(self.protect_scale * r_grid, 0.12 * self.L)
        return min(rt, self.protect_cap * self.L)

    def _damp_floor(self, det):
        """Displacement-attenuation factor at the lesion centre, ramped by detector
        confidence: conf >= conf_hi -> core_damp (strong protection); conf <= conf_lo
        -> 1 (no attenuation -> pure Option B). This is where graceful degradation lives."""
        s_conf = np.clip((det["conf"] - self.conf_lo) / (self.conf_hi - self.conf_lo + 1e-9), 0.0, 1.0)
        return 1.0 - s_conf * (1.0 - self.core_damp)

    def build_weight(self, gray, det, rng):
        """Assemble the FULL Option-B augmentation weight w = 1 + random signed
        bumps on the grid domain [0, L]^2 (no lesion damping here -- protection is
        applied afterwards by attenuating the displacement, see solve_grid).

        Bump centres are kept out of the damping well (within 1 sigma) when protection
        is on. Returns (Wf, gWx, gWy) in [X, Y] layout, shape (W, H).
        """
        H, W = gray.shape
        L = self.L
        Xs, Ys = np.linspace(0, L, W), np.linspace(0, L, H)
        Xg, Yg = np.meshgrid(Xs, Ys, indexing="ij")         # (W, H)

        cxp = det["cx"] / (W - 1) * L
        cyp = det["cy"] / (H - 1) * L
        rt = self.protect_sigma_grid(det, W, H)
        damping_on = self._damp_floor(det) < 0.999

        surround = np.zeros((W, H))
        for _ in range(int(rng.integers(self.n_bumps[0], self.n_bumps[1] + 1))):
            bx, by = rng.uniform(0, L), rng.uniform(0, L)
            for _try in range(8):                            # keep bumps in the surround
                if not damping_on or np.hypot(bx - cxp, by - cyp) > rt:
                    break
                bx, by = rng.uniform(0, L), rng.uniform(0, L)
            amp = rng.uniform(*self.bump_amp)
            if rng.random() < self.bump_neg_frac:            # a WELL: cells spread, not cluster
                amp = -amp
            s = rng.uniform(*self.bump_sigma_frac) * L
            surround = surround + amp * np.exp(-((Xg - bx) ** 2 + (Yg - by) ** 2) / (2 * s * s))

        # Clip BEFORE smoothing: the floor would otherwise leave a gradient kink, and a
        # kink in w is a forcing discontinuity the solver would happily chase.
        Wf = gaussian_filter(np.maximum(1.0 + surround, self.w_floor), self.weight_smooth)
        gWx, gWy = np.gradient(Wf, Xs, Ys)
        return Wf, gWx, gWy

    def soft_mask_nodes(self, det, W, H):
        """Displacement-attenuation mask on the n x n grid lattice: ~floor over the
        lesion, rising as a GAUSSIAN to 1 in the surround. Evaluated at each node's
        INITIAL (undeformed) position so it tracks image regions, not moved nodes."""
        n, L = self.grid_dim, self.L
        s = np.linspace(0, L, n)
        Xg, Yg = np.meshgrid(s, s, indexing="ij")
        cxp = det["cx"] / (W - 1) * L
        cyp = det["cy"] / (H - 1) * L
        sig = self.protect_sigma_grid(det, W, H)
        floor = self._damp_floor(det)
        d2 = (Xg - cxp) ** 2 + (Yg - cyp) ** 2
        # Gaussian well: floor at the centre -> 1 far away, monotone, no edge.
        return 1.0 - (1.0 - floor) * np.exp(-d2 / (2.0 * sig * sig))

    def _sampler(self, field, W, H):
        """Callable(xp, yp) -> field sampled at physical coords xp, yp in [0, L]."""
        L = self.L
        return lambda xp, yp: map_coordinates(
            field, [np.clip(xp / L * (W - 1), 0, W - 1),
                    np.clip(yp / L * (H - 1), 0, H - 1)],
            order=1, mode="nearest")

    # ------------------------------------------------------------- grid + warp
    def solve_grid(self, gray, det, rng):
        """Build one deformation grid for the given image + detection + rng seed.

        Two stages:
          1. Solve a clean full-augmentation (Option B) grid from the weight field.
          2. Attenuate the displacement toward the undeformed grid INSIDE the lesion
             (grid = identity + m*(solved - identity), m ~ floor over the lesion).
        Scaling a smooth displacement by a smooth mask gently shrinks both the
        translation and the strain there -- protection without a weight cliff and
        without a hard freeze. Returns (gen, Wf, m).
        """
        H, W = gray.shape

        Wf, gWx, gWy = self.build_weight(gray, det, rng)
        gen = BrackbillSaltzman(grid_dim=self.grid_dim, lambda_v=self.lambda_v,
                                lambda_o=self.lambda_o, tau=self.tau)
        gen._w  = self._sampler(Wf,  W, H)
        gen._wx = self._sampler(gWx, W, H)
        gen._wy = self._sampler(gWy, W, H)
        gen.generate(n_iter=self.n_iter, verbose=False)

        m = self.soft_mask_nodes(det, W, H)
        if m.min() < 0.999:                                  # skip the no-op for normals
            xs, ys = gen.x.copy(), gen.y.copy()              # keep the (valid) solved grid
            s = np.linspace(0, gen.L, gen.n)
            X0, Y0 = np.meshgrid(s, s, indexing="ij")
            gen.x = X0 + m * (gen.x - X0)
            gen.y = Y0 + m * (gen.y - Y0)
            gen.grid_qual()                                  # refresh Sjmin for the attenuated grid
            if gen.Sjmin <= 0.0:                             # rare: the blend tangled a cell ->
                gen.x, gen.y = xs, ys                        #   revert to the valid unprotected grid
                gen.grid_qual()
        return gen, Wf, m

    def strain_inside_outside(self, gen, det, W, H):
        """Mean local area-distortion |J-1| in the lesion vs the surround.

        J is the grid's local Jacobian (cell area; 1 = undeformed). This is the
        label-relevant quantity -- it measures how much the lesion's SHAPE is
        distorted, ignoring harmless bodily translation (which a pixel diff would
        wrongly count). Option C works iff inside < outside.

        There is no lesion boundary to average over any more, so both figures are
        GAUSSIAN-WEIGHTED by the same well the mask uses: "inside" weights by the
        well, "outside" by its complement. Returns (nan, nan) for an image with no
        protection (normal class, or a detection below conf_lo) -- there is nothing
        to protect there, so the ratio would be meaningless rather than merely bad.
        """
        x, y = gen.x, gen.y
        x_xi = 0.5 * (x[2:, 1:-1] - x[:-2, 1:-1]); x_eta = 0.5 * (x[1:-1, 2:] - x[1:-1, :-2])
        y_xi = 0.5 * (y[2:, 1:-1] - y[:-2, 1:-1]); y_eta = 0.5 * (y[1:-1, 2:] - y[1:-1, :-2])
        distortion = np.abs(x_xi * y_eta - x_eta * y_xi - 1.0)     # |J - 1|, shape (n-2, n-2)

        if self._damp_floor(det) >= 0.999:            # nothing was protected -> no ratio
            return float("nan"), float("nan")

        gi = np.arange(1, gen.n - 1)                               # interior initial positions
        ii, jj = np.meshgrid(gi, gi, indexing="ij")
        cxp, cyp = det["cx"] / (W - 1) * self.L, det["cy"] / (H - 1) * self.L
        sig = self.protect_sigma_grid(det, W, H)
        p = np.exp(-((ii - cxp) ** 2 + (jj - cyp) ** 2) / (2.0 * sig * sig))   # the well
        inside = float((p * distortion).sum() / p.sum())
        outside = float(((1 - p) * distortion).sum() / (1 - p).sum())
        return inside, outside

    @staticmethod
    def warp(img, gen):
        """Resample img (H, W, 3) through the deformed grid (reverse/inverse map)."""
        H, W = img.shape[:2]
        Xf = zoom((gen.x / gen.L).T, (H / gen.n, W / gen.n), order=1)
        Yf = zoom((gen.y / gen.L).T, (H / gen.n, W / gen.n), order=1)
        rows = np.clip(Yf * (H - 1), 0, H - 1)
        cols = np.clip(Xf * (W - 1), 0, W - 1)
        out = np.zeros_like(img)
        for c in range(img.shape[2]):
            out[..., c] = map_coordinates(img[..., c], [rows, cols], order=1, mode="reflect")
        return out

    # ------------------------------------------------------------- driver
    def augment(self, path, n_variants=3, class_label=None, seed_base=0,
                return_details=False):
        """Make ``n_variants`` warped versions of the image at ``path``.

        The lesion is detected once. Each variant draws its own random bumps, with a seed
        from the image name and the variant number (see variant_seed). Normal images skip
        the detection.

        Returns a list of warped RGB uint8 arrays, or, if return_details is set, a dict
        with the detection and the details of every variant."""
        from PIL import Image
        img = np.array(Image.open(path).convert("RGB"))
        gray = np.array(Image.open(path).convert("L"), float) / 255.0
        H, W = gray.shape

        cls = class_label or infer_class(path)
        if cls == "normal":                                  # no tumour -> pure Option B
            det = {"cx": W // 2, "cy": H // 2, "r_px": 0.12 * min(H, W), "conf": 0.0}
        else:
            det = self.detect_lesion(gray)

        outs, details = [], []
        for v in range(n_variants):
            seed = variant_seed(path, v, seed_base)
            rng = np.random.default_rng(seed)
            gen, Wf, m = self.solve_grid(gray, det, rng)
            warped = self.warp(img, gen)
            outs.append(warped)
            if return_details:
                details.append({"gen": gen, "Wf": Wf, "m": m,
                                "warped": warped, "seed": seed, "variant": v})

        if return_details:
            return {"img": img, "gray": gray, "det": det, "class": cls,
                    "variants": details}
        return outs
