"""
Speed-optimised drop-in for BrackbillSaltzman, numerics unchanged.

This module does NOT change the method. Every optimisation here removes work
that the production configuration provably discards, or recomputes a value the
original computed more than once. The grid this produces is intended to be
BIT-IDENTICAL to solver/brackbill_saltzman_paper.py; verify_equivalence.py is
the check, and it asserts exact equality rather than a tolerance.

The original is untouched. Nothing under solver/ or augment/ imports this.

Where the time goes (measured, grid_dim=72, n_iter=5000, tau=0.4, lambda_v=8.0,
lambda_o=0.0, production weight-field samplers, one core):

    generate() total                     10.94 s   100.0%
      iterate()                           7.72 s    70.5%
        of which _weight_fields           2.58 s    23.6%
      grid_qual()                         2.68 s    24.5%
      orthogonality()                     0.53 s     4.9%
      loop + history                      0.01 s     0.1%

The seven optimisations, each independently switchable so the benchmark can
attribute savings, and each justified against what production actually reads:

  O1 SKIP_ORTHO_DIAG   orthogonality() is a pure diagnostic: it writes
                       Ortho_mean/Ortho_max and nothing reads them back.
                       ALREADY LIVE IN PRODUCTION -- batch_generate.py's
                       _worker_init_fast subclasses the solver to stub it, so
                       this flag reproduces the existing behaviour rather than
                       adding a new saving. It is here so the fast solver does
                       not depend on that monkey-patch.

  O2 SJMIN_ONLY        grid_qual() computes Sjmin, Aspect and Skew every sweep.
                       Only Sjmin is load-bearing: it drives the tangle safety
                       valve (lambda_v /= tangle_backoff). Aspect and Skew go
                       into the history list, which generate()'s callers discard
                       -- solve_grid() ignores the return value entirely. So the
                       loop computes Sjmin alone and the full triple is computed
                       ONCE after the loop, leaving .Aspect/.Skew populated
                       exactly as before for any external reader.
                       The valve still fires on the same sweeps with the same
                       Sjmin, so lambda_v follows an identical trajectory.

  O3 SHARED_SAMPLER    The production weight is three scipy map_coordinates
                       samplers over Wf/gWx/gWy (lesion_preserving_augment.py
                       :492). All three are called with the SAME (xp, yp) every
                       sweep, so the scale-and-clip coordinate work is done
                       three times. attach_fields() computes the coordinates
                       once per sweep and shares them. Two backends:
                         "scipy"    -- one coordinate array, three
                                       map_coordinates calls. Bit-identical by
                                       construction: scipy sees the same floats.
                         "bilinear" -- the order=1 mode="nearest" interpolation
                                       written out in numpy, with the corner
                                       indices and the four bilinear weights
                                       computed once and reused across all three
                                       fields. Same arithmetic, but the operation
                                       ORDER may differ from scipy's C loop, so
                                       this one is not guaranteed bit-identical
                                       and verify_equivalence.py measures it
                                       rather than assuming.

  O4 NO_ONES_BROADCAST _weight_fields multiplies each of w, wx, wy by
                       np.ones_like(xp) to broadcast a possibly-scalar sympy
                       result. The production samplers already return arrays of
                       the right shape, so this is one allocation and three
                       whole-array multiplies by exactly 1.0 per sweep.
                       Multiplying a finite float by 1.0 is the identity, so
                       dropping it when the shape already matches is exact.

  O5 SKIP_ORTHO_TERM   LAMBDA_O is 0.0 in production
                       (lesion_preserving_augment.py:170), yet iterate() builds
                       nine orthogonality coefficient arrays and two residuals
                       and then multiplies them by zero. When lambda_o == 0 the
                       whole block is skipped. What is left is
                       `Rsx + lambda_v*Rvx` instead of `... + 0.0*Rox`; adding
                       +0.0 to a finite float is the identity. The only reachable
                       difference is the SIGN of a zero, which the eps flooring
                       on DD absorbs before it can reach a division.

  O6 CSE               x_xi**2, x_eta**2, y_xi**2 and y_eta**2 are each rebuilt
                       three to four times per sweep (in B/C, in alpha/gamma, in
                       the volume coefficients, and again in the orthogonality
                       ones). Computed once and reused. numpy maps arr**2 onto
                       np.square, so the cached value is the identical float.

  O7 SKIP_STEP         iterate() ends with float(max|dx| + max|dy|) as a
                       convergence proxy: two abs passes and two max reductions
                       per sweep. It feeds the `tol` early-stop and the history
                       row. Production runs tol=0.0 (DEFAULT_TOL) and discards
                       history, so the number is computed 5000 times and never
                       read. Skipped unless tol > 0 or history was asked for.

  O8 DEFER_WEIGHT      The base constructor installs the paper's Eq. 28a sympy
                       weight -- two sp.diff and three sp.lambdify calls -- which
                       solve_grid then overwrites with image-derived samplers
                       before the first sweep. Per grid, not per sweep, so it is
                       a small share of a 5000-sweep solve and a large one of a
                       short solve. Deferred until something actually samples the
                       analytic weight, which in the production path never
                       happens.

APPROXIMATIONS. Two further knobs exist that do NOT preserve the grid. Both are
off by default and `Opt.is_exact` reports whether they are engaged. They are here
because a 1% output tolerance buys speed that bit-exactness cannot; see
similarity_sweep.py, which measures what each one actually costs in output
likeness rather than assuming it is small.

  A9 QUAL_EVERY        Evaluate the tangle valve every Nth sweep instead of every
                       sweep. Saves most of what O2 leaves behind, but the valve
                       can fire up to N-1 sweeps late, so lambda_v follows a
                       different trajectory on any image that ever tangles, and
                       the grid changes there.

  A10 DTYPE            Solve in float32. Halves the bytes moved per sweep. The
                       Newton update is under-relaxed by tau=0.4 and run for
                       5000 sweeps, so rounding accumulates across a long
                       iteration; the deviation this produces is measured, not
                       assumed.

Usage -- the augmentor-facing path is fast_augment.py, but standalone:

    from fast_solver import FastBrackbillSaltzman
    gen = FastBrackbillSaltzman(grid_dim=72, lambda_v=8.0, tau=0.4)
    gen.attach_fields(Wf, gWx, gWy, W, H, backend="scipy")   # instead of _w/_wx/_wy
    gen.generate(n_iter=5000, verbose=False)

Without attach_fields the solver falls back to whatever _w/_wx/_wy are set to,
so it still works with the paper's sympy weights.
"""

import os
import sys

import numpy as np
from scipy.ndimage import map_coordinates

_HERE = os.path.dirname(os.path.abspath(__file__))
_SOLVER = os.path.abspath(os.path.join(_HERE, "..", "solver"))
if _SOLVER not in sys.path:
    sys.path.insert(0, _SOLVER)

from brackbill_saltzman_paper import BrackbillSaltzman      # noqa: E402


# --------------------------------------------------------------- optimisation flags

class Opt:
    """Which optimisations are on. Defaults to all; the benchmark switches them
    one at a time to attribute the saving, and verify_equivalence.py checks each
    level against the original."""

    __slots__ = ("skip_ortho_diag", "sjmin_only", "shared_sampler",
                 "no_ones_broadcast", "skip_ortho_term", "cse", "skip_step",
                 "defer_weight", "sampler_backend", "qual_every", "dtype")

    def __init__(self, skip_ortho_diag=True, sjmin_only=True, shared_sampler=True,
                 no_ones_broadcast=True, skip_ortho_term=True, cse=True,
                 skip_step=True, defer_weight=True, sampler_backend="scipy",
                 qual_every=1, dtype=None):
        self.skip_ortho_diag = skip_ortho_diag
        self.sjmin_only = sjmin_only
        self.shared_sampler = shared_sampler
        self.no_ones_broadcast = no_ones_broadcast
        self.skip_ortho_term = skip_ortho_term
        self.cse = cse
        self.skip_step = skip_step
        self.defer_weight = defer_weight
        self.sampler_backend = sampler_backend          # "scipy" | "bilinear"
        # ---- APPROXIMATE. Everything above preserves the grid bit for bit;
        # these two do not, and both are off by default. See APPROXIMATIONS in
        # the module docstring.
        self.qual_every = qual_every                    # 1 = exact
        self.dtype = dtype                              # None = float64 = exact

    @property
    def is_exact(self):
        """True when this config preserves the original grid bit for bit
        (bilinear sampling aside, which is measured separately)."""
        return self.qual_every == 1 and self.dtype is None

    @classmethod
    def none(cls):
        return cls(False, False, False, False, False, False, False, False)

    def copy(self, **kw):
        cur = {s: getattr(self, s) for s in self.__slots__}
        cur.update(kw)
        return Opt(**cur)

    def __repr__(self):
        on = [s for s in self.__slots__
              if s not in ("sampler_backend", "qual_every", "dtype")
              and getattr(self, s)]
        extra = ""
        if self.qual_every != 1:
            extra += ", qual_every=%d" % self.qual_every
        if self.dtype is not None:
            extra += ", dtype=%s" % np.dtype(self.dtype).name
        return "Opt(%s, backend=%s%s)" % (",".join(on) or "none",
                                          self.sampler_backend, extra)


OPT_ALL = Opt()
OPT_NONE = Opt.none()


# --------------------------------------------------------------- shared sampler

class SharedFieldSampler:
    """Samples Wf, gWx and gWy at one set of node positions, sharing the
    coordinate work that lesion_preserving_augment._sampler repeats per field.

    Replicates that closure exactly:
        map_coordinates(field,
                        [clip(xp / L * (W - 1), 0, W - 1),
                         clip(yp / L * (H - 1), 0, H - 1)],
                        order=1, mode="nearest")
    Fields are (W, H) in [X, Y] layout, matching build_weight's return.
    """

    def __init__(self, fields, W, H, L, backend="scipy", dtype=None):
        self.W, self.H, self.L = W, H, L
        self.backend = backend
        self.fields = [np.ascontiguousarray(f, dtype=dtype or float)
                       for f in fields]
        if backend == "bilinear":
            # Flat views: a 1-D gather beats 2-D fancy indexing, and the four
            # corner offsets can then be plain integer arithmetic.
            self.flat = [f.ravel() for f in self.fields]

    def __call__(self, xp, yp):
        W, H, L = self.W, self.H, self.L
        cx = np.clip(xp / L * (W - 1), 0, W - 1)
        cy = np.clip(yp / L * (H - 1), 0, H - 1)

        if self.backend == "scipy":
            # One coordinate array built once, handed to all three fields.
            # scipy receives byte-identical floats to the original path.
            coords = np.stack((cx, cy))
            return tuple(map_coordinates(f, coords, order=1, mode="nearest")
                         for f in self.fields)

        # --- manual bilinear; corner indices and weights shared across fields ---
        ix0f = np.floor(cx)
        iy0f = np.floor(cy)
        fx = cx - ix0f
        fy = cy - iy0f
        ix0 = ix0f.astype(np.intp)
        iy0 = iy0f.astype(np.intp)
        # Coordinates are already clipped into range, so the only out-of-bounds
        # case is the upper edge, where frac == 0 and the second corner is
        # unused; clamping it reproduces mode="nearest".
        ix1 = np.minimum(ix0 + 1, W - 1)
        iy1 = np.minimum(iy0 + 1, H - 1)

        gx = 1.0 - fx
        gy = 1.0 - fy
        w00 = gx * gy
        w01 = gx * fy
        w10 = fx * gy
        w11 = fx * fy

        b0 = ix0 * H
        b1 = ix1 * H
        i00 = b0 + iy0
        i01 = b0 + iy1
        i10 = b1 + iy0
        i11 = b1 + iy1

        out = []
        for f in self.flat:
            out.append(f[i00] * w00 + f[i01] * w01 + f[i10] * w10 + f[i11] * w11)
        return tuple(out)


# --------------------------------------------------------------- the solver

class FastBrackbillSaltzman(BrackbillSaltzman):
    """BrackbillSaltzman with the discarded work removed. See module docstring.

    One behavioural difference from the base class, and it is confined to
    internals: with defer_weight on (the default), ``_w`` / ``_wx`` / ``_wy`` do
    not exist until something samples the weight or install_samplers sets them.
    Every path that goes through ``_weight_fields`` materialises them on demand,
    so this is only visible to code reaching for those attributes directly.
    Nothing in solver/, augment/ or diversity/ does.
    """

    def __init__(self, *args, opt=None, **kwargs):
        o = opt if opt is not None else OPT_ALL
        # Must precede super().__init__, which calls set_weight (see O8 below).
        self._defer_weight = o.defer_weight
        super().__init__(*args, **kwargs)
        self.opt = o
        self._fields = None            # SharedFieldSampler, or None to use _w/_wx/_wy

    def set_weight(self, w_expr):
        """O8: skip the sympy work when a sampler is going to replace it anyway.

        The base constructor always installs the paper's Eq. 28a weight, which
        costs two sp.diff and three sp.lambdify calls. solve_grid then overwrites
        all three with image-derived samplers before the first sweep, so for
        every production grid that work is discarded whole. Deferring stores the
        expression and lambdifies only if someone actually samples it.
        """
        if getattr(self, "_defer_weight", False):
            self.w_expr = w_expr
            self._lambdified = False
            return
        super().set_weight(w_expr)
        self._lambdified = True

    def _materialise_weight(self):
        """Lambdify the deferred expression -- only reached if no fields were
        attached, i.e. someone is using the paper's analytic weight after all."""
        self._defer_weight = False
        super().set_weight(self.w_expr)
        self._lambdified = True

    # ------------------------------------------------------------ weight plumbing
    def attach_fields(self, Wf, gWx, gWy, W, H, backend=None):
        """Use one shared sampler for all three weight fields (O3).

        Replaces setting _w / _wx / _wy individually. Falls back to those if
        never called, so the paper's sympy weights still work.
        """
        self._fields = SharedFieldSampler(
            (Wf, gWx, gWy), W, H, self.L,
            backend=backend or self.opt.sampler_backend,
            dtype=self.opt.dtype)
        return self

    def initialize_grid(self):
        """Lay the grid down, then cast if a reduced precision was asked for.
        Casting here rather than per sweep keeps every downstream temporary in
        the reduced dtype, which is where the saving would come from."""
        super().initialize_grid()
        if self.opt.dtype is not None:
            self.x = self.x.astype(self.opt.dtype)
            self.y = self.y.astype(self.opt.dtype)

    def install_samplers(self, w, wx, wy):
        """Set the three weight callables the way the original solve_grid does.

        Marks the deferred sympy weight as satisfied rather than materialising
        it: these samplers replace it outright, so lambdifying an expression
        nothing will evaluate is exactly the work O8 exists to skip. Without
        this, using the three-closure path would silently pay that cost back.
        """
        self._w, self._wx, self._wy = w, wx, wy
        self._lambdified = True
        self._defer_weight = False
        return self

    def _weight_fields(self, xp, yp):
        if self._fields is not None and self.opt.shared_sampler:
            return self._fields(xp, yp)
        if not getattr(self, "_lambdified", True):
            self._materialise_weight()                  # deferred, and now needed
        if self.opt.no_ones_broadcast:
            w = self._w(xp, yp)
            wx = self._wx(xp, yp)
            wy = self._wy(xp, yp)
            # Only broadcast when a sympy weight actually collapsed to a scalar.
            if np.ndim(w) == 0 or np.ndim(wx) == 0 or np.ndim(wy) == 0:
                ones = np.ones_like(xp)
                return w * ones, wx * ones, wy * ones
            return w, wx, wy
        return super()._weight_fields(xp, yp)

    # ------------------------------------------------------------ quality metrics
    def _cell_areas(self):
        """The four per-cell signed sub-areas the quality metrics are built from."""
        x, y = self.x, self.y
        x1, x2, x3, x4 = x[:-1, :-1], x[:-1, 1:], x[1:, 1:], x[1:, :-1]
        y1, y2, y3, y4 = y[:-1, :-1], y[:-1, 1:], y[1:, 1:], y[1:, :-1]
        s1 = (x4 - x1) * (y2 - y1) - (y4 - y1) * (x2 - x1)
        s2 = (x1 - x2) * (y3 - y2) - (y1 - y2) * (x3 - x2)
        s3 = (x2 - x3) * (y4 - y3) - (y2 - y3) * (x4 - x3)
        s4 = (x3 - x4) * (y1 - y4) - (y3 - y4) * (x1 - x4)
        return (x1, x2, x3, x4), (y1, y2, y3, y4), (s1, s2, s3, s4)

    def _sjmin_only(self):
        """Sjmin alone -- the only quality number the solve loop consumes (O2).

        Same expression as grid_qual's, minus the aspect-ratio hypots and the
        skew arcsin. PURE: the caller applies the tangle valve.
        """
        _, _, (s1, s2, s3, s4) = self._cell_areas()
        smin = np.minimum(np.minimum(s1, s2), np.minimum(s3, s4))
        smax = np.maximum(np.maximum(s1, s2), np.maximum(s3, s4))
        return float(np.min(smin) / np.max(smax))

    def _full_quality(self):
        """(Sjmin, Aspect, Skew) exactly as grid_qual computes them, but PURE --
        no attribute writes and no tangle valve. Used once after the loop."""
        (x1, x2, x3, x4), (y1, y2, y3, y4), (s1, s2, s3, s4) = self._cell_areas()
        smin = np.minimum(np.minimum(s1, s2), np.minimum(s3, s4))
        smax = np.maximum(np.maximum(s1, s2), np.maximum(s3, s4))

        d1 = np.hypot(x1 - x2, y1 - y2)
        d2 = np.hypot(x2 - x3, y2 - y3)
        d3 = np.hypot(x3 - x4, y3 - y4)
        d4 = np.hypot(x4 - x1, y4 - y1)
        aspect = np.max(np.maximum.reduce([np.maximum(d1 / d2, d2 / d1),
                                           np.maximum(d2 / d3, d3 / d2),
                                           np.maximum(d3 / d4, d4 / d3),
                                           np.maximum(d4 / d1, d1 / d4)]))

        with np.errstate(divide='ignore', invalid='ignore'):
            sk = np.minimum.reduce([
                np.where(d1 * d4 > 1e-12, s1 / (d1 * d4), 0),
                np.where(d1 * d2 > 1e-12, s2 / (d1 * d2), 0),
                np.where(d2 * d3 > 1e-12, s3 / (d2 * d3), 0),
                np.where(d3 * d4 > 1e-12, s4 / (d3 * d4), 0)])

        return (float(np.min(smin) / np.max(smax)),
                float(aspect),
                float(np.degrees(np.arcsin(np.clip(np.min(sk), -1, 1)))))

    # grid_qual() is deliberately NOT overridden: solve_grid() calls it directly
    # after the protection blend, and it must keep the original's side effects.

    # ------------------------------------------------------------ one sweep
    def iterate(self, need_step=True):
        """One Jacobi sweep. Identical arithmetic to the original; see O5/O6."""
        x, y = self.x, self.y
        eps = self.jacobian_floor
        cse = self.opt.cse
        drop_ortho = self.opt.skip_ortho_term and self.lambda_o == 0.0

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

        # O6: the four squares, each of which the original rebuilds 3-4 times.
        A = x_xi * y_xi + x_eta * y_eta
        beta = (x_xi * x_eta + y_xi * y_eta) / J2
        if cse:
            xxi2 = x_xi ** 2
            xeta2 = x_eta ** 2
            yxi2 = y_xi ** 2
            yeta2 = y_eta ** 2
            B = yxi2 + yeta2
            C = xxi2 + xeta2
            alpha = (xeta2 + yeta2) / J2
            gamma = (xxi2 + yxi2) / J2
        else:
            xxi2 = xeta2 = yxi2 = yeta2 = None       # forces recomputation below
            B = y_xi ** 2 + y_eta ** 2
            C = x_xi ** 2 + x_eta ** 2
            alpha = (x_eta ** 2 + y_eta ** 2) / J2
            gamma = (x_xi ** 2 + y_xi ** 2) / J2

        as1, bs1, cs1 = -A * alpha, B * alpha, C * alpha
        as2, bs2, cs2 = 2 * A * beta, -2 * B * beta, -2 * C * beta
        as3, bs3, cs3 = -A * gamma, B * gamma, C * gamma

        Rsx = (bs1 * x_xixi + bs2 * x_xieta + bs3 * x_etaeta
               + as1 * y_xixi + as2 * y_xieta + as3 * y_etaeta)
        Rsy = (as1 * x_xixi + as2 * x_xieta + as3 * x_etaeta
               + cs1 * y_xixi + cs2 * y_xieta + cs3 * y_etaeta)

        if cse:
            av1, bv1, cv1 = -x_eta * y_eta, yeta2, xeta2
            av3, bv3, cv3 = -x_xi * y_xi, yxi2, xxi2
        else:
            av1, bv1, cv1 = -x_eta * y_eta, y_eta ** 2, x_eta ** 2
            av3, bv3, cv3 = -x_xi * y_xi, y_xi ** 2, x_xi ** 2
        av2, bv2, cv2 = (x_xi * y_eta + x_eta * y_xi,
                         -2 * y_xi * y_eta, -2 * x_xi * x_eta)

        w, wx, wy = self._weight_fields(x[1:-1, 1:-1], y[1:-1, 1:-1])

        Rvx = 2 * w * (bv1 * x_xixi + bv2 * x_xieta + bv3 * x_etaeta
                       + av1 * y_xixi + av2 * y_xieta + av3 * y_etaeta) + J2 * wx
        Rvy = 2 * w * (av1 * x_xixi + av2 * x_xieta + av3 * x_etaeta
                       + cv1 * y_xixi + cv2 * y_xieta + cv3 * y_etaeta) + J2 * wy

        twv, lo = self.lambda_v * 2.0 * w, self.lambda_o

        if drop_ortho:
            # O5: lambda_o == 0, so every ortho contribution below is a
            # multiply-by-zero followed by an add-of-zero.
            Rx = Rsx + self.lambda_v * Rvx
            Ry = Rsy + self.lambda_v * Rvy
            b1 = bs1 + twv * bv1
            b3 = bs3 + twv * bv3
            a1 = as1 + twv * av1
            a3 = as3 + twv * av3
            c1 = cs1 + twv * cv1
            c3 = cs3 + twv * cv3
        else:
            ao1, ao2, ao3 = x_eta * y_eta, x_xi * y_eta + x_eta * y_xi, x_xi * y_xi
            if cse:
                bo1, bo3 = xeta2, xxi2
                co1, co3 = yeta2, yxi2
            else:
                bo1, bo3 = x_eta ** 2, x_xi ** 2
                co1, co3 = y_eta ** 2, y_xi ** 2
            bo2 = 2 * (2 * x_xi * x_eta + y_xi * y_eta)
            co2 = 2 * (x_xi * x_eta + 2 * y_xi * y_eta)

            Rox = (bo1 * x_xixi + bo2 * x_xieta + bo3 * x_etaeta
                   + ao1 * y_xixi + ao2 * y_xieta + ao3 * y_etaeta)
            Roy = (ao1 * x_xixi + ao2 * x_xieta + ao3 * x_etaeta
                   + co1 * y_xixi + co2 * y_xieta + co3 * y_etaeta)

            Rx = Rsx + self.lambda_v * Rvx + self.lambda_o * Rox
            Ry = Rsy + self.lambda_v * Rvy + self.lambda_o * Roy
            b1 = bs1 + twv * bv1 + lo * bo1
            b3 = bs3 + twv * bv3 + lo * bo3
            a1 = as1 + twv * av1 + lo * ao1
            a3 = as3 + twv * av3 + lo * ao3
            c1 = cs1 + twv * cv1 + lo * co1
            c3 = cs3 + twv * cv3 + lo * co3

        Rxx = -2.0 * (b1 + b3)
        Rxy = -2.0 * (a1 + a3)
        Ryy = -2.0 * (c1 + c3)

        DD = Rxx * Ryy - Rxy ** 2
        DD = np.where(np.abs(DD) < eps, np.sign(DD + eps) * eps, DD)
        dx = (Rxy * Ry - Ryy * Rx) / DD
        dy = (Rxy * Rx - Rxx * Ry) / DD

        self.x[1:-1, 1:-1] += self.tau * dx
        self.y[1:-1, 1:-1] += self.tau * dy

        if not need_step:
            return None                                  # O7
        return float(np.max(np.abs(dx)) + np.max(np.abs(dy)))

    # ------------------------------------------------------------ driver
    def generate(self, n_iter=None, verbose=True, tol=None, collect_history=False):
        """Run n_iter sweeps. Same contract as the original, except history is
        opt-in: solve_grid() discards it, and building it forces the per-sweep
        diagnostics this class exists to skip.

        Returns (x, y, history); history is [] when collect_history is False.
        """
        from brackbill_saltzman_paper import DEFAULT_N_ITER, DEFAULT_TOL
        if n_iter is None:
            n_iter = DEFAULT_N_ITER
        if tol is None:
            tol = DEFAULT_TOL

        o = self.opt
        # verbose prints `step`, so it has to be computed even when nothing else
        # needs it, or the format call gets None.
        want_step = collect_history or tol > 0.0 or verbose or not o.skip_step
        want_ortho = collect_history or not o.skip_ortho_diag
        want_full_qual = collect_history or not o.sjmin_only

        self.initialize_grid()
        history = []
        for it in range(1, n_iter + 1):
            step = self.iterate(need_step=want_step)

            if want_full_qual:
                sj, asp, sk = self.grid_qual()           # original, valve included
            elif o.qual_every == 1 or it % o.qual_every == 0 or it == n_iter:
                sj = self._sjmin_only()                  # O2
                self.Sjmin = sj
                if sj < self.tangle_threshold:
                    self.lambda_v /= self.tangle_backoff
                asp = sk = None
            else:
                # A9: valve not evaluated this sweep. It can therefore fire up to
                # qual_every-1 sweeps late, which moves lambda_v onto a different
                # trajectory and changes the grid on any image that ever tangles.
                sj = self.Sjmin
                asp = sk = None

            if want_ortho:
                om, ox = self.orthogonality()
            else:
                om = ox = None                           # O1

            if collect_history:
                history.append({'iter': it, 'step': step, 'Sjmin': sj,
                                'Aspect': asp, 'Skew': sk, 'lambda_v': self.lambda_v,
                                'Ortho_mean': om, 'Ortho_max': ox})
            if verbose and (it % 20 == 0 or it == 1):
                print(f'iter {it:4d}  step {step:.3e}  Sjmin {sj:.4f}  '
                      f'lambda_v {self.lambda_v:.3f}')
            if tol > 0.0 and step < tol:
                if verbose:
                    print(f'converged at iter {it} (step {step:.2e} < tol {tol:.1e})')
                break

        # Leave .Aspect/.Skew populated for any external reader, as the original
        # does. Pure: no second application of the tangle valve, so lambda_v ends
        # where the loop left it.
        if not want_full_qual:
            self.Sjmin, self.Aspect, self.Skew = self._full_quality()

        return self.x, self.y, history
