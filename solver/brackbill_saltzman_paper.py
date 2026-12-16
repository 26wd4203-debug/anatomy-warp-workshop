"""
Brackbill-Saltzman adaptive grid generation -- faithful to the original paper:

    J. U. Brackbill and J. S. Saltzman, "Adaptive Zoning for Singular Problems
    in Two Dimensions", J. Comput. Phys. 46, 342-368 (1982).

The grid x(xi, eta) minimizes a weighted sum of integrals (Eq. 21):

    I = I_s + lambda_v * I_v + lambda_o * I_o

    I_s = | (x_xi^2 + x_eta^2 + y_xi^2 + y_eta^2) / J  d_xi d_eta      (Eq. 6)  smoothness
    I_v = | w * J^2  d_xi d_eta                                        (Eq. 14) weighted volume
    I_o = | (r_xi . r_eta)^2  d_xi d_eta                               (Eq. 3a/18) orthogonality

where J = x_xi*y_eta - x_eta*y_xi (Eq. 1) is the mapping Jacobian and
w = w(x, y) >= 0 is the WEIGHT FUNCTION. Cells shrink where w is large and grow
where w is small -- this is how adaptivity is steered. lambda_v is the penalty
weight: lambda_v = 0 recovers Winslow's uniform (smoothness-only) mesh; larger
lambda_v concentrates the grid more aggressively at the cost of smoothness.

The orthogonality term penalizes SHEAR: r_xi = (x_xi, y_xi) and r_eta = (x_eta, y_eta)
are the two grid-line directions, and their dot product vanishes exactly when the lines
cross at 90 degrees. lambda_o = 0 (the default) switches the term off entirely, leaving
the paper's headline I_s + lambda_v*I_v formulation bit-for-bit unchanged. It trades off
against lambda_v: adaptivity wants to shear cells to pack them, orthogonality wants them
square, so raising lambda_o buys straighter crossings and pays in weaker clustering.

Note on the I_o form: the paper writes orthogonality with the contravariant gradients,
|(grad xi . grad eta)^2 dV, which equals |(r_xi . r_eta)^2 / J^3 d_xi d_eta. We implement
the unweighted |(r_xi . r_eta)^2 d_xi d_eta -- the same zero set (both vanish iff the grid
is orthogonal), differing only in how the penalty is distributed over cell sizes. This is
the form the C++ GridGenerator uses (grid_generator.hpp, the ao/bo/co coefficients), so
the two implementations stay consistent.

This is a DIFFERENT formulation from the retired monitor-surface lineage in this track,
which used sqrt(1+|grad f|^2) built from a control *curve* Y0(x) (the MATLAB originals and
their faithful port brackbill_control_function.py, both removed -- recoverable from git
history). The paper instead uses a scalar weight *field* w(x,y) in the volume term above.

Discretization: centered finite differences on the integer (xi, eta) mesh, spacing
Delta_xi = Delta_eta = 1 (Eqs. 22-24). Solution: pointwise residuals (R_x, R_y) and
a local 2x2 Newton/Jacobi update (Eqs. 25-27), identical in structure to the other
solver in this folder -- only the residual definitions change.

Scale note: the smoothness coefficients carry 1/J^2 while the volume forcing carries
J^2, so the two terms are only comparable (and lambda_v in the paper's [0,16] range
behaves as intended) when cell spacing ~ 1, i.e. J ~ O(1). We therefore lay the grid
on [0, L]^2 with L = grid_dim - 1 (one physical unit per cell), exactly as the paper
does (its examples use X = Y = M = N = 50). Rescale to [0,1]^2 at the end if needed --
the warping pipeline normalizes anyway.
"""

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt


# ============================== TUNABLE PARAMETERS ==============================
# Every knob lives here in one place. Each is also a constructor/generate()
# argument, so you can override it per run without editing this block.
#
# Solver knobs (the ones you change often):
DEFAULT_GRID_DIM = 50      # nodes per side (n x n grid); the paper used 50
DEFAULT_LAMBDA_V = 4.0     # volume penalty = adaptivity strength; 0 -> uniform Winslow mesh
DEFAULT_LAMBDA_O = 0.0     # orthogonality penalty; 0 -> term off (paper's headline formulation)
DEFAULT_SIGMA    = 100.0   # contrast of the DEFAULT weight; max/min of w is 2*sigma + 1
DEFAULT_TAU      = 0.5     # Newton under-relaxation in (0, 1]; lower = stabler but slower
DEFAULT_N_ITER   = 200     # Jacobi sweeps run by generate()
DEFAULT_TOL      = 0.0     # early-stop when the Newton step drops below this (0 = run all n_iter)
#
# Numerical / stability knobs (rarely need touching):
JACOBIAN_FLOOR   = 1e-12   # |J| and |det| are floored to this to avoid divide-by-zero
TANGLE_THRESHOLD = 1e-6    # if Sjmin falls below this, the safety valve trips...
TANGLE_BACKOFF   = 2.0     # ...dividing lambda_v by this to back off the adaptivity
# ===============================================================================


class BrackbillSaltzman:
    def __init__(self, grid_dim=DEFAULT_GRID_DIM, lambda_v=DEFAULT_LAMBDA_V,
                 sigma=DEFAULT_SIGMA, tau=DEFAULT_TAU, lambda_o=DEFAULT_LAMBDA_O,
                 jacobian_floor=JACOBIAN_FLOOR,
                 tangle_threshold=TANGLE_THRESHOLD, tangle_backoff=TANGLE_BACKOFF):
        """
        grid_dim         : nodes per side (grid is grid_dim x grid_dim)
        lambda_v         : penalty weight on the volume term (Eq. 21); 0 = pure Winslow
        sigma            : contrast of the default weight; max/min of w is 2*sigma + 1 (p. 351)
        tau              : under-relaxation of the Newton step (stability)
        lambda_o         : penalty weight on the orthogonality term (Eq. 21); 0 = term off
        jacobian_floor   : |J|/|det| floor guarding the divisions
        tangle_threshold : Sjmin below which the adaptivity safety valve trips
        tangle_backoff   : factor lambda_v is divided by when the valve trips
        """
        self.n = grid_dim
        self.lambda_v = lambda_v
        self.lambda_o = lambda_o
        self.sigma = sigma
        self.tau = tau
        self.jacobian_floor = jacobian_floor
        self.tangle_threshold = tangle_threshold
        self.tangle_backoff = tangle_backoff
        self.L = grid_dim - 1            # physical extent -> unit cell spacing, J ~ O(1)

        # Physical-coordinate symbols for the analytic weight and its gradient.
        self.X, self.Y = sp.symbols('X Y', real=True)

        # Default weight = Eq. 28a with periods X = Y = L:
        #   w = sin(2*pi*x/L) sin(2*pi*y/L) + 1 + 1/sigma   (min = 1/sigma > 0)
        self.set_weight(
            sp.sin(2*sp.pi*self.X/self.L) * sp.sin(2*sp.pi*self.Y/self.L)
            + 1 + sp.Rational(1)/sigma
        )

        self.x = None
        self.y = None
        self.Sjmin = self.Aspect = self.Skew = None
        self.Ortho_mean = self.Ortho_max = None

    # ------------------------------------------------------------------ weight
    def set_weight(self, w_expr):
        """
        Set the weight function w(x, y) as a SymPy expression in self.X, self.Y
        (PHYSICAL coordinates on [0, L]^2). Stores w and its gradient w_x, w_y,
        which the volume Euler equation (Eq. 15) needs as forcing terms.

        Paper examples (periods X = Y = L):
            Eq. 28a  sin(2*pi*X/L)*sin(2*pi*Y/L) + 1 + 1/sigma     (2-D, Fig. 1)
            Eq. 28b  sin(2*pi*X/L)              + 1 + 1/sigma       (x only, Fig. 3)
            Eq. 28c  sin(4*pi*(X+Y)/(2L))       + 1 + 1/sigma       (diagonal, Fig. 4)
        For a singular problem, set w from the solution gradient so cells pack
        into the feature, e.g. w = 1 + K*|grad u|.
        """
        self.w_expr = w_expr
        self._w  = sp.lambdify((self.X, self.Y), w_expr, 'numpy')
        self._wx = sp.lambdify((self.X, self.Y), sp.diff(w_expr, self.X), 'numpy')
        self._wy = sp.lambdify((self.X, self.Y), sp.diff(w_expr, self.Y), 'numpy')

    def _weight_fields(self, xp, yp):
        # Broadcast scalar lambdified results to the interior array shape.
        ones = np.ones_like(xp)
        return (self._w(xp, yp) * ones,
                self._wx(xp, yp) * ones,
                self._wy(xp, yp) * ones)

    # -------------------------------------------------------------- initialize
    def initialize_grid(self):
        s = np.linspace(0.0, self.L, self.n)
        self.x, self.y = np.meshgrid(s, s, indexing='ij')   # x[i,j], xi<->i, eta<->j
        self.x = self.x.astype(float)
        self.y = self.y.astype(float)

    # ----------------------------------------------------------- one iteration
    def iterate(self):
        """One Jacobi sweep of the combined Euler equations over interior nodes."""
        x, y = self.x, self.y
        eps = self.jacobian_floor

        # Centered differences on the integer mesh, spacing 1 (Eqs. 22-24).
        # Interior block shape (n-2, n-2); xi <-> axis 0, eta <-> axis 1.
        x_xi  = 0.5 * (x[2:, 1:-1] - x[:-2, 1:-1])
        x_eta = 0.5 * (x[1:-1, 2:] - x[1:-1, :-2])
        y_xi  = 0.5 * (y[2:, 1:-1] - y[:-2, 1:-1])
        y_eta = 0.5 * (y[1:-1, 2:] - y[1:-1, :-2])

        x_xixi   = x[2:, 1:-1] - 2*x[1:-1, 1:-1] + x[:-2, 1:-1]
        x_etaeta = x[1:-1, 2:] - 2*x[1:-1, 1:-1] + x[1:-1, :-2]
        x_xieta  = 0.25 * (x[2:, 2:] - x[2:, :-2] - x[:-2, 2:] + x[:-2, :-2])
        y_xixi   = y[2:, 1:-1] - 2*y[1:-1, 1:-1] + y[:-2, 1:-1]
        y_etaeta = y[1:-1, 2:] - 2*y[1:-1, 1:-1] + y[1:-1, :-2]
        y_xieta  = 0.25 * (y[2:, 2:] - y[2:, :-2] - y[:-2, 2:] + y[:-2, :-2])

        # Jacobian (Eq. 1), kept away from zero so 1/J^2 stays finite if a cell tangles.
        J = x_xi*y_eta - x_eta*y_xi
        J = np.where(np.abs(J) < eps, np.sign(J + eps)*eps, J)
        J2 = J*J

        # --- Smoothness coefficients (Eqs. 9, 10, 13) ---
        A = x_xi*y_xi + x_eta*y_eta
        B = y_xi**2 + y_eta**2
        C = x_xi**2 + x_eta**2
        alpha = (x_eta**2 + y_eta**2) / J2
        beta  = (x_xi*x_eta + y_xi*y_eta) / J2
        gamma = (x_xi**2 + y_xi**2) / J2

        as1, bs1, cs1 = -A*alpha,  B*alpha,  C*alpha
        as2, bs2, cs2 = 2*A*beta, -2*B*beta, -2*C*beta
        as3, bs3, cs3 = -A*gamma,  B*gamma,  C*gamma

        # Smoothness residuals (Eqs. 12a, 12b).
        Rsx = bs1*x_xixi + bs2*x_xieta + bs3*x_etaeta + as1*y_xixi + as2*y_xieta + as3*y_etaeta
        Rsy = as1*x_xixi + as2*x_xieta + as3*x_etaeta + cs1*y_xixi + cs2*y_xieta + cs3*y_etaeta

        # --- Volume coefficients (Eq. 17) ---
        av1, bv1, cv1 = -x_eta*y_eta,            y_eta**2,    x_eta**2
        av2, bv2, cv2 =  x_xi*y_eta + x_eta*y_xi, -2*y_xi*y_eta, -2*x_xi*x_eta
        av3, bv3, cv3 = -x_xi*y_xi,              y_xi**2,     x_xi**2

        # Weight + its physical-space gradient at the current node positions.
        w, wx, wy = self._weight_fields(x[1:-1, 1:-1], y[1:-1, 1:-1])

        # Volume residuals (Eqs. 16a, 16b): stencil part + J^2 * grad(w) forcing.
        Rvx = 2*w*(bv1*x_xixi + bv2*x_xieta + bv3*x_etaeta
                   + av1*y_xixi + av2*y_xieta + av3*y_etaeta) + J2*wx
        Rvy = 2*w*(av1*x_xixi + av2*x_xieta + av3*x_etaeta
                   + cv1*y_xixi + cv2*y_xieta + cv3*y_etaeta) + J2*wy

        # --- Orthogonality coefficients (Eq. 3a/18) ---
        # Euler-Lagrange of I_o = |(r_xi . r_eta)^2 d_xi d_eta, with
        # P = x_xi*x_eta + y_xi*y_eta (zero iff the grid lines cross at 90 deg):
        #   dI_o/dx = 2[ P_xi*x_eta + P_eta*x_xi + 2P*x_xieta ]
        # Collecting the second derivatives gives the coefficients below (the overall
        # factor 2 is absorbed into lambda_o). Mirrors the C++ GridGenerator's
        # ao/bo/co block in grid_generator.hpp -- keep the two in step.
        ao1, ao2, ao3 = x_eta*y_eta, x_xi*y_eta + x_eta*y_xi, x_xi*y_xi
        bo1, bo2, bo3 = x_eta**2, 2*(2*x_xi*x_eta + y_xi*y_eta), x_xi**2
        co1, co2, co3 = y_eta**2, 2*(x_xi*x_eta + 2*y_xi*y_eta), y_xi**2

        # Orthogonality residuals -- same stencil shape as the smoothness pair.
        Rox = bo1*x_xixi + bo2*x_xieta + bo3*x_etaeta + ao1*y_xixi + ao2*y_xieta + ao3*y_etaeta
        Roy = ao1*x_xixi + ao2*x_xieta + ao3*x_etaeta + co1*y_xixi + co2*y_xieta + co3*y_etaeta

        # --- Combine (Eq. 21) ---
        Rx = Rsx + self.lambda_v*Rvx + self.lambda_o*Rox
        Ry = Rsy + self.lambda_v*Rvy + self.lambda_o*Roy

        # Diagonal Newton coefficients (Eq. 27): only x_..xi..xi and x_..eta..eta
        # contribute -2 at the center node; the cross term contributes 0.
        twv, lo = self.lambda_v * 2.0 * w, self.lambda_o
        b1 = bs1 + twv*bv1 + lo*bo1;  b3 = bs3 + twv*bv3 + lo*bo3   # d Rx / d x_ij via -2(b1+b3)
        a1 = as1 + twv*av1 + lo*ao1;  a3 = as3 + twv*av3 + lo*ao3   # d Rx / d y_ij = d Ry / d x_ij
        c1 = cs1 + twv*cv1 + lo*co1;  c3 = cs3 + twv*cv3 + lo*co3   # d Ry / d y_ij via -2(c1+c3)

        Rxx = -2.0*(b1 + b3)
        Rxy = -2.0*(a1 + a3)
        Ryy = -2.0*(c1 + c3)

        # Local 2x2 Newton solve  [[Rxx,Rxy],[Rxy,Ryy]] . d = -R  (Eqs. 26).
        DD = Rxx*Ryy - Rxy**2
        DD = np.where(np.abs(DD) < eps, np.sign(DD + eps)*eps, DD)
        dx = (Rxy*Ry - Ryy*Rx) / DD
        dy = (Rxy*Rx - Rxx*Ry) / DD

        # Jacobi update of interior nodes, under-relaxed by tau. Boundaries fixed.
        self.x[1:-1, 1:-1] += self.tau * dx
        self.y[1:-1, 1:-1] += self.tau * dy

        return float(np.max(np.abs(dx)) + np.max(np.abs(dy)))   # convergence proxy

    # --------------------------------------------------------------- quality
    def grid_qual(self):
        """Min normalized Jacobian (Sjmin), max aspect, min skew angle (deg).
        Halves lambda_v if a cell is near-degenerate: a safety valve that backs off
        the adaptivity when smoothness is being lost. Not from Brackbill & Saltzman
        (1982), which holds lambda_v fixed and only reports non-convergence above
        lambda_v ~ O(10) (p. 354); adapted from the MATLAB Grid_Qual.m that Dr. Samart
        supplied (commit c48bccd), which divides the coefficient by 3 on the same Sjmin < 1e-6 trigger."""
        x, y = self.x, self.y
        x1, x2, x3, x4 = x[:-1, :-1], x[:-1, 1:], x[1:, 1:], x[1:, :-1]
        y1, y2, y3, y4 = y[:-1, :-1], y[:-1, 1:], y[1:, 1:], y[1:, :-1]

        s1 = (x4-x1)*(y2-y1) - (y4-y1)*(x2-x1)
        s2 = (x1-x2)*(y3-y2) - (y1-y2)*(x3-x2)
        s3 = (x2-x3)*(y4-y3) - (y2-y3)*(x4-x3)
        s4 = (x3-x4)*(y1-y4) - (y3-y4)*(x1-x4)
        smin = np.minimum(np.minimum(s1, s2), np.minimum(s3, s4))
        smax = np.maximum(np.maximum(s1, s2), np.maximum(s3, s4))

        d1 = np.hypot(x1-x2, y1-y2); d2 = np.hypot(x2-x3, y2-y3)
        d3 = np.hypot(x3-x4, y3-y4); d4 = np.hypot(x4-x1, y4-y1)
        aspect = np.max(np.maximum.reduce([np.maximum(d1/d2, d2/d1),
                                           np.maximum(d2/d3, d3/d2),
                                           np.maximum(d3/d4, d4/d3),
                                           np.maximum(d4/d1, d1/d4)]))

        with np.errstate(divide='ignore', invalid='ignore'):
            sk = np.minimum.reduce([
                np.where(d1*d4 > 1e-12, s1/(d1*d4), 0),
                np.where(d1*d2 > 1e-12, s2/(d1*d2), 0),
                np.where(d2*d3 > 1e-12, s3/(d2*d3), 0),
                np.where(d3*d4 > 1e-12, s4/(d3*d4), 0)])

        self.Sjmin = float(np.min(smin) / np.max(smax))
        self.Aspect = float(aspect)
        self.Skew = float(np.degrees(np.arcsin(np.clip(np.min(sk), -1, 1))))
        if self.Sjmin < self.tangle_threshold:
            self.lambda_v /= self.tangle_backoff
        return self.Sjmin, self.Aspect, self.Skew

    def orthogonality(self):
        """Deviation of grid-line crossings from 90 degrees, in degrees (0 = perfect).

        At each interior node the two grid-line directions are the covariant base
        vectors r_xi = (x_xi, y_xi) and r_eta = (x_eta, y_eta) -- the same centered
        differences the solver uses -- and the crossing angle follows from
        cos(theta) = (r_xi . r_eta) / (|r_xi| |r_eta|). This is what lambda_o drives
        down, so it is the metric to watch when tuning it. Pure post-process on the
        current grid; mirrors computeOrthogonality() in the C++ GridGenerator.

        Returns (mean_deg, max_deg) and caches them as Ortho_mean / Ortho_max.
        """
        x, y = self.x, self.y
        x_xi  = 0.5 * (x[2:, 1:-1] - x[:-2, 1:-1])
        x_eta = 0.5 * (x[1:-1, 2:] - x[1:-1, :-2])
        y_xi  = 0.5 * (y[2:, 1:-1] - y[:-2, 1:-1])
        y_eta = 0.5 * (y[1:-1, 2:] - y[1:-1, :-2])

        mag = np.hypot(x_xi, y_xi) * np.hypot(x_eta, y_eta)
        mag = np.maximum(mag, self.jacobian_floor)          # degenerate node -> cos 0 -> 90 deg
        cos_t = np.clip((x_xi*x_eta + y_xi*y_eta) / mag, -1.0, 1.0)
        dev = np.abs(90.0 - np.degrees(np.arccos(cos_t)))

        self.Ortho_mean = float(dev.mean())
        self.Ortho_max = float(dev.max())
        return self.Ortho_mean, self.Ortho_max

    # --------------------------------------------------------------- driver
    def generate(self, n_iter=DEFAULT_N_ITER, verbose=True, tol=DEFAULT_TOL):
        """Run up to n_iter Jacobi sweeps. If tol > 0, stop early once the Newton
        step falls below tol."""
        self.initialize_grid()
        history = []
        for it in range(1, n_iter + 1):
            step = self.iterate()
            sj, asp, sk = self.grid_qual()
            om, ox = self.orthogonality()
            history.append({'iter': it, 'step': step, 'Sjmin': sj,
                            'Aspect': asp, 'Skew': sk, 'lambda_v': self.lambda_v,
                            'Ortho_mean': om, 'Ortho_max': ox})
            if verbose and (it % 20 == 0 or it == 1):
                print(f'iter {it:4d}  step {step:.3e}  Sjmin {sj:.4f}  '
                      f'Aspect {asp:.3f}  Skew {sk:.2f}  Ortho {om:.2f}  '
                      f'lambda_v {self.lambda_v:.3f}')
            if tol > 0.0 and step < tol:
                if verbose:
                    print(f'converged at iter {it} (step {step:.2e} < tol {tol:.1e})')
                break
        return self.x, self.y, history

    def plot_final_grid(self, save_path='brackbill_saltzman_grid.png'):
        plt.figure(figsize=(8, 8))
        plt.plot(self.x, self.y, 'k-', lw=0.5)
        plt.plot(self.x.T, self.y.T, 'k-', lw=0.5)
        plt.axis('equal'); plt.axis('off')
        title = f'Brackbill-Saltzman (1982)  lambda_v={self.lambda_v:.2f}'
        if self.lambda_o:
            title += f'  lambda_o={self.lambda_o:.2f}'
        plt.title(title)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print('saved', save_path)


if __name__ == '__main__':
    plt.switch_backend('Agg')

    # Fig. 1: 2-D checkerboard weight (Eq. 28a), lambda_v = 4.
    gen = BrackbillSaltzman(grid_dim=50, lambda_v=4.0, sigma=100.0)
    gen.generate(n_iter=200)
    gen.plot_final_grid('bs_eq28a_2d.png')

    # Fig. 3: clustering in x only (Eq. 28b).
    gen = BrackbillSaltzman(grid_dim=50, lambda_v=4.0, sigma=100.0)
    gen.set_weight(sp.sin(2*sp.pi*gen.X/gen.L) + 1 + sp.Rational(1)/100)
    gen.generate(n_iter=200, verbose=False)
    gen.plot_final_grid('bs_eq28b_x.png')

    # Fig. 4: clustering along the diagonal (Eq. 28c).
    gen = BrackbillSaltzman(grid_dim=50, lambda_v=4.0, sigma=100.0)
    gen.set_weight(sp.sin(4*sp.pi*(gen.X + gen.Y)/(2*gen.L)) + 1 + sp.Rational(1)/100)
    gen.generate(n_iter=200, verbose=False)
    gen.plot_final_grid('bs_eq28c_diag.png')
