"""
LesionPreservingAugmentor wired to the fast solver. Method unchanged.

Subclasses the production augmentor and overrides exactly one method,
solve_grid, to build a FastBrackbillSaltzman and hand it the three weight
fields through one shared sampler instead of three independent closures.
Everything else -- detect_lesion, build_weight, soft_mask_nodes, warp,
strain_inside_outside, augment -- is inherited untouched, so the rng draw order,
the protection blend and the warp are the originals.

The rng is consumed only inside build_weight, which is inherited verbatim and
called at the same point with the same object, so a given (image, seed) draws
the identical bump sequence here and in the original.

    from fast_augment import FastLesionPreservingAugmentor
    aug = FastLesionPreservingAugmentor()
    outs = aug.augment("benign1.png", n_variants=3)      # same signature

Equivalence is checked by verify_equivalence.py, timing by benchmark.py.
"""

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_AUGMENT = os.path.abspath(os.path.join(_HERE, "..", "augment"))
_SOLVER = os.path.abspath(os.path.join(_HERE, "..", "solver"))
for _p in (_HERE, _AUGMENT, _SOLVER):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lesion_preserving_augment import LesionPreservingAugmentor    # noqa: E402
from fast_solver import FastBrackbillSaltzman, Opt, OPT_ALL        # noqa: E402


class FastLesionPreservingAugmentor(LesionPreservingAugmentor):
    """Same method, faster solve. See fast_solver for what is skipped and why."""

    def __init__(self, *args, opt=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.opt = opt if opt is not None else OPT_ALL

    def solve_grid(self, gray, det, rng):
        """Mirrors LesionPreservingAugmentor.solve_grid step for step; the only
        change is which solver class is built and how the weight reaches it."""
        H, W = gray.shape

        Wf, gWx, gWy = self.build_weight(gray, det, rng)
        gen = FastBrackbillSaltzman(grid_dim=self.grid_dim, lambda_v=self.lambda_v,
                                    lambda_o=self.lambda_o, tau=self.tau,
                                    opt=self.opt)
        if self.opt.shared_sampler:
            gen.attach_fields(Wf, gWx, gWy, W, H)
        else:
            # Attribution mode: keep the original three-closure plumbing so the
            # benchmark can isolate what the shared sampler is worth.
            gen.install_samplers(self._sampler(Wf, W, H),
                                 self._sampler(gWx, W, H),
                                 self._sampler(gWy, W, H))
        gen.generate(n_iter=self.n_iter, verbose=False)

        m = self.soft_mask_nodes(det, W, H)
        if m.min() < 0.999:                                  # skip the no-op for normals
            xs, ys = gen.x.copy(), gen.y.copy()              # keep the (valid) solved grid
            s = np.linspace(0, gen.L, gen.n)
            X0, Y0 = np.meshgrid(s, s, indexing="ij")
            gen.x = X0 + m * (gen.x - X0)
            gen.y = Y0 + m * (gen.y - Y0)
            gen.grid_qual()                                  # inherited: valve semantics intact
            if gen.Sjmin <= 0.0:                             # rare: the blend tangled a cell ->
                gen.x, gen.y = xs, ys                        #   revert to the valid grid
                gen.grid_qual()
        return gen, Wf, m
