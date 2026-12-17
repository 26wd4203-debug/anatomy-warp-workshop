"""Energy terms for the workshop. The group's warp is the class GroupWarp.

Members do not need to edit this file. Edit tumour_term.py, probe_term.py and levels.py.

A term is a class with up to four hooks. Leave a hook out and the current tool's
behaviour is used for that step.

  weight(ctx, Wf)      -> weight map, same shape as Wf ([X, Y] layout, shape (W, H)).
                          Wf is the current tool's random weight.
  solver(d)            -> dict with Rx, Ry and Newton terms Rxx, Rxy, Ryy to ADD to
                          the solver's residuals, once per sweep.
  side_edges(s, L)     -> (left, right): y positions of the nodes on the left and
                          right edges, which the solver otherwise keeps still.
  protection(ctx, m)   -> blend mask m (grid_dim x grid_dim): 1 = keep the full warp,
                          near 0 = hold still. Applied after the solve.

Sign convention for solver(): R is minus the gradient of the added energy. Grid axes:
xi runs across the image (x), eta runs down it (y, depth).

ctx holds, for one image and one warp: gray (H, W) in [0, 1], mask (the lesion mask,
all False for normal images), det (the detector output), cls, stem, variant, W, H, L, n,
data_dir, and soft_mask(det), the current tool's protection mask.
"""

import csv
import os
import zlib

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

import levels
import probe_term
import tumour_term

LEVELS = {"tumour": levels.TUMOUR, "probe": levels.PROBE}
COMBINATIONS = [(t, p) for t in ("low", "medium", "high") for p in ("low", "medium", "high")]


class Term:
    name = "base"
    description = ""

    def __init__(self, **params):
        self.params = params

    def p(self, key, default):
        return float(self.params.get(key, default))


class Baseline(Term):
    """The current tool, unchanged: random bumps."""
    name = "baseline"
    description = "the current random warp"


class StrengthScale(Term):
    """The current random warp with its bumps scaled by k (1 = as used now)."""
    name = "strength_scale"
    description = "the current random warp, scaled by k"

    def weight(self, ctx, Wf):
        return 1.0 + (Wf - 1.0) * self.p("k", 0.8)


def borrowed_tumour(ctx):
    """A tumour mask for a normal image, taken from another image.

    Why: if only tumour images were warped around a tumour, the warp itself would tell
    the classifier the class. The choice depends only on the image name, so it never
    changes."""
    with open(os.path.join(ctx.data_dir, "pool.csv"), newline="") as fh:
        donors = sorted(r["stem"] for r in csv.DictReader(fh) if r["class"] != "normal")
    donor = donors[zlib.crc32(ctx.stem.encode()) % len(donors)]
    mask = np.array(Image.open(os.path.join(ctx.data_dir, "masks", donor + ".png")).convert("L")) > 127
    return mask, donor


def tumour_position(ctx):
    """(mask, donor): the tumour place to warp around and protect, for any class.

    The class label decides, not the empty mask: a tumour image whose mask is missing
    must stop here, not be treated as normal and warped around a wrong place."""
    if ctx.cls == "normal":
        return borrowed_tumour(ctx)
    if not ctx.mask.any():
        raise ValueError(f"{ctx.stem} is {ctx.cls} but has no tumour mask in data/masks")
    return ctx.mask, ""


# Numbers in the two pair files that a run may replace, for example WIDTH=20.
NUMBERS = {k: (m, getattr(m, k)) for m, keys in ((tumour_term, ("WIDTH", "GAP", "SQUEEZE")),
                                                 (probe_term, ("SKIN", "FADE", "CENTRE_UP")))
           for k in keys}


class GroupWarp(Term):
    """The group's warp: tumour term + probe term, NO random bumps.

    Parameters
      tumour, probe   strength of each term: low, medium, high (levels.py) or a number.
                      A term that is not named is off. With neither named, warps
                      0, 1, 2, ... of an image go through the 9 low/medium/high
                      combinations, and each image starts at its own place in the list.
      protect         1 = hold the tumour area still, as the current tool does. It uses
                      the same tumour position as the ring, borrowed ones included. 0 = off.
      WIDTH, GAP, SQUEEZE, SKIN, FADE, CENTRE_UP
                      replace that number from tumour_term.py or probe_term.py for this run.
      TSHAPE, PSHAPE  1 = starter shape, 2 = the pair's own my_shape().
    """
    name = "group"
    description = "tumour term + probe term, no random bumps"
    PULL = 2.0                                  # how strongly the probe term pulls
    SHAPES = {"TSHAPE": (tumour_term, tumour_term.SHAPE), "PSHAPE": (probe_term, probe_term.SHAPE)}

    def __init__(self, **params):
        super().__init__(**params)
        known = {"tumour", "probe", "protect", *NUMBERS, *self.SHAPES}
        if set(params) - known:
            raise SystemExit(f"unknown name {', '.join(sorted(set(params) - known))}; "
                             f"use one of {', '.join(sorted(known))}")
        for k, (module, value) in NUMBERS.items():      # always reset: a worker makes many warps
            setattr(module, k, params.get(k, value))
        for k, (module, value) in self.SHAPES.items():
            module.SHAPE = params.get(k, value)

    def strengths(self, ctx):
        if "tumour" in self.params or "probe" in self.params:
            return tuple(LEVELS[k][v] if (v := self.params.get(k, 0.0)) in LEVELS[k] else float(v)
                         for k in ("tumour", "probe"))
        if ctx.variant >= len(COMBINATIONS):
            raise ValueError(f"there are {len(COMBINATIONS)} combinations, so at most "
                             f"{len(COMBINATIONS)} warps per image")
        start = zlib.crc32(ctx.stem.encode())
        t, p = COMBINATIONS[(start + ctx.variant) % len(COMBINATIONS)]
        return LEVELS["tumour"][t], LEVELS["probe"][p]

    def weight(self, ctx, Wf):                  # Wf, the random bumps, is not used
        self.tumour, self.probe = self.strengths(ctx)
        self.mask, self.donor = tumour_position(ctx)
        # "benign" = the tumour formula. Every class uses it, so the warp does not show the class.
        probe_term.set_probe_context("benign", image=ctx.gray, mask=self.mask)   # as in preview.py
        if not self.tumour:
            return np.ones_like(Wf)
        effect = tumour_term.ring(distance_transform_edt(~self.mask))
        return np.exp(gaussian_filter(-self.tumour * effect, 3.0)).T

    def target(self, x, y, L):
        """Where the probe term wants each node. The grid says which point of the old
        picture is shown at each place, so tissue that moves DOWN needs a point from above."""
        return y - self.probe * L * probe_term.drop(2.0 * x / L - 1.0, y / L)

    def solver(self, d):
        if not self.probe:
            return {}
        s = np.linspace(0.0, d["L"], d["yp"].shape[0] + 2)[1:-1]
        X, Y = np.meshgrid(s, s, indexing="ij")
        return {"Ry": self.PULL * (self.target(X, Y, d["L"]) - d["yp"]), "Ryy": -self.PULL}

    def side_edges(self, s, L):
        if not self.probe:
            return s, s
        return self.target(np.zeros_like(s), s, L), self.target(np.full_like(s, L), s, L)

    def protection(self, ctx, m):
        if not self.p("protect", 1):
            return np.ones_like(m)
        r, c = np.nonzero(self.mask)
        return ctx.soft_mask({"cx": c.mean(), "cy": r.mean(), "conf": 1.0,
                              "r_px": float(np.sqrt(self.mask.sum() / np.pi))})

    def info(self):
        return {"tumour": self.tumour, "probe": self.probe, "borrowed_from": self.donor}


TERMS = {t.name: t for t in (Baseline, StrengthScale, GroupWarp)}


def make_term(spec):
    """'name' or 'name:key=value,key=value' -> Term instance."""
    name, _, rest = spec.partition(":")
    params = {}
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        try:
            params[k.strip()] = float(v)
        except ValueError:
            if v not in LEVELS.get(k.strip(), {}):
                raise SystemExit(f"{kv!r}: use low, medium, high or a number")
            params[k.strip()] = v
    if name not in TERMS:
        raise SystemExit(f"unknown term {name!r}; known: {', '.join(sorted(TERMS))}")
    term = TERMS[name](**params)
    term.label = spec.replace(":", "_").replace(",", "_").replace("=", "")
    return term
