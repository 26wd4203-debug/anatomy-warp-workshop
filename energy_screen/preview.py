"""Quick pictures of the two terms, without making any warp. Used by tumour_term.py
and probe_term.py."""

import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _images(per_class=2):
    from engine import load_image
    with open(os.path.join(HERE, "data", "screen_set.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    for c in ("benign", "malignant", "normal"):
        for r in [r for r in rows if r["class"] == c][:per_class]:
            yield r["stem"], *load_image(os.path.join(HERE, "data"), r["stem"])[1:]


def _save(fig, name):
    out = os.path.join(HERE, "results", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110)
    print("wrote", out)


def _plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def preview_tumour():
    from types import SimpleNamespace

    from scipy.ndimage import distance_transform_edt

    from terms import borrowed_tumour
    from tumour_term import ring
    plt = _plot()
    fig, ax = plt.subplots(1, 6, figsize=(16, 3.4), layout="constrained")
    for x, (stem, gray, mask) in zip(ax, _images()):
        title = stem
        if not mask.any():
            mask, donor = borrowed_tumour(SimpleNamespace(stem=stem, data_dir=os.path.join(HERE, "data")))
            title = f"{stem} (tumour place from {donor})"
        x.imshow(gray, cmap="gray", vmin=0, vmax=1)
        im = x.imshow(ring(distance_transform_edt(~mask)), cmap="RdBu_r", vmin=-1, vmax=1, alpha=0.45)
        x.contour(mask, [0.5], colors="#ffd400", linewidths=1)
        x.set_title(title, fontsize=8)
        x.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.8, label="red = squeezed, blue = stretched")
    _save(fig, "preview_tumour.png")


def preview_probe():
    from probe_term import drop
    plt = _plot()
    fig, ax = plt.subplots(1, 6, figsize=(16, 3.4), layout="constrained")
    for x, (stem, gray, _) in zip(ax, _images()):
        H, W = gray.shape
        depth, across = np.meshgrid(np.linspace(0, 1, H), np.linspace(-1, 1, W), indexing="ij")
        d = drop(across, depth)
        x.imshow(gray, cmap="gray", vmin=0, vmax=1)
        im = x.imshow(d, cmap="RdBu_r", vmin=-1, vmax=1, alpha=0.45)
        rows = np.arange(0, H, 16)
        for r in rows:                          # lines that were flat before the warp
            x.plot(np.arange(W), r + 0.08 * H * d[r], color="#00d5ff", lw=0.8)
        x.set_ylim(H - 1, 0)
        x.set_title(stem, fontsize=8)
        x.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.8, label="red = down, blue = up")
    _save(fig, "preview_probe.png")
