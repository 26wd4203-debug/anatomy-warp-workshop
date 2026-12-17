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
    from types import SimpleNamespace

    import probe_term
    from terms import tumour_position
    plt = _plot()
    fig, ax = plt.subplots(1, 6, figsize=(16, 3.4), layout="constrained")
    for x, (stem, gray, mask) in zip(ax, _images()):
        # 全クラス同じ式を使う。normal は他画像から借りた腫瘍位置で計算する（terms.py と同じ）
        title = stem
        if hasattr(probe_term, "set_probe_context"):
            from us_physics_aug import detect_class_from_path
            cls = detect_class_from_path(stem)
            place, donor = tumour_position(SimpleNamespace(
                stem=stem, cls=cls, mask=mask, data_dir=os.path.join(HERE, "data")))
            probe_term.set_probe_context("benign", image=gray, mask=place)
            if donor:
                title = f"{stem} (tumour place from {donor})"

        H, W = gray.shape
        depth, across = np.meshgrid(np.linspace(0, 1, H), np.linspace(-1, 1, W), indexing="ij")
        d = probe_term.drop(across, depth)
        x.imshow(gray, cmap="gray", vmin=0, vmax=1)
        im = x.imshow(d, cmap="RdBu_r", vmin=-1, vmax=1, alpha=0.45)
        rows = np.arange(0, H, 16)
        for r in rows:                          # lines that were flat before the warp
            x.plot(np.arange(W), r + 0.08 * H * d[r], color="#00d5ff", lw=0.8)
        x.set_ylim(H - 1, 0)
        x.set_title(title, fontsize=8)
        x.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.8, label="red = down, blue = up")
    _save(fig, "preview_probe.png")

def save_preview_raw_images(save_each: bool = True, save_grid: bool = True):
    """
    preview と同じ6枚の超音波画像（gray）を、ラインやカラーオーバーレイ無しで保存する。
    - save_each=True: results/raw_preview/<stem>.png に1枚ずつ元解像度のまま保存
    - save_grid=True: results/preview_raw_grid.png に6枚並べた画像を保存
    """
    import matplotlib.image as mpimg

    plt = _plot()
    items = list(_images())

    # 1. 1枚ずつ余白なしの純粋な超音波画像として保存
    if save_each:
        out_dir = os.path.join(HERE, "results", "raw_preview")
        os.makedirs(out_dir, exist_ok=True)
        for stem, gray, _ in items:
            out_path = os.path.join(out_dir, f"{stem}.png")
            mpimg.imsave(out_path, gray, cmap="gray", vmin=0, vmax=1)
            print("wrote", out_path)

    # 2. 6枚並べたグリッド画像（ライン無し）として保存
    if save_grid:
        fig, ax = plt.subplots(1, len(items), figsize=(16, 3.4), layout="constrained")
        for x, (stem, gray, _) in zip(ax, items):
            x.imshow(gray, cmap="gray", vmin=0, vmax=1)
            x.set_title(stem, fontsize=8)
            x.axis("off")
        _save(fig, "preview_raw_grid.png")

