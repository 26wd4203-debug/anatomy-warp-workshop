import numpy as np
from scipy.ndimage import map_coordinates
from us_physics_aug import (
    compute_class_aware_probe_df,
    load_image_and_same_name_mask,
)

SKIN = 0.35
FADE = 0.35
CENTRE_UP = 0.33
SHAPE = 2

CURRENT_CLASS = "normal"
CURRENT_IMAGE = None
CURRENT_MASK = None


_FIELD = None  # 正規化済みの場 (256, 256)。コンテキストごとに1回だけ計算する


def set_probe_context(label_class: str, image: np.ndarray | None = None, mask: np.ndarray | None = None):
    """preview.py や terms.GroupWarp.weight() から現在のクラス・画像・マスクをセットする"""
    global CURRENT_CLASS, CURRENT_IMAGE, CURRENT_MASK, _FIELD
    CURRENT_CLASS = label_class
    CURRENT_IMAGE = image
    CURRENT_MASK = mask
    _FIELD = None


def _field():
    """画像全体で一度だけ計算し、全体の最大値で正規化する。
    渡された点だけで正規化すると、side_edges() のように端の列だけ渡されたとき基準がずれる。"""
    global _FIELD
    if _FIELD is None:
        depth, across = np.meshgrid(np.linspace(0, 1, 256), np.linspace(-1, 1, 256), indexing="ij")
        raw_df = compute_class_aware_probe_df(
            across,
            depth,
            label_class=CURRENT_CLASS,
            image=CURRENT_IMAGE,
            mask=CURRENT_MASK,
            d_probe=65.0,
            sigma_x_px=18.0,
        )
        _FIELD = raw_df / (np.max(np.abs(raw_df)) + 1e-8)  # -1.0（最大持ち上げ） ～ 0.0
    return _FIELD


def smooth_step(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def my_shape(across, depth):
    sample_y = np.clip(depth, 0.0, 1.0) * 255
    sample_x = (np.clip(across, -1.0, 1.0) + 1.0) * 0.5 * 255
    norm_df = map_coordinates(_field(), [sample_y, sample_x], order=1, mode="nearest")

    if CURRENT_CLASS == "normal":
        # Normal: 全体を一様に上（青色・マイナス方向）へ持ち上げる
        lateral_and_vertical = norm_df * 0.75
    else:
        # Benign / Malignant: 腫瘍位置を上に持ち上げ(-)、腫瘍外側は下に逃がす(+)
        lateral_and_vertical = norm_df + (1.0 - CENTRE_UP)

    envelope = smooth_step(depth / SKIN) * smooth_step((1.0 - depth) / FADE)
    return lateral_and_vertical * envelope


def drop(across, depth):
    if SHAPE == 2:
        return my_shape(across, depth)
    sides = across ** 2 - CENTRE_UP
    return sides * smooth_step(depth / SKIN) * smooth_step((1.0 - depth) / FADE)


if __name__ == "__main__":
    from preview import preview_probe, save_preview_raw_images
    preview_probe()
    save_preview_raw_images()