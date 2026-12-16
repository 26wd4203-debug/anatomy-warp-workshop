import numpy as np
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


def set_probe_context(label_class: str, image: np.ndarray | None = None, mask: np.ndarray | None = None):
    """preview.py や try_it.py のループから現在のクラス・画像・マスクをセットする"""
    global CURRENT_CLASS, CURRENT_IMAGE, CURRENT_MASK
    CURRENT_CLASS = label_class
    CURRENT_IMAGE = image
    CURRENT_MASK = mask


def smooth_step(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def my_shape(across, depth):
    raw_df = compute_class_aware_probe_df(
        across,
        depth,
        label_class=CURRENT_CLASS,
        image=CURRENT_IMAGE,
        mask=CURRENT_MASK,
        d_probe=65.0,
        sigma_x_px=18.0,
    )

    max_lift = np.max(np.abs(raw_df)) + 1e-8
    norm_df = raw_df / max_lift  # -1.0（最大持ち上げ） ～ 0.0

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