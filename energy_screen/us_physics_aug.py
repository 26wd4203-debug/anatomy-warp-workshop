import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pathlib import Path
import cv2

def estimate_tumor_location(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    top_margin: float = 0.12,
    bottom_margin: float = 0.15,
) -> tuple[float, float, float]:
    """
    腫瘍の正規化位置 (x_norm, y_norm, half_width_norm) を取得する。
    - mask が与えられた場合: マスクの重心と横幅から算出
    - mask が None の場合: 全体輝度（低エコー領域＝暗い領域）から自動推定
    戻り値:
      x_norm: -1.0 (左端) ～ 1.0 (右端)
      y_norm:  0.0 (上端) ～ 1.0 (下端)
      half_width_norm: 正規化半幅 (0.1 ～ 0.8)
    """
    h, w = image.shape[:2]

    # 1. マスクがある場合はマスクから直接計算
    if mask is not None and np.any(mask > 0):
        ys, xs = np.where(mask > 0)
        y_norm = float(np.mean(ys)) / max(h - 1, 1)
        x_norm = (float(np.mean(xs)) / max(w - 1, 1)) * 2.0 - 1.0
        width_px = float(np.max(xs) - np.min(xs) + 1)
        half_width_norm = np.clip((width_px / w), 0.15, 0.75)
        return x_norm, y_norm, float(half_width_norm)

    # 2. マスクがない場合は画像輝度（低エコー領域）から推定
    img_f = image.astype(np.float32)
    if img_f.ndim == 3:
        img_f = img_f.mean(axis=-1)

    # ノイズ除去のために大きめのガウシアン平滑化を適用
    smooth_img = gaussian_filter(img_f, sigma=max(min(h, w) * 0.04, 3.0))

    # 皮膚直下や最深部の黒抜けを除外した探索領域を設定
    y_start = int(h * top_margin)
    y_end = int(h * (1.0 - bottom_margin))
    roi = smooth_img[y_start:y_end, :]

    # ROI内で最も暗い（低エコー）上位10%の領域の重心を腫瘍中心とする
    thresh = np.percentile(roi, 10)
    dark_ys, dark_xs = np.where(roi <= thresh)

    if len(dark_ys) > 0:
        cy = float(np.mean(dark_ys)) + y_start
        cx = float(np.mean(dark_xs))
        std_x = float(np.std(dark_xs)) * 2.0
        y_norm = cy / max(h - 1, 1)
        x_norm = (cx / max(w - 1, 1)) * 2.0 - 1.0
        half_width_norm = np.clip(std_x / w, 0.20, 0.65)
    else:
        # 検出できない場合は中央付近をデフォルトとする
        x_norm, y_norm, half_width_norm = 0.0, 0.45, 0.35

    return x_norm, y_norm, float(half_width_norm)


def compute_class_aware_probe_df(
    across: np.ndarray,
    depth: np.ndarray,
    label_class: str = "normal",
    image: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    d_probe: float = 65.0,
    sigma_x_px: float = 18.0,
    grid_size: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """
    クラス（normal / benign / malignant）に応じたプローブ圧迫の目標変位場を計算する。
    - normal: 画像全体を均一に持ち上げる
    - benign / malignant: マスクまたは画像輝度から腫瘍位置を特定し、その位置を持ち上げる
    """
    cls = label_class.strip().lower()
    h, w = grid_size
    sigma_t = np.zeros((h, w), dtype=np.float32)

    if cls == "normal":
        # Normal: 全体を一様に上に持ち上げる（全列に対して深さ比例の均一圧縮を適用）
        # 深さ方向は中間層で最大になり、最深部に向けて減衰するプロファイル
        j_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        # 全体が一様に上（マイナス方向）へ変位
        sigma_t = -d_probe * np.sin(np.pi * j_norm) * np.ones((1, w), dtype=np.float32)

    elif cls in ("benign", "malignant"):
        # Benign / Malignant: マスクまたは輝度から腫瘍位置 (x_c, y_c, half_w) を決定
        if image is not None or mask is not None:
            ref_img = image if image is not None else np.zeros((h, w), dtype=np.float32)
            x_c, y_c, half_w = estimate_tumor_location(ref_img, mask=mask)
        else:
            # 画像もマスクも未指定時のフォールバック（中央付近）
            x_c, y_c, half_w = 0.0, 0.45, 0.35

        # 悪性(malignant)は良性(benign)より組織が硬く局所歪みが強いため係数を調整
        stiffness_scale = 1.15 if cls == "malignant" else 0.90
        effective_d = d_probe * stiffness_scale

        # 腫瘍位置に仮想的な支持体（マスク）を配置して論文 Algorithm 1 を実行
        x_grid = np.linspace(-1.0, 1.0, w)[None, :]
        tumor_row = int(np.clip(y_c * (h - 1), 1, h - 2))
        tumor_cols = np.abs(x_grid[0] - x_c) <= half_w

        for i in np.where(tumor_cols)[0]:
            j_above = np.arange(tumor_row, dtype=np.float32)
            sigma_t[:tumor_row, i] = -(effective_d / tumor_row) * j_above
            sigma_t[tumor_row:, i] = -effective_d

        # 横方向ガウシアン平滑化（Section 2.1）
        sigma_t = gaussian_filter(sigma_t, sigma=(0.0, sigma_x_px))
    else:
        raise ValueError(f"Unknown label_class: {label_class}. Use 'normal', 'benign', or 'malignant'.")

    # 高さ h で正規化し、渡された (across, depth) グリッドへ補間
    norm_df = sigma_t / float(h)
    sample_y = np.clip(depth * (h - 1), 0, h - 1)
    sample_x = np.clip((across + 1.0) * 0.5 * (w - 1), 0, w - 1)
    return map_coordinates(norm_df, [sample_y, sample_x], order=1, mode="nearest")

def detect_class_from_path(image_path: str | Path) -> str:
    """ファイル名または親フォルダ名から normal / benign / malignant を自動判定する"""
    path_str = str(image_path).lower()
    if "malignant" in path_str:
        return "malignant"
    if "benign" in path_str:
        return "benign"
    if "normal" in path_str:
        return "normal"
    raise ValueError(f"パスからクラスを判定できませんでした: {image_path}")


def load_image_and_same_name_mask(
    image_path: str | Path,
    mask_dir: str | Path | None = None,
) -> tuple[str, np.ndarray, np.ndarray | None]:
    """
    画像パスからクラス判定・画像読み込み・同名マスク読み込みを一括で行う。
    - image_path: 元画像のパス (例: 'data/images/benign (1).png')
    - mask_dir: マスクが入っているフォルダ (例: 'data/masks')
                None の場合は親ディレクトリの兄弟フォルダ 'masks' や 'mask' を自動探索
    """
    img_path = Path(image_path)
    label_class = detect_class_from_path(img_path)

    image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"画像が読み込めません: {img_path}")

    # マスクフォルダの決定
    candidate_dirs: list[Path] = []
    if mask_dir is not None:
        candidate_dirs.append(Path(mask_dir))
    else:
        # 例: .../images/benign (1).png -> .../masks/benign (1).png などを自動探索
        parent = img_path.parent
        grandparent = parent.parent
        for name in ("masks", "mask", "Masks", "Mask", "labels", "gt"):
            candidate_dirs.append(parent / name)
            candidate_dirs.append(grandparent / name)
            # クラス別サブフォルダがある場合 (例: .../masks/benign/benign (1).png)
            candidate_dirs.append(grandparent / name / parent.name)

    mask = None
    exts = [img_path.suffix, ".png", ".jpg", ".jpeg", ".bmp", ".tif"]
    for d in candidate_dirs:
        if not d.exists():
            continue
        for ext in dict.fromkeys(exts):  # 重複排除しつつ元の拡張子を優先
            m_path = d / f"{img_path.stem}{ext}"
            if m_path.exists():
                loaded_mask = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
                if loaded_mask is not None:
                    # 画像とマスクの解像度が微妙に異なる場合は画像サイズに合わせる
                    if loaded_mask.shape != image.shape:
                        loaded_mask = cv2.resize(
                            loaded_mask,
                            (image.shape[1], image.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    mask = loaded_mask
                    break
        if mask is not None:
            break

    return label_class, image, mask