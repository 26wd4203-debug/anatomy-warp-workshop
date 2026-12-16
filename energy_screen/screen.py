"""Screen energy terms against the production warp, on a laptop.

    python screen.py --terms "baseline,group:tumour=high" --warps 1 --out results/try1
    python screen.py --terms baseline,group --images 6 --warps 4      # quick look

Every term runs on the same images with the same seeds, so each warp has a
baseline twin. Outputs in --out:
  per_warp.csv     one row per (term, image, warp): every metric
  per_image.csv    within-image variety per term
  summary.md       medians per term, and paired differences against baseline
  panels/          original + 3 warps per image (first 3 images per term)
  compare.png      warp 0 of 4 images, one column per term

Time: about 4 s per warp on one core, 3 to 8 s per warp per worker when all cores
are busy (5,000 sweeps). 30 images x 10 warps = 300 warps per term, roughly 5 to
15 minutes per term on a 4-core laptop.
Use --sweeps 1500 for rough drafts only: fewer sweeps means weaker warps.
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                       # noqa: E402

from engine import run_image             # noqa: E402

# metric, how to read it
METRICS = [
    ("mean_disp_px", "strength: mean displacement (px)"),
    ("folded_cells", "folded grid cells after blend (0 is required)"),
    ("valve_fired", "share of warps where the tangle valve cut lambda_v"),
    ("strain_out", "mean |J-1| outside the lesion"),
    ("lateral_share", "sideways share of displacement (0 = all along depth)"),
    ("near_field_disp_px", "displacement in the top 10% (skin, probe)"),
    ("deep_disp_px", "displacement in the bottom 10% (held back by the fixed image edge)"),
    ("near_share", "top 10% displacement / whole-image displacement (lower = quieter skin)"),
    ("deep_share", "displacement at 65 to 85% depth / whole-image displacement (higher = deep tissue moves more)"),
    ("dark_disp_px", "displacement in the darkest third at each depth, outside the lesion"),
    ("bright_disp_px", "displacement in the brightest third at each depth, outside the lesion"),
    ("dark_bright_ratio", "dark / bright displacement at the same depth (above 1 = dark tissue moves more)"),
    ("column_tilt_all_deg", "median scan-line tilt, whole image (deg)"),
    ("posterior_tilt_deg", "median scan-line tilt below the lesion (deg)"),
    ("lesion_dice", "warped vs original lesion mask"),
    ("lesion_shift_px", "lesion centroid shift (px)"),
    ("lesion_area_ratio", "lesion area, warped / original"),
    ("aspect_change", "|log| change in lesion height/width"),
    ("tall_flip", "share of warps that flip taller-than-wide"),
    ("margin_ratio", "lesion edge contrast, warped / original"),
    ("strain_in", "mean |J-1| inside the lesion"),
    ("lesion_strain_ratio", "strain inside the lesion / outside (lower = stiffer lesion)"),
    ("speckle_axial_ratio", "speckle grain size along depth, warped / original"),
    ("speckle_lateral_ratio", "speckle grain size across, warped / original"),
    ("image_change", "mean |grey change| (0-255)"),
    ("seconds", "seconds per warp"),
]


def load_set(data_dir, n_images):
    with open(os.path.join(data_dir, "screen_set.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    if n_images and n_images < len(rows):
        # keep the class mix: take from each class in turn
        by = {}
        for r in rows:
            by.setdefault(r["class"], []).append(r)
        picked, i = [], 0
        while len(picked) < n_images:
            for c in ("benign", "malignant", "normal"):
                if i < len(by.get(c, [])) and len(picked) < n_images:
                    picked.append(by[c][i])
            i += 1
        rows = picked
    return [(r["stem"], r["class"]) for r in rows]


def med(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    return float(np.median(v)) if len(v) else float("nan")


def fmt(x):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:.3g}" if abs(x) < 1000 else f"{x:.0f}"


def write_summary(out, rows, images, labels):
    base = labels[0]
    by = {}
    for r in rows:
        by.setdefault(r["term"], []).append(r)
    twin = {(r["stem"], r["variant"]): r for r in by.get(base, [])}
    lines = [f"# Screening summary", "",
             f"{len({r['stem'] for r in rows})} images, "
             f"{max(r['variant'] for r in rows) + 1} warps each. Reference term: `{base}`.", ""]

    lines += ["## Medians per term", "",
              "| metric | " + " | ".join(f"`{t}`" for t in labels) + " | meaning |",
              "|---|" + "---|" * len(labels) + "---|"]
    for key, meaning in METRICS:
        vals = [med([float(r[key]) for r in by[t]]) for t in labels]
        lines.append(f"| {key} | " + " | ".join(fmt(v) for v in vals) + f" | {meaning} |")
    div = {t: med([i["diversity_px"] for i in images if i["term"] == t]) for t in labels}
    lines.append("| diversity_px | " + " | ".join(fmt(div[t]) for t in labels)
                 + " | within-image variety: RMS difference between warps (px) |")

    lines += ["", "## Strength check", ""]
    b = med([r["mean_disp_px"] for r in by[base]])
    for t in labels[1:]:
        ratio = med([r["mean_disp_px"] for r in by[t]]) / b
        flag = "OK" if 0.9 <= ratio <= 1.1 else "NOT MATCHED: tune the term before comparing"
        lines.append(f"- `{t}`: strength_ratio {ratio:.3f} ({flag})")

    if len(labels) > 1:
        lines += ["", "## Paired differences against the reference", "",
                  "Median of (term - reference) over the same image and seed.", "",
                  "| metric | " + " | ".join(f"`{t}`" for t in labels[1:]) + " |",
                  "|---|" + "---|" * (len(labels) - 1)]
        for key, _ in METRICS:
            cells = []
            for t in labels[1:]:
                d = [float(r[key]) - float(twin[(r["stem"], r["variant"])][key])
                     for r in by[t] if (r["stem"], r["variant"]) in twin]
                cells.append(fmt(med(d)))
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines += ["", "Screening metrics are proxies. None has been shown to predict macro-F1; "
              "use them to choose which terms go to the classification runs."]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def figures(out, results, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.join(out, "panels"), exist_ok=True)
    seen = {}
    for res in results:
        t = res["term"]
        if seen.get(t, 0) >= 3:
            continue
        seen[t] = seen.get(t, 0) + 1
        k = len(res["keep"])
        fig, ax = plt.subplots(1, k + 2, figsize=(3 * (k + 2), 3.2))
        ax[0].imshow(res["rgb"])
        if res["mask"].any():
            ax[0].contour(res["mask"].astype(float), [0.5], colors="#ffd400", linewidths=1)
        ax[0].set_title(f"{res['stem']} original", fontsize=8)
        for i, kp in enumerate(res["keep"]):
            ax[i + 1].imshow(kp["warped"])
            if kp["wmask"].any():
                ax[i + 1].contour(kp["wmask"].astype(float), [0.5], colors="#ffd400", linewidths=1)
            ax[i + 1].set_title(f"warp {i}", fontsize=8)
        g = res["keep"][0]
        H, W = res["rgb"].shape[:2]
        gx, gy = g["x"] / res["L"] * (W - 1), g["y"] / res["L"] * (H - 1)
        for i in range(0, res["n"], 3):
            ax[-1].plot(gx[i, :], gy[i, :], color="#1b5e8c", lw=0.5)
            ax[-1].plot(gx[:, i], gy[:, i], color="#1b5e8c", lw=0.5)
        ax[-1].set_xlim(0, W - 1); ax[-1].set_ylim(H - 1, 0); ax[-1].set_aspect("equal")
        ax[-1].set_title("grid, warp 0", fontsize=8)
        for a in ax:
            a.axis("off")
        fig.suptitle(t, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "panels", f"{t}_{res['stem']}.png"), dpi=110)
        plt.close(fig)

    by_class = {}
    for res in results:
        if res["term"] == labels[0]:
            by_class.setdefault(res["image"]["class"], []).append(res["stem"])
    stems = [v[i] for i in range(4) for v in by_class.values() if i < len(v)][:4]
    look = {(r["term"], r["stem"]): r for r in results}
    fig, ax = plt.subplots(len(stems), len(labels) + 1, figsize=(2.6 * (len(labels) + 1), 2.7 * len(stems)),
                           squeeze=False)
    for i, s in enumerate(stems):
        ref = look[(labels[0], s)]
        ax[i, 0].imshow(ref["rgb"]); ax[i, 0].set_title(f"{s}", fontsize=8)
        if ref["mask"].any():
            ax[i, 0].contour(ref["mask"].astype(float), [0.5], colors="#ffd400", linewidths=0.8)
        for j, t in enumerate(labels):
            r = look.get((t, s))
            if r and r["keep"]:
                ax[i, j + 1].imshow(r["keep"][0]["warped"])
                if r["keep"][0]["wmask"].any():
                    ax[i, j + 1].contour(r["keep"][0]["wmask"].astype(float), [0.5],
                                         colors="#ffd400", linewidths=0.8)
            ax[i, j + 1].set_title(t, fontsize=7)
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "compare.png"), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--terms", default="baseline",
                    help="comma list; first is the reference. Parameters: name:key=value;key=value")
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", time.strftime("%Y%m%d-%H%M%S")))
    ap.add_argument("--images", type=int, default=0, help="first N of the 30-image set (0 = all)")
    ap.add_argument("--warps", type=int, default=10, help="warps per image")
    ap.add_argument("--sweeps", type=int, default=5000, help="solver sweeps (production 5000)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed-base", type=int, default=0)
    a = ap.parse_args()

    # term parameters use ';' between pairs on the command line, since ',' separates terms
    specs = [s.replace(";", ",") for s in a.terms.split(",")]
    if specs[0].split(":")[0] != "baseline":
        print("note: the first term is the reference for paired differences; usually 'baseline'")
    images = load_set(a.data, a.images)
    os.makedirs(a.out, exist_ok=True)
    tasks = [{"term": t, "stem": s, "cls": c, "data_dir": a.data, "n_warps": a.warps,
              "seed_base": a.seed_base, "n_iter": a.sweeps, "keep": 3}
             for t in specs for s, c in images]
    print(f"{len(specs)} term(s) x {len(images)} images x {a.warps} warps = "
          f"{len(tasks) * a.warps} warps on {a.workers} worker(s)")
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, res in enumerate(ex.map(run_image, tasks), 1):
            results.append(res)
            el = time.time() - t0
            print(f"  {i}/{len(tasks)}  {res['term']} {res['stem']}  "
                  f"{el:.0f}s elapsed, ~{el / i * (len(tasks) - i):.0f}s left", flush=True)

    rows = [r for res in results for r in res["rows"]]
    images_out = [res["image"] for res in results]
    for name, data in (("per_warp.csv", rows), ("per_image.csv", images_out)):
        with open(os.path.join(a.out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    labels = []
    for res in results:
        if res["term"] not in labels:
            labels.append(res["term"])
    write_summary(a.out, rows, images_out, labels)
    figures(a.out, results, labels)
    print(f"done in {time.time() - t0:.0f}s -> {a.out}")
    print(open(os.path.join(a.out, "summary.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
