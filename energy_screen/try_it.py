"""Make the warps and measure them. This is the tool the members use every day.

    python try_it.py tumour                       tumour term at low, medium, high
    python try_it.py probe                        probe term at low, medium, high
    python try_it.py both                         all 9 combinations
    python try_it.py tumour --strengths 0.5,1,2   other strengths, to choose the levels
    python try_it.py tumour --sweep WIDTH=5,11,20 one number at three values, at medium strength

Options:
    --images 6            how many test images. 6 is quick; use 30 for a result you present.
    --stems benign10,...  your own choice of images instead (names are in data/pool.csv)
    --at 1.4              the strength for --sweep: low, medium (default), high or a number
    --name my_test        saves to results/my_test, so an older result is not overwritten

Every run also adds its lines to results/log.csv. Open it in Excel, fill in "keep" and
"why", then close it again: the tool cannot add lines while Excel has the file open.

Output in results/<name>/:
    pictures.png   original, current random warp, then every level (yellow = tumour)
    grids.png      the same, with the grid drawn on top
    table.md       the numbers
    per_warp.csv   every number for every warp
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                      # noqa: E402

from engine import run_image                            # noqa: E402
from screen import load_set                             # noqa: E402

NAMES = ("low", "medium", "high")
COLUMNS = [             # key, heading
    ("mean_disp_px", "motion (px)"),
    ("lesion_dice", "tumour overlap"),
    ("aspect_change", "height/width change (%)"),
    ("margin_ratio", "edge sharpness"),
    ("column_tilt_all_deg", "line tilt (deg)"),
]


def med(rows, key):
    v = np.array([float(r[key]) for r in rows])
    v = v[np.isfinite(v)]
    if key == "aspect_change":
        v = 100 * (np.exp(v) - 1)
    return float(np.median(v)) if len(v) else float("nan")


def specs(a):
    if a.which == "both":
        return [(f"tumour {t}\nprobe {p}", f"group:tumour={t},probe={p}") for t in NAMES for p in NAMES]
    if a.sweep:
        key, _, values = a.sweep.partition("=")
        key = key.strip()
        real = {"SHAPE": "TSHAPE" if a.which == "tumour" else "PSHAPE"}.get(key, key)
        return [(f"{key} {v.strip()}", f"group:{a.which}={a.at},{real}={v.strip()}") for v in values.split(",")]
    levels = a.strengths.split(",") if a.strengths else NAMES
    return [(f"{a.which} {v.strip()}", f"group:{a.which}={v.strip()}") for v in levels]


def check(spec):
    """Try the pair files on a small picture. Returns a message if something is wrong."""
    import probe_term
    import tumour_term
    from terms import make_term
    make_term(spec)
    a, d = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(0, 1, 7))
    for name, run in (("tumour_term.py", lambda: tumour_term.ring(40.0 * d)),
                      ("probe_term.py", lambda: probe_term.drop(a, d))):
        try:
            v = np.asarray(run(), float)
        except NotImplementedError as e:
            return str(e)
        if v.shape != d.shape or not np.isfinite(v).all():
            return f"{name}: the result must be an array of the same size as the input, without NaN"
        if np.abs(v).max() > 1.5:
            return f"{name}: the values should stay between -1 and 1, but reach {np.abs(v).max():.1f}"


def table(results, n):
    lines = [f"# {n} images, one warp each", "",
             "| warp | " + " | ".join(h for _, h in COLUMNS)
             + " | motion: benign / malignant / normal | smallest to largest motion | folded cells | solver struggled |",
             "|---|" + "---|" * (len(COLUMNS) + 4)]
    for label, part in results:
        rows = [r["rows"][0] for r in part]
        d = [r["mean_disp_px"] for r in rows]
        by = " / ".join(f"{med([r for r in rows if r['class'] == c], 'mean_disp_px'):.2f}"
                        for c in ("benign", "malignant", "normal"))
        lines.append(f"| {label.replace(chr(10), ', ')} | " + " | ".join(f"{med(rows, k):.2f}" for k, _ in COLUMNS)
                     + f" | {by} | {min(d):.2f} to {max(d):.2f} | {sum(r['folded_cells'] for r in rows)}"
                     f" | {sum(r['valve_fired'] or r['blend_reverted'] for r in rows)}/{n} |")
    return "\n".join(lines + [
        "", "Middle value (median) over the images, except the last three columns.", "",
        "- **motion:** how far the tissue moves on average. Compare warps at the same motion.",
        "- **tumour overlap:** 1 = the tumour keeps its place and outline. Tumour images only.",
        "- **height/width change:** taller than wide is a sign of cancer, so keep this small.",
        "- **edge sharpness:** warped / original at the tumour edge. About 1 is good.",
        "- **line tilt:** how far the vertical scan lines lean. Real shadows run straight down.",
        "- **benign / malignant / normal:** should be close. If one class moves much more, the warp",
        "  itself gives away the class.",
        "- **folded cells:** must be 0. A fold tears the tissue.",
        "- **solver struggled:** warps where the solver had to weaken itself. Should be 0: go weaker or smoother.", ""])


def add_to_log(name, results, n):
    """One line per warp in results/log.csv: the settings, the numbers, and two empty columns."""
    from terms import LEVELS, NUMBERS, GroupWarp, make_term
    path = os.path.join(HERE, "results", "log.csv")
    head = ["when", "folder", "warp", "images", "tumour", "probe", "TSHAPE", "PSHAPE", *NUMBERS,
            *(h for _, h in COLUMNS), "folded cells", "keep (y/n)", "why"]
    lines = []
    for label, spec, part in results:
        rows = [r["rows"][0] for r in part]
        p = make_term(spec).params
        group = spec != "baseline"
        sets = ([LEVELS[k].get(p.get(k, 0), p.get(k, 0)) for k in ("tumour", "probe")]
                + [p.get(k, v) for k, (_, v) in {**GroupWarp.SHAPES, **NUMBERS}.items()]
                if group else [""] * (4 + len(NUMBERS)))
        lines.append([time.strftime("%Y-%m-%d %H:%M"), name, label.replace("\n", ", "), n, *sets,
                      *(f"{med(rows, k):.2f}" for k, _ in COLUMNS), sum(r["folded_cells"] for r in rows), "", ""])
    try:
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerows(([head] if new else []) + lines)
    except PermissionError:
        print("\nlog.csv is open in another program, so this run was NOT added to it. Close it next time.")


def draw(path, results, with_grid, show_all=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first = results[0][1]
    pick = [next((i for i, r in enumerate(first) if r["image"]["class"] == c), None)
            for c in ("benign", "malignant", "normal")]
    pick = list(range(min(len(first), 8))) if show_all else [i for i in pick if i is not None]
    fig, ax = plt.subplots(len(pick), len(results) + 1, squeeze=False, layout="constrained",
                           figsize=(2.3 * (len(results) + 1), 2.5 * len(pick)))
    for j, i in enumerate(pick):
        for k, x in enumerate(ax[j]):
            r = results[max(k, 1) - 1][1][i]
            kp = r["keep"][0]
            x.imshow(kp["warped"] if k else r["rgb"])
            m = kp["wmask"] if k else r["mask"]
            if m.any():
                x.contour(m.astype(float), [0.5], colors="#ffd400", linewidths=0.8)
            if with_grid and k:
                # The stored grid looks up old points. Contours of the old row and column
                # show where straight lines of the old picture went.
                from engine import source_coords
                from types import SimpleNamespace
                H, W = r["rgb"].shape[:2]
                rows, cols = source_coords(SimpleNamespace(x=kp["x"], y=kp["y"], L=r["L"], n=r["n"]), H, W)
                for f, size in ((rows, H), (cols, W)):
                    x.contour(f, np.arange(12, size, 14), colors="#00d5ff", linewidths=0.6)
            x.set_title(results[k - 1][0] if k else r["stem"] + "\noriginal", fontsize=8)
            x.axis("off")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=("tumour", "probe", "both"))
    ap.add_argument("--strengths", help="numbers instead of low, medium, high; for tumour or probe")
    ap.add_argument("--sweep", metavar="NAME=a,b,c", help="one number at several values, e.g. WIDTH=5,11,20")
    ap.add_argument("--at", default="medium", help="strength used by --sweep")
    ap.add_argument("--stems", help="your own images, e.g. benign10,malignant66")
    ap.add_argument("--images", type=int, default=6, help="first N of the 30 test images")
    ap.add_argument("--name", help="folder name inside results/")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if (a.strengths or a.sweep) and a.which == "both":
        ap.error("--strengths and --sweep work with tumour or probe, one at a time")
    if a.strengths and a.sweep:
        ap.error("use --strengths or --sweep, not both")
    if a.sweep and "=" not in a.sweep:
        ap.error("write --sweep like this: --sweep WIDTH=5,11,20")
    todo = [("random (now)", "baseline")] + specs(a)
    for _, t in todo:                                   # mistakes stop here, not in a worker
        if problem := check(t):
            ap.error(problem)

    out = os.path.join(HERE, "results", a.name or f"try_{a.which}")
    os.makedirs(out, exist_ok=True)
    data = os.path.join(HERE, "data")
    images = load_set(data, a.images)
    if a.stems:
        with open(os.path.join(data, "pool.csv"), newline="") as fh:
            pool = {r["stem"]: r["class"] for r in csv.DictReader(fh)}
        wanted = [s.strip() for s in a.stems.split(",")]
        if missing := [s for s in wanted if s not in pool]:
            ap.error(f"not in data/pool.csv: {', '.join(missing)}")
        images = [(s, pool[s]) for s in wanted]
    tasks = [{"term": t, "stem": s, "cls": c, "data_dir": data, "n_warps": 1, "seed_base": 0,
              "n_iter": 5000, "keep": 1} for _, t in todo for s, c in images]
    print(f"{len(tasks)} warps on {a.workers} worker(s), about 5 to 10 seconds each per worker")
    t0, done = time.time(), []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(run_image, tasks), 1):
            done.append(r)
            if i % 5 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}  {time.time() - t0:.0f} s", flush=True)
    n = len(images)
    results = [(label, done[k * n:(k + 1) * n]) for k, (label, _) in enumerate(todo)]

    rows = [r["rows"][0] for r in done]
    with open(os.path.join(out, "per_warp.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    text = table(results, n)
    with open(os.path.join(out, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    draw(os.path.join(out, "pictures.png"), results, False, bool(a.stems))
    draw(os.path.join(out, "grids.png"), results, True, bool(a.stems))
    add_to_log(os.path.basename(out), [(la, t, part) for (la, part), (_, t) in zip(results, todo)], n)
    print("\n" + text + "\nsaved in " + out)


if __name__ == "__main__":
    main()
