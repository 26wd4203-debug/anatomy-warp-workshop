"""Write a term's warped training images, for the classification runs.

    python generate_set.py --term group --rows rows.csv --out sets/group

rows.csv has columns stem, class, variant: one row per warped image wanted,
taken from the same rows as the existing weight-field arm, so every term is
compared on the same source images and seeds. Images come from data/ (the
training pool only). Output: <stem>_<variant>.png at 224 x 224, plus index.csv
with the seed and solver diagnostics for every file.

Variants of one image are made in order 0, 1, 2, ... in one process, so terms
that look at earlier warps (diversity) see the same history as in screening.
"""

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from PIL import Image                                         # noqa: E402

from engine import detect, load_image, make_warp              # noqa: E402
from fast_augment import FastLesionPreservingAugmentor        # noqa: E402
from terms import make_term                                   # noqa: E402


def one_image(task):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    term = make_term(task["term"])
    aug = FastLesionPreservingAugmentor()
    rgb, gray, mask = load_image(task["data"], task["stem"])
    det = detect(aug, gray, task["cls"])
    previous, out = [], []
    wanted = set(task["variants"])
    for v in range(max(wanted) + 1):
        gen, warped, *_rest, info = make_warp(term, aug, rgb, gray, mask, det, task["cls"],
                                              task["stem"], v, task["seed_base"], previous,
                                              task["sweeps"], task["data"])
        previous.append((gen.x.copy(), gen.y.copy()))
        if v in wanted:
            name = f"{task['stem']}_{v}.png"
            Image.fromarray(warped).save(os.path.join(task["out"], name))
            out.append({"filename": name, "stem": task["stem"], "class": task["cls"], "variant": v,
                        "term": term.label, **info})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--term", required=True, help="name or name:key=value;key=value")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--sweeps", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed-base", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    with open(a.rows, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    by = {}
    for r in rows:
        by.setdefault((r["stem"], r["class"]), []).append(int(r["variant"]))
    tasks = [{"term": a.term.replace(";", ","), "stem": s, "cls": c, "variants": v, "data": a.data,
              "out": a.out, "sweeps": a.sweeps, "seed_base": a.seed_base} for (s, c), v in by.items()]
    index = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, res in enumerate(ex.map(one_image, tasks), 1):
            index += res
            print(f"  {i}/{len(tasks)} images", flush=True)
    with open(os.path.join(a.out, "index.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(index[0].keys()))
        w.writeheader()
        w.writerows(index)
    folded = sum(1 for r in index if r["Sjmin"] <= 0)
    print(f"wrote {len(index)} images to {a.out}; folded after blend: {folded}")


if __name__ == "__main__":
    main()
