"""Run this first. It makes three baseline warps and compares them with stored values.

    python check_setup.py        (under a minute)
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EXPECTED = {       # (image, class): (mean displacement in px, smallest cell measure)
    ("benign347", "benign"): (10.5149, 0.359046),
    ("malignant66", "malignant"): (4.9721, 0.566928),
    ("normal41", "normal"): (5.4616, 0.365468),
}


def main():
    from engine import run_image
    ok = True
    for (stem, cls), (disp, sjmin) in EXPECTED.items():
        res = run_image({"term": "baseline", "stem": stem, "cls": cls, "n_warps": 1, "seed_base": 0,
                         "n_iter": 5000, "data_dir": os.path.join(HERE, "data")})
        r = res["rows"][0]
        good = abs(r["mean_disp_px"] - disp) < 0.01 and abs(r["Sjmin"] - sjmin) < 0.001
        ok &= good
        print(f"{stem:14s} displacement {r['mean_disp_px']:.4f} px (expected {disp:.4f})  "
              f"{r['seconds']:.1f} s  {'OK' if good else 'DIFFERENT'}")
    print("\nSetup OK. You are ready to start." if ok else
          "\nThe numbers differ. Send this output to Purin before you continue.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
