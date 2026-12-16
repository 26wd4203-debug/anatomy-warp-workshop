# Technical reference: two-term warp tool

A laptop tool for the group's warp: a tumour term and a probe term instead of random bumps. It makes the warps and measures them, before any classification run.

`README.md` explains the code in simple words. This file has the details.

## Files

| File | What |
|---|---|
| `tumour_term.py` | Pair A: the ring around the tumour. Run it for a quick preview. |
| `probe_term.py` | Pair B: the side droop. Run it for a quick preview. |
| `levels.py` | low, medium and high for both terms |
| `try_it.py` | makes the warps, the pictures and the table |
| `check_setup.py` | run first; compares three baseline warps with stored values |
| `terms.py` | how the two terms enter the method (class `GroupWarp`) |
| `engine.py` | solver, warp and metrics |
| `screen.py` | compares any terms on every metric, with paired differences |
| `generate_set.py` | writes the warped training images for the classification runs |
| [TERMS.md](TERMS.md) | the ultrasound reasons, and other ideas for terms |

**Data:** the 424 BUSI529 training-pool images at 224 x 224 with lesion masks. No test image is included. `data/screen_set.csv` fixes the 30 test images for the tool: 12 benign, 12 malignant, 6 normal.

## How the two terms work

The method finds the grid with the lowest energy. Its energy has a smoothness part and an area part:

    I = smoothness + 8 x (sum of weight x area^2)

- **Tumour term: it changes the weight.** `weight = exp(-strength x ring)`. Tissue becomes smaller where the weight is below 1. Inside the tumour and far away the weight stays 1.
- **Probe term: it adds a new energy.** `1/2 x 2 x (y - wanted y)^2` pulls every grid point towards the place drawn in `probe_term.py`. A weight alone cannot do this: in a first test it moved tissue mostly sideways.
- **Edges:** the top and bottom edges stay still. With the probe term, the left and right edges slide up and down. No empty areas appear.
- **Tumour protection:** after the solve, the motion is reduced around the tumour, as in the current tool. Switch it off with `protect=0`.
- **Normal images** borrow a tumour mask from another image, chosen from the image name, so it never changes. The ring and the protection both use it. Otherwise the warp itself would give away the class.
- **The tumour position comes from the lesion mask.** The training images have one. A dataset without masks would need a tumour detector.

## Commands

```
python try_it.py tumour                              # low, medium, high on 6 images
python try_it.py both --images 30                    # all 9 combinations
python try_it.py tumour --sweep WIDTH=5,11,20        # one number at three values, at medium strength
python try_it.py tumour --sweep SHAPE=1,2            # the starter against the pair's own my_shape()
python try_it.py both --stems benign10,malignant66   # chosen images, up to 8 drawn
python screen.py --terms "baseline,group:tumour=high;probe=high" --warps 1 --out results/compare
python generate_set.py --term group --rows data/rows_friday.csv --out sets/group
```

- **`results/log.csv`** gets one line per warp from every `try_it.py` run, with the settings and the numbers.
- **Strengths** can be `low`, `medium`, `high` or a number. A term that is not named is off.
- **`group` alone** goes through the 9 combinations, one per warp, so use at most 9 warps per image. Each image starts at its own place in the list.
- **`rows_friday.csv`** lists the 482 pictures of the existing weight-field arm. Most images have one picture there, so each gets one of the 9 combinations.
- **Time:** about 5 to 10 s per warp per worker. 300 warps took about 4.5 minutes on a 12-thread desktop.

## Starter levels, measured

30 images, one warp each, 15 Dec 2026. Median motion in pixels; the current random warp gives 4.89.

| | probe low | probe medium | probe high |
|---|---|---|---|
| **tumour low** | 1.57 | 2.64 | 3.81 |
| **tumour medium** | 2.37 | 3.19 | 4.15 |
| **tumour high** | 3.19 | 4.00 | 4.78 |

- No folded cells in any of these 270 warps.
- **Motion differs by class:** malignant images move less than benign ones (4.10 against 5.66 px at high + high). Their tumours are bigger, so more of the picture is protected. The random warp has the same gap (3.71 against 6.57 px).
- **Lines lean more than with the random warp** at high + high: 3.71 degrees against 2.12.

## Checks (15 Dec 2026)

- **The baseline is the current tool:** 6 of 6 stored training pictures reproduced pixel for pixel, 2 per class.
- **Both terms off:** 0.000 px motion on one benign and one normal image.
- **Repeatable:** 11 of 11 pictures identical when made twice.
- **Too strong is visible:** strengths of 6 and 0.4, or a very sharp probe shape, gave folded cells and a "solver struggled" count.

None of these numbers has been shown to predict classification accuracy.
