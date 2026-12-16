# 6 images, one warp each

| warp | motion (px) | tumour overlap | height/width change (%) | edge sharpness | line tilt (deg) | motion: benign / malignant / normal | smallest to largest motion | folded cells | solver struggled |
|---|---|---|---|---|---|---|---|---|---|
| random (now) | 7.98 | 0.88 | 3.84 | 0.96 | 3.16 | 10.50 / 4.16 / 8.45 | 3.34 to 11.44 | 0 | 0/6 |
| probe low | 1.52 | 0.99 | 1.45 | 0.97 | 0.80 | 1.73 / 1.18 / 1.43 | 1.04 to 1.73 | 0 | 0/6 |
| probe medium | 3.03 | 0.98 | 2.59 | 0.95 | 1.60 | 3.45 / 2.36 / 2.86 | 2.08 to 3.46 | 0 | 0/6 |
| probe high | 4.53 | 0.96 | 3.40 | 0.98 | 2.42 | 5.17 / 3.54 / 4.29 | 3.11 to 5.18 | 0 | 0/6 |

Middle value (median) over the images, except the last three columns.

- **motion:** how far the tissue moves on average. Compare warps at the same motion.
- **tumour overlap:** 1 = the tumour keeps its place and outline. Tumour images only.
- **height/width change:** taller than wide is a sign of cancer, so keep this small.
- **edge sharpness:** warped / original at the tumour edge. About 1 is good.
- **line tilt:** how far the vertical scan lines lean. Real shadows run straight down.
- **benign / malignant / normal:** should be close. If one class moves much more, the warp
  itself gives away the class.
- **folded cells:** must be 0. A fold tears the tissue.
- **solver struggled:** warps where the solver had to weaken itself. Should be 0: go weaker or smoother.
