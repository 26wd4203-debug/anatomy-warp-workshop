# 6 images, one warp each

| warp | motion (px) | tumour overlap | height/width change (%) | edge sharpness | line tilt (deg) | motion: benign / malignant / normal | smallest to largest motion | folded cells | solver struggled |
|---|---|---|---|---|---|---|---|---|---|
| random (now) | 7.98 | 0.88 | 3.84 | 0.96 | 3.16 | 10.50 / 4.16 / 8.45 | 3.34 to 11.44 | 0 | 0/6 |
| probe low | 2.63 | 0.99 | 2.93 | 0.99 | 0.78 | 3.04 / 1.94 / 2.63 | 1.62 to 3.18 | 0 | 0/6 |
| probe medium | 5.25 | 0.97 | 3.32 | 0.96 | 1.50 | 6.06 / 3.88 / 5.25 | 3.24 to 6.35 | 0 | 0/6 |
| probe high | 7.86 | 0.95 | 6.35 | 0.98 | 2.11 | 9.08 / 5.79 / 7.88 | 4.84 to 9.53 | 0 | 0/6 |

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
