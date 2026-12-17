# 8 images, one warp each

| warp | motion (px) | tumour overlap | height/width change (%) | edge sharpness | line tilt (deg) | motion: benign / malignant / normal | smallest to largest motion | folded cells | solver struggled |
|---|---|---|---|---|---|---|---|---|---|
| random (now) | 5.68 | 0.95 | 3.08 | 0.96 | 1.99 | 7.06 / 2.85 / 6.75 | 2.23 to 7.40 | 0 | 0/8 |
| probe low | 1.81 | 0.99 | 0.65 | 0.98 | 0.74 | 1.90 / 0.86 / 2.97 | 0.86 to 3.01 | 0 | 0/8 |
| probe medium | 3.61 | 0.98 | 2.09 | 0.98 | 1.46 | 3.79 / 1.72 / 5.93 | 1.70 to 6.03 | 0 | 0/8 |
| probe high | 5.39 | 0.97 | 4.30 | 0.96 | 2.04 | 5.65 / 2.56 / 8.88 | 2.52 to 9.03 | 0 | 0/8 |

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
