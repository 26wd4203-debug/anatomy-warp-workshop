# How the code works

The tasks are in `START_HERE.md`. This file explains the code.

## Folders and files

| Item                             | What it is                                                      |
| -------------------------------- | --------------------------------------------------------------- |
| `START_HERE.md`                  | Tasks, setup and commands                                       |
| `READING.md`                     | Papers, with links and short summaries                          |
| `papers`                         | A visual guide to the grid method |
| `energy_screen`                  | The tool. All work happens here                                 |
| `solver`, `fastsolve`, `augment` | The grid method itself. No changes needed                       |

## The idea

A grid is placed on the image. The program moves the grid points, and the image follows the grid.

The best grid is the one with the lowest **energy**:

    energy = smoothness + 8 x weighted area + probe term

| Part          | What it does                                                                                         |
| ------------- | ---------------------------------------------------------------------------------------------------- |
| Smoothness    | Keeps the grid lines smooth                                                                          |
| Weighted area | Makes tissue smaller or larger, depending on a **weight** at every pixel. Pair A changes this weight |
| Probe term    | Pulls the tissue up or down. Pair B draws where it should go                                         |

## One warp, step by step

1. **Load** an image and its tumour mask (`engine.py`).
2. **Draw the weight** around the tumour (`tumour_term.py`).
3. **Draw the wanted motion** from probe pressure (`probe_term.py`).
4. **Solve:** move the grid points in small steps, 5,000 times, to lower the energy (`solver`, `fastsolve`).
5. **Protect the tumour:** reduce the motion there, so its shape stays almost the same.
6. **Make the new image** by reading the old image through the new grid.
7. **Measure** the result and save the images and the table.

A normal image has no tumour, so the tool borrows a tumour position from another image. Otherwise the warp would show which images are normal.

## The files for each pair

### Pair A: `tumour_term.py`

`ring(distance)` gives the strength of the effect at every pixel. `distance` is the number of pixels from the tumour edge.

```python
effect = np.exp(-0.5 * ((distance - GAP) / WIDTH) ** 2)
```

This is a bell curve. The effect is strongest (1) at `GAP` pixels from the edge and fades to 0 on both sides. `WIDTH` sets how fast it fades. Inside the tumour the effect is always 0.

| Effect  | Weight  | Tissue          |
| ------- | ------- | --------------- |
| Above 0 | Below 1 | Becomes smaller |
| 0       | 1       | No change       |
| Below 0 | Above 1 | Becomes larger  |

### Pair B: `probe_term.py`

`drop(across, depth)` gives the wanted motion at every point. Above 0 is down, below 0 is up.

- `across` goes from -1 (left edge) through 0 (middle) to 1 (right edge).
- `depth` goes from 0 (skin) to 1 (bottom).

```python
sides = across ** 2 - CENTRE_UP
return sides * smooth_step(depth / SKIN) * smooth_step((1.0 - depth) / FADE)
```

- `across ** 2` is 0 in the middle and 1 at the sides, so the sides move down.
- `CENTRE_UP` is subtracted, so the middle moves up.
- The first `smooth_step` starts the motion slowly below the skin.
- The second `smooth_step` stops it slowly before the bottom.

The top and bottom edges of the image cannot move.

### Both pairs

- **`my_shape()`** is an empty function for a new formula. It is used when `SHAPE = 2`.
- **`levels.py`** has the numbers for low, medium and high.

## The other files in `energy_screen`

| File                       | What it does                                                                                   |
| -------------------------- | ---------------------------------------------------------------------------------------------- |
| `check_setup.py`           | Checks the installation with three images                                                      |
| `try_it.py`                | Makes the warps, the images and the table. This is the main command                            |
| `preview.py`               | Draws a quick preview without a warp, when `tumour_term.py` or `probe_term.py` is run directly |
| `terms.py`                 | Connects the two terms to the solver                                                           |
| `engine.py`                | Runs one warp from start to end and measures it                                                |
| `screen.py`                | Compares several warps with more measures                                                      |
| `generate_set.py`          | Makes a full set of training images. Not needed for the tasks                                  |
| `REFERENCE.md`, `TERMS.md` | More technical details (optional)                                                              |

The folder `data` has 424 training images (224 x 224 pixels) and the tumour masks. They come from the public BUSI dataset: Al-Dhabyani et al. 2020, [Dataset of breast ultrasound images](https://doi.org/10.1016/j.dib.2019.104863).
