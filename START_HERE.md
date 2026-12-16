# Anatomy-based warps for breast ultrasound

**Question:** can two terms based on real scanning replace the random bumps, and how strong should the warp be?

## Tasks

| Pair | Task                                     | Idea                                                                       | File             |
| ---- | ---------------------------------------- | -------------------------------------------------------------------------- | ---------------- |
| A    | Design a warp around the tumour          | A tumour is stiff, so the soft tissue around it moves more                 | `tumour_term.py` |
| B    | Design a warp that copies probe pressure | The probe presses hardest in the middle, so the left and right sides droop | `probe_term.py`  |

A working starter version of each warp is included. The task is to improve it and to choose three strengths: low, medium and high.

**By Friday noon, please prepare:**

1. The final settings and the three strengths
2. A comparison with the starter version
3. One example that does not work well
4. Two slides

Each pair plans their own work. A short group check-in is held each day, please contact me if there are any issues or questions.

`README.md` explains the code. The papers are listed in `READING.md`.

## Setup

Python 3.11 or newer. Clone this repository, or choose **Code > Download ZIP** and unzip it. In the main folder:

```
pip install -r energy_screen/requirements.txt
cd energy_screen
python check_setup.py
```

The last line should start with `Setup OK`. Then run the starter version:

```
python try_it.py tumour
python try_it.py probe
```

Images, grids and a table are saved in `results`.

## Changing the warp

**Settings.** These are at the top of each pair's file.

| Pair | Setting     | Meaning                                                       | Starter |
| ---- | ----------- | ------------------------------------------------------------- | ------- |
| A    | `WIDTH`     | Width of the zone around the tumour (pixels)                  | 11      |
| A    | `GAP`       | Distance from the tumour edge to the strongest point (pixels) | 18      |
| A    | `SQUEEZE`   | 1 = squeeze, -1 = stretch                                     | 1       |
| B    | `CENTRE_UP` | 0 = sides move down, 1 = middle moves up                      | 0.33    |
| B    | `SKIN`      | Depth of the still zone under the probe (0 to 1)              | 0.35    |
| B    | `FADE`      | Height above the bottom where the motion fades out (0 to 1)   | 0.35    |

**New shape (optional).** Write a new formula in `my_shape()` in the same file. The file explains the inputs and the output.

**Strengths.** Low is the weakest warp that is clearly different from the original. High is the strongest warp that still looks real. The numbers are in `levels.py`. The same level should give a similar motion in both terms.

## Commands

| Purpose                       | Command                                                                |
| ----------------------------- | ---------------------------------------------------------------------- |
| Several values of one setting | `python try_it.py tumour --sweep WIDTH=5,11,20 --name width`           |
| Starter and new shape         | `python try_it.py tumour --sweep SHAPE=1,2 --name shape`               |
| Several strengths             | `python try_it.py tumour --strengths 0.5,1,2,3 --name strengths`       |
| Chosen images                 | `python try_it.py tumour --stems benign141,malignant105 --name chosen` |
| Both terms together           | `python try_it.py both --name both`                                    |

For Pair B, replace `tumour` with `probe`. Useful strengths for `probe` are between 0.04 and 0.16. The images are in `data/images`.

A run uses 6 images. Please add `--images 30` for the results on the slides.

## Results

| Column in `table.md` | Meaning                                     |
| -------------------- | ------------------------------------------- |
| motion               | Average tissue movement, in pixels          |
| tumour overlap       | 1 = the tumour keeps its place and outline  |
| line tilt            | How far the vertical lines lean, in degrees |
| folded cells         | Must be 0                                   |
| solver struggled     | Should be 0. If not, use a lower strength   |

Compare warps at a similar motion, because a weaker warp scores better on most measures. All runs are recorded in `results/log.csv`.
