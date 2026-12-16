"""PAIR A: the tumour term. Warp more around the tumour, not inside it.

Why: a tumour is stiffer than the tissue around it. When the breast is pressed,
the soft tissue next to the tumour gives way and the tumour itself hardly changes.

How it works: the solver makes tissue smaller where the weight is below 1 and
larger where it is above 1. This file draws a ring of changed weight around the
tumour. Inside the tumour and far away the weight stays 1.

Settings to test, one at a time:

    python tumour_term.py            draws the ring on 6 images (seconds, no warp)
    python try_it.py tumour          makes the warps and measures them (minutes)
    python try_it.py tumour --sweep WIDTH=5,11,20      tries three values in one go

New shape: write it in my_shape() and compare it with the starter:

    python try_it.py tumour --sweep SHAPE=1,2

The edge of the tumour (the margin) is one of the main signs of cancer. Do not damage it.
"""

import numpy as np

WIDTH = 11.0       # how wide the ring is, in pixels (the picture is 224 x 224)
GAP = 18.0         # distance from the tumour edge to the strongest point, in pixels
SQUEEZE = 1        # 1 = squeeze the tissue around the tumour, -1 = stretch it
SHAPE = 1          # 1 = the starter ring, 2 = your own my_shape()


def my_shape(distance):
    """Your own shape. distance: pixels from the tumour edge, a 224 x 224 array.
    Return an array of the same size: 0 = no effect, 1 = strongest.

    Base the shape on the anatomy or a paper. The inside of the tumour is kept still."""
    raise NotImplementedError("SHAPE = 2 needs your own code in my_shape() in tumour_term.py")


def ring(distance):
    """distance: pixels from the tumour edge, 0 inside the tumour.
    Returns the effect at every pixel: 0 = none, 1 = strongest."""
    if SHAPE == 2:
        effect = my_shape(distance)
    else:
        effect = np.exp(-0.5 * ((distance - GAP) / WIDTH) ** 2)
    return SQUEEZE * effect * (distance > 0)


if __name__ == "__main__":
    from preview import preview_tumour
    preview_tumour()
