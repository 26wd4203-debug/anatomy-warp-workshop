"""PAIR B: the probe term. The left and right sides droop down.

Why: the probe presses hardest under its middle. The tissue there is pushed
together, so next to it the left and right sides sit lower in the picture.

How it works: this file says where each point of the picture WANTS to go. A new
energy term, 1/2 * (distance from that place)^2, pulls the grid there. The smoothness
and area terms of the original method still act, so the result stays smooth.
The left and right edges of the picture may slide up and down.

Settings to test, one at a time:

    python probe_term.py             draws the wanted motion on 6 images (seconds, no warp)
    python try_it.py probe           makes the warps and measures them (minutes)
    python try_it.py probe --sweep SKIN=0.2,0.35,0.5   tries three values in one go

New shape: write it in my_shape() and compare it with the starter:

    python try_it.py probe --sweep SHAPE=1,2

The top and bottom edges of the picture cannot move. That is a limit of the method.
"""

import numpy as np

SKIN = 0.35        # the motion grows from 0 at the top to full at this depth (0 to 1)
FADE = 0.35        # the motion dies out over this last part of the depth (0 to 1)
CENTRE_UP = 0.33   # 0 = only the sides move; 0.33 = up in the middle, down at the sides
SHAPE = 1          # 1 = the starter, 2 = your own my_shape()


def smooth_step(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def my_shape(across, depth):
    """Your own shape. across and depth are arrays of the same size, see drop() below.
    Return the wanted motion: above 0 = down, below 0 = up, 0 = stays.

    Base the shape on the anatomy or a paper. It must be 0 at the top (depth 0) and at
    the bottom (depth 1)."""
    raise NotImplementedError("SHAPE = 2 needs your own code in my_shape() in probe_term.py")


def drop(across, depth):
    """across: -1 = left edge, 0 = middle, 1 = right edge.  depth: 0 = skin, 1 = bottom.
    Returns the wanted motion: above 0 = down, below 0 = up, 0 = stays."""
    if SHAPE == 2:
        return my_shape(across, depth)
    sides = across ** 2 - CENTRE_UP
    return sides * smooth_step(depth / SKIN) * smooth_step((1.0 - depth) / FADE)


if __name__ == "__main__":
    from preview import preview_probe
    preview_probe()
