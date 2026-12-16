"""EVERYBODY: the three strengths of each term.

low     the weakest warp that is still clearly different from the original picture
medium  between the two
high    the strongest warp that still looks real

The numbers are strengths, not pixels. `python try_it.py tumour` and
`python try_it.py probe` show how many pixels the tissue really moves for each one.
Choose them so that the same level means about the same motion in both terms.

The starter numbers are a first guess. Two terms x three levels = 9 new pictures
per image, always the same 9. Nothing is random.
"""

TUMOUR = {"low": 0.6, "medium": 1.4, "high": 2.4}
PROBE = {"low": 0.04, "medium": 0.08, "high": 0.12}
