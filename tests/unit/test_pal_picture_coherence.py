"""PAL head reversal validation must abstain on ambiguous picture content."""
import numpy as np

from vhsdecode.chroma import pal_picture_coherence

WIDTH = 128
ROWS = 140
ACTIVE = (56, 120)
BURST = (8, 48)


def picture(invert_2h):
    data = np.zeros((ROWS, WIDTH), dtype=np.float32)
    wave = np.tile([1.0, 0.0, -1.0, 0.0], WIDTH // 4)
    data[:, BURST[0]:BURST[1]] = 8.0 * wave[BURST[0]:BURST[1]]
    for row in range(ROWS):
        sign = -1.0 if invert_2h and row % 4 >= 2 else 1.0
        data[row, ACTIVE[0]:ACTIVE[1]] = sign * 4.0 * wave[ACTIVE[0]:ACTIVE[1]]
    return data


def score(data):
    return pal_picture_coherence(data.ravel(), WIDTH, ACTIVE, BURST)


def test_comb_preserving_and_cancelling_candidates():
    assert score(picture(True)) > 0.99
    assert score(picture(False)) < -0.99


def test_abstain_on_missing_or_conflicting_evidence():
    assert score(np.zeros((ROWS, WIDTH), dtype=np.float32)) is None
    data = picture(True)
    data[:, ACTIVE[0]:ACTIVE[1]] = 0.0
    assert score(data) is None
    data = picture(True)
    data[90:] = picture(False)[90:]
    assert score(data) is None
