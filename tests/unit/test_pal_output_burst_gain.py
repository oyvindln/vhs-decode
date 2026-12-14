"""PAL output-referenced gain calibration and unreliable burst handling."""
import numpy as np
import pytest

from vhsdecode.chroma import pal_output_burst_gains

WIDTH = 64
ROWS = 100
AREA = (8, 48)
PEAKS = np.full(ROWS, 8.0)
INDICES = np.arange(ROWS, dtype=np.int64)


def signal(amplitude):
    return np.tile(np.array([amplitude, 0.0, -amplitude, 0.0], dtype=np.float32), ROWS * WIDTH // 4)


def gains(data, peaks=PEAKS):
    return pal_output_burst_gains(data, WIDTH, AREA, peaks, INDICES, 0, 5.0)


@pytest.mark.parametrize("amplitude", [4.0, 8.0])
def test_filtered_burst_is_normalized_to_rms_reference(amplitude):
    result = gains(signal(amplitude))
    np.testing.assert_allclose(result[50] * amplitude / np.sqrt(2.0), 5.0)


def test_missing_burst_inherits_field_gain():
    data = signal(8.0)
    data[50 * WIDTH:51 * WIDTH] = 0.0
    result = gains(data)
    assert result[50] == result[51]


def test_unreliable_fields_leave_existing_gain_path_unchanged():
    assert gains(signal(2.0)) is None
    assert gains(np.zeros(ROWS * WIDTH, dtype=np.float32)) is None
    assert gains(np.full(ROWS * WIDTH, 8.0, dtype=np.float32)) is None
    assert gains(signal(8.0), np.zeros(ROWS)) is None
