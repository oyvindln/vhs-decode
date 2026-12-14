"""Regression tests for the PAL color-under burst timing estimator."""

import numpy as np

from vhsdecode.burst_hsync import refine_pal_burst_linelocs


WIDTH = 1135
RATE = WIDTH * 15625.0
CARRIER = 626953.125
INPUT_LINE = 2560.0
LINES = np.arange(10, 300, dtype=np.int64)
MAGNITUDES = np.full(len(LINES), 100.0)
IDEAL = np.arange(314, dtype=np.float64) * INPUT_LINE


def apply(grid, phases, magnitudes=MAGNITUDES, detected=0):
    return refine_pal_burst_linelocs(
        grid, WIDTH, RATE, CARRIER, LINES, phases, magnitudes, detected,
    )


def phase_trend():
    return (35.0 + 1.7 * LINES + 90.0 * (LINES % 2)) % 360.0


def test_carrier_drift_and_pal_swing_do_not_move_clean_grid():
    grid = IDEAL.copy()
    assert apply(grid, phase_trend()) == 0.0
    np.testing.assert_array_equal(grid, IDEAL)


def test_removes_timing_jitter_without_following_carrier_drift():
    rng = np.random.default_rng(42)
    grid = IDEAL.copy()
    jitter = rng.normal(0.0, 0.8, len(LINES))
    grid[LINES] += jitter
    phase_per_input_sample = 360.0 * CARRIER / (INPUT_LINE * 15625.0)
    phases = phase_trend() + jitter * phase_per_input_sample
    before = np.mean(np.diff(grid[10:300], n=2) ** 2)
    assert apply(grid, phases) > 0.5
    after = np.mean(np.diff(grid[10:300], n=2) ** 2)
    # A robust estimator may deliberately leave outlier lines unchanged.
    assert after < before * 0.25


def test_weak_bursts_and_phase_outliers_do_not_move_their_lines():
    rng = np.random.default_rng(24)
    grid = IDEAL.copy()
    jitter = rng.normal(0.0, 0.8, len(LINES))
    grid[LINES] += jitter
    phase_per_input_sample = 360.0 * CARRIER / (INPUT_LINE * 15625.0)
    phases = phase_trend() + jitter * phase_per_input_sample
    magnitudes = MAGNITUDES.copy()
    magnitudes[50] = 0.1
    phases[80] += 150.0
    before = grid.copy()
    assert apply(grid, phases, magnitudes) > 0.0
    assert grid[LINES[50]] == before[LINES[50]]
    assert grid[LINES[80]] == before[LINES[80]]


def test_no_color_and_random_burst_phase_leave_grid_unchanged():
    rng = np.random.default_rng(5)
    grid = IDEAL + rng.normal(0.0, 0.8, len(IDEAL))
    before = grid.copy()
    assert apply(grid, phase_trend(), detected=-1) == 0.0
    assert apply(grid, phase_trend(), np.zeros(len(LINES))) == 0.0
    assert apply(grid, rng.uniform(0, 360, len(LINES))) == 0.0
    np.testing.assert_array_equal(grid, before)


def test_buffer_backed_grid_is_refined_in_place():
    rng = np.random.default_rng(42)
    original = IDEAL.copy()
    jitter = rng.normal(0.0, 0.8, len(LINES))
    original[LINES] += jitter
    phase_per_input_sample = 360.0 * CARRIER / (INPUT_LINE * 15625.0)
    phases = phase_trend() + jitter * phase_per_input_sample
    expected = original.copy()
    expected_gain = apply(expected, phases)
    actual = original.copy()
    # Like the typed memoryview from Cython sync.pyx, this exports a
    # writable buffer but does not support NumPy advanced indexing.
    actual_gain = apply(memoryview(actual), phases)
    assert actual_gain > 0.5
    assert actual_gain == expected_gain
    np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(actual, original)
