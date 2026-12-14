"""Robust PAL burst-based HSync refinement, following tape-decode-rs.

The recorded burst is at the color-under carrier. Remove its local phase
trend before interpreting residual phase as input-sample timing error.
"""

import numpy as np


def refine_pal_burst_linelocs(
    linelocs, width, sample_rate, carrier_hz, lines, phases, magnitudes,
    burst_detected_line=0,
):
    """Refine the input-sample grid in place; return the fitted gain.

    A zero gain leaves the original HSync grid unchanged. Phases are the
    fixed-FSC I/Q correlation phases in degrees. The PAL phase repeats every
    two lines, with a shared local slope for both parities.
    """
    if (
        burst_detected_line == -1 or width <= 0
        or not np.isfinite(sample_rate) or sample_rate <= 0
        or not np.isfinite(carrier_hz) or carrier_hz <= 0
    ):
        return 0.0

    # sync.refine_linelocs_hsync returns a Cython typed memoryview.
    # NumPy's buffer view supports fancy indexing and writes through to
    # the original float64 grid, without allocating a separate copy.
    linelocs = np.asarray(linelocs)

    first_line = max(10, burst_detected_line)
    valid = (
        (lines >= first_line) & (lines < len(linelocs) - 1)
        & np.isfinite(phases) & np.isfinite(magnitudes)
        & (magnitudes >= 0.0)
    )
    lines = lines[valid]
    phases = phases[valid]
    magnitudes = magnitudes[valid]
    if len(lines) < 8:
        return 0.0

    # Drop blanked bursts and dropouts. The threshold is relative to the field.
    floor = np.median(magnitudes) * 0.5
    reliable = (magnitudes >= floor) & (magnitudes > 0.0)
    lines = lines[reliable]
    phases = phases[reliable]
    if len(lines) < 8 or np.any(np.diff(lines) <= 0):
        return 0.0

    stride = 2
    half_window = 16
    phase_rad = np.deg2rad(phases)

    # The circular mean of successive same-parity phase advances estimates
    # local carrier drift. Precompute pairs once, excluding missing lines.
    successors = np.searchsorted(lines, lines + stride)
    first = np.flatnonzero(successors < len(lines))
    second = successors[first]
    paired = lines[second] == lines[first] + stride
    first, second = first[paired], second[paired]
    advances = np.exp(1j * (phase_rad[second] - phase_rad[first]))

    departures = np.empty(len(lines), dtype=np.float64)
    for at, line in enumerate(lines):
        nearby_pairs = (
            (lines[first] >= line - half_window)
            & (lines[second] <= line + half_window)
        )
        drift = np.sum(advances[nearby_pairs])
        slope = np.angle(drift) / stride
        nearby = (
            (np.abs(lines - line) <= half_window)
            & (lines % stride == line % stride)
        )
        carried = phase_rad[nearby] + slope * (line - lines[nearby])
        trend = np.angle(np.sum(np.exp(1j * carried)))
        departures[at] = (trend - phase_rad[at] + np.pi) % (2 * np.pi) - np.pi

    # Random burst phases do not contain usable HSync timing information.
    if abs(np.mean(np.exp(1j * departures))) < 0.5:
        return 0.0

    lengths = linelocs[lines + 1] - linelocs[lines]
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        return 0.0
    carrier_ratio = sample_rate / carrier_hz
    correction = departures / (2 * np.pi) * carrier_ratio * lengths / width
    absolute = np.abs(correction)
    median = np.median(absolute)
    limit = median + 5.0 * np.median(np.abs(absolute - median))

    # A head switch or abrupt phase step is not an HSync timing error.
    corrections = np.zeros(len(linelocs), dtype=np.float64)
    corrections[lines] = np.where(absolute <= limit, correction, 0.0)

    # Choose the share of the phase residual that minimizes the second
    # differences of the input grid, rather than blindly moving every line.
    start, end = lines[0], lines[-1] + 1
    grid = np.diff(linelocs[start:end], n=2)
    delta = np.diff(corrections[start:end], n=2)
    energy = np.dot(delta, delta)
    if not np.isfinite(energy) or energy <= 0.0:
        return 0.0
    gain = -np.dot(grid, delta) / energy
    if not np.isfinite(gain):
        return 0.0
    gain = float(np.clip(gain, 0.0, 1.0))
    if gain > 0.0:
        linelocs += gain * corrections
    return gain
