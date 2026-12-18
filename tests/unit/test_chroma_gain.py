"""The chroma gain must follow the burst level that is left after the comb filter.

Crosstalk from the adjacent tracks adds to the burst on one line and subtracts
from it on the next (PAL: on alternating line pairs). The comb removes it, so a
gain derived from the level before the comb comes out too high.
"""

import types

import numpy as np
import pytest
import scipy.signal as sps
from numba.typed import List

import vhsdecode.chroma
from vhsdecode.chroma import (
    BurstInfo,
    _burst_amplitude,
    _demod_burst,
    chroma_automatic_gain,
    comb_c_ntsc,
    comb_c_pal,
    process_chroma,
)

BURST_REF = 5000.0
BURST_AREA = (76, 116)
AMPLITUDE = 1000.0
SYNC_TIP_LEN = 60

# line length, line count, comb filter, comb delay in lines, fsc
NTSC = (910, 263, comb_c_ntsc, 1, 315e6 / 88)
PAL = (1135, 313, comb_c_pal, 2, 4.43361875e6)


def _fitted_amplitude(burst, fsc):
    carrier = np.pi / 2 * np.arange(len(burst))
    return _demod_burst(burst, 0, len(burst), np.sin(carrier), np.cos(carrier), fsc)[2]


@pytest.mark.parametrize("fsc", [NTSC[-1], PAL[-1]])
@pytest.mark.parametrize("phase_deg", [0, 45, 135, 200])
def test_burst_amplitude_matches_iterative_fit(phase_deg, fsc):
    rng = np.random.default_rng(phase_deg)
    burst = AMPLITUDE * np.cos(np.pi / 2 * np.arange(40) - np.radians(phase_deg)) + 300
    assert _burst_amplitude(burst) == pytest.approx(AMPLITUDE)
    # a partial cycle at the end is left out
    assert _burst_amplitude(burst[:39]) == pytest.approx(AMPLITUDE)

    burst += rng.normal(0, AMPLITUDE / 20, len(burst))
    assert _burst_amplitude(burst) == pytest.approx(_fitted_amplitude(burst, fsc), rel=1e-3)


def _gain_stage_input(system, crosstalk):
    """Combed chroma with a constant burst, and the phase sequence measured before the comb."""
    chroma, seq = _uncombed_input(system, crosstalk)
    return system[2](chroma, system[0]), seq


def _uncombed_input(system, crosstalk):
    outwidth, linesout, _, comb_delay, _ = system
    n = np.arange(outwidth)
    chroma = np.empty((linesout, outwidth), dtype=np.float32)
    for row in range(linesout):
        # The comb subtracts the neighbouring lines: the wanted burst inverts
        # over the comb delay, the crosstalk doesn't. Its phase drifts slowly.
        sign = 1 - 2 * ((row // comb_delay) % 2)
        drift = np.cos(2 * np.pi * row / 150)
        chroma[row] = AMPLITUDE * (sign + crosstalk * drift) * np.cos(np.pi / 2 * n - np.pi / 4)
    return chroma.ravel(), _measured_sequence(chroma, system)


def _measured_sequence(chroma, system):
    outwidth, linesout, _, _, fsc = system
    seq = List()
    for row in range(linesout):
        amplitude = _fitted_amplitude(chroma[row, slice(*BURST_AREA)].astype(np.float64), fsc)
        start = row * outwidth
        seq.append(BurstInfo(
            row + 1, start, start + 40, start + 20, 45.0, amplitude, amplitude * 20, 0.0, fsc, 0.0, 0.0
        ))
    return seq


def _output_level(system, crosstalk, measure_burst=True):
    outwidth, linesout = system[:2]
    chroma, seq = _gain_stage_input(system, crosstalk)
    chroma_automatic_gain(
        chroma, BURST_REF, seq, 0, SYNC_TIP_LEN, 1, outwidth, BURST_AREA,
        chroma if measure_burst else None,
    )
    rows = chroma.reshape(linesout, outwidth)[:, slice(*BURST_AREA)].astype(np.float64)
    # The comb leaves the first 16 and last 2 lines alone, and the gain is
    # smoothed over 4 lines to either side.
    return np.array([_burst_amplitude(row) for row in rows])[21:-7]


@pytest.mark.parametrize("crosstalk", [0.0, 0.3, 0.6])
@pytest.mark.parametrize("system", [NTSC, PAL], ids=["NTSC", "PAL"])
def test_crosstalk_does_not_change_output_level(system, crosstalk):
    np.testing.assert_allclose(_output_level(system, crosstalk), BURST_REF, rtol=2e-3)


@pytest.mark.parametrize("system", [NTSC, PAL], ids=["NTSC", "PAL"])
def test_level_from_before_the_comb_is_too_high(system):
    # What the test above guards against.
    assert np.median(_output_level(system, 0.6, measure_burst=False)) > 1.1 * BURST_REF


@pytest.mark.parametrize("system", [NTSC, PAL], ids=["NTSC", "PAL"])
def test_gain_from_combed_copy(system):
    # --no_comb: the output keeps the crosstalk, but its gain is even
    outwidth, linesout, comb = system[:3]
    chroma, seq = _uncombed_input(system, 0.6)
    uncombed = chroma.copy()
    chroma_automatic_gain(
        chroma, BURST_REF, seq, 0, SYNC_TIP_LEN, 1, outwidth, BURST_AREA,
        comb(uncombed.copy(), outwidth),
    )
    level = np.sqrt(np.mean(chroma.reshape(linesout, outwidth) ** 2, axis=1))
    level /= np.sqrt(np.mean(uncombed.reshape(linesout, outwidth) ** 2, axis=1))
    np.testing.assert_allclose(level[21:-7], BURST_REF / AMPLITUDE, rtol=2e-3)


def test_fitted_amplitudes_are_used_without_burst_chroma():
    # for ME-SECAM, which has no burst to measure in the output
    outwidth, linesout = NTSC[:2]
    chroma, seq = _gain_stage_input(NTSC, 0.0)
    expected = chroma * (BURST_REF / AMPLITUDE)
    chroma.reshape(linesout, outwidth)[:, slice(*BURST_AREA)] *= 3
    chroma_automatic_gain(
        chroma, BURST_REF, seq, 0, SYNC_TIP_LEN, 1, outwidth, BURST_AREA, None
    )
    active = np.s_[:, BURST_AREA[1] :]
    np.testing.assert_allclose(
        chroma.reshape(linesout, outwidth)[active],
        expected.reshape(linesout, outwidth)[active],
        rtol=1e-4,
    )


@pytest.mark.parametrize("system", [NTSC, PAL], ids=["NTSC", "PAL"])
def test_burst_attenuated_by_comb_reaches_reference(system):
    # The comb lowers the burst on all lines if it doesn't quite invert over the comb delay.
    outwidth, linesout, comb, comb_delay, _ = system
    phase = np.arange(linesout)[:, None] * np.radians(180 - 57) / comb_delay
    chroma = AMPLITUDE * np.cos(np.pi / 2 * np.arange(outwidth) - phase)
    chroma = chroma.astype(np.float32)
    seq = _measured_sequence(chroma, system)
    chroma = comb(chroma.ravel(), outwidth)
    rows = chroma.reshape(linesout, outwidth)[:, slice(*BURST_AREA)]
    assert _burst_amplitude(rows[100]) == pytest.approx(0.77 * AMPLITUDE, rel=0.01)

    chroma_automatic_gain(
        chroma, BURST_REF, seq, 0, SYNC_TIP_LEN, 1, outwidth, BURST_AREA, chroma
    )
    level = np.array([_burst_amplitude(row) for row in rows])[21:-7]
    np.testing.assert_allclose(level, BURST_REF, rtol=2e-3)


def _process_chroma(monkeypatch, color_system, disable_comb):
    """Run process_chroma on noise, returns what it passed to the gain and its output."""
    outwidth, linesout = PAL[:2]
    rng = np.random.default_rng(0)
    passed = {}

    def gain(chroma, *args):
        passed["chroma"] = chroma.copy()
        passed["burst_chroma"] = None if args[-1] is None else args[-1].copy()
        return 0.0, 0.0

    monkeypatch.setattr(vhsdecode.chroma, "chroma_automatic_gain", gain)

    heterodyne = rng.standard_normal((4, linesout * outwidth)).astype(np.float32)
    seq = List()
    for row in range(linesout):
        burst = BurstInfo(row + 1, 0, 40, 20, 0.0, 1.0, 1.0, 0.0, PAL[-1], 0.0, 0.0)
        burst.phase_rotation = row % 4
        seq.append(burst)

    mesecam = color_system == "MESECAM"
    rf = types.SimpleNamespace(
        color_system=color_system,
        options=types.SimpleNamespace(disable_phase_correction=False, cti_mix=0),
        SysParams={
            "fsc_mhz": PAL[-1] / 1e6, "burst_abs_ref": BURST_REF,
            "hsyncPulseUS": 4.7, "colorBurstUS": (5.6, 7.85),
        },
        DecoderParams={"color_under_carrier": 626953.0},
        Filters={
            "FChromaFinal": sps.butter(2, [0.4, 0.6], btype="bandpass", output="sos")
        },
        chroma_afc=types.SimpleNamespace(
            conversion_lo=5e6 if mesecam else None,
            updateConversion=lambda *args: None,
            getChromaHet=lambda: heterodyne,
        ),
        secam_servo_avg=types.SimpleNamespace(has_values=lambda: False),
        do_cafc=False,
        chroma_heterodyne=heterodyne,
        field_averages=types.SimpleNamespace(
            chroma_level=types.SimpleNamespace(push=lambda level: None)
        ),
    )
    field = types.SimpleNamespace(
        rf=rf, lineoffset=0, outlinecount=linesout, outlinelen=outwidth,
        burst_detected_line=0, field_number=0, phase_sequence=seq,
        usectooutpx=lambda us: us * PAL[-1] * 4 / 1e6,
        chroma_tbc_buffer=rng.standard_normal(linesout * outwidth).astype(np.float32),
    )
    return passed, process_chroma(field, disable_comb=disable_comb)


def test_process_chroma_measures_the_combed_burst(monkeypatch):
    combed, output = _process_chroma(monkeypatch, "PAL", disable_comb=False)
    np.testing.assert_array_equal(combed["burst_chroma"], combed["chroma"])
    np.testing.assert_array_equal(output, combed["chroma"])

    # --no_comb still measures a combed copy, but the output isn't combed
    uncombed, output = _process_chroma(monkeypatch, "PAL", disable_comb=True)
    np.testing.assert_array_equal(uncombed["burst_chroma"], combed["chroma"])
    np.testing.assert_array_equal(output, uncombed["chroma"])
    np.testing.assert_array_equal(comb_c_pal(output.copy(), PAL[0]), combed["chroma"])
    assert not np.allclose(output, combed["chroma"])


def test_process_chroma_mesecam_keeps_fitted_amplitudes(monkeypatch):
    passed, _ = _process_chroma(monkeypatch, "MESECAM", disable_comb=True)
    assert passed["burst_chroma"] is None
