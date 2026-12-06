"""FieldShared.downscale_channel resamples one demod channel with a time shift.

The colour-under chroma path needs the chroma moved against the luma to undo
the group delay of the heterodyne filter. ld-decode's Field.downscale has no
shift, so vhs-decode resamples the chroma channel itself, from the same wow
spline and with the same resampler.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import lddecode.core as ldd
from lddecode.rfdecode import RFDecode
from vhsdecode.field import FieldShared

pytestmark = [pytest.mark.unit]

INLINELEN = 2542.0
OUTLINELEN = 910
OUTLINECOUNT = 30
LINEOFFSET = 2
LINES = 40
METHODS = ["linear", "quadratic", "cubic"]


@pytest.fixture(scope="module")
def lut():
    return RFDecode(inputfreq=40, system="NTSC").downscale_sinc_lut


def _field(lut, linelocs, buf, method="linear", smoothing=0):
    field = SimpleNamespace(
        linelocs=linelocs,
        inlinelen=INLINELEN,
        outlinelen=OUTLINELEN,
        outlinecount=OUTLINECOUNT,
        lineoffset=LINEOFFSET,
        wow_interpolation_method=method,
        wow_level_adjust_smoothing=smoothing,
        WOW_METHODS=ldd.Field.WOW_METHODS,
        data={"video": {"demod_burst": buf}},
        dsaudio=None,
        rf=SimpleNamespace(
            downscale_sinc_lut=lut,
            decode_analog_audio=False,
            decode_digital_audio=False,
        ),
    )
    field.wow_spline = lambda: ldd.Field.wow_spline(field)
    return field


def _wobbly(seed=1):
    """Line locations with wow and jitter, and a noisy buffer under them."""
    rng = np.random.default_rng(seed)
    expected = np.arange(LINES, dtype=np.float64) * INLINELEN
    wow = 30.0 * np.sin(np.arange(LINES) / 6.0)
    linelocs = expected + 4000.0 + wow + rng.normal(0.0, 0.4, LINES)
    buf = (1e5 * rng.standard_normal(int(linelocs[-1]) + 8000)).astype(np.float32)
    return linelocs, buf


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("smoothing", [0, 1.5])
def test_unshifted_matches_field_downscale_bit_for_bit(lut, method, smoothing):
    linelocs, buf = _wobbly()
    field = _field(lut, linelocs, buf, method, smoothing)

    want, _, _ = ldd.Field.downscale(field, channel="demod_burst")
    got = FieldShared.downscale_channel(field, "demod_burst")

    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shift", [2.7, -2.7])
def test_shift_is_the_same_as_moving_the_line_locations(lut, method, shift):
    linelocs, buf = _wobbly()

    want = FieldShared.downscale_channel(
        _field(lut, linelocs + shift, buf, method), "demod_burst"
    )
    got = FieldShared.downscale_channel(
        _field(lut, linelocs, buf, method), "demod_burst", shift=shift
    )

    # Not bit for bit: the two build the spline from different numbers.
    np.testing.assert_allclose(got, want, rtol=0, atol=1e5 * 1e-5)
    unshifted = FieldShared.downscale_channel(
        _field(lut, linelocs, buf, method), "demod_burst"
    )
    assert np.abs(got - unshifted).max() > 1e3


@pytest.mark.parametrize("shift", [2.7, -2.7])
def test_positive_shift_reads_later_input_samples(lut, shift):
    # Each input sample holds its own index, and the lines are at nominal
    # timing, so every output sample reads back the input position it came from.
    linelocs = np.arange(LINES, dtype=np.float64) * INLINELEN + 4000.0
    buf = np.arange(int(linelocs[-1]) + 8000, dtype=np.float32)
    field = _field(lut, linelocs, buf)

    unshifted = FieldShared.downscale_channel(field, "demod_burst")
    shifted = FieldShared.downscale_channel(field, "demod_burst", shift=shift)

    np.testing.assert_allclose(shifted - unshifted, shift, atol=0.05)


def test_shift_leaves_the_fields_wow_spline_alone(lut):
    # The luma path resamples from the same spline; a field that hands out
    # one cached spline must not have the chroma shift written into it.
    linelocs, buf = _wobbly()
    field = _field(lut, linelocs, buf)
    breaks, coeffs = field.wow_spline()
    field.wow_spline = lambda: (breaks, coeffs)
    before = coeffs.copy()

    FieldShared.downscale_channel(field, "demod_burst", shift=3.0)

    np.testing.assert_array_equal(coeffs, before)
