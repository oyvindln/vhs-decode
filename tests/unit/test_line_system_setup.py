"""405- and 819-line decoders are set up by ld-decode as PAL ones, from the
line system's own parameters."""

import pytest

import lddecode.rfdecode as ld_rfdecode
import vhsdecode.formats as vhs_formats
from vhsdecode.process import _LINE_SYSTEM_PARAMS, _ld_decode_pal_params

pytestmark = [pytest.mark.unit]


@pytest.mark.parametrize("system, frame_lines", [("405", 405), ("819", 819)])
def test_ld_decode_sets_a_pal_decoder_up_with_the_line_systems_timing(
    system, frame_lines
):
    pal = ld_rfdecode.RFDecode(inputfreq=40, system="PAL")

    with _ld_decode_pal_params(_LINE_SYSTEM_PARAMS[system]):
        decoder = ld_rfdecode.RFDecode(inputfreq=40, system="PAL")

    expected = _LINE_SYSTEM_PARAMS[system]()
    assert decoder.SysParams["frame_lines"] == frame_lines
    assert decoder.linelen == pytest.approx(
        40e6 / (expected["FPS"] * frame_lines), rel=1e-3
    )
    assert decoder.linelen != pal.linelen


def test_pal_parameters_are_put_back_even_after_an_error():
    original = ld_rfdecode.SysParams_PAL

    with pytest.raises(RuntimeError):
        with _ld_decode_pal_params(vhs_formats.get_sys_params_405):
            assert ld_rfdecode.SysParams_PAL is not original
            raise RuntimeError

    assert ld_rfdecode.SysParams_PAL is original


def test_other_systems_leave_ld_decodes_parameters_alone():
    original = ld_rfdecode.SysParams_PAL

    with _ld_decode_pal_params(_LINE_SYSTEM_PARAMS.get("PAL")):
        assert ld_rfdecode.SysParams_PAL is original
