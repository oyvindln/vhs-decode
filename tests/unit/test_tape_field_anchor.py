"""Tape fields hand the next field a TapeFieldAnchor.

ld-decode gives each field a snapshot of the one before it instead of the
field itself. The tape field and chroma code read values from the previous
field that ld-decode's own snapshot does not carry.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from lddecode.field import FieldAnchor
from vhsdecode.field import FieldShared
from vhsdecode.field_anchor import TapeFieldAnchor

pytestmark = [pytest.mark.unit]


def _field(**overrides):
    values = dict(
        data={"startloc": 4096},
        linelocs=np.arange(300, dtype=np.float64) * 2542.0,
        linecount=263,
        valid=True,
        sync_confidence=90,
        isFirstField=True,
        fieldPhaseID=3,
        readloc=4096,
        field_number=7,
        isProgressiveField=True,
        burst_detected_line=-1,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_carries_what_the_tape_code_reads_from_the_previous_field():
    anchor = TapeFieldAnchor.from_field(_field())

    assert anchor.read_location == 4096
    assert anchor.field_number == 7
    assert anchor.is_progressive_field is True
    assert anchor.burst_detected_line == -1


def test_carries_what_ld_decode_reads_from_the_previous_field():
    anchor = TapeFieldAnchor.from_field(_field())

    assert isinstance(anchor, FieldAnchor)
    assert anchor.startloc == 4096
    assert anchor.end_lineloc == 263 * 2542.0
    assert anchor.valid is True
    assert anchor.sync_confidence == 90
    assert anchor.is_first_field is True
    assert anchor.field_phase_id == 3


def test_does_not_run_the_laserdisc_skip_check():
    """Field.skip_check reads lines past the end of a tape field's line
    locations. The stand-in field has no such method, so calling it would
    fail here."""
    assert TapeFieldAnchor.from_field(_field()).skip_score == 0


def test_field_without_chroma_state_gets_defaults():
    field = _field()
    del field.isProgressiveField
    del field.burst_detected_line
    del field.field_number

    anchor = TapeFieldAnchor.from_field(field)

    assert anchor.is_progressive_field is False
    assert anchor.burst_detected_line == 0
    assert anchor.field_number == 0


def test_anchor_out_reflects_the_field_when_it_is_read():
    """decodefield reads anchor_out as it starts the next field, after the
    previous field's chroma decode has set its colour killer line."""

    class Field(FieldShared):
        pass

    field = Field()
    field.__dict__.update(vars(_field(burst_detected_line=0)))

    assert field.anchor_out.burst_detected_line == 0
    field.burst_detected_line = 12
    assert isinstance(field.anchor_out, TapeFieldAnchor)
    assert field.anchor_out.burst_detected_line == 12
