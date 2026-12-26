"""What a tape field reads from the field before it.

ld-decode hands each new field a FieldAnchor: a snapshot of the previous
field's values rather than the field itself, so the previous field's
sample data can be freed. The tape decoders read a few things from the
previous field that ld-decode does not, which TapeFieldAnchor adds.

Tape fields offer this anchor through their anchor_out attribute (see
FieldShared.anchor_out), which LDdecode.decodefield prefers to building
a plain FieldAnchor itself.
"""

from dataclasses import dataclass

from lddecode.field import FieldAnchor


@dataclass
class TapeFieldAnchor(FieldAnchor):
    #: Previous field's readloc (file samples).
    read_location: float = 0.0
    #: Previous field's running field number.
    field_number: int = 0
    is_progressive_field: bool = False
    #: Line the previous field's colour killer released on (see the
    #: burstStartLine description in VHSDecode.buildmetadata).
    burst_detected_line: int = 0

    @classmethod
    def from_field(cls, f):
        return cls(
            startloc=f.data["startloc"],
            end_lineloc=f.linelocs[f.linecount],
            valid=f.valid,
            sync_confidence=f.sync_confidence,
            # ld-decode's player-skip probability, which only its own
            # line 0 search reads. Tape fields find line 0 their own way,
            # and Field.skip_check reads lines a tape field may not have.
            skip_score=0,
            is_first_field=f.isFirstField,
            field_phase_id=getattr(f, "fieldPhaseID", 1),
            phase_adjust=getattr(f, "phase_adjust", None),
            phase_adjust_median=getattr(f, "phase_adjust_median", 0.0),
            read_location=f.readloc,
            field_number=getattr(f, "field_number", 0),
            is_progressive_field=bool(getattr(f, "isProgressiveField", False)),
            burst_detected_line=getattr(f, "burst_detected_line", 0),
        )
