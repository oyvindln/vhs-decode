"""The .tbc.db capture row is written from the .tbc.json metadata."""

import sqlite3
from types import SimpleNamespace

import pytest

from lddecode.decoder import LDdecode
from vhsdecode.dbwriter import write_capture
from vhsdecode.decode_pipeline import AnchoredPipeline

pytestmark = [pytest.mark.unit]

def _metadata(fields=2, white=56320.0, black=16243.2, system="NTSC"):
    return {
        "videoParameters": {
            "system": system,
            "gitBranch": "branch",
            "gitCommit": "commit",
            "sampleRate": 14318181,
            "activeVideoStart": 134,
            "activeVideoEnd": 894,
            "fieldWidth": 910,
            "fieldHeight": 263,
            "numberOfSequentialFields": fields,
            "colourBurstStart": 74,
            "colourBurstEnd": 110,
            "white16bIre": white,
            "black16bIre": black,
            "blanking16bIre": 15360,
        },
        "pcmAudioParameters": {
            "bits": 16,
            "isLittleEndian": True,
            "isSigned": True,
            "sampleRate": 44100,
        },
    }


@pytest.fixture
def db():
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    # ld-decode's own schema, constraints and all.
    LDdecode.create_db_schema(SimpleNamespace(dbconn=connection))
    yield connection
    connection.close()


def test_first_write_inserts_the_capture(db):
    capture_id = write_capture(db, None, _metadata())

    row = db.execute("SELECT * FROM capture").fetchone()
    assert row["capture_id"] == capture_id
    assert row["system"] == "NTSC"
    assert row["white_16b_ire"] == 56320.0
    assert row["black_16b_ire"] == 16243.2
    assert row["is_subcarrier_locked"] == 1
    audio = db.execute("SELECT * FROM pcm_audio_parameters").fetchone()
    assert audio["capture_id"] == capture_id
    assert audio["sample_rate"] == 44100


@pytest.mark.parametrize(
    "system, recorded",
    [
        ("NTSC", "NTSC"),
        ("PAL", "PAL"),
        ("PAL-M", "PAL_M"),
        # The schema has no value for SECAM; it is timed as PAL.
        ("SECAM", "PAL"),
        ("MESECAM", "PAL"),
    ],
)
def test_every_json_system_is_one_the_schema_accepts(db, system, recorded):
    write_capture(db, None, _metadata(system=system))

    assert db.execute("SELECT system FROM capture").fetchone()[0] == recorded


@pytest.mark.parametrize("system", ["SECAM", "MESECAM"])
def test_a_secam_capture_says_so_in_its_notes(db, system):
    write_capture(db, None, _metadata(system=system))

    notes = db.execute("SELECT capture_notes FROM capture").fetchone()[0]
    # MESECAM is a way of recording SECAM on tape; the output is SECAM.
    assert notes.startswith("SECAM: the content is SECAM.")


@pytest.mark.parametrize("system", ["NTSC", "PAL", "PAL-M"])
def test_systems_the_schema_names_get_no_note(db, system):
    write_capture(db, None, _metadata(system=system))

    assert db.execute("SELECT capture_notes FROM capture").fetchone()[0] is None


def test_later_writes_refresh_the_same_capture(db):
    capture_id = write_capture(db, None, _metadata(fields=2))

    assert write_capture(db, capture_id, _metadata(fields=40)) == capture_id

    rows = db.execute("SELECT * FROM capture").fetchall()
    assert len(rows) == 1
    assert rows[0]["number_of_sequential_fields"] == 40
    assert db.execute("SELECT COUNT(*) FROM pcm_audio_parameters").fetchone()[0] == 1


class _FieldWriter:
    """Stands in for DBWriter: records how safely each field was written."""

    def __init__(self, db):
        self._db = db
        self.synchronous = []

    def write_field(self, fi, capture_id, do_dod):
        self.synchronous.append(self._db.execute("PRAGMA synchronous").fetchone()[0])


class _Decoder(AnchoredPipeline):
    DB_SYNC_FIELDS = 3
    doDOD = True

    def __init__(self, db, metadata):
        self.dbconn = db
        self.capture_id = None
        self._metadata = metadata
        self._db_writer = _FieldWriter(db)

    def build_json(self):
        return self._metadata


def test_decoder_writes_its_json_levels_to_the_capture(db):
    decoder = _Decoder(db, _metadata(white=50000.0, black=17000.0))

    decoder.build_sqlite_metadata()
    decoder.build_sqlite_metadata()

    rows = db.execute("SELECT * FROM capture").fetchall()
    assert len(rows) == 1
    assert rows[0]["capture_id"] == decoder.capture_id
    assert (rows[0]["white_16b_ire"], rows[0]["black_16b_ire"]) == (50000.0, 17000.0)


def test_decoder_writes_no_capture_before_a_field_has_decoded(db):
    decoder = _Decoder(db, None)

    decoder.build_sqlite_metadata()

    assert decoder.capture_id is None
    assert db.execute("SELECT COUNT(*) FROM capture").fetchone()[0] == 0


def test_every_few_fields_are_committed_to_disk_synchronously(db):
    off, full = 0, 2
    decoder = _Decoder(db, _metadata())

    for seq_no in range(1, 8):
        decoder.write_field_to_db({"seqNo": seq_no})

    assert decoder._db_writer.synchronous == [off, off, full, off, off, full, off]
    assert db.execute("PRAGMA synchronous").fetchone()[0] == off
    assert not db.in_transaction
    assert db.execute("SELECT COUNT(*) FROM capture").fetchone()[0] == 1
