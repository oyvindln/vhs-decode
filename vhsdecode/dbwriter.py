import sqlite3
import os
from sqlite3 import Connection


class DBWriter:
    """Class for unifying sqlite writing between cvbs and vhs. Currently doesn't store anything."""

    def __init__(self, fname_out):
        if os.path.exists(fname_out + ".tbc.db"):
            os.unlink(fname_out + ".tbc.db")
        self._db_connection = sqlite3.connect(fname_out + ".tbc.db")

    @property
    def db_connection(self) -> Connection:
        return self._db_connection

    def write_field(self, field_data: dict, capture_id: int, do_dod):
        field_id = field_data["seqNo"] - 1

        decodeFaults = (
            None
            if field_data.get("decodeFaults") == 0
            else field_data.get("decodeFaults")
        )

        # Insert parent record into 'field_record'
        # We cast booleans to int because of the CHECK (val IN (0,1)) constraint
        self._db_connection.execute(
            """
            INSERT INTO field_record (
                capture_id, field_id, is_first_field, sync_conf, disk_loc,
                file_loc, field_phase_id, decode_faults,
                pad
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                capture_id,
                field_id,
                int(field_data["isFirstField"]),
                field_data["syncConf"],
                field_data["diskLoc"],
                field_data["fileLoc"],
                field_data["fieldPhaseID"],
                decodeFaults,
                0,
            ),
        )

        w_snr = field_data["vitsMetrics"].get("wSNR", 0)
        b_psnr = field_data["vitsMetrics"].get("bPSNR", 0)

        self._db_connection.execute(
            """
            INSERT INTO vits_metrics (
                capture_id, field_id, w_snr, b_psnr
            ) VALUES (?, ?, ?, ?)""",
            (capture_id, field_id, w_snr, b_psnr),
        )

        # Insert VBI data if present
        vbi_data = field_data.get("vbi", {}).get("vbiData", [])
        if vbi_data:
            # Ensure we have exactly 3 values for the vbi0, vbi1, vbi2 columns
            # This pads with 0 if fewer than 3 are found
            vbi_row = (vbi_data + [0, 0, 0])[:3]

            self._db_connection.execute(
                """
                INSERT INTO vbi (
                    capture_id, field_id, vbi0, vbi1, vbi2
                ) VALUES (?, ?, ?, ?, ?)""",
                (capture_id, field_id, vbi_row[0], vbi_row[1], vbi_row[2]),
            )

        # Insert dropouts (if any) into 'drop_outs'
        if do_dod and field_data.get("dropOuts"):
            dropout_lines = field_data["dropOuts"]["fieldLine"]
            dropout_starts = field_data["dropOuts"]["startx"]
            dropout_ends = field_data["dropOuts"]["endx"]

            # Use executemany for cleaner/faster insertion of multiple rows
            dropout_data = [
                (capture_id, field_id, line, start, end)
                for line, start, end in zip(dropout_lines, dropout_starts, dropout_ends)
            ]

            self._db_connection.executemany(
                """
                INSERT INTO drop_outs (
                    capture_id, field_id, field_line, startx, endx
                ) VALUES (?, ?, ?, ?, ?)""",
                dropout_data,
            )
        # Skip committing for now it's called again afterwards in build_sqlite_metadata
        # db_connection.commit()


#: The .tbc.json system names the .tbc.db schema spells differently, or has
#: no value for. SECAM is timed as 625-line PAL, the nearest it can record.
DB_SYSTEM_NAMES = {
    "PAL-M": "PAL_M",
    "SECAM": "PAL",
    "MESECAM": "PAL",
}

#: capture_notes for SECAM output, which the schema has no system for, as
#: decode-orc writes it for its own: the one place the .tbc.db says so.
SECAM_CAPTURE_NOTE = (
    "SECAM: the content is SECAM. The ld-decode SQLite schema for TBC has "
    "no SECAM system, so capture.system reads PAL."
)


def capture_notes(system):
    """The capture_notes text for a .tbc.json system name, or None.

    A MESECAM tape's output is SECAM like any other: MESECAM is how the
    chroma was recorded, not what the decoder writes.
    """
    if system in ("SECAM", "MESECAM"):
        return SECAM_CAPTURE_NOTE
    return None


def write_capture(db_connection: Connection, capture_id, metadata: dict) -> int:
    """Write the capture and audio parameter rows of a .tbc.db from the
    decoder's .tbc.json metadata (its build_json), so the two outputs
    describe the capture the same way.

    The system is the one exception: the schema only knows NTSC, PAL and
    PAL_M, so it is recorded as the nearest of those (DB_SYSTEM_NAMES),
    with a capture note where that loses something (capture_notes).

    Inserts when capture_id is None and refreshes that row otherwise.
    Commits, and returns the capture's id.
    """
    vp = metadata["videoParameters"]
    pcm = metadata["pcmAudioParameters"]

    cursor = db_connection.cursor()
    cursor.execute(
        """
        INSERT INTO capture (
            capture_id,
            system, decoder, git_branch, git_commit,
            video_sample_rate, active_video_start, active_video_end,
            field_width, field_height, number_of_sequential_fields,
            colour_burst_start, colour_burst_end,
            white_16b_ire, black_16b_ire, blanking_16b_ire,
            is_mapped, is_subcarrier_locked, is_widescreen, capture_notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(capture_id) DO UPDATE SET
            system=excluded.system, decoder=excluded.decoder,
            git_branch=excluded.git_branch, git_commit=excluded.git_commit,
            video_sample_rate=excluded.video_sample_rate,
            active_video_start=excluded.active_video_start,
            active_video_end=excluded.active_video_end,
            field_width=excluded.field_width, field_height=excluded.field_height,
            number_of_sequential_fields=excluded.number_of_sequential_fields,
            colour_burst_start=excluded.colour_burst_start,
            colour_burst_end=excluded.colour_burst_end,
            white_16b_ire=excluded.white_16b_ire,
            black_16b_ire=excluded.black_16b_ire,
            blanking_16b_ire=excluded.blanking_16b_ire,
            is_mapped=excluded.is_mapped,
            is_subcarrier_locked=excluded.is_subcarrier_locked,
            is_widescreen=excluded.is_widescreen,
            capture_notes=excluded.capture_notes
        """,
        (
            capture_id,
            DB_SYSTEM_NAMES.get(vp["system"], vp["system"]),
            vp.get("decoder", "ld-decode"),
            vp.get("gitBranch", ""),
            vp.get("gitCommit", ""),
            vp["sampleRate"],
            vp["activeVideoStart"],
            vp["activeVideoEnd"],
            vp["fieldWidth"],
            vp["fieldHeight"],
            vp["numberOfSequentialFields"],
            vp["colourBurstStart"],
            vp["colourBurstEnd"],
            vp["white16bIre"],
            vp["black16bIre"],
            vp["blanking16bIre"],
            0,
            vp["system"] == "NTSC",
            0,
            capture_notes(vp["system"]),
        ),
    )
    if capture_id is None:
        capture_id = cursor.lastrowid

    cursor.execute(
        """
        INSERT INTO pcm_audio_parameters (
            capture_id, bits, is_little_endian, is_signed, sample_rate
        ) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(capture_id) DO UPDATE SET
            bits=excluded.bits, is_little_endian=excluded.is_little_endian,
            is_signed=excluded.is_signed, sample_rate=excluded.sample_rate
        """,
        (
            capture_id,
            pcm["bits"],
            int(pcm["isLittleEndian"]),
            int(pcm["isSigned"]),
            pcm["sampleRate"],
        ),
    )

    db_connection.commit()
    cursor.close()
    return capture_id
