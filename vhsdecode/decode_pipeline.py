"""The decode loop the tape and CVBS decoders share.

ld-decode's readfield drives a decode: it advances the chain of fields
(_advance_chain), runs the per-field work (decode_stage2), settles the
calibration (calibrate, decoding the field again when it moves) and
commits the field (commit_field). AnchoredPipeline replaces the first
three for decoders whose signal is not a laserdisc; put it ahead of
LDdecode in the bases.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

import lddecode.utils as lddu

from vhsdecode.dbwriter import write_capture
from vhsdecode.json_dumper import FieldInfoJson


class AnchoredPipeline:
    #: Whether stage 2 of a field may run on a thread beside stage 1 of the
    #: next. See prepare_field_decode.
    overlap_stage2 = False

    @staticmethod
    def pipeline_options(extra_options):
        """extra_options for LDdecode.__init__, with the laserdisc-only
        parts of its pipeline that cannot be overridden switched off:

        - auto_deemp and chroma_dg are servos on disc test signals, and
          the first holds back all output until it has settled.
        - process_demod hands block demodulation, and then whole fields,
          to worker processes that build ld-decode's own RFDecode and
          field classes. Threads still demodulate blocks ahead.
        """
        return {
            **extra_options,
            "auto_deemp": False,
            "chroma_dg": False,
            "process_demod": False,
        }

    def setup_pipeline(self):
        """Finish what LDdecode.__init__ set up for its own RFDecode. Call
        once self.rf is the decoder's own."""
        # The .tbc.json needs every field's metadata, not the last few.
        self.fieldinfo = FieldInfoJson()

        # Stage 2 carries state from each field to the next (the chroma
        # AFC, the SECAM line parity), so it gets one thread at most.
        threaded = self._stage2_pool is not None
        if threaded:
            self._stage2_pool.shutdown(wait=False)
        if threaded and self.overlap_stage2:
            self._pipeline_depth = 2
            self._stage2_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="stage2"
            )
        else:
            self._pipeline_depth = 1
            self._stage2_pool = None

        # The last two fields the chain returned. Stage 2 of the older one
        # has finished whenever the chain advances.
        self._chain_last = None
        self._chain_settled = None

        # ld-decode holds back its demodulation threads until its
        # calibration servos have settled, since they change what a block
        # demodulates to. Nothing here does: calibrate only moves the
        # levels the demodulated signal is read against, and a field that
        # is decoded again flushes the blocks demodulated ahead. So
        # demodulate ahead from the first field, which matters most on a
        # capture that opens with a long stretch of no signal.
        self.pipeline_warm = True

        # The block sizes follow how much the RF decoder cuts off each
        # demodulated block, which differs from ld-decode's.
        self.blocksize = self.rf.blocklen
        self.demod_blocksize = self.rf.blocklen - (
            self.rf.blockcut + self.rf.blockcut_end
        )

    def _advance_chain(self, initphase=False):
        """Decode the next field in file order, anchored to the last one.

        ld-decode decodes each field on its own once its calibration has
        settled, which is what lets it decode several at once. A tape
        field cannot: field order, the chroma track phase and the colour
        killer all carry over from the field before it. So this is
        ld-decode's _advance_chain as it runs before that point: every
        field anchored, and the first field and the one after a bad
        field read wide.
        """
        prevfield = self._chain_prev
        self.prepare_field_decode(self._chain_settled)

        while True:
            f, offset = self.decodefield(
                self.fdoffset,
                self.mtf_level,
                prevfield,
                initphase,
                wide=(prevfield is None),
            )

            if f is None:
                # End of input, or the demodulation failed.
                return None

            if not f.valid:
                # Skip past the bad field and try the next one unanchored.
                self.fdoffset += offset
                prevfield = None
                continue

            entry = {
                "f": f,
                "start": self.fdoffset,
                "offset": offset,
                "independent": False,
                "initphase": initphase,
            }
            self._chain_prev = f
            self._chain_settled, self._chain_last = self._chain_last, f
            self.fdoffset += offset
            return entry

    def prepare_field_decode(self, settled):
        """Called before each field's stage 1 with the newest field whose
        stage 2 has certainly finished: the one two back in the chain, or
        None. Anything stage 1 reads of stage 2's results has to come from
        it.
        """

    def decode_stage2(self, f):
        """Time-base correct the field (and, for tape, decode its chroma).

        Returns (picture, efm, metrics) as LDdecode.decode_stage2 does,
        without the laserdisc test signal measurements. picture is
        whatever the field class's downscale gives.
        """
        picture, _, efm = f.downscale(linesout=self.output_lines, final=True)
        metrics = self.computeMetrics(f, None, verbose=True)

        return picture, efm, metrics

    def calibrate(self, f, metrics, redos):
        """Settle the levels from this field. Returns True when they moved
        and the field should be decoded again.

        This is the AGC step of LDdecode.calibrate on its own: the rest
        of that are servos on laserdisc test signals.
        """
        return self._adjust_agc(f, False)

    def computeMetrics(self, f, fp=None, verbose=False):
        """The white and black line metrics, without the measurements
        ld-decode takes from laserdisc test signals and from the carrier."""
        if self.verboseVITS:
            verbose = True

        metrics = {}

        # FIXME: these should probably be computed in the Field class
        f.whitesnr_slice = None

        for l in f.rf.SysParams["LD_VITS_whitelocs"]:
            wl_slice = f.lineslice_tbc(*l)
            if lddu.inrange(np.mean(f.output_to_ire(f.dspicture[wl_slice])), 90, 110):
                f.whitesnr_slice = l
                metrics["wSNR"] = self.calcpsnr(f, wl_slice)
                metrics["whiteIRE"] = np.mean(f.output_to_ire(f.dspicture[wl_slice]))

                rawslice = f.lineslice(*l)
                rawdata = f.rawdata[
                    rawslice.start
                    - int(self.rf.delays["video_white"]) : rawslice.stop
                    - int(self.rf.delays["video_white"])
                ]
                metrics["whiteRFLevel"] = np.std(rawdata)

                break

        bl_slice = f.lineslice(*f.rf.SysParams["blacksnr_slice"])
        bl_slicetbc = f.lineslice_tbc(*f.rf.SysParams["blacksnr_slice"])

        delay = int(f.rf.delays["video_sync"])
        bl_sliceraw = slice(bl_slice.start - delay, bl_slice.stop - delay)
        metrics["blackLineRFLevel"] = np.std(f.rawdata[bl_sliceraw])

        # The field's own levels: the decoder's may be the next field's.
        ire0 = getattr(f, "level_ire0", f.rf.DecoderParams["ire0"])
        hz_ire = getattr(f, "level_hz_ire", f.rf.DecoderParams["hz_ire"])
        metrics["blackLinePreTBCIRE"] = (
            np.mean(f.data["video"]["demod"][bl_slice]) - ire0
        ) / hz_ire
        metrics["blackLinePostTBCIRE"] = f.output_to_ire(
            np.mean(f.dspicture[bl_slicetbc])
        )

        metrics["bPSNR"] = self.calcpsnr(f, bl_slicetbc)

        if "whiteRFLevel" in metrics:
            metrics["blackToWhiteRFRatio"] = (
                metrics["blackLineRFLevel"] / metrics["whiteRFLevel"]
            )

        outputkeys = metrics.keys() if verbose else ["wSNR", "bPSNR"]

        metrics_rounded = {}

        for k in outputkeys:
            if k not in metrics:
                continue

            if "Ratio" in k:
                digits = 4
            elif "Burst" in k:
                digits = 3
            else:
                digits = 1
            rounded = lddu.roundfloat(metrics[k], places=digits)
            if np.isfinite(rounded):
                metrics_rounded[k] = rounded

        return metrics_rounded

    def build_sqlite_metadata(self):
        """Write the .tbc.db capture row from this decoder's build_json.

        ld-decode's own works the row out from its laserdisc levels and
        options instead, now that it no longer writes a .tbc.json.
        """
        metadata = self.build_json()
        if metadata is None:
            return

        self.capture_id = write_capture(
            self.dbconn, self.capture_id or None, metadata
        )

    def write_field_to_db(self, fi):
        """Write one field's rows to the .tbc.db and commit them.

        The database runs with synchronous writes off; as LDdecode's own
        field writer does, the commit of every DB_SYNC_FIELDS-th field is
        made a synchronous one, so that a decode cut short loses that
        tail at most.
        """
        if not self.capture_id:
            self.build_sqlite_metadata()

        sync_now = fi["seqNo"] % self.DB_SYNC_FIELDS == 0
        if sync_now:
            # The safety level cannot be changed inside a transaction.
            if self.dbconn.in_transaction:
                self.dbconn.commit()
            self.dbconn.execute("PRAGMA synchronous=FULL")

        self._db_writer.write_field(fi, self.capture_id, self.doDOD)
        # Refreshes the field count in the capture row, and commits.
        self.build_sqlite_metadata()

        if sync_now:
            self.dbconn.execute("PRAGMA synchronous=OFF")
