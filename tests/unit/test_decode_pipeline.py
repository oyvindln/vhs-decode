"""The decode loop steps the tape and CVBS decoders give ld-decode's readfield."""

from types import SimpleNamespace

import pytest

from vhsdecode.decode_pipeline import AnchoredPipeline
from vhsdecode.json_dumper import FieldInfoJson, build_json_base
from vhsdecode.process import VHSDecode

pytestmark = [pytest.mark.unit]


def _field(valid=True, first=True, nextfieldoffset=None):
    return SimpleNamespace(
        valid=valid, isFirstField=first, readloc=0, nextfieldoffset=nextfieldoffset
    )


class _Chain(AnchoredPipeline):
    """Just enough decoder for _advance_chain: decodefield plays back a
    scripted list of (field, offset) results and records its calls."""

    def __init__(self, results):
        self._results = list(results)
        self.calls = []
        self.fdoffset = 1000
        self.mtf_level = 1
        self._chain_prev = None
        self._chain_last = None
        self._chain_settled = None
        self.prepared_with = []

    def prepare_field_decode(self, settled):
        self.prepared_with.append(settled)

    def decodefield(self, start, mtf_level, prevfield=None, initphase=False,
                    wide=None, trust_window=False):
        self.calls.append(
            SimpleNamespace(start=start, prevfield=prevfield, wide=wide,
                            trust_window=trust_window)
        )
        return self._results.pop(0)


def test_pipeline_options_switch_off_the_laserdisc_only_stages():
    given = {"threads": 4, "process_demod": True}

    options = AnchoredPipeline.pipeline_options(given)

    assert options["auto_deemp"] is False
    assert options["chroma_dg"] is False
    assert options["process_demod"] is False
    assert options["threads"] == 4
    assert given == {"threads": 4, "process_demod": True}


class _Pool:
    def __init__(self):
        self.shut_down = False

    def shutdown(self, wait=True):
        self.shut_down = True


def _set_up(overlap_stage2=False, threaded=True):
    decoder = AnchoredPipeline()
    decoder.overlap_stage2 = overlap_stage2
    decoder.system = "NTSC"
    decoder.rf = SimpleNamespace(
        blocklen=32768, blockcut=1024, blockcut_end=1024, linelen=2542
    )
    decoder._stage2_pool = pool = _Pool() if threaded else None
    decoder.pipeline_warm = False

    decoder.setup_pipeline()
    return decoder, pool


def test_setup_pipeline_fits_ld_decodes_pipeline_to_a_tape_decoder():
    decoder, pool = _set_up()

    # Block sizes follow the decoder's own rf.
    assert decoder.blocksize == 32768
    assert decoder.demod_blocksize == 32768 - 2048
    # Fields are committed one at a time.
    assert decoder._pipeline_depth == 1
    assert decoder._stage2_pool is None
    assert pool.shut_down
    # Demodulation runs ahead from the first field.
    assert decoder.pipeline_warm is True
    # ld-decode's read windows are left alone.
    assert not hasattr(decoder, "readlen")
    # Every field's metadata is kept for the .tbc.json.
    assert isinstance(decoder.fieldinfo, FieldInfoJson)


def test_a_decoder_that_allows_it_runs_stage_2_beside_the_next_stage_1():
    decoder, ld_decodes_pool = _set_up(overlap_stage2=True)

    # Two fields in flight, and one thread so stage 2 stays in field order.
    assert decoder._pipeline_depth == 2
    assert ld_decodes_pool.shut_down
    assert decoder._stage2_pool._max_workers == 1
    decoder._stage2_pool.shutdown()


def test_no_stage_2_thread_when_ld_decode_was_not_using_threads():
    decoder, _ = _set_up(overlap_stage2=True, threaded=False)

    assert decoder._pipeline_depth == 1
    assert decoder._stage2_pool is None


class TestAdvanceChain:
    def test_anchors_each_field_to_the_last(self):
        first, second = _field(), _field(first=False)
        chain = _Chain([(first, 500), (second, 600)])

        entry = chain._advance_chain()
        assert entry["f"] is first
        assert entry["start"] == 1000
        assert entry["independent"] is False
        assert chain.fdoffset == 1500

        entry = chain._advance_chain()
        assert entry["f"] is second
        assert chain.calls[1].prevfield is first
        assert chain.calls[1].start == 1500

    def test_hands_over_the_field_two_back_before_each_decode(self):
        # The newest field whose stage 2 cannot still be running. A bad
        # field in between does not move it on.
        a, b, c = _field(), _field(first=False), _field()
        chain = _Chain([(a, 500), (b, 500), (_field(valid=False), 100), (c, 500)])

        for _ in range(3):
            chain._advance_chain()

        assert chain.prepared_with == [None, None, a]

    def test_reads_wide_only_without_an_anchor_and_never_independent(self):
        chain = _Chain([(_field(), 500), (_field(), 500)])
        chain._advance_chain()
        chain._advance_chain()

        assert [call.wide for call in chain.calls] == [True, False]
        assert not any(call.trust_window for call in chain.calls)

    # The skip can point backwards: a field starting too late in the window
    # is read again from just before it.
    @pytest.mark.parametrize("skip", [300, -9083])
    def test_skips_an_invalid_field_by_decodefields_offset_and_drops_the_anchor(
        self, skip
    ):
        good = _field()
        chain = _Chain([(_field(valid=False, nextfieldoffset=2560), skip), (good, 500)])
        chain._chain_prev = _field()

        entry = chain._advance_chain()

        assert entry["f"] is good
        assert entry["start"] == 1000 + skip
        assert chain.calls[1].prevfield is None
        assert [call.wide for call in chain.calls] == [False, True]
        assert chain.fdoffset == 1000 + skip + 500

    def test_returns_none_at_the_end_of_the_input(self):
        chain = _Chain([(None, None)])

        assert chain._advance_chain() is None
        assert chain.fdoffset == 1000


class _Calibrating(AnchoredPipeline):
    def __init__(self, adjusts):
        self._adjusts = adjusts

    def _adjust_agc(self, f, redo):
        return self._adjusts


# How many redos a field gets is LDdecode's to cap, so moved levels ask for
# one however many there have been.
@pytest.mark.parametrize("moved, redos", [(False, 0), (True, 0), (True, 1)])
def test_calibrate_asks_for_a_redo_whenever_the_levels_moved(moved, redos):
    assert _Calibrating(moved).calibrate(_field(), {}, redos) is moved


class _Committing:
    """The decoder state VHSDecode.commit_field touches."""

    commit_field = VHSDecode.commit_field

    def __init__(self, metadata):
        self._metadata = list(metadata)
        self.fname_out = "out"
        self.fieldinfo = []
        self.lastvalidfield = {False: None, True: None}
        self.lastFieldWritten = None
        self.fields_written = 0
        self.written = []

    def buildmetadata(self, f):
        return self._metadata.pop(0)

    def writeout(self, dataset):
        self.written.append(dataset[0])
        self.fieldinfo.append(dataset[1])
        self.fields_written += 1


class TestCommitField:
    def test_writes_nothing_before_a_first_field(self):
        decoder = _Committing([])

        decoder.commit_field(_field(first=False), "picture", None)

        assert decoder.written == []

    def test_writes_a_field(self):
        decoder = _Committing([({"n": 1}, False, True)])
        field = _field()

        decoder.commit_field(field, "picture", None)

        assert decoder.written == [field]
        assert decoder.lastFieldWritten == (0, field.readloc)

    def test_dropped_field_is_not_written_or_kept(self):
        decoder = _Committing([({"n": 1}, False, True), ({"n": 2}, False, False)])
        first, dropped = _field(), _field()
        decoder.commit_field(first, "picture", None)

        decoder.commit_field(dropped, "picture", None)

        assert decoder.written == [first]
        assert decoder.lastvalidfield[True][0] is first

    def test_repeated_field_order_writes_the_last_pair_again(self):
        decoder = _Committing([
            ({"n": 1}, False, True),
            ({"n": 2}, False, True),
            ({"n": 3}, True, True),
        ])
        first, second, repeat = _field(), _field(first=False), _field(first=False)
        decoder.commit_field(first, "picture", None)
        decoder.commit_field(second, "picture", None)

        decoder.commit_field(repeat, "picture", None)

        assert decoder.written == [first, second, first, repeat]


def test_field_info_json_reads_back_the_latest_and_hands_each_over_once():
    info = FieldInfoJson()
    for n in range(5):
        info.append({"seqNo": n})

    assert len(info) == 5
    assert info[-1] == {"seqNo": 4}
    assert info[-2] == {"seqNo": 3}

    assert [f["seqNo"] for f in info.read()] == [0, 1, 2, 3, 4]
    info.append({"seqNo": 5})
    assert [f["seqNo"] for f in info.read()] == [5]
    assert info.read() == []


def test_no_json_before_a_field_has_decoded():
    decoder = SimpleNamespace(
        analog_audio=0,
        fieldinfo=FieldInfoJson(),
        fieldstack=[None, None, None, None],
        version="branch:commit",
    )

    assert build_json_base(decoder) is None
