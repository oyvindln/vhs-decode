"""The heterodyne a field's burst lock gets does not depend on how far the
field before it has got with retuning the chroma AFC."""

from types import SimpleNamespace

import numpy as np
import pytest

from vhsdecode.addons.chromaAFC import ChromaAFC
from vhsdecode.process import VHSDecode

pytestmark = [pytest.mark.unit]


def _afc(heterodyne):
    afc = ChromaAFC.__new__(ChromaAFC)
    afc.chroma_heterodyne = heterodyne
    afc.latchChromaHet()
    return afc


def test_latch_takes_the_current_heterodyne_or_the_one_given():
    current, older = np.zeros(4), np.ones(4)
    afc = _afc(current)
    assert afc.getLatchedChromaHet() is current

    afc.latchChromaHet(older)

    assert afc.getLatchedChromaHet() is older
    assert afc.getChromaHet() is current


def test_burst_lock_gets_the_heterodyne_the_settled_field_left():
    left_by_settled, retuned_since = np.ones(4), np.zeros(4)
    decoder = SimpleNamespace(rf=SimpleNamespace(chroma_afc=_afc(retuned_since)))
    settled = SimpleNamespace(chroma_heterodyne_out=left_by_settled)

    VHSDecode.prepare_field_decode(decoder, settled)

    assert decoder.rf.chroma_afc.getLatchedChromaHet() is left_by_settled


def test_first_fields_lock_against_the_afc_as_it_starts():
    start = np.ones(4)
    decoder = SimpleNamespace(rf=SimpleNamespace(chroma_afc=_afc(start)))

    VHSDecode.prepare_field_decode(decoder, None)

    assert decoder.rf.chroma_afc.getLatchedChromaHet() is start
