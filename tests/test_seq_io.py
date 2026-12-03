"""lib/seq_io.finalize_sequence: a sequence that fails the timing check is not
written, and the error carries it for inspection and plotting."""

import os

import pypulseq as pp
import pytest

from lib.seq_io import TimingCheckError, finalize_sequence
from params import load_params


def _off_raster_sequence():
    seq = pp.Sequence()
    seq.add_block(pp.make_delay(1e-3))
    seq.add_block(pp.make_delay(3.3e-6))  # not a multiple of the 10 us block raster
    seq.add_block(pp.make_delay(1e-3))
    return seq


def test_failed_timing_check_writes_nothing_and_carries_the_sequence(tmp_path):
    params = load_params(output_dir=str(tmp_path))
    seq = _off_raster_sequence()
    with pytest.raises(TimingCheckError, match='bad.seq was not written') as e:
        finalize_sequence(seq, params, 'bad', params.fov)
    assert not os.path.exists(tmp_path / 'bad.seq')
    assert e.value.seq is seq and e.value.seqname == 'bad'
    assert 'block 2' in str(e.value)

    pytest.importorskip('matplotlib')
    from plot.plotting import plot_timing_error

    fig = plot_timing_error(e.value.seq, e.value.report)
    assert 'block 2' in fig._suptitle.get_text()


def test_write_false_only_reports(tmp_path):
    params = load_params(output_dir=str(tmp_path))
    assert finalize_sequence(_off_raster_sequence(), params, 'bad', params.fov, write=False) is False
