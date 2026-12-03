"""What every sequence generator does at its end (timing check, FOV/Name
definitions, writing the .seq), and scan_info.mat access.
"""

import os

import hdf5storage
import pypulseq as pp

from lib.mask2epi import max_blip_steps
from params import Params


def scan_info_path(params: Params) -> str:
    return os.path.join(params.output_dir, 'scan_info.mat')


def _describe(err) -> str:
    """One line of pypulseq's check_timing report."""
    try:
        return (f'block {err.block}: {err.event} {err.field} = {err.value:.6g} '
                f'({err.error_type}, {err.raster})')
    except AttributeError:
        return str(err)


class TimingCheckError(RuntimeError):
    """A sequence failed pypulseq's timing check, so its .seq was not written. The
    sequence itself is `seq`, to inspect: plot.plotting.plot_timing_error(e.seq,
    e.report) draws the first failing block, e.seq.plot(time_range=...) any part;
    `report` is check_timing's listing."""

    def __init__(self, seqname: str, report, seq: pp.Sequence):
        self.seqname, self.report, self.seq = seqname, report, seq
        report = list(report)
        listing = '\n'.join(_describe(r) for r in report[:10])
        more = f'\n... ({len(report)} in all)' if len(report) > 10 else ''
        super().__init__(
            f'{seqname}: the timing check failed, so {seqname}.seq was not written. The sequence '
            'is this exception\'s `seq`, to plot or inspect (`except TimingCheckError as e: '
            f'plot.plotting.plot_timing_error(e.seq, e.report)`). First errors:\n{listing}{more}'
        )


def finalize_sequence(
    seq: pp.Sequence, params: Params, seqname: str, fov, write: bool = True, verbose: bool = True
) -> bool:
    """check_timing (printing the verdict), set the FOV and Name definitions and write
    `<output_dir>/<seqname>.seq`. Returns whether the timing check passed; with
    write=True a failed check raises TimingCheckError instead of writing the file."""
    ok, error_report = seq.check_timing()
    if verbose:
        print('Timing check passed successfully' if ok else 'Timing check failed!')
    seq.set_definition('FOV', fov)
    seq.set_definition('Name', seqname)
    if write and not ok:
        raise TimingCheckError(seqname, error_report, seq)
    if write:
        os.makedirs(params.output_dir, exist_ok=True)
        seq.write(os.path.join(params.output_dir, f'{seqname}.seq'))
    return ok


def patch_scan_info(params: Params, updates: dict, hint: str) -> bool:
    """Overwrite just the keys of `updates` in scan_info.mat (hdf5storage.savemat's
    default truncate_existing=False updates them in place, leaving what
    sequences/ArbEPI.py wrote untouched). main.py always runs generate_arbepi
    (which creates the file) first, but the GRE generators can also be called
    standalone: with no file the patch is skipped, not an error, and `hint`
    says what that costs. Returns whether it was written."""
    fn = scan_info_path(params)
    if not os.path.exists(fn):
        print(f"  '{fn}' not found -- {hint}")
        return False
    hdf5storage.savemat(fn, updates, fmt='7.3')
    return True


def load_blip_steps(params: Params):
    """(max_ky_step, max_kz_step) of the schedule sequences/ArbEPI.py saved, which
    size the readout gradients EPIcal and noise must match. scan_info.mat is
    MATLAB v7.3 (HDF5), which scipy.io.loadmat cannot read, so this is
    hdf5storage. Index base doesn't matter: only consecutive-echo differences
    are used."""
    fn = scan_info_path(params)
    if not os.path.exists(fn):
        raise FileNotFoundError(
            f"'{fn}' not found: run generate_arbepi(omegas, params) first, with the same "
            "output_dir (it writes scan_info.mat, which EPIcal and noise read)."
        )
    return max_blip_steps(hdf5storage.loadmat(fn)['schedules'])
