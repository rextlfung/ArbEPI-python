"""Generate all 4 sequences for an ArbEPI scan session.

Ported from ../ArbEPI/main.m. Edit params.py to configure the experiment,
then run this script. Sequences are written to the output/ directory.

Order matters: generate_arbepi must run first because generate_epical and
generate_noise load scan_info.mat that it produces, and generate_degre must
run after it so its scan_info.mat TE_degre patch (see generate_degre's
docstring) takes effect -- so generate_degre runs last.
"""

import argparse
import os

from lib.seq_io import TimingCheckError
from params import load_params
from sample.gen_sampling_masks import resolve_omegas
from sequences.ArbEPI import generate_arbepi
from sequences.deGRE import generate_degre
from sequences.EPIcal import generate_epical
from sequences.meGRE import generate_megre
from sequences.noise import generate_noise


def main(export_ge: bool = False, plot: bool = False, gre: str = 'degre'):
    params = load_params()

    # 1. Sampling masks and main EPI sequence. resolve_omegas returns
    # params.custom_omegas when params.custom_mask_path points at a
    # collaborator-provided mask (see README's "Using custom ky-kz-t
    # sampling masks" section); otherwise it falls back to this repo's own
    # gen_sampling_masks, using params.R/sampling_method and params.seed
    # (0 by default -- reproducible mask, every PNS/timing number quoted in
    # lib/CLAUDE.md/README is seed-dependent; None gives a fresh, unseeded mask
    # each run).
    try:
        omegas = resolve_omegas(params)
        generate_arbepi(omegas, params)

        # 2. Calibration sequence (ghost correction + receiver gain)
        generate_epical(params)

        # 3. Noise prescan (noise covariance)
        generate_noise(params)

        # 4. deGRE: dual-echo gradient echo reference (sensitivity maps + B0 field
        # map). Last, not because 2/3 depend on it, but so its scan_info.mat
        # TE_degre patch (see generate_degre's docstring) runs after
        # generate_arbepi has created that file.
        # --gre megre swaps it for the 20-echo monopolar multi-echo GRE
        # (sequences/meGRE.py, 2.4 mm like the EPI), which patches the same
        # scan_info.mat keys; its output is meGRE.seq/.pge, and the archive is
        # still passed to preprocess/ as fn_gre.
        if gre == 'megre':
            generate_megre(params)
        else:
            generate_degre(params)

    except TimingCheckError as e:
        # Nothing invalid is written; draw where it went wrong instead.
        from plot.plotting import plot_timing_error

        fn = os.path.join(params.output_dir, f'{e.seqname}_timing_error.png')
        plot_timing_error(e.seq, e.report).savefig(fn, dpi=100)
        raise SystemExit(f'{e}\nPlot of the first failing block: {fn}') from e

    if plot:
        # Diagnostic sampling-mask/trajectory/PSF plots — see plot_last_run.py.
        # Written before GE export (only depends on scan_info.mat/ArbEPI.seq,
        # both already on disk by this point) so they're available even if
        # export_ge fails below.
        from plot.plot_last_run import plot_last_run

        plot_last_run(params)

    if export_ge:
        from ge.ge_export import check_all_ge_feasibility, export_to_ge

        seq_paths = {
            name: os.path.join(params.output_dir, f'{name}.seq')
            for name in ('ArbEPI', 'EPIcal', 'noise', 'meGRE' if gre == 'megre' else 'deGRE')
        }

        # Check all four sequences for GE hardware/PNS/acoustic-resonance
        # feasibility before writing any .pge file, so an infeasible
        # sequence is caught up front rather than after several full
        # exports have already run. Reuse each loaded Sequence + report in
        # the export pass below instead of re-reading and re-checking --
        # neither is cheap on a large sequence like ArbEPI.seq.
        # check_all_ge_feasibility evaluates all four before raising once,
        # so every infeasible sequence is reported, not just the first.
        checked = check_all_ge_feasibility(seq_paths, params)

        for name, seq_path in seq_paths.items():
            seq, report = checked[name]
            export_to_ge(
                seq_path, os.path.join(params.output_dir, name), params, seq=seq, report=report,
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--ge', action='store_true', dest='export_ge',
        help='also export each sequence to GE .pge format (see ge/ge_export.py)',
    )
    parser.add_argument(
        '--plot', action='store_true',
        help='also write diagnostic sampling-mask/trajectory/PSF plots (see plot_last_run.py)',
    )
    parser.add_argument(
        '--gre', choices=('degre', 'megre'), default='degre',
        help="calibration GRE for maps: dual-echo 3 mm 'degre' (default) or "
             "20-echo 2.4 mm monopolar 'megre' (sequences/meGRE.py)",
    )
    args = parser.parse_args()
    main(export_ge=args.export_ge, plot=args.plot, gre=args.gre)
