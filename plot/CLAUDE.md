# CLAUDE.md: `plot/`

Design notes for `plot/`, loaded when working in this folder. The documentation
site shows these sections by heading (`docs/design_*.md`), so keep the headings
in step with those markers. Repository-wide rules are in the root `CLAUDE.md`.

### `plot/`

- **Plotting** (`plot/plotting.py`): static, non-interactive matplotlib
  equivalents of the sampling-mask/trajectory/PSF plots. The interactive
  scroll/slider mask viewer from the MATLAB repo is not ported — no
  algorithmic content worth preserving there. `plot_one_tr` is an
  exception: it's a thin wrapper around pypulseq's own
  `Sequence.plot(stacked=True, time_range=...)` for a single-TR snippet
  (resized taller + `tight_layout()`'d, since the default stacked-plot
  figure size is too short for 6 rows and leaves labels overlapping) —
  not a reimplementation, just parameterized correctly. `plot_sampling_mask`/
  `plot_psf`/`plot_trajectory` all take an optional `frame_idx` to select
  one frame out of a multi-frame array; `plot_trajectory`'s per-frame case
  exact-slices `k_traj_adc` (`Sequence.calculate_kspace()` has no
  per-frame breakdown) rather than the fine continuous line — see that
  function's docstring for why (a sub-sequence block-extraction approach
  was tried and abandoned after finding an unexplained ~16-22 m^-1
  discrepancy on the readout axis). `plot_trajectory`'s per-frame case also
  marks each shot's first ADC sample (a black-edged dot, same size as the
  rest) so where each echo train actually begins is visible at a glance —
  most informative for `mask2epi_radial`, where starts scatter around the
  spoke ends rather than clustering near one corner of k-space like
  `mask2epi_laminar`'s raster order. `plot/plot_last_run.py` drives all
  five plotting functions (including `plot_pns_one_tr`) against the most recent `output/` run and is
  wired into `main.py --plot`, which now runs *before* the `--ge` export
  step (both independently depend only on `scan_info.mat`/`ArbEPI.seq`, not
  on each other) so the diagnostic plots are still written even if `--ge`
  fails. `demo.ipynb` (repo root) is `main.py` step by step with these
  same plots shown inline, plus a second `'laminar'` build (into
  `output/laminar/`) for a radial-vs-laminar comparison and the `--ge`
  feasibility check; its saved outputs are from the shipped defaults, so
  re-run it (`uv run --with nbconvert --with ipykernel jupyter nbconvert
  --to notebook --execute --inplace demo.ipynb`) after changes that
  alter the plots. Its section 2 builds and loads a custom mask. It replaced README's old Demo section and its static
  `docs/demo/` images.
