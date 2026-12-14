# CLAUDE.md: `analyze/`

Design notes for `analyze/`, loaded when working in this folder. The documentation
site shows these sections by heading (`docs/design_*.md`), so keep the headings
in step with those markers. Repository-wide rules are in the root `CLAUDE.md`.

### `analyze/` -- task activation maps (GLM t-scores) from reconstructions

User-facing documentation is `analyze/README.md`; this section keeps the
design decisions. Added 2026-10-09 (user request: maps on real data, as in
`../fmri-analysis`, the Julia successor to `fmri-analysis-matlab`), as its own
package rather than in `simulate_fmri/`, whose `analysis.py` had the only GLM
and was a misnomer for real data. Its data flow is `recon/`'s
`<name>_recon.h5` -> `<name>_<scale>_{t,psc}.nii.gz`; it needs no torch and
runs in the main `.venv` (`uv sync --extra analyze`).

- **One GLM, one HRF, one DCT.** `analyze/glm.py`'s `fit_glm`,
  `analyze/design.py`'s `canonical_hrf`/`hrf_integral`/`dct_matrix` are the
  single copies; `analyze/score.py`'s `_glm`/`_dct` and
  `simulate_fmri/task.py` call them. A "low-band" GLM (the fit restricted to
  DCT components below 0.15 Hz, `glm.low_band`/`fit_glm(basis=)`, with its own
  degrees of freedom) and everything built on it -- `analysis.t_map`/
  `t_threshold`, the scorer's `_t_lowband`/`false_pos_frac_lowband`, and the
  demo notebook's activation-map, ROC and test-retest sections -- was removed
  2026-10-13 (user: confusing; nothing in the literature goes by that name).
  `analyze/` never low-passed the data and prewhitens instead.
- **AR(1) prewhitening, SPM style, not full SPM.** One coefficient pooled over
  voxels (pooled lag-1 autocorrelation of unit-variance GLS residuals,
  iterated), exact Prais-Winsten whitening, dof = nt - rank. SPM12 fits AR(1)
  plus white noise by ReML; FSL FILM is per-voxel. Calibration is tested on
  synthetic AR(1) noise (`tests/test_analyze_glm.py`), not on these
  reconstructions: whether AR(1) is adequate for a regularized recon's
  residuals is the open question `simulate_fmri/` raised (its plain GLM
  flagged 34-37% of non-task brain), so check `rho` and a null region before
  trusting thresholds on a new reconstruction.
- **No z-scores** (removed 2026-12-09, user decision): the z maps were the t
  maps put through `Phi^-1(F_t(.; dof))`, so they added nothing, and the user
  does not want z-score claims made from this data. Maps, `analyze.report` and
  its thresholds are in t. `analyze.report` reads only the t, psc and mask
  NIfTIs, so it also runs on analysis folders written before the change.
- **DCT drift terms are on by default** (128 s, SPM's high-pass), constant and
  linear trend only with `drift_cutoff_s=None`. Run length matters: a run
  under ~64 s gets no drift terms.
- **Brain mask**: FSL `bet` if on PATH, else `brainextractor` (pure-Python
  BET, Python >= 3.11, so its extra is marker-gated: the 3.10
  `.venv-preprocessing` still resolves). A phantom needs `--mask threshold` or a
  file. Not checked against FSL's output on real data.
- **Per-scale maps** (user request, to test a global/local low-rank
  background/foreground separation): a component of `--reg mslr` is analyzed
  as `Re(X_s conj(phi))`, phi the phase of the summed image's temporal mean,
  not `|X_s|`, which rectifies the near-zero-mean dynamic scale. Percent
  change is relative to the summed image's mean for every scale. Scale order is
  the order of `recon.sense --patch`; the file does not record patch sizes.
- **`compare.py`** analyzes several files with one design and the first
  file's brain mask, on one threshold (p < 0.001 uncorrected of the first
  series' dof), so a panel that shows less shows less. Top-n% voxels are
  selected on the first series by default (same voxels in every line).
  `analyze_recon(keep_series=True)` keeps the masked series (percent of the
  summed image's mean) for it.
- **`score.py`** (`python -m analyze.score <truth> <recon>`; moved from
  `recon/testbed.py` 2026-10-13) scores a reconstruction against a `truth`
  group: error, fluctuation in/out of band, per-ROI activation amplitude,
  t, leakage, false-positive
  fraction and edge sharpness, on magnitudes after one global scale. It
  shares `fit_glm` and `dct_matrix` with the rest of the package, and
  `simulate_fmri/from_real.py` imports `object_masks` from it, so the ROI
  placement and the scorer's object definitions cannot drift apart. Its tests
  (`tests/test_analyze_score.py`) write a synthetic truth file directly and
  need no torch; the builder's are `tests/test_simulate_fmri_from_real.py`.
- **Not done**: motion regressors (none estimated), per-voxel AR, cluster
  correction.
