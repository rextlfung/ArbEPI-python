# CLAUDE.md: `postprocess/`

Design notes for `postprocess/`, loaded when working in this folder. The documentation
site shows these sections by heading (`docs/design_*.md`), so keep the headings
in step with those markers. Repository-wide rules are in the root `CLAUDE.md`.

### `postprocess/` -- operations on `recon/` output before `analyze/` (prototype, 2026-10-15)

User-facing documentation is `postprocess/README.md`. Named for being
recon-centric (user's wording: confusing, but it fits this repo). First and so
far only feature: inter-frame rigid-body motion correction, requested as FSL
MCFLIRT without making FSL a dependency, so `postprocess/motion.py` has two
backends behind one result type: MCFLIRT when `mcflirt` is found (PATH,
`$FSLDIR/bin`, `~/fsl/bin`; `/home/rexfung/fsl` is installed but not on PATH),
else a scipy implementation (the same fallback pattern as `analyze/mask.py`'s
`bet`/`brainextractor`). FSL supplies transforms only; resampling is ours so
both agree and complex data works. Alternatives looked at: nipy `SpaceTimeRealign`
(pure Python, 2.6 MB wheel, last release 2024), SimpleITK (53 MB wheel),
antspyx (22 MB); a ~200-line scipy registration was enough and adds no
dependency (`uv sync --extra analyze`, no new extra). Gotchas, both measured:
FSL's matrices need no x-flip with a negative-x affine (det < 0 means FSL
uses voxel x size directly); trilinear interpolation inside the cost biases
rotations by ~0.6 deg. Estimation is on magnitude; the transforms are applied
to `X_recon` and every `X` component.

Brain mask (2026-10-22, `postprocess/brainmask.py`, `--brain-mask-from`): BET
on the first deGRE echo, applied to the motion-corrected series. Why the deGRE:
`bet` on the EPI temporal mean (coil shading, no skull contrast) returned
4184 cm3 at 2.4 mm on 20261006tap; the deGRE's first echo has anatomical
contrast and is on the EPI grid, and the same file on 20261006tap gives
1964 cm3 (still generous). Why registered: the deGRE is acquired minutes
before the EPI, so the skull-stripped deGRE is rigidly registered (`flirt`,
normalized mutual information, rotations limited to +-15 deg) to the mean of
the corrected series and the mask moved with that transform, nearest-neighbour;
checked on synthetic heads only (a 7.2 mm shift is recovered to ~0.4 mm),
not yet on real data. The matrix's translation is not the head's
displacement (it is measured from the grid origin, so rotation adds to it),
hence `mask_shift_mm`, the shift at the mask's centre of mass, for the printout.
As for `mcflirt`, the images use the negative-x affine (det < 0) so FSL needs
no x flip. The mask is applied at this stage, not inside `analyze/`, so every
reconstruction of a session is masked the same way; `analyze/` takes the saved
`_brain_mask.nii.gz` through its existing NIfTI-mask path.
