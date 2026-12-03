# Review findings backlog

Working to-do list of open code-review findings for this repo, meant to be
worked through locally with Claude Code. This file is the canonical home
for the backlog; it was split out from CLAUDE.md's "Open TODOs" section
(items 1-102, five review passes between 2026-08-31 and 2026-09-02) so the
list can grow without CLAUDE.md itself becoming unwieldy. CLAUDE.md's
Architecture section still has the authoritative design documentation this
list assumes as background.

**Conventions** (carried over from the CLAUDE.md history): **[measured]**
= reproduced by running the code (or by arithmetic on shapes the code
fixes), with the number quoted. **[verify]** = suspicious, but needs a
judgement call against the reference implementation before acting.

**Numbering**: items are never renumbered or reused, even once fixed or
closed -- source files and this document cross-reference each other by
item number. New findings continue from the highest number below. When an
item is fixed, mark it `[x]` in place (don't delete it) so the reference
stays resolvable; a closed-as-not-a-bug item stays listed with a note
explaining the disposition.

**Provenance**: items 1-102 were found across five prior review passes
(2026-08-31 through 2026-09-02, recorded in CLAUDE.md's git history) and
migrated here unchanged in substance -- only the pass-by-pass narrative
framing ("re-confirmed this pass", baseline deltas per pass, etc.) was
trimmed, since this file tracks current status rather than a chronological
log. Every migrated item was re-verified against the tree at `da32cfc`
(this file's origin commit) before migration: `git diff db66ee2 HEAD
--stat` shows only CLAUDE.md itself changed since the last source commit
(`8f0936a`), so every still-open item's cited code is exactly as
described below. Items 103+ are new findings from the review pass that
created this file (2026-09-03, against `da32cfc`). Items 107-118 are new
findings from a later pass (2026-09-04, against `b16098b`) that also
re-verified every item above still marked `[x]`: all 106 were confirmed
still resolved against the current tree (no source file changed between
`da32cfc` and `b16098b` except CLAUDE.md's own doc cleanup and one
docs-plus-11-line-comment addition, `b16098b`), so nothing needed
reopening. Items 119-124 are new findings from a later pass (2026-09-05,
against `1870671`) that also re-verified every item 107-118 against the
current tree: no source file changed between `b16098b` and `1870671`
except this doc itself, so all twelve were confirmed still open exactly
as described (none needed closing). Items 125-130 are new findings from
a later pass (2026-09-06, against `fb48c22`) that also re-verified every
item 107-124 against the current tree: no source file changed between
`1870671` and `fb48c22` except this doc itself, so all eighteen were
confirmed still open exactly as described (none needed closing). Items
131-135 are new findings from a later pass (2026-09-07, against
`30ea2c7`) that also re-verified every item 107-130 against the current
tree: no source file changed between `fb48c22` and `30ea2c7` except this
doc itself, so all twenty-four were confirmed still open exactly as
described (none needed closing). Items 136-145 are new findings from a
later pass (2026-09-08, against `6915245`) that also re-verified every
item 107-135 against the current tree: `git diff 30ea2c7 HEAD --stat`
shows only this doc itself changed between `30ea2c7` and `6915245`
(items 131-135 were added in that span, doc-only), so all thirty-five
were confirmed still open exactly as described (none needed closing).
This pass split the review across six parallel subagents (`ge/`;
`lib/`+`sequences/`+`params.py`/`scanners.py`/`main.py`;
`sample/`+`plot/`; `preprocessing/`; `recon/`; a dedicated
docs-vs-code consistency sweep), each briefed on the open items in its
scope to avoid duplication; every new finding below was independently
re-verified against the live tree (not just trusted from the subagent's
report) before being recorded here, including a from-scratch
reproduction of item 136's sampling bug and item 137's trigger-detection
bug. Items 147-159 are new findings from a later pass (2026-09-09,
against `b369ba7`) that also re-verified every item 107-146 against the
current tree: `git diff 6915245 HEAD --stat` shows `CLAUDE.md`,
`README.md`, `main.py`, `params.py`, `plot/plotting.py`,
`sample/caipi_sample.py`, `sample/external_mask.py`,
`sample/gen_sampling_masks.py`, and several test files changed in that
span (a "Simplify user-facing config" reorg of `params.py`/README, a
generalization of the top-level sampling-mask flow to accept
collaborator-provided masks, and a rewrite of `caipi_sample.py`'s
`balanced_factors`), alongside this doc itself (items 136-146 were added
there) -- none of those changed files are cited by any item 107-146's own
file:line citations, so all forty were confirmed still open exactly as
described (none needed closing). This pass split the review across four
parallel subagents (`sample/`+`plot/`;
`params.py`/`main.py`/`scanners.py`+README/CLAUDE.md consistency;
`ge/`+`lib/`+`sequences/`; `preprocessing/`+`recon/`), each briefed on
the open items already tracked in its scope plus an explicit note to
scrutinize the recently-changed, least-reviewed code first; every new
finding below was independently re-verified against the live tree (not
just trusted from the subagent's report) before being recorded here,
including a from-scratch reproduction of item 147's `caipi_sample`
regression and item 150's `noise.py` timing shortfall. Items 160-165 are
new findings from a later pass (2026-09-10, against `a393863`) that also
re-verified every item 107-145 against the current tree: `git diff
b369ba7 HEAD --stat` shows `ge/read_pge.py`, `ge/seq2ceq.py`, `params.py`,
`plot/compare_readout_pns.py`, `plot/plotting.py`,
`preprocessing/gre_diagnostics.py`, `preprocessing/run_b0map.py`,
`sample/caipi_sample.py`, `sample/ticaipi_sample.py`, `scanners.py`,
`sequences/noise.py`, and several test files changed in that span (items
127/147-159's fixes), alongside this doc itself -- of the still-open
107-145 items, all were confirmed still open with unchanged substance
except: item 116 (closed, superseded -- item 147's `balanced_factors`
restriction made `ticaipi_sample`'s own divisibility guard unreachable via
the public API, so the regression test it asked for can no longer
exercise that code path; the equivalent invariant is already covered by
item 147's own `test_balanced_factors_raises_when_no_factor_pair_divides`),
item 143 (closed -- its own baseline-correction action was already
complete when logged, and this pass confirmed no other file, including
CLAUDE.md, carries the misattributed claim it warned a future reader
about), item 121 (still open, citation updated -- `plot_pns_one_tr` now
spans `plotting.py:286-342` after `plot_one_tr`'s item 127/149 fix added
lines above it), item 130 (still open, citation updated --
`run_b0map.py`'s per-sequence try/except now spans lines 105-162 after
item 151's fix widened it), and item 133 (still open, citation updated --
`gre_diagnostics.py`'s `fn_gre` path line moved from `:34` to `:39` after
item 152's docstring expansion). This pass split the review across four
parallel subagents with the same scope split as the previous pass
(`sample/`+`plot/`; `ge/`+`lib/`+`sequences/`+`params.py`/`main.py`/
`scanners.py`+docs; `preprocessing/`; `recon/`), each re-verifying its
assigned open items against the live tree (not just re-reading this file)
before reporting, and independently hunting for new findings in its
scope; six survived independent re-verification and are recorded below,
the rest (several test-coverage-gap candidates that overlapped existing
items, and one low-confidence/unmeasured hypothesis about
`run_b0_recon.py` rebuilding its encoding operator twice) were judged
either duplicates or not solid enough to record. Items 166-168 are new
findings from a later pass (2026-09-11, against `772e40d`) that also
re-verified the state of the tree since the previous pass: `git diff
a393863 HEAD --stat` shows only `docs/review-findings.md` (items 160-165,
added by the previous pass) and one new test,
`tests/test_arbepi_kx_oversamples_when_nyquist_rate_exceeds_max_grad`
(`tests/test_trajectory_matches_schedule.py`, a pure regression-test
addition with no production-code change) changed in that span -- so every
still-open item's cited code is exactly as it was when last verified, and
none needed re-checking line-by-line; this pass instead spent its budget
entirely on hunting for new findings. Split across four parallel
subagents with the same scope as the previous two passes (`sample/`+
`plot/`; `ge/`+`lib/`+`sequences/`; `preprocessing/`; `recon/`+
`params.py`/`main.py`/`scanners.py`+docs), each independently re-verifying
its assigned scope's open items were still accurately described (not just
trusting this file) before hunting for anything new; three findings
survived independent reproduction against the live tree (recorded as
items 166-168 below) and are recorded in the section their content best
matches (all three landed in Correctness) rather than strictly by which
subagent found them. One subagent (`recon/`+top-level) found nothing new
after checking several specific hypotheses that all turned out to already
be covered or to check out as correct; one candidate from another
subagent (a latent `gz_ss.delay` negative-delay risk, item 168) was kept
despite being "not live today" -- the same disposition as items 45/107's
sibling 122 -- since it's a real, reproducible code gap with no test or
guard, not a stylistic nitpick. Items 169-180 are new findings from a
later pass (2026-09-12, against `0510ce8`) that also re-verified every
item 107-168 against the current tree: `git diff 772e40d HEAD --stat`
shows `ge/coppe.py`, `lib/make_spoilers.py`, `lib/mask2epi.py`,
`params.py`, `preprocessing/config.py`, `preprocessing/preprocess.py`,
`preprocessing/smaps.py`, `sequences/ArbEPI.py`, `sequences/EPIcal.py`,
and two test files changed in that span -- a gradient-spoiler redesign
(area now expressed as cycles/voxel, varied per shot, with a new
gx-residual cancellation term), `mask2epi_radial`'s golden-angle-based
echo-train start-direction flip, an RF-spoiling phase increment change
from 117 to 115.4 degrees, a `ge/coppe.py` fix for a silently-failing SSH
hop, and `preprocessing/smaps.py`'s new sensitivity-map edge smoothing --
alongside this doc itself. Every item citing an unchanged file was
confirmed still accurate; items 117, 132, 133, 138, 139, 140, 141, and 142
needed citation and/or substance updates (applied in place below) since
their cited code moved or its surrounding behavior changed by these
commits. This pass split the review across four parallel subagents
(`lib/`+`sequences/`+`params.py`'s spoiler/golden-angle changes;
`preprocessing/`'s smaps changes; `ge/coppe.py`'s SSH fix; `recon/`,
untouched this round, a lighter re-verification-plus-hunt pass), each
re-verifying its assigned open items against the live tree before hunting
for anything new; eleven of their findings survived independent
verification and are recorded as items 170-180 below. Item 169 (a real TE-
feasibility regression in the shipped default config, caused by the
golden-angle change increasing the worst-case ky blip step from 37 to 39
samples) was found and verified directly in this pass's own synthesis
step, not by a subagent, after a fresh `main.py --ge` build surfaced a new
`calc_te_tr_delays` warning no prior baseline had reported; confirmed by
reproducing `max_blip_steps` with `_golden_angle_flip_start` forced off
(37) vs. on (39) against the same seed-0 schedules. Items 181-187 are new
findings from a later pass (2026-09-13, against `91ddd31`) that also
re-verified the state of the tree since the previous pass: `git diff
0510ce8 HEAD --stat` shows only `docs/review-findings.md` itself changed
in that span (items 169-180, added by the previous pass) -- the source
tree is byte-for-byte identical to what that pass reviewed, confirmed
again by a fresh `uv run ruff check .` (29 errors, all `E501`), `uv run
pytest` (143 passed/15 skipped plain, 209 passed/5 skipped with
`preprocessing`+`recon` extras, 34 passed for `tests/test_recon_*.py`
alone), and a fresh `main.py --ge` build (identical peak-PNS/acoustics
numbers and the identical item-169 TE-feasibility warning) all matching
the previous pass's baseline exactly -- so no still-open item needed
re-verification against changed code this pass; the entire budget went
into hunting for new findings. Split across four parallel subagents with
the same scope as the previous several passes (`sample/`+`plot/`;
`ge/`+`lib/`+`sequences/`+`params.py`/`main.py`/`scanners.py`;
`preprocessing/`; `recon/`), each confirming its assigned scope's open
items were unchanged before hunting for anything new; seven findings
survived independent re-verification against the live tree (not just
trusted from each subagent's own report -- every one below was re-checked
by direct code reading and, where executable, a fresh reproduction) and
are recorded as items 181-187 below. Also sharpened item 115's own
citation: one of its supporting sub-claims ("no test file... imports
`plot.plotting` at all") went stale after `tests/test_plotting.py` was
added for items 127/149, though that item's substantive finding -- none of
the actual plotting *functions* are tested -- remains fully open. Item 188
is a new finding from a later pass (2026-09-14, against `fc300a0`) that
also re-verified every item 107-187 against the current tree: `git diff
91ddd31 HEAD --stat` shows only `docs/review-findings.md` itself changed in
that span (items 181-187, added by the previous pass) -- the source tree is
byte-for-byte identical to what that pass reviewed, confirmed again by a
fresh `uv run ruff check .` (29 errors, all `E501`), `uv run pytest` (143
passed/15 skipped plain, 209 passed/5 skipped with `preprocessing`+`recon`
extras, 34 passed for `tests/test_recon_*.py` alone), and a fresh `main.py
--ge` build (identical peak-PNS/acoustics numbers and the identical
item-169 TE-feasibility warning) all matching the previous pass's baseline
exactly. Split across four parallel subagents with the same scope as the
previous several passes (`sample/`+`plot/`; `ge/`+`lib/`+`sequences/`+
`params.py`/`main.py`/`scanners.py`; `preprocessing/`; `recon/`), each
independently re-verifying its assigned open items against the live tree
(not just trusting this file) before hunting for anything new. Three of the
four subagents (`ge/`+`lib/`+`sequences/`+`params.py`/`main.py`/
`scanners.py`; `preprocessing/`; `recon/`) confirmed every one of their
assigned open items unchanged and found nothing new that survived their own
verification bar -- expected at this point given how many prior passes have
already combed this exact scope at high rigor (matching the 2026-09-11
pass's own precedent for a clean "nothing new" result). The `preprocessing/`
subagent's one candidate finding, a third untracked instance of item 133's
cache-path-duplication pattern (`<seqname>_b0map.h5`, independently
hand-built in `run_b0map.py:76`/`gre_diagnostics.py:40`), survived
independent re-verification and is recorded as item 188 below. The
`sample/`+`plot/` subagent confirmed all eight of its assigned open
items unchanged, found no new findings, but while re-running item 136's own
reproduction methodology found that one of its two reported mechanisms
needed a substantive correction: mechanism (b) (the calibration-disc
seed-stall) reproduced precisely, with a sharper root-cause confirmation
than originally reported (frame 3's raw pre-crop mask sums to exactly
`n_calib`, confirming zero points were placed beyond the calibration disc),
but mechanism (a) (the claimed "~2% every single run" unfiltered-fill leak)
did not reproduce across 100 independent trials in this environment and has
been downgraded to `[verify]`/unconfirmed in place below, rather than
re-reported as newly measured -- this is a correction to an existing item,
not a new finding, so it isn't separately numbered. Item 110 also needed a
one-line citation update (write site shifted from `:413` to `:414`).
Items 189-191 are new findings from a later pass (2026-09-15, against
`255bdf8`) that also re-verified every item 107-188 against the current
tree: `git diff fc300a0 HEAD --stat` shows `preprocessing/config.py`,
`preprocessing/julia/b0map.jl`, `preprocessing/preprocess.py`,
`preprocessing/run_b0map.py`, `preprocessing/run_cg_sense.py`,
`preprocessing/run_recon_sigpy.py`, `preprocessing/smaps.py` (heavily
rewritten, +208/-lines), and two test files changed in that span --
`PreprocessingConfig.threshold_mask` (default 0.2) was renamed to `crop`
(default 0.95, now a single eigenvalue threshold shared between sigpy's
EspiritCalib and `process_smaps`'s object mask, itself the fix for a
previously-tracked two-thresholds-fighting bug), `preprocess.py` gained
gzip compression on `ksp_epi_zf`, and `smaps.py` gained masked Gaussian
re-smoothing helpers, GPU device auto-selection, and a post-resize
re-mask step while dropping a now-redundant pre-resize mask -- alongside
this doc itself. Every item citing only the unchanged files (ge/, lib/,
sequences/, sample/, plot/, recon/, params.py, scanners.py,
main.py -- byte-identical since the last several passes, reconfirmed
again this pass by a fresh `uv run ruff check .` (29 errors, all
`E501`), `uv run pytest` (143 passed/15 skipped plain, 209 passed/5
skipped with `preprocessing`+`recon` extras, 34 passed for
`tests/test_recon_*.py` alone), and a fresh `main.py --ge` build
(identical peak-PNS/acoustics numbers and the identical item-169
TE-feasibility warning)) needed no re-verification. Items 110, 117, 139,
141, 175, and 178 needed citation-only updates (line numbers shifted by
the `smaps.py`/`config.py`/`preprocess.py` changes, substance unchanged
in every case); items 161, 174, 183, and 188 were confirmed fully
unchanged (their cited lines fall outside the diff's actual edits).
Item 177 was closed as superseded -- the specific numbered comments it
quoted (`# 1. Eigenvalue support mask...`, `# 2+3. Crop
z...interpolate...`) no longer exist in `smaps.py` after the crop/mask
rewrite removed the step they partly labeled -- and item 192 records the
differently-shaped inconsistency the rewrite left behind (a single
orphaned `# 4. Normalize` with no `1`/`2`/`3` above it). This pass split
its budget across two parallel subagents: one focused entirely on
re-verifying the items above against the actual `preprocessing/` diff and
hunting for new findings there (items 189-190 plus the item 177/192
disposition), the other doing a lighter fresh-eyes hunt across the
unchanged areas per the established rotation (found one new
documentation gap, item 191, plus confirmation that several other
specific hypotheses it traced -- a README `--plot` file-list omission, a
spoiler off-by-one, a `calc_te_tr_delays` missing term, missing
`write_ceq`/`read_pge` coverage -- were all already-tracked duplicates,
not new). Every finding below was independently re-verified against the
live tree (not just trusted from either subagent's report) before being
recorded. Items 196-202 are new findings from a later pass (2026-09-16,
against `4e23f9a`) that also re-verified every item 107-195 against the
current tree: `git diff 255bdf8 HEAD --stat` shows `CLAUDE.md`,
`lib/readout_from_params.py`, `main.py`, `params.py`, two brand-new files
(`preprocessing/lowres_calib_recon.py`, `preprocessing/r2star_map.py`),
`recon/operators_b0.py`, `recon/reconstruct.py`, `recon/run_b0_recon.py`,
`sample/pd_sample.py`, `sequences/ArbEPI.py`, `sequences/deGRE.py`, and
three test files changed in that span (item 194/195's acoustic-resonance
dwell-selection and calibration-sizing fixes, a default-protocol switch to
"ABCD" at 2.4mm iso/90x90x60/R=6/TE=30ms, deGRE now generated last, and a
generalization of B0 correction to a complex off-resonance+T2* field),
alongside this doc itself (items 193-195, added in the same commit range
as the code fixes they close). Items 119, 124, 133, 135, 138, 140, 163,
164, and 167 needed citation-only updates (line numbers shifted by these
changes, substance unchanged in every case); item 136's mechanism (b) is
now resolved (closed as 136(b), fixed by `fa9078d`'s seed-rejection fix)
while mechanism (a) remains open/unconfirmed as 136(a); item 169 was
closed as no longer live -- not a code fix, but the default-protocol
switch to a much smaller matrix means today's shipped default no longer
triggers the TE-feasibility warning the item described, though the
underlying golden-angle mechanism it flagged is confirmed still present
in a smaller, currently-harmless form. This pass split its budget across
four parallel subagents with the same scope as the previous several
passes (`sample/`+`plot/`; `ge/`+`lib/`+`sequences/`+`params.py`/
`main.py`/`scanners.py`; `preprocessing/`; `recon/`), each re-verifying
its assigned open items against the live tree before hunting for anything
new, with explicit instruction to give the newly-changed/newly-added code
(especially the two new `preprocessing/` files and the rewritten
`recon/operators_b0.py` complex-field generalization) the heaviest
scrutiny. Seven findings survived independent re-verification against the
live tree (not just trusted from each subagent's report) and are recorded
as items 196-202 below; the `recon/` subagent's pass over the rewritten
B0/R2* code found it consistent with CLAUDE.md's documented sign
convention and end-to-end parameter threading, so no new findings were
recorded there despite the size of that rewrite. Items 204-212 are new
findings from a later, automated pass (2026-09-17, against `e5f58a2`) that
also re-verified every item 107-203 against the current tree: `git diff
14b03e5 HEAD --stat` shows `CLAUDE.md`, `preprocessing/gre_diagnostics.py`,
`preprocessing/grid_resize.py`, `preprocessing/preprocess.py`,
`preprocessing/run_b0map.py`, `preprocessing/smaps.py` (substantially
rewritten again -- `load_smaps` now derives compressed smaps by projecting
a single uncompressed-coil ESPIRiT calibration through `cc_matrix` instead
of two independent calibrations), a brand-new file (`recon/cg_sense_b0.py`,
232 lines, "add B0-informed CG-SENSE reconstruction"), six files moved from
`preprocessing/` into `recon/` (`recon_frames.py`, `run_cg_sense.py`,
`run_rss.py`, `run_recon_sigpy.py`, `recon_sigpy.py`,
`lowres_calib_recon.py`), and several test files changed/added in that
span, alongside this doc itself (items 196-202, added in the prior commit).
`ge/`, `lib/`, `sequences/`, `sample/`, `plot/`, `params.py`,
`main.py`, and `scanners.py` are confirmed byte-identical to the tree the
previous pass reviewed (`git diff 4e23f9a HEAD --stat -- ge/ lib/
sequences/ params.py main.py scanners.py` produces no output), so every
item citing only those files needed no re-verification beyond a
representative spot check. This pass split its budget across four parallel
subagents with the same scope as the previous several passes
(`sample/`+`plot/`; `ge/`+`lib/`+`sequences/`+`params.py`/`main.py`/
`scanners.py`; `preprocessing/`, briefed to give the `smaps.py`/
`grid_resize.py` rewrite the heaviest scrutiny; `recon/`, briefed to give
the brand-new `cg_sense_b0.py` the heaviest scrutiny), each re-verifying
its assigned open items against the live tree before hunting for anything
new. Nine findings survived independent verification and are recorded as
items 204-212 below. Item 136(a) (the `crop_corner=True` exact-fill-leak
hypothesis) was substantially strengthened, not just re-verified: a third
reproduction attempt succeeded via direct instrumentation on small grids
(<=40x30) at both extreme and realistic acceleration factors -- see that
item's updated text. Item 199's claim that both `recon/lowres_calib_recon.py`
and `preprocessing/r2star_map.py` share the same live-risk `_ift3` copy was
narrowed: `r2star_map.py`'s copy is safe by construction (its result is
always `np.abs()`'d before use), only `lowres_calib_recon.py`'s is a live
risk. Items 110, 117, 128, 132, 133, 140, 141, 161, 167, 174, 175, 178, 182,
186, 188, 189, 190, 192, 199, 200, and 202 needed citation-only updates
(line numbers shifted by the `smaps.py`/`preprocess.py` rewrite and/or a
path-prefix change from the `preprocessing/` -> `recon/` file moves,
substance unchanged in every case); items 114, 118, 160, and 166 needed
citation-only updates from unrelated README/`params.py`/`ArbEPI.py`
line drift. `uv run ruff check .` now reports **32 errors** (31 `E501` + 1
new `I001`), up from 29 (all `E501`) -- entirely attributable to the new
`recon/cg_sense_b0.py` (unsorted imports plus two new over-length lines),
not a regression anywhere else in the tree. Items 214-217 are new findings
from a later, automated pass (2026-09-18, against `aefe126`) that also
re-verified every item 107-213 against the current tree: `git diff e5f58a2
HEAD --stat` shows `preprocessing/r2star_map.py`, five new/changed files
under `recon/` (`hdf5_chunked_io.py`, `lowres_calib_recon.py`,
`lowres_calib_recon_b0.py`, `lowres_calib_recon_b0complex.py`,
`lowres_temporal_stability.py`, `reconstruct.py`), and one new test file
(`tests/test_recon_hdf5_chunked_io.py`) changed in that span -- a
memory-blowup fix for the calibration-region reconstructions (crop during
the HDF5 read instead of after, closed in this backlog as item 213, added
directly by commit `dbb3e87` rather than an automated pass) plus a
B0-corrected and a complex-field (phase + magnitude / T2*) variant of the
low-res calibration reconstruction and a temporal-stability diagnostic
comparing them, alongside this doc itself (items 204-212, added in the
prior commit, and items 200/211/213, added directly by commit `dbb3e87`
outside the automated-pass process -- see that commit for item 213's full
writeup). `ge/`, `lib/`, `sequences/`, `sample/`, `plot/`, `params.py`,
`main.py`, and `scanners.py` are confirmed byte-identical to the tree the
previous pass reviewed (`git diff e5f58a2 HEAD --stat -- ge/ lib/
sequences/ sample/ plot/ params.py main.py scanners.py` produces no
output), so every item citing only those files needed no re-verification
beyond a representative spot check, and the whole-sequence feasibility
table below is carried forward unchanged (not re-measured, since nothing
that determines it changed). This pass's budget went entirely into
re-verifying `recon/`'s own already-open items against the diff (items
131, 124, 135, and 199 needed citation updates from line drift introduced
by item 213's `_load_array`/`_load_chunked` consolidation into the new
`recon/hdf5_chunked_io.py`; item 201 closed as resolved -- the file it
flagged as absent-without-a-qualifier now genuinely exists, added by this
same span's `aefe126`; item 202 broadened to cover three more new,
zero-test-coverage siblings) and hunting for new findings in the new/
changed code, rather than a full four-subagent sweep (the diff was small
and concentrated entirely in `recon/`, unlike every prior pass). Four
findings survived independent verification and are recorded as items
214-217 below: item 214 (a wrong item-number cross-reference, "204"
instead of "213", copy-pasted into three sites before the very next
commit got it right in a fourth), item 215 (CLAUDE.md and four source
files describing `recon/lowres_calib_recon_b0complex.py` as existing only
on an unmerged branch, now stale since a real file of that name/path
landed on this branch in the same span -- a broader version of what item
201 caught in its one `r2star_map.py` instance before the file existed at
all), item 216 (a genuinely reproduced flaky test in
`tests/test_recon_operators_b0.py`, caught by running its test file
seven times in a row and observing one failure with no code change in
between, traced to an unseeded `torch.rand()` call amid an otherwise fully
seeded file), and item 217 (an undocumented, likely-inert smaps
re-normalization inconsistency between `lowres_calib_recon.py` and its two
new B0-corrected siblings).

Items 220-221 are new findings from a later pass (2026-09-19, against
`ddb962a`) that also re-verified all 80 items open at the start of this
pass (107-135, 137-142, 144, 160-167, 170-175, 178-192, 196-199, 202,
205-212, 216-219) against the current tree, via five parallel agents (three
covering disjoint slices of the 80 open items, two hunting for new findings
in recently-changed code and in `ge/`/`sample/`/`lib/`/`recon/` areas not
covered by the other prior passes' most recent citations). None of the 80
were found fixed or mistaken -- every one is still open and substantively
unchanged, though twelve (130, 133, 140, 141, 142, 166, 167, 172, 179, 181,
190, 197, 219) needed citation corrections from line drift or file moves in
the intervening commits (item 138's spoiler fix, `run_mslr_local.py`'s
absence from this checkout, `recon/hdf5_chunked_io.py`'s split from
`reconstruct.py`, etc. -- see each item's own updated bracket note for the
specific correction). Item 220 (a wrong backlog cross-reference, "item 63"
instead of "item 168", introduced by the very commit that resolved item
168) and item 221 (a low-severity redundant-recomputation conciseness
finding in the new `recon/lowres_temporal_stability.py`) are the only two
new findings that survived independent verification this pass -- both
agents doing fresh-finding hunts independently concluded the six files
touched since the last pass (`lib/make_excitation_pulse.py`, `params.py`,
`plot/plotting.py`, `sequences/ArbEPI.py`, `sequences/EPIcal.py`,
`sequences/deGRE.py`) and the four less-recently-reviewed areas
(`ge/`, `sample/`, most of `lib/`, most of `recon/`) are otherwise in
good shape, with several independently-rederived candidate bugs turning
out to already be tracked (items 107, 126, 133, 136(a)/196, 170, 197, 198,
199, 202) -- itself a useful cross-check that those citations are accurate.
The fixes for items 121, 125, 138, 168, 176, and 204 (landed in this same
span) were each individually re-verified against their write-ups and found
fully correct, with no gaps or partial fixes.

Item 222 is a new finding from a later, automated pass (2026-09-20, against
`30aa40e`). No source file changed between `ddb962a` and `30aa40e` -- the
only commit in between is `30aa40e` itself, this doc's own previous
automated-pass commit -- so this pass's re-verification of every item open
at its start (107-135, 137-142, 144, 160-167, 170-175, 178-192, 196-199,
202, 205-212, 214-221) rested on the fact that the code they describe is
byte-for-byte the tree the immediately preceding pass already re-verified
against, not a fresh independent re-read of all 83 open items line by line; two
parallel subagents (one covering `ge/`+`lib/`+`sequences/`+`params.py`/
`scanners.py`/`main.py`+`sample/`+`plot/`, one covering
`preprocessing/`+`recon/`) each spot-checked a representative sample of
their scope's open items against current source (12 and 5 items
respectively, all confirmed still open and substantively unchanged) and
hunted for new findings across their full scope. The `ge/`+`lib/`+
`sequences/` subagent found no new findings after a full line-by-line pass
(every candidate issue it traced led back to an existing item). The
`preprocessing/`+`recon/` subagent's hunt produced one new finding, item
222 (`run_b0map.py`/`r2star_map.py` never re-masking after a cubic-spline
grid resize, unlike the identical, already-fixed case in `smaps.py`'s
`process_smaps`), independently re-verified against the live tree
(including a standalone reproduction of the spline-leakage magnitude via
`resize_to_epi_grid` itself, and confirming `recon/operators_b0.py`
applies no masking of its own) before being recorded here, not just
trusted from the subagent's report. `uv run ruff check .` (33 errors) and
all three `pytest` configurations (154/17, 192/12, 231/5) reproduced
exactly the previous pass's counts with no drift, and the whole-sequence
feasibility table was re-measured and found within the same run-to-run
noise band as the previous pass (see below) -- consistent with no code
having changed since the last pass.

Item 223 is a new finding from a later, automated pass (2026-09-21, against
`b89cc43`). `git diff 30aa40e HEAD --stat` shows only `docs/review-
findings.md` itself changed since the previous pass (item 222's own
addition) -- no production source file has changed since `30aa40e`, so
this pass's re-verification rested on the same "byte-for-byte unchanged"
basis the previous pass documented, not a fresh line-by-line re-read of
every open item. Four parallel subagents ran with the full four-way scope
split used by most earlier passes (`sample/`+`plot/`; `ge/`+`lib/`+
`sequences/`+`params.py`/`main.py`/`scanners.py`; `preprocessing/`;
`recon/`), each spot-checking a representative sample of its scope's open
items against current source before hunting for anything new. The
`ge/`+`lib/`+`sequences/` subagent re-verified seven open items (107, 122,
126, 142, 170, 181, 220) with no drift and found nothing new after a full
read of `main.py`, `scanners.py`, `params.py`, `ge/blocks.py`, `ge/pns.py`,
`ge/acoustics.py`, `ge/writeceq.py`, and `lib/calc_te_tr_delays.py`. The
`sample/`+`plot/` subagent re-verified every open item in its scope
(118, 136(a), 160, 166, 187, 196, 115, 185) plus every closed item's fix,
found one citation drift (item 118, corrected in place below), and no new
findings. The `recon/` subagent re-verified essentially every open item
citing `recon/` (109, 131, 132, 133, 140, 163, 164, 167, 182, 186, 199,
202, 207, 208, 210, 211, 212, 214, 215, 216, 217, 218, 219, 221) with no
drift except item 165 (corrected in place below -- its own citation had
already gone stale before the 2026-09-17 pass that last touched it, missed
by every "citation updated" note since), and found no new findings after
specifically checking B0/R2* sign-convention consistency across all three
`lowres_calib_recon_b0*.py` variants, whether item 216's unseeded-
`torch.rand()` flakiness pattern recurs elsewhere (found three more
unseeded call sites, all judged not live-flaky since their assertions are
insensitive to which mask is drawn), and whether item 202's
zero-test-coverage pattern or item 221's redundant-recomputation pattern
have any new siblings (none found). The `preprocessing/` subagent
re-verified twelve open items (108, 110, 120, 178, 189, 192, 199, 205,
206, 209, 210, 222) with no drift, and its hunt (specifically for a fifth
FFT-shift-pairing copy, a new masking-after-resize gap beyond item 222,
and a new cache-path-duplication site -- none of which turned up anything
new) produced one new finding, item 223 (`run_b0map.py` has no
caching/skip logic for its own primary output, unlike every sibling
cacheable artifact in this pipeline), independently re-verified against
the live tree (confirmed no `os.path.exists(output_path)` check anywhere
in the function, and compared directly against `preprocess.py`'s own
`*_valid`/checkpoint patterns) before being recorded here, not just
trusted from the subagent's report. `uv run ruff check .` (33 errors) and
all three `pytest` configurations (154/17, 192/12, 231/5) reproduced
exactly the previous pass's counts with no drift, and the whole-sequence
feasibility table was re-measured and found within the same run-to-run
noise band as the previous pass (see below) -- consistent with no code
having changed since the last pass.

Items 224-230 are new findings from a later, automated pass (2026-09-22,
against `9eaee07`). `git diff b89cc43 HEAD --stat` shows a large span this
time: `recon/` was restructured from 25 files down to 7 flat modules
(commits `581d220`..`df31c63` -- `reconstruct.py` renamed to `mslr.py`
and absorbed `solvers.py`/`lowrank.py`/`save_result.py`; `operators_b0.py`
merged into `operators.py`; `sigpy_b0.py`+`sigpy_recon.py` merged into
`L1-wavelet_TV_B0_SENSE.py`; `run_b0_recon.py`+`run_mslr_local.py`+
`cg_sense_b0.py` merged into `run_recon.py`; the four
`lowres_calib_recon*.py`/`lowres_temporal_stability.py` files merged into
`lowres_calib.py`; `sweep_time_segments.py`+`benchmark_b0_cost.py`+
`validate_against_mslr.py` merged into `analysis.py`; `recon_frames.py`/
`run_rss.py`/`run_cg_sense.py`/`run_recon_sigpy.py`/`recon_sigpy.py`
deleted outright, not merged), plus a smaller `preprocessing/epi_gridding.py`
absolute-scale fix (commit `a1567ff`) and minor changes to `cg_sense.py`/
`gre_diagnostics.py`/`grid_resize.py`/`nifti_io.py`/`oephase.py`/
`preprocess.py`/`r2star_map.py`/`run_b0map.py`/`smaps.py`, alongside
substantial `CLAUDE.md`/`README.md` rewrites documenting the restructuring
and `docs/review-findings.md` itself (items 222/223, added by the previous
two passes). `ge/`, `lib/`, `sequences/`, `sample/`, `plot/`,
`params.py`, `main.py`, and `scanners.py` are confirmed byte-identical to
the tree the previous pass reviewed. This pass split its budget across
three parallel subagents given the shape of the diff: one dedicated
entirely to re-verifying every open item citing `recon/` (39 items) and
hunting for new findings in the restructured modules; one dedicated to
every open item citing `preprocessing/` (36 items, 19 overlapping the
`recon/` agent's scope for cross-checking) plus hunting there; and one
covering the remaining 28 open items (`ge/`/`lib/`/`sequences/`/
`sample/`/`plot/`/`params.py`/`scanners.py`/`main.py`, confirmed
unchanged) plus a dedicated CLAUDE.md/README.md-vs-code consistency sweep
and a fresh `ruff`/`pytest`/`--ge` baseline run. Every item update and new
finding below was independently re-verified against the live tree before
being recorded (including a direct `git show`/diff check of the pre-merge
source for item 226's garbled-docstring finding, and a direct
`--continue-on-collection-errors` pytest reproduction for item 224's
CUDA-assert finding), not just trusted from a subagent's report; the
`ruff`/plain-`pytest` counts in the baseline below were independently
re-run a second time by this pass's synthesis step and matched exactly.
Of the ~90 open items touched, four were closed as superseded (128, 132,
167, 182 -- all solely about `recon/recon_frames.py`, deleted outright in
the consolidation with no successor) and three as resolved (207, 208, 215
-- all documentation gaps the consolidation's own doc rewrite happened to
fix); item 205 was narrowed rather than closed (commit `ffcb97a` fixed
its `load_smaps()`/`run_b0map()` half, `preprocess.py`'s STEP 3 half
remains open); item 91 (previously closed) was found to have silently
regressed when `recon/run_rss.py` was deleted out from under its fix, and
is annotated in place (kept `[x]`, per this file's own "closed items stay
marked" convention) rather than reopened, with the live regression tracked
under item 199. The remaining ~80 items needed citation/substance updates
ranging from trivial line-number drift to full file-path rewrites (most of
the `recon/`-citing items, since old filenames like `reconstruct.py`/
`operators_b0.py`/`run_b0_recon.py` no longer exist anywhere in the tree).
Seven new findings survived independent verification and are recorded as
items 224-230 above/below (by category): a real, reproduced test/tooling
regression (224, a module-level CUDA assert now breaks `recon.run_recon`
imports and two tests on any CPU-only machine); a README `preprocessing/`
tree gap (225, independently found by two of the three subagents and
merged into one item here); a garbled merge-time docstring in
`recon/L1-wavelet_TV_B0_SENSE.py` (226); an overstated test-coverage claim
in `preprocessing/epi_gridding.py`'s docstring (227); a stale
`pyproject.toml` comment plus an incomplete CLAUDE.md dependency list for
the `recon` extra's new `sigpy` dependency (228); three straggler
unqualified references to files the consolidation deleted (229); and a
test-coverage gap for `load_smaps()`'s new `zero_pad_z` parameter (230).
Items 231-246 are new findings from a later pass (2026-09-23, against
`8826101`) that also re-verified every item 107-230 against the current
tree: `git diff 9eaee07 HEAD --stat` shows only this doc itself changed in
that span (items 224-230 were added there), so every still-open item's
cited code is exactly as described -- none needed reopening or
substance changes, beyond the two closures below. This pass split the
review across four parallel subagents, each briefed on the open items
already tracked in its scope (`ge/`+`lib/`+`sequences/`+`params.py`/
`scanners.py`/`main.py`; `sample/`+`plot/`; `preprocessing/`;
`recon/`, the last one also asked to scrutinize the recent 25-module ->
7-module consolidation for merge artifacts specifically); every new
finding below was independently re-verified against the live tree (not
just trusted from the subagent's report) before being recorded here,
including a from-scratch reproduction of item 231's `--r2star`
`zero_pad_z` gap, item 234's checkpoint-resume `KeyError`, item 235's
dict-comprehension short-circuit, item 236's `NaN`-coercion, and item
243's empirical claim that `apply_whitening` doesn't promote dtype (run
directly against this repo's own `preprocessing/coils.py` under `uv run`).
Sixteen new findings survived independent verification and are recorded
as items 231-246 above/below (by category): four real, reproduced
correctness bugs in `recon/run_recon.py` (231, `--r2star` crashes when
the EPI z-FOV exceeds deGRE's; 232, `validate()` no longer matches its
own cited Julia reference now that `run_recon` defaults to normalized
noise; 233, `main_mslr_local` has no legacy-file fallback for `omegas`
unlike its two siblings) plus one in `preprocessing/preprocess.py` (234,
a checkpoint left mid-pre-allocation by an interrupted run crashes the
resume path with a raw `KeyError`); a `main.py` `--ge` pre-check that
only ever surfaces the first of up to four infeasible sequences despite
its own comment (235); a validation gap in
`sample/external_mask.py:44`'s bare `.astype(bool)` cast, which
silently accepts `NaN`/negative/fractional values as sampled points
(236); seven consistency findings, mostly stale numbers/references
surviving the 2026-09-15 ABCD-protocol switch and the `recon/`
consolidation (237–241, 243) plus an extension of item 160's citation
list (242); and three conciseness findings (244, duplicated per-shot
spoiler logic between `sequences/ArbEPI.py`/`EPIcal.py`; 245, a dead
re-clamp in `sample/pd_sample.py`; 246, seven dead fields on
`PreprocessingConfig`). Two items were closed this pass, both without any
code change: item 179 (superseded -- its cited file,
`recon/sweep_time_segments.py`, no longer exists anywhere in the tree,
deleted by the `recon/` consolidation; its content and its own stale-`L=6`
problem now live in `recon/analysis.py`'s `sweep` subcommand, already
tracked by item 112) and a self-correction to item 199's own "Fix"
paragraph (its old fix direction, "import the shared `_ift3` from
`recon.run_rss`," cited a file the same item's own body already
documents as deleted -- corrected in place to point at a real current
fix direction rather than a self-contradiction; item 199 itself stays
open). Items 247-250 are new findings from a later pass (2026-09-24,
against `66a6c4d`): `git diff 9eaee07 HEAD --stat` shows only this doc
itself changed since the previous pass's source snapshot (items 231-246
were added there, doc-only) -- no source file in the repo has changed at
all since `9eaee07`, so every still-open item's citations were already
confirmed accurate as of the previous pass and did not need re-checking
line by line this pass; this pass's budget instead went entirely to
hunting for new findings, split across the same four parallel subagents
as recent passes (`ge/`+`lib/`+`sequences/`+`params.py`/`scanners.py`/
`main.py`; `sample/`+`plot/`; `preprocessing/`; `recon/`), each
briefed on the open items already tracked in its scope and told
explicitly not to re-verify them, only to hunt for new ones; every
candidate finding below was independently re-verified against the live
tree by this top-level pass (not just trusted from a subagent's report)
before being recorded, including a from-scratch reproduction of item
248's Poisson-disc seed-exclusion gap (163/200 seeded trials) and a
direct read confirming items 247/249/250's cited code. Four findings
survived: a real correctness bug in `sequences/deGRE.py`'s `te_min`
(247, the same `tr_min`-vs-`te_min` prephase-block-duration asymmetry
item 36 already fixed for `tr_min` alone, now found to persist in
`te_min`); a real correctness bug in `sample/pd_sample.py`'s
Poisson-disc core (248, inherited from upstream real sigpy 0.1.27 but
kept per this module's own established precedent of auditing and fixing
sigpy's algorithm rather than trusting it blindly); a CLI consistency gap
in `recon/run_recon.py`'s `_cli_mslr_ref` (249, missing the `--device`
flag its two siblings both have); and a conciseness/dead-code finding in
`preprocessing/cg_sense.py` (250, zero production callers anywhere in
the tree since its former caller was deleted by the `recon/`
consolidation). No items needed closing this pass.

## Current baseline (2026-09-28, against `fb87a39` plus that day's comment/test-only edits)

Everything below was re-measured directly on 2026-09-28; nothing is carried
forward from an earlier pass. The previous baseline (2026-09-24, against
`66a6c4d`) is in git history.

- `uv run ruff check .` (after `uv sync --extra test --extra lint`): **19
  errors, all `E501`** (down from 48; the `recon/`/`preprocess/`
  restructures removed every file behind the old `E402`/`recon/` hits).
  By file: `ge/check.py` (1), `ge/validate_against_matlab.py` (2),
  `ge/writeceq.py` (1), `lib/calc_te_tr_delays.py` (2),
  `lib/make_readout_grads.py` (2), `params.py` (1), `plot/plotting.py`
  (2), `sample/pd_sample.py` (1), `sequences/ArbEPI.py` (2),
  `sequences/EPIcal.py` (2), `sequences/noise.py` (1),
  `tests/test_gen_gaussian_pdf.py` (1), `tests/test_recon_regularizers.py`
  (1). `demo.ipynb` is clean.
- `pytest` per venv (`-p no:cacheprovider`, full suite each time):

  | venv | result | skips |
  |---|---|---|
  | `.venv` (Python 3.13, `test` + `lint` extras) | **162 passed, 13 skipped** | 13 import skips: `sigpy` (6 preprocess files), `nibabel` (2), `torch` (5 recon files) |
  | `.venv-preprocessing` (Python 3.10, GERecon) | **207 passed, 5 skipped** | 5 `torch` import skips (recon files) |
  | `.venv-recon` (Python 3.12, torch 2.13 + CUDA, RTX A6000; `julia` on PATH) | **269 passed, 0 skipped** | none |

  No failures or collection errors anywhere. Item 224 is resolved: the
  `recon/` restructure moved the `assert DEVICE == "cuda"` inside
  `recon/utils.py`'s `benchmark()`, so importing the module no longer
  needs a GPU (not re-run on a CPU-only machine).
- Whole-sequence feasibility (`ge.ge_export.check_ge_feasibility`, the
  check `main.py --ge` runs, on a full default-params build: GE_MR750,
  2.4 mm, 90x90x60, R=6, ETL=60, TE 30 ms, seed=0). Measured four times
  that day (`main.py`-equivalent builds and `demo.ipynb` runs); the range
  is the gradient-spoiler RNG, deliberately unseeded (item 176):

  | sequence | peak PNS | acoustics | max grad | max slew | max B1 |
  |---|---|---|---|---|---|
  | `ArbEPI.seq` | 69.4-70.2% | 0.0231 | 28.82-28.83 mT/m | 119.2 T/m/s | 0.0440 G |
  | `EPIcal.seq` | 64.0-65.1% | 0.0231 | 28.25-28.48 mT/m | 119.2 T/m/s | 0.0440 G |
  | `deGRE.seq` | 77.4% | 0.2556 | 49.76 mT/m | 174.3 T/m/s | 0.0583 G |
  | `noise.seq` | 0.0% | 0.0000 | 0.00 mT/m | 0.0 T/m/s | 0.0334 G |

  All `OK`; no `calc_te_tr_delays` warning, realized TE 30.00 ms, echo
  spacing 0.696 ms. `deGRE.seq` now has the least PNS margin of the four
  (2.6 percentage points), not `ArbEPI.seq`.
- **Changed since (2026-09-29, SLR fat-sat, item 255; one build, same
  params):** `ArbEPI.seq`/`EPIcal.seq` max B1 0.0440 → 0.0334 G (the
  Gaussian fat-sat was the B1 peak), peak PNS 69.9% / 66.4%, per-shot min
  TR 60.46 → 62.46 ms (+2 ms of fat-sat; 4.20 ms of slack left at the
  66.67 ms per-shot TR). Both still all `OK`, no `calc_te_tr_delays`
  warning, and both `.pge` exports run clean.
- **Changed since (2026-09-30, new default protocol; explicit user
  request):** EPI R=6 -> 10, ETL 60 -> 54 (10 shots of 54 = the 540-sample
  mask exactly), water excitation instead of fat-sat, spoilers 3-4 -> 2-6
  cycles/voxel, slews re-swept to `slew_derate` 120 and rise/fall/blip
  155/190/200 (CLAUDE.md's PNS history), `volume_tr` 1.0 -> 0.506 s
  (per-shot min TR 50.524 ms x 10; 119 frames; flip 15.9 deg). deGRE 2 ->
  3 mm (72 x 72 x 51, 216 x 216 x 153 mm), `TE_degre` [3.04, 5.27] ->
  [2.237, 4.474] ms, `TR_degre` 8 -> 5.70 ms, prephasers stretched to fill
  the TE1 padding, slew moved to `params.slew_degre` (175). Full builds
  (GE_MR750, seed=0, PNSwt [0.8, 1.0, 0.7]):

  | sequence | peak PNS | acoustics | max grad | max slew | max B1 |
  |---|---|---|---|---|---|
  | `ArbEPI.seq` | 78.9% | 0.088-0.093 | 27.37 mT/m | 196.6 T/m/s | 0.0359 G |
  | `EPIcal.seq` | 78.4% | 0.0929 | 27.18 mT/m | 188.8 T/m/s | 0.0359 G |
  | `deGRE.seq` | 79.2% | 0.2837 | 49.55 mT/m | 174.5 T/m/s | 0.0492 G |

  All `OK`; no `calc_te_tr_delays` warning, realized TE 30.00 ms (min TE
  18.67 ms), echo spacing 0.576 ms. ArbEPI's peak is the readout and
  doesn't depend on the spoiler draws (78.9% with every spoiler forced to
  6 cycles/voxel, and on two random builds). All three now sit within
  ~1 point of the 80% line, deGRE closest. Test suites: `.venv` 186
  passed/19 skipped, `.venv-recon` 252 passed/12 skipped, and the sigpy
  files in `.venv-preprocessing` 55 passed (all skips are import skips).

## Correctness

- [x] **8.** Closed as not-a-bug: `check_grad_acoustics`'s axis
  cross-product is a faithful port of `../ArbEPI/lib/check_grad_acoustics.m`'s
  identical loop structure, already documented with a comment in
  `ge/acoustics.py`. No code change.
- [x] **13.** Resolved by `30f7873`: `sequences/noise.py` now captures
  `sys.adc_dead_time` before zeroing `sys_seq`'s copy, so `pad_duration`
  adds the real dead time instead of always adding zero.
- [x] **36.** Resolved by `30f7873`: `sequences/deGRE.py`'s `tr_min` now
  takes `max()` over `gx_pre`/`gy_pre`/`gz_pre` and over
  `gx_spoil`/`gy_pre`/`gz_pre`, instead of charging the prephase/spoiler
  blocks only their x-axis gradient's duration.
- [x] **37.** Resolved by `30f7873`: `sequences/deGRE.py`'s `te_min` now
  uses the same `max(calc_duration(rf), calc_duration(gz_ss)) - (rf.delay
  + pp.calc_rf_center(rf)[0])` formula `lib/calc_te_tr_delays.py` uses,
  instead of the RF block's midpoint. Item 62 (ΔTE export precision) is a
  separate, not-yet-fixed follow-on that needs cross-module coordination
  with `sequences/ArbEPI.py`'s `scan_info.mat` writer.
- [x] **38.** Resolved: `test_arbepi_default_params_peak_pns_under_normal_mode_limit`
  now builds the full default-`Nframes` (30) sequence instead of
  `Nframes=1`, so it measures the real worst frame rather than frame 0.
  Chose "accept the full-build cost" over the other two options the item
  offered (picking `argmax` of per-frame blip steps, or parametrizing over
  several frames) -- simplest and matches the "real worst frame" guarantee
  exactly, and the cost is modest (~11s measured, not the ~5x pessimistic
  estimate the item guessed). Verified: peak PNS now measures 79.84%
  (frame 10), exactly matching CLAUDE.md's/this doc's recorded worst-frame
  number, and the test still passes under the 80% limit.
- [x] **39.** Resolved by `30f7873`: `resize_to_epi_grid` now raises
  (`np.allclose(fov_src[:2], fov[:2], rtol=1e-6, atol=1e-6)`) on an x/y FOV
  mismatch, matching the existing z check's strictness.
- [x] **40.** Resolved by `30f7873`: `preprocess()` now opens `mf` and
  calls `resume_start_frame(...)` inside the `try/finally`, so a short
  archive's `StopIteration` during resume both closes the handle and gets
  converted to the friendly `RuntimeError`.
- [x] **41.** Resolved by `30f7873`: `smaps.load_smaps` now compares the
  cached `Nvcoils` attr against the current `<seqname>_gre.h5`'s
  `ksp_gre.shape[-1]` before trusting the smaps cache, re-estimating on
  mismatch (falls back to trusting the cache only if the GRE file isn't
  available to check against).
- [x] **42.** Resolved by `30f7873`: `recon_frames.py` now wraps
  `min(cfg.Nframes, nframes_avail)` in `int()`.
- [x] **43.** Resolved by `30f7873`: `lib/trap4ge.py` now sets
  `gout.flat_area = gout.amplitude * gout.flat_time` after rescaling,
  alongside the existing `gout.area` update. Also resolves item 71's
  prerequisite for reverting item 17's `crt`.
- [x] **44.** Resolved: both `preprocessing/oephase.py`'s `epiphasecorrect`
  and `preprocessing/preprocess.py`'s `compute_oephase` now use the same
  standard `fftshift(ifft(ifftshift(.)))` / `fftshift(fft(ifftshift(.)))`
  centered-FFT pairing on axis 0 (ifftshift *before* the transform,
  fftshift after -- the textbook-correct one, not `epiphasecorrect`'s old
  fftshift-on-both-sides spelling or `compute_oephase`'s old mixed
  fftshift-in/ifftshift-out). Verified: for even `nx` this is numerically
  identical to the old code on both functions (fftshift == ifftshift
  there), so this repo's current `Nx=240` production behavior is
  unchanged. Added odd-`nx` coverage:
  `tests/test_preprocessing_oephase.py::test_epiphasecorrect_removes_odd_even_mismatch`
  is now parametrized over `nx in [64, 63]` (both pass) -- and its
  `_img_to_kspace`/`_kspace_to_img` test helpers were updated to the same
  standard convention, since the previous helpers only round-tripped
  correctly for even `nx` themselves. `compute_oephase`'s deliberate
  whole-array (not just axis-0) shift is unaffected by this change for any
  axis whose length isn't guaranteed even, since the other two axes are
  either averaged (`np.mean` over cal shots) or summed
  (`getoephase`'s per-coil accumulation) downstream -- both operations
  invariant to a circular reorder. `_center_out`'s odd-length trap in
  `lib/mask2epi.py` is unrelated (a different function, not touched).
  Items 64/91 (the other two spellings of this same convention question,
  in `run_rss.py`/`gre_diagnostics.py`) are tracked separately.
- [x] **45.** Closed as not live today: `check_seq_feasibility`'s
  bin-center `max_slew` sampling only under-reports ramps shorter than ~2
  gradient rasters, and this repo's POPE readout ramps are ~50 rasters
  (accurate today). Matches pypulseq's own `calc_pns.py` sampling
  convention, so not a plain bug either. Revisit if a future ramp design
  ever approaches the 1-2 raster range. No code change.
- [x] **61.** Resolved by `30f7873`: `sequences/deGRE.py` now calls
  `seq.set_definition('FOV', params.fov_degre)`. Confirmed in a fresh
  build: `output/deGRE.seq`'s `[DEFINITIONS]` now reads `FOV 0.216 0.216
  0.042`, matching the sequence's actual encoding.
- [x] **62.** Resolved: `sequences/deGRE.py` now derives `delay_te[1]`
  from `delay_te[0]` plus `round(dTE_prescribed / raster) * raster`
  (nearest raster multiple of the prescribed ΔTE) instead of ceiling each
  echo's delay independently against `te_min` -- guaranteeing the
  realized ΔTE is within half a raster step (2 us) of prescribed, vs. up
  to a full raster step (4 us) of drift possible with two independent
  ceils. `generate_degre` now also patches `scan_info.mat`'s `TE_degre`
  field with the realized (not prescribed) pair after
  `sequences/ArbEPI.py` writes it (`main.py` always runs `generate_arbepi`
  first; the patch is a no-op skip, not an error, if `scan_info.mat`
  doesn't exist yet, so `generate_degre` is still callable standalone) --
  fixes the 0.040% scale error `b0map.jl`'s ΔTE-based Hz conversion was
  carrying. CLAUDE.md's stale "deGRE doesn't touch scan_info.mat" claim
  updated to match. Verified end to end (`main.py --ge`, full build):
  `scan_info.mat`'s `TE_degre` reads `[3.040, 5.276]` ms (realized) after
  `deGRE.seq` builds, not `[3.0369, 5.2738]` ms (prescribed); all four
  sequences still build, pass timing checks, and pass GE feasibility.
  Caveat found while verifying: at this repo's actual current
  `te_min`/`TE_degre` values (post items 36/37's fixes), the old
  independent-ceil method happens to land on the same nearest-raster ΔTE
  as the new method by coincidence -- so this fix doesn't change the
  *currently exported* numbers for the default config, only the general
  case (confirmed by a 200k-trial sweep: ~25% of random `te_min`/`TE_degre`
  combinations diverge, and the new method is always at least as close to
  the prescribed ΔTE, provably within half a raster step vs. the old
  method's up-to-a-full-raster-step worst case).
- [x] **63.** Partially resolved by `30f7873`: `lib/make_readout_grads.py`'s
  comment now states what actually happens (blips can start up to 2
  samples before the ADC window closes) instead of the opposite. The
  functional rounding itself is unchanged (still `round`, not `floor`) --
  that's a real timing/coverage tradeoff (a slightly larger flat top),
  left as a deliberate choice for whoever wants to spend that margin, not
  applied here.
- [x] **64.** Resolved: `preprocessing/run_rss.py`'s `_ift3` docstring now
  states the convention is magnitude-/difference-safe (not
  shift-equivalent), names the odd `Nz_degre=21` case where it actually
  bites, and explains why both current consumers (`_rss_recon`'s `np.abs`,
  `b0map.jl`'s echo-difference) are immune. Left the FFT-shift spelling
  itself unchanged (switching to `ifftshift` was the other option offered
  by this item, but changing behavior wasn't necessary once the docstring
  is honest about it, and `_ift3` is a literal port of
  `toppe.utils.ift3.m`). `ge/acoustics.py:77`'s `ifftshift` remains
  provably equivalent to the MATLAB original there (`n1 + ZF_FAC*n1` is
  always even) -- not touched. See item 91 for the still-open
  `gre_diagnostics.py` copy of this same function.
- [x] **74.** Resolved by `30f7873`: `recon/run_b0_recon.py`'s
  `_load_omega` now reads the authoritative `omegas` dataset directly via
  `h5py` (mirroring `reconstruct._load_omega`'s non-fallback path),
  falling back to the coil-0 `!= 0` derivation (with a printed warning)
  only for a recon file written before `omegas` existed -- removing both
  the mask-correctness bug and the redundant full-archive read in the
  common case.
- [x] **75.** Resolved: `GatheredSenseB0` now stores `pos` (int64, `(K,)`,
  2.3 MB/frame, 69 MB total) plus one `b_by_echo` table shared across every
  frame's instance, gathering `self.b_by_echo[self.pos, il:il+1]` lazily
  inside `_apply`/`_apply_adjoint` instead of precomputing a materialized
  `(K,L)` tensor per frame (was 2.21 GB total at `L=32`). Constructor
  signature changed (`b_weights` -> `pos, b_by_echo`); updated all three
  other call sites (`tests/test_recon_operators_b0.py` x2,
  `recon/sweep_time_segments.py`) to pass `pos=torch.arange(K)` alongside
  their existing `(K,L)` tensor, an identity gather that reproduces the
  old behavior exactly. Later confirmed with the real `torch`/`mirtorch`
  extras: all 32 `tests/test_recon_*.py` cases pass.
- [x] **76.** Resolved by `30f7873`: `operators_b0.py`'s
  `estimate_spectral_norm` now delegates to `recon/solvers.py`'s
  `poweriter(A.apply, A.adjoint, x0, niter=niter, tol=tol)` (defaults
  changed from a fixed `niter=30` to `niter=200, tol=1e-6`, matching
  `poweriter`'s own defaults) instead of its own fixed-30-iteration loop
  with no convergence check. Also resolves half of item 89's duplication.
  `run_b0_recon.py`'s call site no longer pins `niter=30`.
- [x] **77.** Resolved: `operators_b0.py`'s `nbins` docstring now says
  `mri_exp_approx` fits from a plain *voxel-count* histogram (with the
  `_uniform_histogram` scatter-add cited), not a "magnitude-weighted" one,
  and explains background dominates by sheer count instead. Also added
  the equal-width-range note (`b0.amin()`/`amax()` over the whole volume
  is what makes an asymmetric in-object range expensive in bins).
- [x] **78.** Resolved by `30f7873`: `gre_diagnostics.py` now raises a
  clear `ValueError` naming the cause (pre-dual-echo cache) when
  `TE_degre` is missing from the GRE cache's attrs, and asserts
  `n_echoes == 2` before the echo2/ratio panels that assumed it -- instead
  of a bare `KeyError`/`IndexError`.
- [x] **93.** Resolved by `30f7873`: `run_recon`'s `sigma1A` now defaults
  to `None`; when `None` and `fn_b0map` is set, it's measured
  automatically via `estimate_spectral_norm` on the operator actually
  built. Calling without `fn_b0map` and without `sigma1A` now raises a
  clear `ValueError` instead of silently needing a value with no
  auto-estimate path. `run_b0_recon.py`'s own pre-measured `sigma1A` is
  still passed explicitly, so its behavior is unchanged.
- [x] **96.** Resolved by `30f7873`: `plot/plotting.py`'s `plot_psf`
  now computes `np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(omega)))`.
  Verified: for an all-ones `(240, 45)` mask the PSF magnitude now peaks
  at exactly `(Ny//2, Nz//2) = (120, 22)`, matching the analytic delta.
- [x] **97.** Resolved by `30f7873`: `ge/seq2ceq.py` now seeds each
  `Segment`'s `Emax_n` from its own first row (`row0`) at construction
  time, instead of leaving it at the dataclass's cross-segment default of
  `1` for a segment whose energy never exceeds the initial `Emax_val=0.0`.
- [x] **98.** Resolved by `30f7873`: the same `nBlocksInSegment` bounds
  guard the consistency-check loop already had is now applied to the
  other three block-walking loops in `ge/seq2ceq.py` (variable-delay
  detection, loop-table construction, gradient-heating) -- each `break`s
  before reading past the final, possibly-truncated segment instance.
  Verified: full test suite (`uv run pytest`) still passes, including
  `test_seq2ceq.py`'s whole-sequence smoke tests.
- [x] **99.** Resolved by `30f7873`: `cg_sense.py`'s mask is now RSS
  across all coils (`np.sqrt(np.sum(np.abs(kdata_zf) ** 2, axis=coil_dim,
  keepdims=True)) > 0`), matching `recon_sigpy.py`'s `sp.rss(...) > 0`
  approach, instead of a single coil's exact-zero check.
- [x] **103.** Resolved by `30f7873`: `ticaipi_sample` now raises a
  `ValueError` when `Ny % Ry != 0 or Nz % Rz != 0`, naming the offending
  `(Ny,Nz)`/`(Ry,Rz)`/`R`, instead of silently double-sampling/missing
  locations. Verified against the item's own measured repro:
  `(240,45,4)` and `(240,45,6)` now raise; `(240,45,9)` (this repo's
  actual production `R`) still passes. Existing
  `tests/test_ticaipi_sample.py` cases all use evenly-dividing configs and
  still pass unchanged. Chose "raise" over reworking `caipi_sample` to
  pass a per-frame `shift_offset` (the item's other option, which would
  make the guarantee hold generally) -- raising is the smaller, safer
  change and this repo's own shipped config never hits it.
- [x] **104.** Resolved by `30f7873`: `ge/blocks.py`'s `_compare_gradients`
  non-trap branch now also checks `g1.delay == g2.delay`, matching the
  trap branch. Verified: full test suite still passes, including
  `test_seq2ceq.py`'s whole-sequence smoke tests over `ArbEPI.seq`/
  `EPIcal.seq` (the only sequences with 'grad'-type events).
- [x] **107. `ge/seq2ceq.py`'s consistency-check and gradient-heating loops
  silently skip the sequence's final segment instance whenever it's a
  complete (non-truncated) fit.** [measured] Two of the four
  `nBlocksInSegment`-bounded block-walking loops added by item 98
  (`seq2ceq.py:154` and `:175`, both `if n + seg.nBlocksInSegment >
  ceq.nMax: break`) use a different, off-by-one formula from the other
  two (`:83` and `:131`, both the correct `if n + seg.nBlocksInSegment - 1
  > ceq.nMax: break`). For a segment instance starting at row `n` with
  `nb` blocks, the last block it touches is row `n + nb - 1`; the instance
  is complete iff `n + nb - 1 <= ceq.nMax`. The `:154`/`:175` formula
  breaks one raster too early -- it treats a perfect, complete instance
  ending exactly at `ceq.nMax` as if it were truncated, and never
  processes it. Confirmed with a synthetic 4-TR, one-segment repro (8
  blocks total, no trailing rows, gradient amplitude increasing each TR so
  the true worst instance is the last one): the buggy gradient-heating
  loop reports `Emax_n = 5` when the true worst instance starts at row 7.
  Also confirmed against the real committed `output/ArbEPI.seq` (41400
  blocks, one segment, `nb=69`, 600 perfectly-tiled instances, no
  truncation anywhere): the buggy loop visits only 599 of the 600
  instances (never reaching row 41332, the true last instance's start).
  In that particular build the true global max (row 4900) isn't the last
  instance, so today's exported `Emax_n` happens to still be correct by
  coincidence -- but `seg.Emax_n` is written directly into the `.pge`
  binary (`ge/writeceq.py:242`, a field GE's scanner-side gradient-heating
  logic reads), so this under-reports the true worst-case instance
  whenever a sequence's last TR genuinely has peak gradient/blip energy.
  The consistency-check omission (`:154`) is lower-stakes (only emits a
  `warnings.warn`) but means a real segment-definition bug occurring
  specifically in the sequence's last TR goes completely undetected --
  and `tests/test_seq2ceq.py::test_seq2ceq_self_consistency` only asserts
  *no* warnings fire, which trivially passes whether or not the last
  instance was even checked. Item 98's own description ("Added the
  missing `nBlocksInSegment` bounds guard... the same... bounds guard the
  consistency-check loop already had") is itself slightly inaccurate: only
  the gradient-heating loop got the literal (buggy) formula the
  consistency-check loop already had; the variable-delay and loop-table
  loops in the same commit got the different, correct `-1` formula --
  nobody noticed the consistency-check loop's own formula was off by one,
  or that copying it verbatim reproduced the defect in the gradient-
  heating loop. Not covered by CLAUDE.md's disclosed `Emax_n` deviation
  (that's about the stale *column* indices 11:13, not about skipping an
  entire *instance*). Fix direction: change both breaks to `if n +
  seg.nBlocksInSegment - 1 > ceq.nMax:`, matching the other two loops, and
  re-run `ge/validate_against_matlab.py` against a fresh MATLAB reference
  to confirm the `-1` formula matches `seq2ceq.m`'s own (no MATLAB
  reference available in this environment to check directly).
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **108. `preprocessing/calibrate_delay.py`'s inline oephase
  computation is a third, unfixed copy of the FFT-shift-convention bug
  item 44 was supposed to have fixed everywhere.** [measured]
  `calibrate_delay.py:93` reads
  `np.fft.ifftshift(np.fft.ifft(np.fft.fftshift(oephase_data), n=Nx,
  axis=0))` -- `fftshift`-in / `ifftshift`-out. Item 44 explicitly fixed
  this exact spelling in both `preprocess.py`'s `compute_oephase`
  (`:134`, now `fftshift(ifft(ifftshift(.)))`, the textbook-correct
  pairing) and `oephase.py`'s `epiphasecorrect`, citing "`compute_oephase`'s
  old mixed fftshift-in/ifftshift-out" as the bug -- but
  `calibrate_delay.py` hand-duplicates the same odd/even-phase-estimation
  math inline instead of calling `compute_oephase` (it already imports
  `apply_delay`/`load_kxoe` from `preprocess.py`, so importing
  `compute_oephase` too would be a direct drop-in), and its copy still
  carries the pre-fix spelling. Item 44's own writeup states this
  discrepancy is numerically inert only for even `nx` (this repo's real
  `Nx=240`) and a real difference for odd `nx` -- so this is currently
  silent but latent, and directly contradicts item 44's "both functions
  now use the same convention" resolution, since there were really three
  copies of this computation, not two, and only two got fixed. No test
  exercises `calibrate_delay()` end-to-end
  (`tests/test_preprocessing_calibrate_delay.py` only covers
  `select_best_delay`/`_matlab_round`), so nothing caught the miss. Fix:
  replace `calibrate_delay.py:92-94` with a call to
  `preprocess.compute_oephase(ksp_cal, kxo, kxe, Nx, fov[0]*100)`, which
  also removes the duplication (see item 117 for the same "should call the
  shared helper instead of duplicating" pattern elsewhere in
  `preprocess.py`).
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **109. `recon/analysis.py`'s `benchmark` subcommand crashes on its own
  documented usage -- stale `Nx`-expanded `echo_times` shape left behind by
  item 90.** [measured; citation updated 2026-09-22 against `9eaee07` --
  `recon/benchmark_b0_cost.py` merged into `recon/analysis.py`'s
  `benchmark` subcommand in the `recon/` 25-modules-to-7 consolidation;
  substance fully unchanged, re-confirmed live] `_build_inputs()`
  (`recon/analysis.py:255-286`) still builds `echo_times_s =
  t_yz_s.reshape(1, Ny, Nz, 1).expand(Nx, Ny, Nz, Nt).contiguous()` -- a
  dense `(Nx,Ny,Nz,Nt)`
  tensor -- and `benchmark()` (`:303-326`) still passes it into
  `build_encoding_operator_b0(...)` at `:326`. But item 90
  changed `build_encoding_operator_b0` (now `recon/operators.py:470-471`)
  to expect the compact `(Ny,Nz,Nt)`
  shape with no `Nx` broadcast (its body does `echo_times_flat =
  echo_times_yz.reshape(n_yz, Nt)` where `n_yz = Ny*Nz`, only valid for
  exactly `Ny*Nz*Nt` elements). `recon/mslr.py`'s `run_recon` (formerly
  `reconstruct.py`) and `recon/run_recon.py` (formerly `run_b0_recon.py`)
  were
  both updated to the new contract via the shared `_load_echo_times`
  helper item 90 added, but this one-off script's own tensor construction
  was missed by that fix and survived the later file merge unchanged.
  Reproduced directly: running `python -m
  recon.analysis benchmark` (the subcommand's own documented usage) would
  still raise
  `RuntimeError: shape '[18, 2]' is invalid for input of size 144` at the
  very first swept `L` value. Fix: build `echo_times_s` at `(Ny, Nz, Nt)`
  (drop the `Nx` expand), matching `recon/mslr.py`'s/`recon/run_recon.py`'s
  convention.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **110. `preprocessing/preprocess.py`'s `n_frames_discard` is
  computed and written but has no reader anywhere in the repo.** [verify;
  citation updated 2026-09-22 against `9eaee07` -- the "no reader" file
  list is stale: `recon_frames.py`/`run_rss.py`/`run_cg_sense.py`/
  `run_recon_sigpy.py` were all deleted outright (not moved) in the
  `recon/` 25-modules-to-7 consolidation; re-grepped `n_frames_discard`
  across every current `recon/` module (`mslr.py`, `operators.py`,
  `run_recon.py`, `L1-wavelet_TV_B0_SENSE.py`, `lowres_calib.py`,
  `analysis.py`, `hdf5_chunked_io.py`) -- still zero hits, so the
  underlying finding is unchanged, only the list of files that don't read
  it needs updating; citation updated 2026-09-17 against `e5f58a2` -- write site shifted again
  from `:416` to `:450` (unrelated `smaps.py`/`preprocess.py` edits added
  lines above it; substance unchanged); citation updated 2026-09-15 against
  `255bdf8` -- the write site shifted
  from `:414` to `:416` after `255bdf8` added `compression='gzip',
  compression_opts=4` (2 lines) to the `ksp_epi_zf` dataset creation just
  above it; substance unchanged] `preprocess.py:274`
  computes `NframesDiscard =
  round(seq_params.discard_duration / seq_params.volume_tr)` and `:416`
  writes it as `mf.attrs['n_frames_discard']`; a repo-wide grep for
  `n_frames_discard` finds only this write site -- no reader anywhere in
  `recon/`. `params.py` computes
  `Nframes = round((duration + discard_duration) / volume_tr)`, i.e.
  `Nframes` (and hence the sampling `schedules`/`omegas` and the
  `ksp_epi_zf` volume `preprocess()` writes) already includes any
  discard/steady-state frames as ordinary frames `0..N-1`, and every
  Stage-2 driver reconstructs `range(nframes)` from frame 0 with no skip
  logic. So if `discard_duration` is ever set > 0 (a real, documented
  field, just defaulting to 0 today, so this is inert in the shipped
  config), the non-steady-state frames would land in every reconstructed
  time series unfiltered -- `n_frames_discard` looks like it was meant to
  let a consumer trim them, but nothing does. Either wire a Stage-2
  consumer to skip the first `n_frames_discard` frames, or document
  explicitly that this attr is metadata-only for a human/future consumer
  to act on by hand.
  Re-verified 2026-10-09: discard frames are NOT trimmed in preprocessing (`ksp_epi_zf`/`omegas`/`echo_times` keep all `Nframes`; `discard_duration` is 0 by default), so the attr was kept. Nothing reads `n_frames_discard`; drop it only once discard frames are trimmed or the attr is deemed unnecessary.
  Resolved 2026-10-09 (user decision): `n_frames_discard` is now the `params.py` setting, with `discard_duration = n_frames_discard * volume_tr` derived from it and `Params.n_frames_discard` reading it back. The attr stays in `<seq>_preprocessed.h5` as documented metadata (the warm-up frames remain in `ksp_epi_zf`, so a consumer skips the first `n_frames_discard` itself); README, `preprocess/README.md` and CLAUDE.md say so. `tests/test_params_discard.py` guards the derivation.
- [x] **119. `lib/mask2epi.py`'s `mask2epi_radial` crashes with `ETL=1`
  (`.max()` on a zero-size array), while `mask2epi_laminar` handles the
  same input fine.** [measured; citation updated 2026-09-16 against
  `4e23f9a` -- write site shifted from `:1126-1128` to `:1186-1188`,
  substance and crash unchanged, re-reproduced directly this pass] The
  pass-3 uncrossing-cleanup step's "achieved worst-case step" computation
  (`mask2epi.py:1186-1188`) is:
  ```python
  shot_max = _pairwise_weighted_dist(shot_coords, deltak)[
      np.arange(ETL - 1), np.arange(1, ETL)
  ].max()
  ```
  For `ETL == 1`, both `np.arange(ETL - 1)` and `np.arange(1, ETL)` are
  empty, so the fancy-indexed selection is a zero-size array and `.max()`
  raises `ValueError: zero-size array to reduction operation maximum which
  has no identity`. Reproduced directly: `mask2epi_radial(mask, ETL=1,
  Nshots=4)` on an 8x8 mask with 4 sample points raises this exact error;
  `mask2epi_laminar` on the identical input succeeds and returns a correct
  schedule, confirming `ETL=1` is a legitimately-supported input in
  general -- the module's own docstring calls the two functions
  "interchangeable," and `max_blip_steps` in this same file explicitly
  special-cases `ETL == 1` for precisely this failure mode ("ETL == 1 has
  no consecutive samples within a shot to diff... handled explicitly here
  rather than at each of this function's three call sites"). Every other
  helper in this file that could face a single-point tour already guards
  this case (`_sum_optimized_order`/`_bottleneck_2opt_order`: `if m <= 2:
  return ...`; `_mst_bottleneck`: `if m <= 1: return 0.0`;
  `_euclidean_uncross_refine`: `if m <= 2: return order`) -- only this one
  inline computation lacks an equivalent guard. `ETL=2`/`ETL=3` both work
  correctly through `mask2epi_radial`, so the failure is specific to
  `ETL=1`. Inert in the shipped default config (`ETL=60`), but a real crash
  for any caller who scans `ETL` down toward 1 -- exactly the kind of sweep
  CLAUDE.md itself recommends for checking `calc_te_tr_delays` feasibility
  ("don't hand-derive feasibility... or scan across candidate `ETL`
  values"). `tests/test_mask2epi.py` has no `ETL=1` case for
  `mask2epi_radial` (only implicitly for `mask2epi_laminar`). Fix: guard
  the `.max()` the same way `max_blip_steps` does, e.g. `shot_max = 0.0 if
  ETL <= 1 else _pairwise_weighted_dist(...)[...].max()`, and add a
  parametrized `ETL=1` case to `tests/test_mask2epi.py` covering
  `mask2epi_radial`.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **120. `preprocessing/epi_gridding.py`'s `rampsamp2cart` is a fourth,
  untracked copy of the FFT-shift-pairing bug items 44/64/91/108 already
  cover elsewhere -- and this copy can cause a real image-domain shift, not
  just an inert phase artifact.** [measured] `rampsamp2cart:53` computes
  ```python
  dc = np.fft.fftshift(np.fft.fft(np.fft.fftshift(ximg, axes=0), axis=0), axes=0)
  ```
  -- `fftshift`-in / `fftshift`-out, the same non-canonical pairing item 44
  fixed everywhere it had already been found (`preprocess.py`'s
  `compute_oephase`, `oephase.py`'s `epiphasecorrect`, both now
  `ifftshift`-in / `fftshift`-out, e.g. `oephase.py:123,130`) and that item
  108 (still open) flags as un-fixed in `calibrate_delay.py:93`.
  `epi_gridding.py` itself is not cited anywhere in this file (grep only
  finds items 59 and 102, about unrelated things in the same module), so
  this is a genuinely new instance, not a re-report. `fftshift`/`ifftshift`
  only disagree for odd-length axes; `ximg`'s axis 0 has length `nx`
  (this repo's real `Nx=240`, even), so this is currently a no-op
  difference -- inert today, the same "silent but latent" framing item 108
  uses. No test would catch it either way: `tests/
  test_preprocessing_epi_gridding.py` only uses even `nx` (64, 48, 48), and
  its own oracle (`test_rampsamp2cart_recovers_object_location_and_shape`)
  independently reproduces the same non-canonical pairing to invert `dc`
  back to image space, so it self-consistently can't detect the mismatch
  even in principle. **Why this instance is worse than the already-tracked
  ones**: items 44/64/91/108's mismatched shift acts on *k-space* data
  right before the terminal inverse transform to image space, so by the
  Fourier shift theorem it only bakes in a linear *phase* ramp in the
  image -- invisible to every real consumer (magnitude, or a phase
  *difference*). Here the shift acts the other way: it circularly rotates
  `ximg` (image-space, from `nufft_adjoint`) before the *forward* FFT that
  produces `dc` (k-space) -- for odd `nx` this bakes a linear phase ramp
  into k-space along kx, which the terminal inverse FFT in Stage 2
  (`_ift3`/`_ifftc` etc.) turns into a genuine one-voxel *circular shift of
  the reconstructed image* along the readout axis, visible in magnitude,
  plus direct corruption of `compute_oephase`/`epiphasecorrect`'s
  phase-based ghost-correction fit (which consumes `rampsampepi2cart`'s
  complex output, not just its magnitude). Fix: change
  `epi_gridding.py:53` to `np.fft.fftshift(np.fft.fft(np.fft.ifftshift(ximg,
  axes=0), axis=0), axes=0)`, matching `oephase.py`'s canonical pairing,
  and parametrize `tests/test_preprocessing_epi_gridding.py` over an odd
  `nx` the way item 44's fix parametrized
  `test_epiphasecorrect_removes_odd_even_mismatch` over `[64, 63]`.
  Resolved 2026-10-09 (backlog sweep): closed as intended; the fftshift-in/out is kept to match MATLAB's `rampsamp2cart` (see CLAUDE.md's `preprocess/` notes on the odd/even frame).
- [x] **121. `plot/plotting.py`'s `plot_pns_one_tr` loses gradient
  history before the window start, contradicting its own docstring's claim
  of exact parity with `check_seq_feasibility`'s PNS number for any
  `shot_index > 0`.** [verify] `plot_pns_one_tr(seq, params, shot_index)`
  (`plotting.py:286-342` -- shifted down from `:270-326` by items 127/149's
  `nominal_te_value`/`plot_one_tr` additions above it in the same file;
  this function itself is untouched) calls `sample_gradients_tesla_per_m(seq,
  time_range=(t0, t0 + params.TR))` for `t0 = shot_index * params.TR`, then
  feeds that window straight into `ge/pns.py`'s `pns()`. `pns()` computes
  its result via `fftconvolve(s[ch], f)` on `s = np.diff(g, axis=1)/dt`,
  which implicitly treats everything before the start of the passed-in
  array as zero gradient. `check_seq_feasibility` (`ge/check.py:231`) calls
  `sample_gradients_tesla_per_m(seq)` with no `time_range`, i.e. the whole
  sequence from t=0, so its convolution correctly carries forward the tail
  of every prior TR's slew activity into the next. For `shot_index > 0`,
  `plot_pns_one_tr`'s windowed call has no memory of the previous shot's
  trailing gradients (readout ramp-down, blips, spoilers), so it reads
  artificially low for roughly `20 * chronaxie` (~6.68 ms for GE_MR750's
  `chronaxie=334e-6`) into a TR that's only ~100 ms long
  (`volume_tr=2s / Nshots=20`) -- directly contradicting the docstring's
  "this is a decomposition of the same peak number [`check_seq_feasibility`]
  reports, not an independent estimate." Currently masked: both call sites
  in this repo always pass `shot_index=0` (`plot_last_run.py`'s
  `frame_idx * params.Nshots` with default `frame_idx=0`;
  `compare_readout_pns.py`'s call with no override), so today's numbers are
  unaffected, since there's genuinely no prior history to miss at t0=0. But
  `plot_last_run`'s `frame_idx` is a documented, user-facing parameter
  meant to select any frame -- calling it with `frame_idx > 0` (a
  legitimate, supported use) would silently understate PNS near the
  window's start despite the docstring's parity claim. Fix direction:
  either sample gradients from t=0 through the window end and pass the
  full history into `pns()` (windowing only the plotted/reported region
  afterward), or make the docstring explicit that `shot_index > 0` is an
  approximation that omits inter-shot PNS memory.

  Resolved 2026-09-18, direction (a): `plot_pns_one_tr` now calls
  `sample_gradients_tesla_per_m(seq, time_range=(0.0, t0 + params.TR))`
  (full history from t=0) and runs `pns()` over that whole array, then
  slices the result down to `[idx0:]` (`idx0 = round(t0/dt)`) for plotting
  -- `gw_tm`/`pt`/`p` are all sliced the same way before the rest of the
  function (unchanged) computes `t_ms`/draws the figure. Docstring updated
  to state the mechanism and cite this item. Verified two ways on the real
  default-params sequence (seed=0, `Nshots=15`): (1) no crash and a
  plausible, `shot_index`-dependent peak for `shot_index` in `{0, 3}`; (2)
  a direct before/after comparison of the PNS waveform showed the fix is a
  numerical no-op on this particular schedule (max diff ~1e-11, floating-
  point noise) -- this TR (66.7 ms) leaves gradients at exactly zero for
  longer than `20*chronaxie` before every shot boundary (TR padding), so
  there's genuinely no history being lost here either, the same reason
  `shot_index=0` was already unaffected -- but the fix is still correct in
  general (a denser schedule/shorter TR would show a real difference) and
  costs nothing extra for `shot_index=0`. Full test suite (154 passed, 17
  skipped) and a fresh `main.py --ge` build unaffected.
- [x] **122. `ge/seq2ceq.py`'s two loops item 107 flags also use a
  stricter outer `while` bound than the two already-correct loops, a
  distinct root cause item 107's own proposed fix doesn't address.**
  [verify, not live today] The two already-correct block-walking loops use
  `while n <= ceq.nMax:` (`seq2ceq.py:81,126`); the two loops item 107
  flags for a missing `-1` in their inner break condition use `while n <
  ceq.nMax:` instead (`:150,171`). For a segment with `nBlocksInSegment ==
  1` whose final instance starts exactly at row `n == ceq.nMax` (a
  complete, non-truncated single-block instance), `n <= ceq.nMax` enters
  the loop body correctly but `n < ceq.nMax` is `False` and the body never
  runs -- so even after applying item 107's fix verbatim (which only
  touches the inner `if n + seg.nBlocksInSegment [- 1] > ceq.nMax: break`
  condition), the consistency-check and gradient-heating loops would still
  skip that final instance whenever its segment happens to have exactly
  one block. Not reachable in this repo's actual sequences today (every
  real segment spans many blocks -- e.g. `ArbEPI.seq`'s documented `nb=69`
  -- since TRID is set once per shot, not once per block), so this is in
  the same "not live today" category as item 45. Flagging it as a separate
  item because it's a distinct root cause from item 107's break-formula
  bug, and item 107's own stated fix direction would leave it unfixed --
  worth changing both outer bounds to `<=` in the same pass as item 107's
  fix.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **125. `sequences/deGRE.py` excites with the EPI sequence's flip angle
  and RF duration instead of the deGRE-specific values `params.py` computes
  for exactly this purpose and that are never read anywhere.** [measured]
  `deGRE.py:72-74` calls
  ```python
  rf, gz_ss, gz_ssr = pp.make_sinc_pulse(
      params.fa / 180 * math.pi,
      duration=params.rf_dur,
      ...
  ```
  -- `params.fa` and `params.rf_dur` are the *EPI* sequence's Ernst angle
  (derived from the EPI `TR`, `params.py:215`) and RF duration
  (`params.py:216`, `2e-3`). But `params.py:97-98` declares
  `alpha_degre`/`rf_dur_degre` on `Params`, computed at `:264,266`
  (`alpha_degre = 180/pi * acos(exp(-TR_degre/T1))`, `rf_dur_degre =
  0.4e-3`) and threaded into the `Params(...)` constructor at `:347-348`
  -- named and structured exactly in parallel with `fa`/`rf_dur`, clearly
  intended as deGRE's own Ernst angle/RF duration for its much shorter
  `TR_degre` (8 ms vs. the EPI sequence's ~100 ms per-shot TR). A
  repo-wide grep confirms `alpha_degre`/`rf_dur_degre` have zero read
  sites anywhere outside `params.py` itself. Measured directly against
  this repo's shipped defaults (`load_params()`): `params.fa` = 22.19°,
  `params.rf_dur` = 2.0 ms, vs. the unused `alpha_degre` = 6.35°,
  `rf_dur_degre` = 0.4 ms -- a >3x difference in both flip angle and RF
  duration. Using 22° instead of the Ernst-optimal 6.35° for an 8 ms TR
  causes substantial extra saturation and lower steady-state SNR in the
  actual `deGRE.seq` build that feeds coil-sensitivity-map estimation and
  B0 field mapping; using a 2 ms RF pulse instead of 0.4 ms also eats far
  more of the already-tight `TR_degre` budget than necessary. Not a
  recent regression: traced through git history to the original
  single-echo `sequences/gre.py` (`a3df8fc^:sequences/gre.py:52-53`,
  before the dual-echo deGRE upgrade), which already used
  `params.fa`/`params.rf_dur` with an unused `alpha_gre`/`rf_dur_gre`
  sitting in `params.py` at the time -- the deGRE rename (`a3df8fc`)
  carried the same dead fields/bug forward unchanged, just renaming the
  suffix. No test references `alpha_degre`/`rf_dur_degre`, so nothing
  catches this. Fix: change `deGRE.py:73-74` to use `params.alpha_degre`
  and `params.rf_dur_degre`, then re-verify `te_min`/`tr_min`/`TR_degre`
  still clear (the much shorter 0.4 ms RF should shrink the timing
  budget, not break it) and re-check
  `test_degre_excitation_is_centered`/the PNS and timing regression tests
  after the change.

  Resolved 2026-09-18, per explicit user instruction: `deGRE.py`'s
  excitation now calls `pp.make_sinc_pulse(params.alpha_degre / 180 *
  math.pi, duration=params.rf_dur_degre, ...)` instead of `params.fa`/
  `params.rf_dur`. Verified on a fresh build with the repo's real shipped
  defaults (`alpha_degre=6.35°`, `rf_dur_degre=0.4 ms`, `TR_degre=8 ms`,
  `TE_degre=[3.04, 5.27] ms`): `seq.check_timing()` passes, neither the
  `te_min`/`TE_degre` nor `tr_min`/`TR_degre` `ValueError` guards fire (the
  much shorter RF pulse shrinks the timing budget rather than breaking
  it, as expected), and `ge.check.check_seq_feasibility` reports
  `deGRE.seq` fully `OK` (max grad 49.76/50.00 mT/m, max slew 174.3/200
  T/m/s, max B1 0.058/0.25 G, peak PNS 77.4%, acoustics 0.256/0.3) --
  matching a fresh full `main.py --ge` build's own summary line for
  `deGRE.seq`. `test_degre_excitation_is_centered`/
  `test_degre_raises_actionable_error_below_minimum_tr` both still pass,
  and the full suite (154 passed, 17 skipped) is unaffected.
- [x] **126. `ge/writeceq.py`'s sliding-window gradient/RF heating-check
  block count undercounts by exactly one segment instance's block count
  whenever a segment's block count evenly divides
  `NMAXBLOCKSFORGRADHEATCHECK` (40000).** [measured] The header field
  computation (`ge/writeceq.py:93-100`):
  ```python
  n = 1
  while n < min(ceq.nMax, NMAXBLOCKSFORGRADHEATCHECK):
      seg = segment_by_id[int(ceq.loop[n - 1, 0])]
      n += seg.nBlocksInSegment
      if n > NMAXBLOCKSFORGRADHEATCHECK:
          n -= seg.nBlocksInSegment
          break
  _w(fid, 'i', n - 1)
  ```
  rolls back and discards the *entire* last segment instance whenever that
  instance ends exactly at the cap (`n` becomes `CAP + 1`, which is `>
  CAP`, even though the instance itself is complete, not truncated) --
  the same "off-by-one at an exact boundary" class of bug as items
  107/122 in the sibling `ge/seq2ceq.py`. Reproduced directly with a
  synthetic single-segment case (`nb=40`, `nMax=40200`, matching the
  code above verbatim): the written value comes out **39960** instead of
  the correct **40000** -- an exact undercount of one instance's `nb=40`
  blocks. This isn't specific to `nb=40`: any `nb` dividing 40000 evenly
  (40, 50, 80, 100, 125, 160, 200, 250, ...) reproduces the same-size
  undercount. Inert for this repo's shipped sequences today (checked all
  four `output/*.seq` files via `seq2ceq()`: `ArbEPI.seq` has `nb=69`,
  `40000 % 69 = 31 != 0`; `EPIcal.seq`/`deGRE.seq`/`noise.seq` all have
  `nMax` well under 40000) -- but this field is written directly into the
  `.pge` binary (`_w(fid, 'i', n - 1)`, immediately below the code
  quoted above), a value GE's scanner-side gradient/RF-heating logic
  reads, so a future sequence whose per-segment block count happens to
  divide 40000 evenly would silently get a wrong (short) heating-check
  window. No test exercises this field at all -- `tests/` has zero
  references to `NMAXBLOCKSFORGRADHEATCHECK` or a synthetic `nMax > 40000`
  case. Fix: compare against the instance's *last row* rather than the
  next instance's start row, e.g. `if n - 1 > NMAXBLOCKSFORGRADHEATCHECK:
  n -= seg.nBlocksInSegment; break` (mirroring the correct `n +
  nBlocksInSegment - 1 > ceq.nMax` form items 107/122 already identify in
  `ge/seq2ceq.py`), and add a regression test with a synthetic `Ceq`
  whose segment size divides 40000 exactly.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **127.** Resolved together with item 149 (the mirror-image bug in
  `plot/plotting.py`'s `plot_one_tr`): added a shared, parity-aware
  `plot.plotting.nominal_te_value(per_echo_values, ETL)` helper
  (exact echo `ETL//2` for odd `ETL`, average of `ETL//2-1`/`ETL//2` for
  even `ETL`, matching `calc_te_tr_delays.py`'s continuous `ETL/2 - 0.5`
  definition) and wired `compare_readout_pns.py:65`'s `te_realized` to it.
  Unit tests added in `tests/test_plotting.py` covering both parities.
- [x] **131. `recon/mslr.py`'s `_reg_weights` computes each scale's
  regularization weight from the *declared* patch size, but the same
  file's `img2patches`/`patches2img` (the functions that
  actually consume `patch_sizes[k]`) silently clip each axis to the image
  dimension first -- so a "whole-volume" scale declared at or above the
  image size gets the wrong weight.** [measured; citation updated
  2026-09-22 against `9eaee07` -- `reconstruct.py` renamed to
  `recon/mslr.py`, which also absorbed `recon/lowrank.py`'s patch code, in
  the `recon/` 25-modules-to-7 consolidation; `_reg_weights` now
  `recon/mslr.py:329-341` (still unclamped), `img2patches`/`patches2img`
  now `recon/mslr.py:828-845`+ (still clipping), call sites now
  `recon/mslr.py:541,550`; test file renamed `tests/test_recon_mslr.py`,
  still no oversized-`patch_sizes` test; substance fully unchanged]
  `_reg_weights`
  (`recon/mslr.py:329-341`) computes `p_k = math.prod(ps)` directly from
  the caller-supplied `patch_sizes[k]`, with no clamping against the
  actual `(Nx,Ny,Nz)`. But `img2patches`/`patches2img`
  (`recon/mslr.py:828-845`+, called with that same
  `patch_sizes[k]` value at `recon/mslr.py:541,550`) both clip every
  axis via `psx, psy, psz = (min(p, n) for p, n in zip(patch_size,
  (Nx,Ny,Nz)))` before ever extracting a patch -- clipping exists
  specifically so a scale can be declared "as large as possible" without
  hardcoding the exact grid dims, a natural way to spell a whole-volume
  scale. Reproduced directly: for a `(12,12,8)` volume, `Nt=5`, declaring
  a whole-volume scale as `(16,16,16)` gives `_reg_weights` `p_k=4096`
  (`lambda_k~=66.8`) while `patchSVST` actually operates on the clipped
  `p_k=1152` patch (correct weight `~=37.4`) -- a ~1.8x miscalibration of
  that scale's regularization strength, silently, with no assertion
  anywhere that `patch_sizes[k] <= (Nx,Ny,Nz)`. This directly undermines
  the module's own docstring claim ("lambda_k set by the Ong & Lustig
  (2016) closed-form formula ... no tuning needed beyond
  lambda_global") -- the whole point of that closed-form weight is that
  it matches the *actual* patch geometry. Currently inert in this repo's
  own driver scripts (`run_b0_recon.py`/`validate_against_mslr.py` both
  read `patch_sizes` from a reference file whose "global" scale already
  matches the image dims exactly, confirmed by checking the validated
  configs cited in CLAUDE.md's MSLR table), and no test in
  `tests/test_recon_lowrank.py`/`tests/test_recon_reconstruct.py` passes
  an oversized `patch_sizes` entry -- but any future caller relying on
  the clipping behavior `img2patches`/`patchSVST` were clearly built to
  support (e.g. specifying a round-number "big" patch instead of the
  exact grid dims) gets a silently wrong regularization weight, not an
  error. Fix: clip each axis the same way inside `_reg_weights` (or have
  it call a shared helper with `img2patches`/`patchSVST`) before computing
  `p_k`, and add a test with `patch_sizes` exceeding the image on at
  least one axis, asserting `_reg_weights`'s implied `p_k` matches what
  `patchSVST` actually used.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **132.** Superseded, 2026-09-22 against `9eaee07`: `recon/recon_frames.py`
  (and its `_recon_one_frame`/`recon_frames()` batch loop this item was
  entirely about) was deleted outright, not merged, in the `recon/`
  25-modules-to-7 consolidation (commits `581d220`..`df31c63`) -- it was
  one of the sigpy-only RSS/CG-SENSE/plain-L1-wavelet+TV sanity-check
  drivers CLAUDE.md's `recon/` section now documents as removed. No
  successor module in current `recon/` (`mslr.py`, `operators.py`,
  `run_recon.py`, `L1-wavelet_TV_B0_SENSE.py`, `lowres_calib.py`,
  `analysis.py`, `hdf5_chunked_io.py`) reimplements an equivalent
  per-frame batch loop with the same unnamed-failure message, so there is
  nothing left to fix.
- [x] **136(b).** Resolved by `fa9078d` ("redefine calibration region as a
  per-axis kmax-fraction rectangle"): `_poisson_disc_core_jit`'s initial
  active point is now rejection-sampled against `calib_mask`
  (`pd_sample.py:170-184`, module docstring "point 4"), eliminating the
  seed-stall described in mechanism (b) below. Re-verified 2026-09-16
  against `4e23f9a`: 200 seeds at a ~13%-area calibration region and 200
  more at `calib_frac=0.3`/`Ny=240,Nz=45,R=9` gave **0 stalls**, where the
  pre-fix code would have stalled a substantial fraction of the time. The
  calibration region's *shape* changed from ellipse to rectangle in the
  same commit range, which independently introduced a different
  corner-stripping bug under `crop_corner=True` -- see item 196.
- [x] **136(a). `sample/pd_sample.py`'s exact-count fill step is
  unguarded against `crop_corner=True`'s ellipse -- now directly confirmed
  reachable via instrumented reproduction, at small (not production-scale)
  grids.** [measured -- upgraded from `[verify]`/unconfirmed 2026-09-17
  against `e5f58a2`, after a third reproduction attempt succeeded where two
  prior passes failed] Originally two distinct, compounding mechanisms were
  reported under one item number; mechanism (b) above is fixed, this
  sub-item (a) is now a confirmed, mechanism-traced code-level bug, just
  not reachable at this repo's actual production grid sizes:

  The exact-count enforcement step (`pd_sample.py`'s fill branch) fills any
  shortfall between the binary-search mask and `target_samples` from
  `np.flatnonzero(~mask)` -- every currently-unsampled pixel in the full
  rectangular `(ny, nx)` grid, with **no** `rho <= 1` filter -- even though
  `crop_corner=True`'s earlier step (`mask = mask * (rho <= 1)`) is
  supposed to confine every sample to the centered inscribed region.

  **This pass's reproduction** (a broad sweep across 7 diverse configs x 300
  seeds = 2100 runs, followed by targeted ablation and direct instrumented
  confirmation) succeeded where the two prior passes' sweeps did not: at
  `shape=(30,20), accel=1.5, calib_frac=0.3`, **79/300 seeds leaked**, some
  with 20+ points landing outside the ellipse. Ablating parameters (100
  seeds each) showed `accel` is the dominant driver, not `calib_frac`:
  `accel=1.5` leaks 73-84/100 across every `calib_frac` tested (0.05-0.3);
  `accel>=2` on the same 30x20 grid drops to 0-1/100. Critically, even at
  *realistic, production-like* `accel` values (6, 9 -- this repo's actual
  shipped `R`s) on a small 30x20 grid, rare leaks (1/100) still occur, and
  on a grid shape matching an *existing test's own parameters* (`(40,30)`,
  `accel=4`, `calib_frac=0.2` -- `tests/test_pd_sample_exact_count`'s exact
  config, which only checks `mask.shape`/`mask.sum()`, not ellipse
  containment) a sweep of 500 seeds found 1 leak. Direct mechanism
  confirmation: an instrumented copy of `pd_sample.py` (a debug print at the
  `elif current_samples < target_samples:` branch) rerun on the
  `accel=9, calib_frac=0.05, seed=17` leaking case printed
  `DEBUG undershoot: current_samples=65 target=66 num_to_add=1` immediately
  followed by `n_outside final: 1` -- an exact, direct confirmation of the
  mechanism this item already hypothesized (binary-search undershoot ->
  unguarded `np.flatnonzero(~mask)` fill -> a corner cell gets added).

  **But** on this repo's actual production-scale grids (`(90,60)` @
  accel=6/calib_frac=0.1, the current "ABCD" default, and `(240,45)` @
  accel=9/calib_frac=0.05, the older default -- 300 seeds each) -- **zero
  leaks**, matching both prior passes' 0/300 results at that scale. So the
  leak is real and directly reproduced, but only on small grids (roughly
  <=40x30); it remains unconfirmed at this repo's actual shipped matrix
  sizes. Fix direction unchanged, now backed by a concrete repro rather
  than a hypothesis: restrict the exact-count fill step's candidate pool to
  `np.flatnonzero(~mask & (rho <= 1))` when `crop_corner=True`, and add a
  regression test using the `(30,20), accel=1.5, calib_frac=0.3, seed`-based
  repro above (or the simpler `accel=9, calib_frac=0.05, seed=17` case) as
  a direct, reliable trigger.
  Resolved 2026-10-09 (backlog sweep): fixed (user decision); the `crop_corner` exact-count fill only draws from `~mask & (rho <= 1)`. Seeded masks changed (~13% of cells on the default protocol); sample counts unchanged.
- [x] **137. `ge/blocks.py`'s `get_block_type` reads a nonexistent `.trig`
  attribute instead of pypulseq's real `.trigger` dict, so physio-trigger
  blocks are never detected.** [measured] `ge/blocks.py:38-39`:
  ```python
  trig = getattr(block, 'trig', None)
  has_trigger = trig is not None and trig.channel == 'physio1'
  ```
  pypulseq 1.5.0.post1's `Sequence.get_block()` never sets any `.trig`
  attribute on the returned block namespace -- trigger extensions are
  attached under `.trigger`, a *dict* (`{0: trigger_obj, ...}`, to allow
  more than one trigger per block), not a single object with its own
  `.channel` field directly on the block. Reproduced directly:
  `seq.add_block(pp.make_trigger(channel='physio1', duration=100e-6))`,
  then `hasattr(seq.get_block(1), 'trig')` is `False` while
  `hasattr(..., 'trigger')` is `True`
  (`{0: namespace(type='trigger', channel='physio1', ...)}`), so
  `get_block_type(...).has_trigger` comes back `False` for a block that
  genuinely carries a `physio1` trigger event. Confirmed through the full
  pipeline too: a synthetic 2-block sequence with one trigger block
  produces `seq2ceq(seq).loop[:, 13]` (the `physioTrigger` loop column,
  per `ge/ceq.py`'s `LOOP_COLUMNS`) as `[0., 0.]` for both instances.
  `has_trigger` is the *only* signal `get_dynamics`
  (`ge/blocks.py:108-183`) uses to populate the loop table's
  per-block-instance `physioTrigger` column -- the dynamic trigger-gating
  mechanism, distinct from `writeceq.py`'s separately-and-deliberately-
  always-0 per-parent-block trigger field (which carries an explicit
  comment disclosing it as an intentional MATLAB-quirk match; this one
  has no such disclosure and is a plain wrong-attribute-name bug).
  Currently 100% inert -- a repo-wide grep confirms no sequence-generation
  code (`sequences/`, `lib/`, `params.py`) anywhere calls
  `pp.make_trigger`/adds a trigger block today -- but it would silently
  break any future cardiac/respiratory-gated sequence added to this repo:
  the exported `.pge`'s loop table would never flag a single block as
  needing a physio trigger, regardless of how many trigger blocks the
  source `.seq` actually contains. No test exercises this
  (`tests/test_seq2ceq.py`/`tests/test_ge_check.py` have zero
  `trig`/`physio` references). Fix: read `block.trigger` (a dict,
  possibly absent) instead of `block.trig`, e.g.
  `trig_dict = getattr(block, 'trigger', None) or {}; has_trigger = any(t.channel == 'physio1' for t in trig_dict.values())`,
  and add a regression test exercising a synthetic trigger block through
  `get_block_type`/`get_dynamics`/`seq2ceq` -- the same untested-bug
  pattern item 134 already flags for `write_ceq`/`read_pge`, one level up
  the pipeline.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **138. `sequences/ArbEPI.py`'s post-readout spoiler scaling has a
  quantifiable off-by-one against this repo's 0-based indexing
  convention, already flagged in an inline comment but untracked in this
  backlog.** [measured, low severity; re-verified/updated 2026-09-12
  against `0510ce8` -- the buggy formula, its cause, and its severity are
  unchanged, but the surrounding code was rewritten by commit `420653a`
  ("Vary gradient spoiler per shot, switch RF phase increment to 115.4
  deg", introducing `params.py`'s `spoil_cycles_min`/`max`), so the quoted
  code/numbers/citation below replace the now-stale originals, and the
  "(and identically EPIcal.py's)" claim in
  this item's own title was wrong even before that rewrite and is
  corrected below; citation re-updated 2026-09-16 against `4e23f9a` --
  shifted from `:276-284` to `:281-289`, substance unchanged]
  `sequences/ArbEPI.py:281-289`:
  ```python
  seq.add_block(
      pp.scale_grad(gx_spoil, (x_scale * gx_spoil.area - gx_residual) / gx_spoil.area),
      pp.scale_grad(
          gy_spoil,
          (y_scale * gy_spoil.area - (y_locs[-1] + 1 - Ny / 2) * rg.deltak[1]) / gy_spoil.area,
      ),
      pp.scale_grad(
          gz_spoil,
          (z_scale * gz_spoil.area - (z_locs[-1] + 1 - Nz / 2) * rg.deltak[2]) / gz_spoil.area,
      ),
  )
  ```
  The `+ 1` in the y/z terms still doesn't match the 0-based `y_locs`/
  `z_locs` convention used everywhere else in this file -- CLAUDE.md's
  "Index convention" section documents 0-based as the deliberate,
  repo-wide internal convention. **Correcting this item's own title: this
  bug is `ArbEPI.py`-only, not "identically EPIcal.py's".**
  `sequences/EPIcal.py`'s post-readout spoiler block (`:150-157`, both
  before and after the per-shot-randomization rewrite) has never contained
  a `y_locs`/`z_locs`-based rewind term at all -- EPIcal applies no ky/kz
  encoding, so there's nothing to rewind on those axes (its own comment
  says exactly this: "no rewind term is needed on y/z here since, unlike
  ArbEPI, no ky/kz encoding was ever applied"); only its x-axis
  `gx_residual` cancellation is shared logic with ArbEPI, and that term
  isn't schedule-index-based, so it's unaffected by this `+1` issue.

  **Framing correction**: the previous "ends at ky = -deltak[1] instead of
  0" description is now stale -- that was accurate when the y-axis
  spoiler was a pure rewind-to-center term (pre-`420653a`:
  `pp.scale_grad(gy_spoil, -((y_locs[-1]+1-Ny/2)*deltak[1])/gy_spoil.area)`,
  no additive spoiling). Post-rewrite, y legitimately carries its own
  per-shot-randomized spoiling moment (`y_scale * gy_spoil.area`) on top
  of the rewind, so the correct framing is: the spoiler under-delivers by
  exactly `deltak[1]` relative to the intended `y_scale * gy_spoil.area`
  target, not "ends at -deltak[1] instead of 0."

  **Updated magnitude** (seed-0 default-params schedule, measured against
  the current `spoil_cycles_max=4.0` build, which replaced the old fixed
  `n_cycles_spoil=2`): the shortfall is still exactly `deltak[1] = 4.6296
  m^-1` (y) / `deltak[2] = 24.6914 m^-1` (z) in absolute terms (depends
  only on `Ny`/`Nz`/`deltak`, confirmed identical across shots 0-2), but
  as a *fraction* of the actually-delivered z-spoil area it's now
  **~0.56%-0.74%** (down from the old fixed ~1.1%), since `gz_spoil.area`
  moved from 2222.2 to a per-shot-randomized value in `[3333.3, 4444.4]`
  at the new `spoil_cycles_min/max = [3.0, 4.0]` range. Severity remains
  low (well under the spoiler's own dephasing margin). Fix direction
  unchanged: drop the `+ 1` to match the 0-based convention (or confirm
  via a fresh MATLAB comparison that the `+1` is intentional and update
  the comment instead), then re-verify against
  `tests/test_trajectory_matches_schedule.py`'s existing k-space coverage
  checks.

  Resolved 2026-09-18, per explicit user instruction ("fix it so that the
  spoilers achieve exactly ncycles_spoil cycles... dropping the +1"):
  `sequences/ArbEPI.py`'s y/z spoiler rewind terms now read
  `(y_locs[-1] - Ny / 2) * rg.deltak[1]` / `(z_locs[-1] - Nz / 2) *
  rg.deltak[2]`, matching the prephaser's own 0-based convention. Verified
  both algebraically and numerically (not just by re-running the existing
  test suite) that this actually delivers the stated goal, not just drops
  the literal `+1`: using the real built `gy_pre`/`gy_spoil` objects at
  shipped defaults, confirmed `gy_pre.area == -(Ny/2)*deltak[1]` exactly
  (the identity the prephaser's scale formula depends on), then computed
  the *total* accumulated y-gradient moment since shot start (prephase +
  blips + spoiler block) for a representative `(y_locs[0], y_locs[-1])`
  pair -- the old `+1` formula left the total moment short of the intended
  `y_scale * gy_spoil.area` target by exactly `deltak[1] = 4.6296`
  (matching this item's own previously-measured shortfall precisely), the
  fixed formula lands on the target with **zero** residual (`0.0` to
  float precision). I.e. the spoiler now delivers exactly the drawn
  cycles/voxel value with no schedule-dependent admixture, not just
  "closer." `x` was already correct and untouched (`gx_residual` isn't
  schedule-index-based, per this item's own text). Verified no
  regression: full test suite (154 passed, 17 skipped) and a fresh
  `main.py --ge` build (all four sequences `OK`, PNS/acoustics essentially
  unchanged from before the fix, as expected for a sub-1%-of-spoiler-area
  correction) both pass; the two touched lines were also reflowed to stay
  under ruff's line-length limit (no new lint errors beyond this file's
  pre-existing, unrelated `E501`s at `:119`/`:143`).
- [x] **139. `preprocessing/config.py`'s `load_seq_params` reads
  `scan_info.mat` via a bare `h5py.File`, not `matio.read_mat`,
  contradicting `matio.py`'s own unconditional stated rule.** [verify,
  not live today; citation updated 2026-09-15 against `255bdf8` --
  `config.py`'s `threshold_mask` field was renamed to `crop` with a 9-line
  docstring expansion above `load_seq_params`, shifting it from
  `config.py:169-200` (body `:177-199`) to `config.py:178-209` (body
  `:186-209`); substance unchanged] `config.py:186-208` opens
  `paths.scan_info` directly
  and reads every field with plain `f[name][()]`
  (`.item()`/`.ravel()`), never calling
  `preprocessing.matio.read_mat`/`read_mat_array`. `matio.py`'s module
  docstring is explicit: "Use these for every hdf5storage-written `.mat`
  this pipeline reads (`scan_info.mat`) -- never `scipy.io`... never a
  bare `h5py` read without the transpose." Every field `load_seq_params`
  reads today is a scalar or a short 1D vector (`Nx`, `TR`, `TE_degre`,
  etc.), and `matio.py`'s own docstring confirms the missing transpose is
  a values no-op for those shapes (only a singleton axis moves) -- so
  this isn't a live correctness bug today, and
  `test_load_seq_params_round_trips_a_scan_info_fixture` (which writes
  its fixture pre-transposed exactly like real hdf5storage output)
  passes. But it's a direct deviation from the stated convention and a
  latent trap: if a future field added to the `scan_info.mat` snapshot
  (or to `SeqParams`) is 2D+ (a matrix, not a scalar/vector), reading it
  through this bare-`h5py` path instead of `matio.read_mat_array` would
  silently return it axis-reversed -- exactly the class of bug
  `matio.py` exists to prevent, and the same class items 44/64/91/108/120
  already document elsewhere in this codebase for the sibling
  FFT-shift-convention mistake. `preprocess.py`'s own
  `load_kxoe`/`load_schedules` (reading the same file) already go through
  `matio.read_mat`/`read_mat_array` correctly, so `config.py` is the
  outlier, not the rule. Fix: route `load_seq_params` through
  `matio.read_mat`/`read_mat_array` like every other `scan_info.mat`
  reader in this repo.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **146. `lib/make_readout_grads.py`'s POPE readout can hard-crash
  (`AssertionError`) on a legitimate small-readout-FOV/sparse-mask
  combination, with no fallback and no actionable guidance toward the fix.**
  [measured] `make_readout_grads.py:245-260` sizes the flat-top readout
  amplitude from Nyquist-critical sampling alone --
  `A = min(deltak[0] / dwell, sys.max_grad)`, i.e. purely a function of
  `dwell` and readout FOV (`deltak[0] = 1/fov[0]`) -- with no awareness of
  how much k-space area the phase-encode blip turnaround (`M =
  max(a1, a_d)`, driven by the largest consecutive-sample ky/kz step in the
  schedule) is about to consume from the same lobe. When `A` is too large
  relative to the target x-resolution (`S = Nx*deltak[0] = 1/res[0]`) and
  `M`, the required flat-top duration goes negative and line 258's
  `assert flat >= 0` fires: `'Readout lobe would be triangular (ramps alone
  exceed the required area) -- unsupported; would need A =
  sqrt(2*S/(1/slew_rise + 1/slew_fall)).'` -- a hard crash mid-build, not a
  warn-and-fall-back like `calc_te_tr_delays` (item 144) uses for its own
  unachievable-parameter case.

  Reproduced against a real collaborator-supplied custom sampling mask
  (109x91, 70 samples, R~142 -- see the "Using custom ky-kz-t sampling
  masks" README section / PR #3): `Nx=91`, `res=[2,2,2]mm`
  (`fov_x=182mm`), `ETL=70`, `Nshots=1` gives `max_ky_step=19`,
  `max_kz_step=17` from `mask2epi_radial`'s ordering -- large jumps,
  since a 70-point mask this sparse forced into one 70-echo train has few
  short hops available -- and at the repo's default `dwell=2e-6` this
  assertion fires immediately; `dwell=4e-6` (or, equivalently, oversampling
  the readout FOV to `Nx~160+` at the same `res_x=2mm`, i.e. `fov_x` up to
  ~320mm+, leaving `dwell` untouched) both clear it, confirming `A`'s
  `1/(fov_x * dwell)` dependence is exactly the lever (doubling either
  factor halves `A` and produces the same `Nfid`/`Tread`, ~0.45ms, either
  way). This is a real, reproducible failure mode independent of the
  custom-mask machinery itself (PR #3's `custom_mask_path` loading/
  validation all worked correctly here; the crash is purely downstream in
  gradient design) -- any sufficiently sparse/scattered mask at a
  small-enough readout FOV would trigger it, custom or built-in
  `sampling_method`. Not investigated further / not fixed here per
  explicit instruction to treat as a separate follow-up. Fix direction:
  at minimum, name both remedies (`dwell`, readout-FOV oversampling) in the
  assertion message so a user hitting this isn't left to reverse-engineer
  the `A`/`S`/`M` algebra themselves; a fuller fix would have
  `make_readout_grads` fall back to solving for a smaller `A` (per the
  message's own `sqrt(2*S/(1/slew_rise + 1/slew_fall))` formula) rather
  than requiring the caller to hand-tune `dwell`/`Nx` until it happens to
  fit.

  Resolved 2026-09-15: reproduced independently against the repo's own
  *default* (non-custom-mask) params after an in-progress, uncommitted
  resolution change (`res` 0.9mm -> 2.4mm, `N` 240x240x45 -> 90x90x60,
  `fov` unchanged at 216mm) -- confirming this is purely
  `1/res[0]`-vs-ramp-area structural, not mask-sparsity-driven as
  originally written above: at the shipped `dwell=2e-6`, the POPE ramps
  alone (`A*(r+d)/2`, with `A` pinned at `sys.max_grad` since
  `1/(fov[0]*dwell)` already exceeds it) consume more k-space area than
  `Nx*deltak[0]` needs even with zero blip contribution (`M=0`), so no
  mask/ETL/trajectory choice could have avoided it at that `Nx`/`dwell`.
  Fix direction 1 (`dwell`, named in the assertion message above) is what
  got implemented, per explicit user request rather than the "fuller fix"
  direction 2 (solving for a smaller `A`): `dwell` is no longer a fixed
  `params.py` field at all -- `lib/readout_from_params.py`'s new
  `find_min_feasible_dwell` linearly searches ADC-raster-quantum
  multiples of `dwell` (the required flat-top duration is monotonically
  non-decreasing in `dwell`, so the first feasible one found is also the
  fastest) and `make_readout_grads_from_params` calls it internally --
  every existing 3-arg call site (`ArbEPI.py`/`EPIcal.py`/`noise.py`,
  `plot/compare_readout_pns.py`, and the test suite) needed no
  signature change. At the reproducing config this landed on `dwell=4e-6`
  (one raster step up from the old fixed `2e-6`), which also happens to
  drop the readout out of the hardware-clamped regime entirely (echo
  spacing 392us/line); full ArbEPI/EPIcal/noise/deGRE builds all pass
  `ge/check.py` feasibility with peak PNS well under the 80% normal-mode
  line (69.6%/64.5%/0%/77.4%) at this lower resolution. One test
  (`test_arbepi_kx_oversamples_when_nyquist_rate_exceeds_max_grad`) had
  to pin a local `Nx=240` override so it keeps exercising the
  hardware-clamped/oversampled branch regardless of the global default's
  own `Nx`, since auto-search now actively steers away from that regime
  whenever a larger dwell both fixes feasibility and clears the clamp.
  `sequences/deGRE.py`'s unrelated `dwell_degre` floor (previously
  `params.dwell`, i.e. always exactly `sys.adc_raster_time`) now reads
  `sys.adc_raster_time` directly -- behavior-preserving, no coupling to
  the EPI search. Not addressed: `dwell` is not surfaced into
  `scan_info.mat`'s scalar snapshot (it never was, even when fixed), so a
  `preprocessing/`-side consumer keying off the realized dwell (e.g. a
  future `calibrate_delay.py` refinement) still has no direct read path --
  only a printed console line at `ArbEPI.py` generation time.
- [x] **147.** Resolved: `balanced_factors` now restricts its candidate
  search to `(Ry, Rz)` pairs that evenly divide `(Ny, Nz)` (raising a
  clear `ValueError` if none exist, e.g. `balanced_factors([64,64], 9)`,
  rather than silently returning a non-dividing pair) instead of picking
  purely by closest FOV-weighted log-ratio. At the shipped default
  `(240, 45, 9)`, the restricted search returns `(3, 3)` -- same as the
  pre-`b369ba7` behavior -- so the crash is gone; the docstring's worked
  example was rewritten to `(240, 60, 4) -> (4, 1)`, which does survive
  the restriction and still demonstrates non-square reweighting. Updated
  `tests/test_caipi_sample.py`'s affected cases accordingly and added
  regression tests: `test_balanced_factors_raises_when_no_factor_pair_divides`,
  and shipped-`(240,45,9)`-config tests in both `test_caipi_sample.py` and
  `test_ticaipi_sample.py` asserting the real `params.Nshots*ETL` sample
  count and no `ticaipi_sample` raise.
- [x] **148.** Resolved: `plot/compare_readout_pns.py` now imports and
  calls `resolve_omegas(p0, rng=np.random.default_rng(p0.seed))` instead
  of `gen_sampling_masks(p0.R, p0, ...)` directly. Also broadened the
  `assert p0.seed is not None` a few lines above to `assert p0.seed is not
  None or p0.custom_omegas is not None`, since `seed` is `None` by design
  on the custom-mask path.
- [x] **149.** Resolved together with item 127: `plot_one_tr` now builds
  `echo_centers = t_adc[n_fid//2::n_fid]` (one ADC-center timestamp per
  echo) and marks TE via the same shared
  `plot.plotting.nominal_te_value(echo_centers, params.ETL)` helper,
  replacing the fixed-parity `(ETL-1)//2` index. Docstring updated to
  describe the parity-aware behavior.
- [x] **150.** Resolved: `noise.py` now computes `pad_duration =
  pp.calc_duration(rg.gro) - pp.calc_duration(rg.adc)` directly, dropping
  the extra `+ sys.adc_dead_time` term (`rg.adc.dead_time` is already `0`
  by construction, so adding the real scanner dead time back on top was
  double-subtracting it). Added
  `test_noise_repetition_duration_matches_epi_readout` in
  `tests/test_trajectory_matches_schedule.py`, building a real
  `noise.seq` and confirming its first `[ADC + delay]` repetition sums
  exactly to `rg.gro`'s duration.
- [x] **151.** Resolved: `run_b0map()`'s try/except now wraps the whole
  per-sequence body (subprocess call through `save_recon_nifti`), not just
  the julia subprocess call, catching `Exception` and printing `ERROR
  [{seqname}]: ...\nSkipping...` -- matching `run_rss.py`'s exact pattern.
  Verified against the existing `tests/test_preprocessing_run_b0map.py`
  suite (all 5 tests still pass).
- [x] **159.** Resolved: added a dedicated `_read_floats` helper
  (bypassing `_r`'s generic length-1 collapse) and used it for the five
  array-valued float reads in `_read_grad`'s raster/corner-points branches
  and `_read_arbitrary`'s `time`/`magnitude`/`phase`. Verified with a real
  `write_ceq`/`read_pge` round trip (a built `ArbEPI.pge`) and a synthetic
  `n_samples=1` case confirming `_read_arbitrary` now returns a length-1
  tuple, not a bare scalar.
- [x] **166. `plot/compare_readout_pns.py`'s `_overlay_figure` centers its
  "gx zoom" panel ~8ms (about 7.5 echo spacings) away from the actual
  nominal-TE echo, because it mixes two different time origins.** [measured;
  citation updated 2026-09-19 against `ddb962a` -- `compare_readout_pns.py`'s
  own citations (`:68`,`:81`,`:92`) confirmed still exactly accurate; the
  supporting `sequences/ArbEPI.py` line refs shifted again, from
  `:222-227`/`:236` to `:228-233`/`:242` (item 138's post-readout spoiler
  fix inserted lines above this section); substance unchanged]
  `_build` (`compare_readout_pns.py:68`) reads `te_realized` from
  `scan_info.mat`'s `schedules[..., 2]`, which CLAUDE.md's ".mat file
  format" section defines as "echo time in seconds since RF excitation" --
  i.e. relative to the RF pulse, not to the start of the sequence/shot.
  `_overlay_figure` (`:81`) instead samples gradients via
  `sample_gradients_tesla_per_m(v['seq'], time_range=(0.0, p.TR))`, whose
  `t=0` is the absolute start of shot 0's block sequence -- which begins
  with a fat-sat pulse and spoiler block (`sequences/ArbEPI.py:228-233`)
  *before* the excitation RF (`:242`), not the RF itself. Line 92,
  `t_c = v['te_realized']`, uses the RF-relative value directly as an
  index into the absolute-time-sampled array, with no correction for the
  fat-sat/spoiler lead-in. Reproduced directly against this repo's shipped
  default params (`Nframes=1`, seed=0): `seq.calculate_kspace()`'s
  `t_excitation[0]` = 8.052 ms (the true absolute RF start), `te_realized`
  = 34.90 ms, so the script's `t_c` (34.90 ms) is short of the correct
  absolute reference (`t_excitation[0] + te_realized` = 42.95 ms) by
  exactly 8.052 ms -- at this config's echo spacing `D` = 1076 us, about
  7.5 echo spacings, far outside the plotted `±1.5*D` zoom window. The
  panel's x-axis label ("time relative to each variant's nominal TE echo")
  and title ("~3 echo spacings around the TE echo... slow rise on the left
  of each lobe, fast fall on the right") both therefore describe an
  earlier, unrelated echo of the train, not the nominal-TE echo they claim
  to show. Scope is narrow: only `ax_gx`'s zoom window is affected -- the
  printed comparison table, the `ax_pns` total-PNS overlay curve, and the
  separate per-variant `plot_pns_one_tr` figures all use correct absolute
  time references and are untouched by this bug. Since the fat-sat/spoiler
  timing is essentially identical between the `symmetric`/`pope` variants
  (governed by `params.fatsat`/spoiler design, not
  `ro_slew_rise`/`ro_slew_fall`/`blip_slew`), both curves are shifted by
  roughly the same amount, so the two curves stay comparable to each
  other even though neither is anchored where the plot claims. Doesn't
  touch any shipped `.seq`/`.pge` output or the `main.py` pipeline -- only
  this one-off analysis script's `compare_pns.png` gx-zoom panel (last
  run 2026-08-27 per CLAUDE.md's PNS finding history). Fix: compute the
  absolute RF start time (e.g. `seq.calculate_kspace()[2][0]`) inside
  `_build` and use `t_c = t_excitation0 + te_realized` in
  `_overlay_figure`.
  Resolved 2026-10-09 (backlog sweep): fixed; `_build` records the absolute RF start (`seq.calculate_kspace()[2][0]`) and `_overlay_figure` centers on `t_excitation0 + te_realized`. Re-ran the script: both variants' gx now cross zero at t = 0.
- [x] **167.** Superseded, 2026-09-22 against `9eaee07`: `recon/recon_frames.py`
  and `recon/run_rss.py` (the two files this item is entirely about) were
  both deleted outright in the `recon/` 25-modules-to-7 consolidation
  (commits `581d220`..`df31c63`) -- the sigpy-only RSS driver and its
  shared per-frame loop no longer exist anywhere in the tree. No current
  `recon/` module (`mslr.py`, `operators.py`, `run_recon.py`,
  `L1-wavelet_TV_B0_SENSE.py`, `lowres_calib.py`, `analysis.py`) calls
  `load_smaps()` at all (repo-wide grep confirms zero hits), so the
  unconditional-smaps-load-crashes-RSS-only-recon failure mode this item
  described has no surviving code path.
- [x] **168. `lib/make_excitation_pulse.py`'s (and `sequences/deGRE.py`'s
  identical inline copy) post-`trap4ge` RF/slice-select resync has no guard
  against producing a negative gradient delay.** [measured, not live today]
  `make_excitation_pulse.py:42` (and `deGRE.py:82`, an intentional inline
  duplicate per that file's own docstring) computes
  `gz_ss.delay = rf.delay - gz_ss.rise_time` to re-center the RF pulse in
  `gz_ss`'s flat top after `trap4ge` rebuilds the trapezoid with raster-
  rounded rise/flat/fall times (`trap4ge` always resets `delay` to 0
  regardless of whether rounding changed anything, per `deGRE.py`'s own
  docstring paragraph explaining why this resync exists). `rf.delay` is
  fixed at RF-pulse-construction time (effectively `max(pre-trap4ge
  gz.rise_time, sys.rf_dead_time)`); if `crt` is large enough that
  `trap4ge`'s rounded-up `gz_ss.rise_time` exceeds that margin, the
  subtraction goes negative, which pypulseq's `seq.check_timing()` flags
  as a hard `NEGATIVE_DELAY` error. Reproduced directly by calling
  `make_excitation_pulse` with the repo's real default `fa`/`rf_dur`/
  `rf_tb`/`fov`/`sys` at three `crt` values: shipped default `crt=4e-6` ->
  `gz_ss.delay=88.00us` (safe, matches CLAUDE.md's "trap4ge is a proven
  no-op at crt==grad_raster_time" claim); the one alternate value CLAUDE.md
  itself names as a plausible future setting, `crt=20e-6` (reverting to
  Siemens-dual-raster compatibility) -> `gz_ss.delay=80.00us` (still safe);
  but `crt=150e-6` (roughly `rf.delay`'s own 100us margin) ->
  `gz_ss.delay=-50.00us`, and adding the resulting `gz_ss` to a block and
  calling `seq.check_timing()` confirms pypulseq reports `error_type=
  'NEGATIVE_DELAY'`. So this is a real, reproducible gap -- no
  `assert`/`max(0, ...)` clamp documents or enforces the implicit
  "trap4ge's rounding delta must stay under rf.delay's margin" assumption
  -- but it isn't reachable at the shipped `crt` and isn't reachable at the
  one alternate `crt` value this codebase's own docs contemplate either, so
  it's in the same "not live today" category as items 45/122. Flagging
  because the resync logic itself fails silently at the point of cause (a
  future change to RF pulse timing -- shorter `sys.rf_dead_time`, longer
  slice-select rise time -- could trip it with no defensive check to
  explain why `check_timing()` suddenly fails). Fix direction: either clamp
  (`gz_ss.delay = max(0.0, rf.delay - gz_ss.rise_time)`, accepting the
  pulse re-decenters slightly rather than crashing) or add an explicit
  `assert gz_ss.rise_time <= rf.delay` with a message naming the `crt`/
  `rf.delay` relationship, in both `make_excitation_pulse.py` and
  `deGRE.py`.

  Resolved 2026-09-18, per explicit user instruction (direction (b), hard
  assert): added `assert gz_ss.rise_time <= rf.delay` immediately before
  the resync line in both `make_excitation_pulse.py` and `deGRE.py`'s
  inline duplicate, each with a message naming the actual `gz_ss.rise_time`/
  `rf.delay`/`crt` values so a future trip point straight to the cause
  instead of surfacing as an opaque downstream `NEGATIVE_DELAY` from
  `seq.check_timing()`. Verified the assert doesn't fire at the shipped
  default `crt=4e-6` (full test suite: 154 passed, 17 skipped; fresh
  `main.py --ge` build succeeds with all four sequences `OK`).
- [x] **169.** Closed as no longer live 2026-09-16 (against `4e23f9a`) --
  not a code fix, a config change. `params.py`'s default protocol was
  switched from the old 240x240x45/R=9/TE=34.9ms config to "ABCD"
  (2.4mm iso, 90x90x60, R=6, TE=30ms, commit `946aeeb`), and under the new
  defaults a fresh `main.py --ge` build prints no `calc_te_tr_delays`
  TE-feasibility warning at all -- confirmed directly this pass (full
  build, all four sequences `OK`, no warning in the log). Re-measured the
  underlying mechanism this item describes (the golden-angle start-flip
  changing `max_blip_steps`'s worst-case step) under the new defaults: it
  still nudges the worst-case step by 1 (`max_kz_step` 9->10 with the flip
  on; `max_ky_step` unchanged at 18 either way), so the mechanism itself is
  real and unfixed -- but at the new, much smaller matrix size it no longer
  pushes `min_te` past the prescribed `TE`. Revisit (reopen under a new
  item number, don't reuse 169) if a future config change reintroduces a
  `calc_te_tr_delays` TE-feasibility warning; the original finding's
  mechanism and reproduction methodology are preserved below for
  reference. Original text follows:

  `mask2epi_radial`'s golden-angle echo-train start-flip
  logic increased the worst-case ky blip step, pushing `min_te` above the
  prescribed `TE` in the (now-superseded) shipped default config -- the
  realized TE was silently ~0.2 ms later than documented, not the "min TE
  34.86 ms" CLAUDE.md's PNS finding history cites. [measured, was live in
  the shipped default config at the time] Commit `b18266c` ("distribute radial echo-train
  starts via golden angle") added `lib/mask2epi.py`'s
  `_golden_angle_flip_start` helper, which flips which physical end of
  each shot's spoke becomes schedule index 0 ("before") based on a
  running full-circle golden-angle target, so echo-train start directions
  spread around the whole circle instead of clustering in one half (see
  `mask2epi_radial`'s own docstring for the full rationale -- this part of
  the change is a deliberate, documented improvement, not itself a bug).
  But changing which points land at the start/end of each shot's tour
  also changes the largest consecutive-sample ky/kz jump `max_blip_steps`
  measures across the whole schedule, which
  `lib/make_readout_grads.py`/`calc_te_tr_delays.py` size the readout's
  blip-turnaround geometry (and hence `gro`'s duration and
  `ReadoutGrads.echo_offset`) against. Reproduced directly against this
  repo's real seed-0 default-params schedule (`load_params()`,
  `resolve_omegas`, `mask2epi_radial` per frame): `max_blip_steps` with
  `_golden_angle_flip_start` forced to always return `False` (reproducing
  the pre-`b18266c` start-selection behavior) gives `max_ky_step=37`, vs.
  **`max_ky_step=39`** with the flip active (current code) -- `max_kz_step`
  unchanged at 8 either way. This 2-sample increase in the worst-case blip
  widens the readout's required blip-turnaround area, which increases
  `pp.calc_duration(gro)` and therefore `calc_te_tr_delays`'s `min_te =
  ... + (ETL/2 - 0.5) * pp.calc_duration(gro)` term. Confirmed end to end:
  a fresh `uv run python main.py --ge` build (full default params, seed 0)
  now prints `UserWarning: Minimum achievable TE (35.104 ms) exceeds
  prescribed TE (34.900 ms)` from `lib/calc_te_tr_delays.py:54` -- a
  warning absent from every prior baseline in this file, and from
  CLAUDE.md's own "PNS finding history" section, which cites "**min TE
  34.86 ms**" for these exact tuned defaults (`slew_derate=100,
  ro_slew_rise=100, ro_slew_fall=120, blip_slew=105`). Per CLAUDE.md's own
  documented `calc_te_tr_delays` contract ("only warns, never raises... 
  silently falls back to zero padding delay, so the sequence still builds
  with the *wrong* TE/TR baked in"), the shipped default `ArbEPI.seq`
  today silently builds with `te_delay=0` and a realized TE of
  `min_te=35.104 ms`, not the prescribed `34.9 ms` -- a ~0.2 ms/~0.6%
  timing error baked into every default-params sequence this repo
  generates, with no error or loud warning in `main.py`'s own summary
  output (the warning appears mid-build, easy to miss in a long log, and
  `main.py --ge`'s own `OK`/feasibility summary says nothing about TE
  accuracy). This also means the PNS/acoustics/TE numbers throughout
  CLAUDE.md's "PNS finding history" (79.8% peak "at min TE 34.86 ms") and
  this file's own historical entries are now stale on the TE axis, on top
  of item 111/123's already-tracked acoustics staleness and this pass's
  own "Current baseline" table's updated acoustics/PNS figures above.
  Severity: real, live, and silent -- not "not live today" like items
  45/107's sibling 122/168 -- but bounded (a fraction of a millisecond,
  well inside typical EPI timing tolerances, and PNS/feasibility are still
  `OK` per this pass's fresh `main.py --ge` build). Fix direction: either
  (a) treat this as an accepted, deliberate cost of the golden-angle
  start-spreading improvement and update `TE` in `params.py` (or
  `blip_slew`/other slew tuning) to restore margin, re-verifying PNS per
  CLAUDE.md's own "re-verify after any seed/mask/R/ETL/resolution change"
  guidance (a golden-angle start-direction change is exactly this kind of
  schedule-affecting change, even though it isn't literally a
  seed/mask/R/ETL/resolution edit), or (b) revisit whether
  `_golden_angle_flip_start` can be constrained to avoid increasing the
  worst-case blip step while still spreading start directions. Either way,
  CLAUDE.md's "PNS finding history" numbers need refreshing to match --
  out of scope to edit this pass (only `docs/review-findings.md` may be
  modified), flagged here for the next pass that touches it.
- [x] **170. `lib/calc_te_tr_delays.py`'s `min_tr` formula omits `gy_spoil`
  from its pre-excitation (fat-sat crusher) spoiler-block duration term,
  while that block now actually plays `gx_spoil`/`gy_spoil`/`gz_spoil`
  together -- undercounts `min_tr` under anisotropic resolution.**
  [measured, not live at the shipped isotropic default, live and
  quantified under anisotropic `res`] Commit `6237867` ("Add gy to fat-sat
  crusher, cancel gx readout residual in spoiler") changed
  `sequences/ArbEPI.py`'s (and `EPIcal.py`'s) fat-sat crusher block to play
  all three spoiler axes together:
  ```python
  seq.add_block(
      pp.scale_grad(gx_spoil, x_scale),
      pp.scale_grad(gy_spoil, y_scale),
      pp.scale_grad(gz_spoil, z_scale),
  )
  ```
  but `lib/calc_te_tr_delays.py` was not touched by that commit, and its
  `min_tr` formula's term for that same block still accounts for only x/z:
  ```python
  # lib/calc_te_tr_delays.py:61
  min_tr = (
      pp.calc_duration(rfsat)
      + max(pp.calc_duration(gx_spoil), pp.calc_duration(gz_spoil))   # no gy_spoil
      ...
  ```
  (the function's *second*, post-readout spoiler term, `:67`, does
  correctly include `gy_spoil` -- `gy_spoil` has been a parameter to this
  function since before this diff, so only the first term's `max(...)`
  call was missed, not a plumbing gap.) Reproduced and quantified: at the
  current isotropic default (`res=[0.9,0.9,0.9]mm`) all three spoiler
  durations are equal (4.676 ms derated), so `max(gx,gz)` trivially equals
  `max(gx,gy,gz)` and the bug is inert today -- confirmed by this pass's
  `main.py --ge` build showing no `min_tr` warning. Varying only `res[1]`
  (the y/phase-encode resolution) reproduces a real, growing undercount:

  | `res_y` | `dur(gy_spoil)` | `min_tr` undercount |
  |---|---|---|
  | 0.90 mm (default) | 4.676 ms | 0.000 ms (inert) |
  | 0.70 mm | 5.872 ms | 1.196 ms (live) |
  | 0.50 mm | 8.016 ms | 3.340 ms (live) |
  | 0.30 mm | 13.028 ms | 8.352 ms (live) |

  Confirmed directly by assembling the real two-block (fat-sat + crusher)
  sequence at `res_y=0.3mm` and measuring its actual duration (17.388 ms)
  against what `min_tr`'s formula computes for that same part (9.036 ms)
  -- an 8.352 ms gap, exactly `calc_duration(gy_spoil) -
  max(calc_duration(gx_spoil), calc_duration(gz_spoil))`. Effect: since
  `min_tr` is under-reported, `tr_delay = floor((TR - min_tr)/raster) *
  raster` comes out larger than the true minimum requires, so the
  *realized* total TR runs measurably longer than intended by exactly the
  undercount -- the mirror-image failure mode of the TE bug CLAUDE.md
  already documents fixing ("saved per-echo times and the realized TE ran
  ~0.6-0.7 ms late because calc_te_tr_delays's min_te omitted the gro1
  lead-in block..."), just for TR and via this newly-introduced omission.
  `seq.check_timing()` cannot catch this -- it only validates raster
  alignment of the already-correct real blocks, not that
  `calc_te_tr_delays`'s own estimate matches them. No test exists for
  `lib/calc_te_tr_delays.py` at all (`tests/` has no
  `test_calc_te_tr_delays.py`, matching item 144's own coverage-gap
  finding), so nothing would catch this. Fix: change
  `lib/calc_te_tr_delays.py:61` to `max(pp.calc_duration(gx_spoil),
  pp.calc_duration(gy_spoil), pp.calc_duration(gz_spoil))`, and add an
  anisotropic-resolution regression case (could share test infrastructure
  with item 142's suggested anisotropic-`res` test for `make_spoilers.py`).
  Resolved 2026-10-09 (backlog sweep): fixed; `min_tr`'s fat-sat crusher term now includes `gy_spoil`. Default protocol (water, isotropic) unchanged; with item 142's shared spoiler duration the omission is unreachable anyway.
- [x] **171. `ge/coppe.py`'s hop-2 SSH-failure fix (commit `928157a`) was
  applied to only 1 of 7 ssh/scp invocations in the file, leaving the
  identical silent-failure mode live on every other hop.** [measured code
  state; the underlying failure mode was previously verified live by this
  same commit's own investigation, not independently re-triggered here;
  citation updated 2026-09-29 against `87f9323` -- line numbers below
  shifted ~10 lines, and hop-2's `BatchMode=yes`/`PreferredAuthentications=
  publickey` has since been replaced by an Okta askpass (see item 173);
  the `-q` finding itself is unchanged]
  The commit's own comment (`ge/coppe.py:133-135`) states, as an empirical
  finding, that `-q` "suppresses the actual auth-failure text too (e.g.
  'Host key verification failed.'), not just the progress meter" -- and
  removes `-q` from `_TRANSFER_SCRIPT`'s hop-2 `scp` (`ge/coppe.py:151-152`)
  for exactly that reason, alongside a new `_ssh_env()` helper (stripping
  `DISPLAY`/`SSH_ASKPASS`/`SSH_ASKPASS_REQUIRE`) and `BatchMode=yes`/
  `PreferredAuthentications=publickey` to force a fast, diagnosable
  non-interactive failure instead of an askpass fallback -- a real,
  structural fix, not a fragile stderr-text-classification one (no
  output-heuristic grepping was introduced anywhere in the diff). But `-q`
  is still present, unremoved, on every other ssh/scp call in the module:
  `ge/coppe.py:251` (`discover_relay_ip`'s `ssh -q user@relay`), `:274` and
  `:286` (`stage_tarball_on_relay`'s `ssh -q ... mktemp -d` and `scp -q`),
  `:303` (`cleanup_relay_staging`'s `ssh -q ... rm -rf`), and `:337-339`
  (`build_ssh_prefix`, both the outer local->epyc/goliath hop and the
  nested epyc/goliath->scanner hop -- used by every `run_remote` call:
  `query_existing_entries`, `query_run_entries`, `claim_entry_numbers`,
  `release_locks`, and the transfer trigger itself). Since `-q` suppresses
  the SSH client's own client-side auth-failure diagnostics (not remote-
  command output, which `-q` doesn't affect), an authentication failure on
  any of these remaining hops -- e.g. a rotated/expired hop-1 key, a relay
  host-key change, a bad `--user` -- would still surface only as
  `run_remote`'s generic `RuntimeError(f'remote command failed (exit
  {result.returncode})\n{detail}')` with `detail` empty or unhelpful,
  reproducing the exact "bare, undiagnosable exit 1" symptom this commit
  set out to fix, just on a different hop. Not a rare edge case: hop 1
  (`query_run_entries`, the very first network call `main()` makes) is on
  the critical path of every single invocation. `run_remote`'s docstring
  (`ge/coppe.py:361-372`) discusses only the `DISPLAY`/askpass side of this
  fix and doesn't mention that `-q` independently undermines the
  "surfaces as diagnosable error" property the commit message claims for
  the fix as a whole. Fix direction: drop `-q` from the same five
  remaining call sites (keeping stderr capture, already correct there) the
  same way it was dropped from `_TRANSFER_SCRIPT`.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **181. `sequences/deGRE.py`'s ADC delay is derived from a pre-`trap4ge`
  gradient object, not the one actually played -- if `crt` ever diverges from
  `grad_raster_time`, the readout's first sample lands inside the gx ramp
  instead of on the flat top.** [measured; citation updated 2026-09-19
  against `ddb962a` -- line numbers below drifted by ~22 lines (the
  `gxtmp`/`adc` block from `:112-119` to `:134-141`, the `gx` block from
  `:122-129` to `:144-151`, `params.py`'s `crt=4e-6` comment from `:287`
  to `:290`); substance unchanged] `deGRE.py:134-141`:
  ```python
  gxtmp = pp.make_trapezoid(
      'x', system=sys, amplitude=params.Nx_degre * deltak[0] / Tread, flat_time=Tread
  )
  ...
  adc = pp.make_adc(params.Nx_degre, system=sys, duration=Tread, delay=gxtmp.rise_time)
  ```
  `gxtmp` is a plain `pp.make_trapezoid(...)`, never passed through `trap4ge` --
  it exists only so `gx_pre`'s area can be derived from `-gxtmp.area / 2` and so
  `adc.delay` can be set from its `rise_time`. But the gradient actually played
  during the readout, `gx` (`:144-151`), is a *separate* object built afterward
  with a slightly different `flat_time` (`Tread + adc.dead_time`) and *is*
  passed through `trap4ge(..., crt, sys)`, which rounds rise/flat/fall times up
  to `crt` multiples -- so `gx.rise_time` only equals `gxtmp.rise_time` when
  `trap4ge` is a no-op, i.e. `crt == grad_raster_time` (today's shipped
  default, `crt = 4e-6`, per `params.py:290`'s comment). Reproduced directly:
  at `crt=4e-6`, `gxtmp.rise_time == gx.rise_time == 156 us` (inert); at
  `crt=20e-6` (the one alternate value CLAUDE.md itself names as a plausible
  future setting, for Siemens-dual-raster compatibility), `gx.rise_time`
  becomes `160 us` while `adc.delay` stays at `gxtmp`'s stale `156 us`.
  Building the real `generate_degre()` output at `crt=20e-6` and inspecting
  the first acquisition block confirms the consequence directly: the gx flat
  top starts at `0.00016 s` but the ADC starts at `0.000156 s` -- 4 us (one
  full dwell) early, so the ADC's first sample (centered at
  `adc.delay + 0.5*dwell = 0.000158 s`) lands during the ramp, not the flat
  top, corrupting kx-trajectory linearity for that sample.
  `seq.check_timing()` passes (it only validates raster alignment of each
  object in isolation, not cross-object consistency between `adc.delay` and a
  *different* gradient's realized rise time), and no test exercises
  `crt != grad_raster_time` for deGRE (`tests/test_trajectory_matches_schedule.py`'s
  only deGRE-specific cases, `test_degre_excitation_is_centered` and
  `test_degre_raises_actionable_error_below_minimum_tr`, neither vary `crt`
  nor check ADC/gradient alignment). Distinct from the two already-documented
  "same class" `trap4ge`-resync issues (the RF-pulse decentering CLAUDE.md's
  `trap4ge` paragraph describes, and item 168's `gz_ss.delay` negative-delay
  gap): `gxtmp` itself is never passed through `trap4ge`, so it's outside the
  audited "0 of 11 real call sites" set those cover -- this bug is the
  *mismatch* between an untransformed reference object and the transformed
  one actually played, not a `trap4ge` call site misbehaving. Fix: derive
  `adc.delay` from the same post-`trap4ge` gradient that's actually played
  (e.g. build/trap4ge `gx` first, or trap4ge `gxtmp` too, before reading a
  rise time for `adc.delay`), and add a regression test building
  `generate_degre` at a non-default `crt` (e.g. `20e-6`) asserting
  `adc.delay == gx.delay + gx.rise_time`.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **182.** Superseded, 2026-09-22 against `9eaee07`: `recon/recon_frames.py`
  (the file this item's `use_parfor=True`/`ProcessPoolExecutor.map()`
  eager-drain finding is entirely about) was deleted outright in the
  `recon/` 25-modules-to-7 consolidation. No current `recon/` module
  reimplements a `use_parfor`/parallel-frame-dispatch concept at all (the
  current batch drivers in `run_recon.py`/`lowres_calib.py` process one
  dataset synchronously, no `ProcessPoolExecutor` anywhere in `recon/`), so
  there is no surviving code path for this finding.
- [x] **183. `preprocessing/julia/b0map.jl`'s `romeo_finit` never receives
  the sensitivity maps the module docstring says replace its noisy
  coil-combine fallback -- the ROMEO-unwrapped `finit` is always built from
  the same low-SNR phase-contrast combine, regardless of whether real `smap`
  was loaded.** [verified by code reading -- no `julia` executable available
  in this environment to execute it, same constraint this repo's own test
  suite already accepts for this file] The module docstring (`b0map.jl:71-90`)
  states the `smap` feature "replaces MRIFieldmaps' own phase-contrast
  coil-combine fallback (`coil_combine(images, nothing)`, ...) with a true
  matched-filter combine (`coil_combine(images, smap)`, ...)", motivated by
  reduced noise "in this pipeline's real low-per-coil-SNR object-center
  regions." That's accurate for the main fit call, `b0map(finit, images,
  echotime; smap, mask, precon)` (`:242`), which does receive `smap`. But
  `romeo_finit(images, echotime, mask)` (`:192-198`) -- the function that
  builds the NCG solve's *initial guess* by ROMEO-unwrapping the coil-combined
  phase difference -- has no `smap` parameter at all, and its one
  `coil_combine` call (`:193`) is hardcoded `coil_combine(images, nothing)`
  unconditionally. In `main()` (`:200-242`), `smap` is fully loaded from
  `smaps_h5_path` (`:221-231`) *before* `finit = romeo_finit(images,
  echotime, mask)` is called (`:234`) -- so a real `smap` is sitting right
  there, unused by the one call that could use it. Since `main()`'s own
  docstring stresses that a bad `finit` can make the NCG solve converge to
  the wrong 2π branch entirely (not just a locally noisier optimum), this gap
  means the `smap` improvement documented in CLAUDE.md's B0 off-resonance
  section is only half-applied: the initial guess is seeded from exactly the
  noisier combine the feature was added to move away from, in precisely the
  low-SNR regions that motivated it. `preprocessing/run_b0map.py` now passes
  a real `smaps_path` whenever `load_smaps()` succeeds (the common case, not
  a corner case), so this is live in essentially every real run today, not a
  rare edge case. `tests/test_preprocessing_run_b0map.py` never exercises the
  `smaps_h5_path` argument at all (confirmed via grep -- zero occurrences),
  so nothing would catch this either way. Fix: thread `smap` into
  `romeo_finit`'s signature and call `coil_combine(images, smap)` when `smap`
  is available (mirroring what the main fit call already does), falling back
  to `coil_combine(images, nothing)` only when no `smap` was loaded.
  Resolved 2026-10-09 (backlog sweep): closed as intended; `romeo_finit` uses the phase-contrast combine by design (CLAUDE.md, B0 field map paragraph).
- [x] **184. `recon/mslr.py`'s `img2patches`/`patches2img` silently zero
  out real image voxels whenever `stride_size > patch_size` on an axis --
  unvalidated, and untested in that regime.** [measured; citation updated
  2026-09-22 against `9eaee07` -- `recon/lowrank.py` merged into
  `recon/mslr.py` in the `recon/` 25-modules-to-7 consolidation
  (`_patch_starts` now `:823`, `img2patches` now `:828-845`, `patches2img`
  now `:848-870`+, call sites now `:541,550`); substance fully unchanged]
  `_patch_starts(n,
  patch, stride)` (`recon/mslr.py:823`) places patch starts at
  `min(i*stride, n-patch)`, guaranteeing the *last* patch reaches `n-patch`,
  but nothing constrains `stride <= patch` the way `img2patches`/
  `patches2img` already validate `stride > 0` (`:29-30`) -- so when
  `stride > patch`, consecutive patch windows can leave real gaps between
  them that no patch ever covers. Reproduced directly:
  ```python
  img = torch.arange(23, dtype=torch.float32).reshape(23,1,1,1)
  P = img2patches(img, (3,1,1), (10,1,1))
  patches2img(P, (3,1,1), (10,1,1), (23,1,1))
  # -> [0,1,2, 0,0,0,0,0,0,0, 10,11,12, 0,0,0,0,0,0,0, 20,21,22]
  ```
  Voxels 3-9 and 13-19 come back exact zero -- not an approximation, an
  actual overwrite, since `patches2img`'s `pcount` (`:57,65,68`) is exactly 0
  there and gets `.clamp_(min=1.0)`'d before the final `img / pcount`
  divide, so those voxels compute `0/1 = 0` with no warning, NaN, or error.
  At a more realistic 3D scale (`23x23x5`, patch `(3,3,3)`, stride
  `(10,10,10)`), `patchSVST(..., beta=0.0)` -- which should be a near-identity
  round-trip -- zeroes **84.7%** of all voxels. Since `recon/mslr.py`'s
  `g_prox`/`reg_cost` call `patchSVST`/`img2patches` every iteration for
  every scale (`recon/mslr.py:541,550`), a config that trips this would
  silently zero out most of a scale's contribution to `X_recon` on every
  iteration. Latent, not live today: every current call site
  (`recon/mslr.py`'s own tests, `recon/run_recon.py`'s `main_mslr_ref`/
  `recon/analysis.py`'s `validate`,
  which both read `patch_sizes`/`strides` from the external Julia reference
  `.mat` already byte-validated against real MSLR output per CLAUDE.md's
  table) uses `stride <= patch` on every axis -- confirmed by grepping every
  `strides=`/`patch_sizes=` call site repo-wide. `tests/test_recon_mslr.py`'s
  only stride-related test (`test_img2patches_rejects_nonpositive_stride`)
  checks `stride <= 0`, not `stride > patch`; every other test uses
  non-overlapping or half-overlapping strides. Fix: assert
  `all(s <= p for s, p in zip(stride_size, (psx,psy,psz)))` in
  `img2patches`/`patches2img` (mirroring the existing nonpositive-stride
  guard) and raise a clear `ValueError`, or have `_patch_starts` clamp
  `stride` to `patch`; either way, add a regression test exercising
  `stride > patch`.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **196. `sample/pd_sample.py`'s `crop_corner=True` post-crop can
  strip calibration-region cells at a high enough `calib_frac`, directly
  contradicting the function's own docstring claim that `calib_mask` cells
  are always fully sampled.** [measured; found 2026-09-16 against
  `4e23f9a`] The calibration region changed from a centered ellipse
  (`rho <= rho_calib`, always inscribed within the full-grid unit ellipse)
  to a centered *rectangle* (`fa9078d`, `_calib_mask_rect`). `pd_sample`'s
  docstring still claims the rectangle's corners "are still forced fully
  sampled via `calib_mask` directly" even under `crop_corner`, but
  `crop_corner=True`'s post-hoc step (`mask = mask * (rho <= 1)`) uses the
  *full-grid* inscribed-ellipse mask, and when the rectangle's own
  `side_frac > 1/sqrt(2) ~= 0.707` its corners fall outside `rho <= 1` and
  get zeroed even though they're in `calib_mask`. Reproduced directly:
  `ny=nx=80, accel=1.5, calib_frac=0.9` gives `side_frac=0.775`, and 40 of
  3721 calibration cells are absent from the final mask
  (`mask[calib_mask].all()` is `False`) -- the same invariant
  `test_pd_sample_calibration_region_fully_sampled` checks, but that
  test's `calib_frac=0.2` never approaches the threshold. Not reachable at
  the shipped default (`pd_calib_frac=0.2`, `R=6` gives `side_frac~=0.18`),
  so this is "not live today" in the same class as items 45/122/168/136(a)
  -- but it's a real, freshly-introduced regression from the
  ellipse-to-rectangle change in `fa9078d` (the old elliptical calib
  region was mathematically immune to this, since every ellipse point
  already satisfies `rho <= rho_calib <= 0.999 < 1`). Fix direction:
  either exclude `calib_mask` cells from the `crop_corner` multiply
  (`mask = calib_mask | (mask * (rho <= 1))`), or clamp `side_frac` to
  `1/sqrt(2)` when `crop_corner=True` so the rectangle's corners never
  leave the inscribed ellipse; add a regression test with a large
  `calib_frac`/low `accel` asserting `mask[calib_mask].all()` under
  `crop_corner=True`.
  Resolved 2026-10-09 (backlog sweep): fixed (user decision); calibration cells are exempt from the ellipse crop (union), keeping the contract that `calib_mask` is fully sampled, rather than clamping `side_frac`.
- [x] **197. `lib/readout_from_params.py`'s `find_min_feasible_dwell`
  catches a bare `AssertionError`, silently masking unrelated,
  dwell-independent geometry bugs behind a misleading "no feasible dwell"
  error.** [measured; found 2026-09-16 against `4e23f9a`]
  `make_readout_grads` raises `AssertionError` for at least two
  structurally different reasons: (1) the dwell-dependent "triangular
  lobe" case `find_min_feasible_dwell`'s search is meant to route around,
  and (2) a dwell-*independent* blip-duration/`crt` raster mismatch
  (`assert abs(t_s / crt - round(t_s / crt)) < 1e-9`,
  `lib/make_readout_grads.py:232`). A real `max_ky_step` (223, reachable
  for masks with large blip jumps) triggers only the second assertion
  (`blip_duration (964.0 us) must be an even multiple of crt`), which does
  not depend on dwell at all -- confirmed directly: calling
  `find_min_feasible_dwell(223, 0, p)` loops through all 100 candidate
  dwells uselessly (`except AssertionError: continue` at
  `readout_from_params.py:123`, in a loop spanning `:111-124`, drifted
  from the `:118-127` cited 2026-09-16) and then raises `RuntimeError: No
  feasible ADC dwell found ... this Nx/fov/slew/mask combination may be
  fundamentally infeasible` -- hiding the real, unrelated, easily-fixable
  root cause (a blip-geometry/`crt` mismatch) behind a message that steers
  debugging toward dwell/Nx/fov tuning instead. Fix direction: only catch
  the specific dwell-feasibility assertions (e.g. give `make_readout_grads`
  a dedicated exception type for the triangular-lobe/coverage-bump cases,
  or check the relevant condition directly before calling), and let
  unrelated assertions propagate with their real message.
  Resolved 2026-10-09 (backlog sweep): fixed; `find_min_feasible_dwell` catches only the new `InfeasibleDwellError` (an `AssertionError` subclass) from `lib/make_readout_grads.py`.
- [x] **199. `recon/lowres_calib.py` (formerly `lowres_calib_recon.py`)/
  `preprocessing/r2star_map.py`/`preprocessing/gre_diagnostics.py` each
  paste an undocumented copy of `_ift3`,
  losing the odd-axis complex-value warning its own source carries --
  but only `lowres_calib_recon.py`'s copy is a live risk, not both, as
  originally claimed (narrowed 2026-09-17).** [measured; narrowed
  2026-09-17 against `e5f58a2`; citation updated again 2026-09-18 against
  `aefe126` -- item 213's memory-fix rewrite (new `recon/hdf5_chunked_io.py`
  import, `_recon_one`/`lowres_calib_recon()` reordered to crop during the
  HDF5 read) shifted `_ift3` from `recon/lowres_calib_recon.py:86-88` to
  `:87-89` (one import line added above it), and its
  `img`-returning-complex claim now sits at `recon/
  lowres_calib_recon.py:156,159-161` (was `:149,168-173` -- `lowres_calib_recon()`'s
  signature changed to take pre-cropped `ksp_crop`/`grid` directly, see item
  213, so the `_ift3` call/combine/return moved and shrank, substance
  unchanged: still returns complex `img` directly). `r2star_map.py:52-54`
  unchanged (stays in `preprocessing/`, never moved) -- **but its severity
  is downgraded**: unlike `lowres_calib_recon.py`, `r2star_map.py`'s one
  caller of its `_ift3` copy (`_rss_echo_images`, `r2star_map.py:57-68`)
  always wraps the result in `np.abs()` before ever combining or returning
  it -- a plain real RSS magnitude that never lets a complex value escape
  the function, the same "safe by construction" pattern as every other
  historically-inert copy of this bug (items 44/64/91/108/120), not the
  newly-escalated "returns complex" class this item originally claimed
  applied to both new files. So this item is really a fifth occurrence
  (`lowres_calib_recon.py`, live risk) plus a sixth, lower-severity
  documentation-only occurrence (`r2star_map.py`, inert but still worth
  deduplicating for consistency). **Citation updated 2026-09-22 against
  `9eaee07`, and a real regression uncovered**: `recon/lowres_calib_recon.py`
  merged into `recon/lowres_calib.py` in the `recon/` 25-modules-to-7
  consolidation; its bare, undocumented `_ift3` copy is now at
  `recon/lowres_calib.py:310-312` (still no docstring, live-complex-consumer
  usage unchanged: `img_coils = _ift3(ksp_crop)` at `:379` through `:383`,
  still returns complex, no `np.abs()`). More significantly, `recon/run_rss.py`
  -- the file item 91's "fix" pointed `gre_diagnostics.py` at -- was
  **deleted outright** in this same consolidation. That means item 91's own
  closure ("`gre_diagnostics.py` now correctly imports this shared
  function") has silently regressed: `gre_diagnostics.py` now defines its
  own **third** local copy of `_ift3` again (own module, ~lines 35-50, same
  non-canonical pairing) since there's no shared home left to import from
  -- still inert today (magnitude-only usage), but item 91 should probably
  be reopened or cross-noted rather than left claiming a fix that no longer
  holds. Ironically, this also changes the right fix for `r2star_map.py`:
  `_ift3` now lives in `preprocessing/gre_diagnostics.py` (same package),
  so `r2star_map.py` could import it in-package with zero cross-package
  coupling -- resolving the very concern this item's own fix paragraph
  raised about `preprocessing/` importing from `recon/`] `run_rss.py:17-32`'s `_ift3`
  docstring explicitly warns its `fftshift`-in/`fftshift`-out pairing (not
  the canonical `ifftshift`-in) is "NOT shift-equivalent on an odd-length
  axis... safe here only because every consumer... takes a magnitude... a
  future complex-valued consumer would inherit it silently."
  `gre_diagnostics.py` no longer imports a shared function at all (item 91's
  fix has regressed -- see the bracket note above). `recon/lowres_calib.py:310-312`
  and `r2star_map.py:52-54` and now `gre_diagnostics.py` itself each paste an undocumented copy. The `lowres_calib`-side module
  docstring cites a real measured example where the calibration-region
  crop is `49 x 10` (`Ny_eff=49`, and `Nx_eff = round(Ny_eff*fov_x/fov_y)
  = 49` too) -- both **odd** -- and `lowres_calib_recon()` returns the
  complex, sensitivity-weighted-combined `img` (not just a magnitude) from
  exactly this odd-sized grid, unlike every prior consumer of this
  function class (item 64's writeup). Verified numerically (`np.allclose`
  on a `7x9x5` odd-axis synthetic case) that the bad/good pairings agree
  on magnitude but diverge on the complex value, both alone and after a
  smaps-weighted coil combine -- confirming the bug is latent today only
  because `lowres_calib_recon.py`'s own `main()` happens to take
  `np.abs()` before writing NIfTI/PNG, exactly the trap the original
  docstring warned about, but that trap is now invisible to a reader of
  either new file, and a future caller reading `img` directly (not
  `np.abs(img)`) would inherit it silently. Same bug class as items
  44/64/91/108/120, now a fifth (live) and sixth (inert) occurrence. Fix
  (**corrected 2026-09-23**: the fix direction below used to say "import
  the shared `_ift3` from `recon.run_rss`," but `recon/run_rss.py` no
  longer exists anywhere in the tree -- see this same item's own text
  above, which already documents its deletion -- so that was never an
  actionable fix as written, only the self-contradiction is corrected
  here, no code changed): delete all three local copies
  (`recon/lowres_calib.py:310-312`, `preprocessing/r2star_map.py:52-54`,
  `preprocessing/gre_diagnostics.py`'s own ~35-50) and factor `_ift3` into
  a small shared, dependency-free module (e.g. alongside
  `preprocessing/matio.py`) both `preprocessing/` and `recon/` can import
  without either coupling to the other's optional-extra dependency set --
  the same cross-package-coupling concern item 200's own note raises for
  its analogous chunked-read duplication.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **205. `preprocessing/preprocess.py`'s STEP 3 never forwards item
  203's `zero_pad_z` parameter -- narrowed 2026-09-22, `load_smaps()`'s
  own half of this gap is now fixed.** [measured; **partially resolved by
  commit `ffcb97a`** ("preprocessing/smaps.py: add zero_pad_z param to
  load_smaps"), confirmed 2026-09-22 against `9eaee07`: `load_smaps()`
  (`smaps.py:395`) now takes `zero_pad_z: bool = False` and threads it
  into its EPI-grid `process_smaps` call (`smaps.py:575-577`);
  `run_b0map.py:102` now forwards its own `zero_pad_z` parameter into
  `load_smaps()` -- this closes the item's most severe documented
  consequence (`run_b0map()`'s silent smap-loss fallback on the real
  5.4mm dataset). **Still open, narrowing this item to just this residual
  gap**: `preprocess.py`'s STEP 3 (`:352-388`) still calls `process_smaps`
  with no `zero_pad_z` at all -- a fresh/invalidated-cache Stage-1 run on
  that dataset would still crash `preprocess()` outright (no surrounding
  try/except). No regression test was added for the new `load_smaps`
  forwarding either -- see item 230 below. Original finding text
  preserved below for context; found 2026-09-17 against `e5f58a2`] Item 203 (closed) added an
  opt-in `zero_pad_z: bool` parameter to `preprocessing/grid_resize.py`'s
  `resize_to_epi_grid`, and `preprocessing/smaps.py`'s `process_smaps`
  forwards it correctly through both of its own `resize_to_epi_grid` calls
  (`smaps.py:229,260,281,318`). But `load_smaps()` -- the function
  `recon/recon_frames.py`, `preprocessing/run_b0map.py`, and
  `preprocessing/preprocess.py`'s STEP-3-adjacent code path all actually
  use in a real pipeline run -- has **no `zero_pad_z` parameter at all**,
  and neither of its two `process_smaps(..., fov_epi, ...)` calls
  (`smaps.py:560-563` fresh-estimate branch, and the equivalent inline call
  in `preprocess.py:372-376`) passes `zero_pad_z=True`.
  `PreprocessingConfig` has no such field either -- a repo-wide
  `grep -rn zero_pad_z` finds it only in `grid_resize.py`, `smaps.py`'s
  `process_smaps` signature/body, `run_b0map.py`'s own field-map driver,
  and `tests/test_preprocessing_grid_resize.py`, never in `load_smaps` or
  `preprocess.py`. Reproduced directly:
  ```
  $ uv run python -c "
  from preprocessing.smaps import process_smaps
  import numpy as np
  fov_gre = (0.216, 0.216, 0.144); fov_epi = (0.216, 0.216, 0.1458)
  smaps_raw = np.ones((24,24,24,4), dtype=complex); emap = np.ones((24,24,24))
  process_smaps(smaps_raw, emap, fov_gre, fov_epi, (40,40,27), crop=0.95)
  "
  ValueError: resize_to_epi_grid: target z-FOV (0.1458 m) exceeds source z-FOV (0.1440 m).
  ```
  -- exactly the code path `load_smaps()`'s fresh-estimation branch and
  `preprocess.py`'s STEP 3 both call, with no way to opt into
  `zero_pad_z`. Consequences: `preprocess()`'s STEP 3 has no surrounding
  try/except, so a fresh/invalidated-cache run on this dataset would
  **crash Stage 1 entirely**; `run_b0map()`'s call to `load_smaps()`
  (`run_b0map.py:102`) is wrapped in a broad `except Exception`, so it
  would instead **silently fall back to no `smap`** (losing the
  matched-filter field-map benefit item 183 already documents as
  important). This directly undercuts item 203's own closure text
  ("Threaded through as an opt-in parameter on `process_smaps` and
  `run_b0map`... both of which now exist and were consumed successfully by
  downstream RSS and B0-informed CG-SENSE reconstructions of real data")
  -- that claim holds for `run_b0map()`'s own field-map resize, but not for
  the smaps side at all; whatever produced the real
  `smaps_1_1x_5.4mm_sigpy.h5` cache item 203 cites must have called
  `process_smaps` directly (bypassing `load_smaps`), not through any
  shipped driver at the time this was written. **`load_smaps()` now has
  the parameter (see the resolution note above) -- remaining fix**: thread
  `zero_pad_z` from `preprocess.py`'s STEP 3 the same way `run_b0map()`
  now does -- likely via a new `PreprocessingConfig` field, since
  this is a per-dataset condition a config value can carry the same way
  item 203 chose for `run_b0map`.
  Resolved 2026-10-09 (backlog sweep): re-checked against the current tree; already fixed (or covered by tests) by earlier work.
- [x] **206. `preprocessing/preprocess.py`'s STEP 3 guarantees a wasted
  full ESPIRiT re-run on every fresh pipeline execution today, not just an
  occasional legacy-cache transition -- sharpens items 117/141.** [measured
  by code tracing plus an existing passing test; a live standalone
  reproduction of this exact mechanism could not be completed this pass due
  to heavy concurrent CPU contention in the review container, see below;
  citation updated 2026-09-22 against `9eaee07` -- line drift only,
  substance fully unchanged: the "opportunistic upgrade" comment block
  drifted `:483-494`->`:498-509`, the cache-validity guard drifted
  `:495-502`->`:510-517`; `preprocess.py:319-350,352-388` citations
  unchanged; STEP 3 still writes no `Ncoils` attr, so the double-ESPIRiT
  behavior is unchanged; found 2026-09-17 against `e5f58a2`] `smaps.py`'s new `Ncoils`-based
  cache-invalidation logic (`smaps.py:498-509`) is commented as "a one-time
  opportunistic upgrade... costs one extra ESPIRiT run exactly once per
  acquisition, the first time `load_smaps` runs after its GRE cache gains
  projection support" -- phrasing that implies a rare, historical
  transition. But `preprocess.py`'s STEP 3 (`preprocess.py:352-388`)
  *always* uses the old, independent-calibration design
  (`estimate_smaps(ksp_gre, ...)` directly, never the new
  `_calibrate_and_compress` projection helper) and writes a cache with
  **no `Ncoils` attr at all** -- even though, moments earlier in that exact
  same `preprocess()` call, STEP 2 already wrote `cc_matrix`/
  `ksp_gre_uncompressed` unconditionally (`preprocess.py:319-350`) into the
  very same `<seqname>_gre.h5`. So the very next call to `load_smaps()` --
  made by `recon/recon_frames.py` or by `run_b0map.py`
  (`run_b0map.py:102`), both documented to run immediately after Stage 1
  completes -- will always find `use_projection=True` (from the fresh GRE
  cache) but `cached_ncoils=None` (from STEP 3's cache), forcing
  `smaps_cache_valid=False` and a **full second ESPIRiT calibration**,
  unconditionally, on every real pipeline run today, not an occasional
  legacy-transition cost. Traced precisely via code reading of
  `preprocess.py`'s STEP 3 and `smaps.py`'s `load_smaps` cache-validity
  guard (`smaps.py:495-502`); the existing unit test
  `test_load_smaps_recomputes_everything_via_projection_when_gre_cache_gains_support`
  (`tests/test_preprocessing_load_smaps.py:140-187`) already reproduces the
  exact mechanism (an old-format cache + a projection-capable `gre.h5` ->
  full recompute, confirmed by its own
  `assert not np.allclose(smaps, placeholder)`) -- a live rerun of this
  test, and of a standalone STEP-3-then-`load_smaps()` reproduction script,
  both stalled under this review pass's own heavy concurrent subagent CPU
  load and were killed rather than left running indefinitely, so this
  finding rests on direct code tracing plus that already-in-tree, already
  passing test rather than a fresh live measurement -- re-run both under
  normal load before treating the numbers as re-confirmed, though the
  code-level trace itself doesn't depend on timing. Fix: same as items
  117/141 already suggest -- have `preprocess.py`'s STEP 3 call
  `load_smaps()` directly (or the new `_calibrate_and_compress` projection
  helper) instead of its own narrower, non-`Ncoils`-tagged copy.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **222. `run_b0map.py`/`r2star_map.py` cubic-spline-resize `b0map_hz`/
  `r2star` onto the EPI grid but never re-apply the resized mask afterward
  -- unlike the identical, already-fixed case in `smaps.py`'s
  `process_smaps`.** [measured; citation updated 2026-09-22 against
  `9eaee07` -- line drift only, substance fully reconfirmed live and
  unchanged: `run_b0map.py`'s resize block drifted `:140-147`->`:139-146`,
  write block `:158-161`->`:157-160`; `r2star_map.py:131-134` unchanged;
  `smaps.py:281,319-320` (the analogous, already-fixed re-mask) unchanged
  exactly; `recon/operators.py` (formerly `recon/operators_b0.py`) still
  applies no masking of its own; `tests/test_preprocessing_run_b0map.py:207-247`
  citation unchanged; found 2026-09-20 against `30aa40e`]
  `preprocessing/run_b0map.py:139-146` builds the EPI-grid field map via
  `resize_to_epi_grid(b0map_hz_degre * mask_degre, ..., order=3, ...)` and
  separately resizes `mask_degre` (`order=0`, nearest) into `mask` -- but
  `b0map_hz` is never multiplied by that resized `mask` before being
  written to `<seqname>_b0map.h5` (`:157-160`).
  `preprocessing/r2star_map.py:131-134` (`estimate_r2star_map_epi_grid`)
  has the identical pattern: `resize_to_epi_grid(r2star_degre *
  mask_degre, ..., order=3, ...)` followed only by `np.clip(r2star, 0.0,
  None)` -- no re-mask, and a positive-valued spline-overshoot voxel
  survives that clip untouched. Contrast with
  `preprocessing/smaps.py:281,319-320` (`process_smaps`), which explicitly
  re-masks after the same cubic-spline resize (`smaps = smaps *
  target_mask[..., None]`), with its own comment explaining exactly why:
  "cubic spline's prefilter is a global (IIR) operation" that "leaks small
  ... nonzero values into a halo just outside the object" -- that fix was
  never carried over to `b0map_hz`/`r2star_map`. Reproduced the mechanism
  directly with `resize_to_epi_grid` itself (same function, same
  masked-then-cubic-resize pattern): for a synthetic field ranging ~+-71 Hz
  inside a spherical mask, resizing to a 2x finer grid left up to 33 Hz of
  leaked/overshoot signal in voxels *outside* the resized mask (mean ~0.31
  Hz, ~6.6% of outside voxels > 1 Hz) -- comparable in scale to the field's
  own real variation, not the ~1e-6-1e-9 far-field leakage
  `process_smaps`' own docstring describes for its case. Downstream impact:
  `recon/operators.py`'s `build_encoding_operator_b0`/`GatheredSenseB0`
  reads `b0map_hz` (and, with `--r2star`, `r2star_map`) at every voxel of
  the full grid with no masking of its own (confirmed: no `mask` reference
  anywhere in `recon/operators.py`) -- the only thing zeroing a
  background voxel's contribution is `smaps` being exactly zero there.
  `smaps`' EPI-grid object mask is a direct cal_size->EPI cubic resize of
  `emap`, computed via a completely different path than `b0map`'s own
  EPI-grid `mask` (deGRE-grid magnitude+eigenvalue mask from `b0map.jl`,
  nearest-neighbor-resized) -- nothing guarantees the two agree, and
  CLAUDE.md's own `gre_diagnostics.py`/B0-correction discussion documents
  this pipeline's real test phantom has regions (air-bubble signal voids)
  where such disagreement is plausible. Any voxel where `smaps` says "real
  signal" but `b0map`'s own mask says "excluded" would pick up an
  unmasked, spline-leaked value as if it were a real off-resonance/decay
  measurement. No test catches this:
  `tests/test_preprocessing_run_b0map.py`'s
  `test_run_b0map_resizes_field_map_to_epi_grid` (`:207-247`) only checks
  a coarse overall-magnitude bound, never boundary/mask consistency, and
  there is no test file for `r2star_map.py` at all. Severity: medium
  (verified mechanism and magnitude; downstream image-domain impact
  plausible but not directly measured against a real reconstruction in
  this pass). Fix: re-multiply `b0map_hz`/`r2star` by their own resized
  boolean mask after the cubic-spline resize, mirroring
  `process_smaps`'s pattern exactly.
  Resolved 2026-10-09 (backlog sweep): fixed; `preprocess/r2star.py`'s `resize_r2star_to_epi` resizes R2* and its mask, clips at zero and re-masks.
- [x] **224. `recon/analysis.py`'s module-level `assert DEVICE == "cuda"`
  breaks import of `recon.run_recon` (and two `recon/operators_b0.py`
  tests) on any CPU-only machine, including one with the full `recon`
  extra installed.** [measured] This bare assert (`recon/analysis.py:248`)
  is left over from the old standalone GPU-only `benchmark_b0_cost.py`
  script, carried verbatim into `analysis.py`'s `benchmark` section by the
  `recon/` 25-modules-to-7 consolidation without being moved inside
  `_cli_benchmark`/behind an `if __name__` guard. Since
  `recon/run_recon.py:175` does `from recon.analysis import
  _read_julia_mat` at module scope, merely importing `recon.run_recon`
  crashes on any machine without an active CUDA device. Reproduced
  directly: `uv sync --extra test --extra preprocessing --extra recon
  --python 3.10` (torch installed, CPU-only), then `uv run pytest
  --continue-on-collection-errors` -> 1 collection error
  (`tests/test_recon_cg_sense_b0.py` fails to collect entirely) plus 2
  failures (`tests/test_recon_operators_b0.py::test_more_segments_reduces_error_at_real_scale`
  and `::test_production_nbins_avoids_row_sum_warning`, both via a lazy
  `from recon.analysis import ...` inside the test body). Also means
  `python -m recon.analysis sweep` -- a subcommand that needs no GPU per
  its own docstring -- is unusable on CPU today, a real regression from
  before the merge (the standalone `sweep_time_segments.py` script had no
  such module-level assert). Fix: move the assert inside
  `_cli_benchmark`'s body (or the `benchmark()` function itself), so
  importing the module and running `sweep`/`validate` on CPU still work.
  Resolved by the 2026-09-25 `recon/` restructure: `recon/analysis.py` is gone, and the assert now sits inside `recon/utils.py`'s `benchmark()` (line ~554), not at module level, so `import recon.utils` works without CUDA.
- [x] **231. `recon/run_recon.py`'s `--r2star` path crashes on any dataset
  whose EPI z-FOV exceeds deGRE's fixed z-FOV, because `main_mslr_ref`/
  `run_cgsense_b0` never thread a `zero_pad_z` parameter through to
  `estimate_r2star_map_epi_grid`, unlike the parallel `recon/lowres_calib.py`
  driver.** [measured 2026-09-23 against `8826101`] `main_mslr_ref`
  (`recon/run_recon.py:270`) and `run_cgsense_b0` (`:553`) both call
  `estimate_r2star_map_epi_grid(datdir, seqname, sp.fov_degre, sp.fov,
  (Nx, Ny, Nz))` with no `zero_pad_z` argument, so it defaults to `False`.
  That function (`preprocessing/r2star_map.py:115-129`) forwards straight
  into `resize_to_epi_grid` (`preprocessing/grid_resize.py:63-83`), which
  unconditionally raises `ValueError` when the target z-FOV exceeds the
  source z-FOV unless `zero_pad_z=True` -- a condition the function's own
  docstring cites as real and currently live ("this session's 5.4mm
  variant, 145.8mm vs. 144mm," `preprocessing/r2star_map.py:128-129`).
  `recon/lowres_calib.py`'s equivalent B0complex driver correctly threads
  a `zero_pad_z` parameter (and a `--zero-pad-z` CLI flag) through to the
  same helper (`recon/lowres_calib.py:783,791,826`), so
  `python -m recon.lowres_calib calib --b0 --r2star --zero-pad-z` works on
  such a dataset while `python -m recon.run_recon mslr-ref --r2star` (or
  `... cg --r2star`) crashes outright on the same data. Fix: add a
  `zero_pad_z` parameter to `main_mslr_ref`/`run_cgsense_b0` and their
  CLIs, forwarding it into `estimate_r2star_map_epi_grid` the way
  `lowres_calib.py` already does.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **232. `recon/analysis.py`'s `validate` subcommand no longer matches
  the Julia reference numbers it compares against, because it never
  disables `run_recon`'s (now-default) noise normalization.** [measured
  2026-09-23 against `8826101`] `recon/mslr.py:359` defaults
  `normalize_noise=True` (added by commit `5631abe`, after the "Validated
  results" table in `recon/analysis.py`'s own module docstring was
  measured on 2026-08-25, against an unnormalized `run_recon`).
  `validate()` (`recon/analysis.py:367-380`) calls `run_recon(...)` with
  no `normalize_noise` argument, so it now runs normalized. `run_recon`'s
  own docstring is explicit that this changes the compared quantities, not
  just their scale: "dc_costs/reg_costs in the returned `ReconResult` are
  measured in this normalized scale ... expect much smaller numbers than
  an unnormalized run" (`recon/mslr.py:429-431`), and the normalization
  factor is data-dependent, measured far from 1 on real data ("background
  std ~184," `recon/mslr.py:194-196`). `validate()` then compares
  `result.dc_costs`/`reg_costs` against the Julia reference's own
  *unnormalized* values at `rtol=1e-4`/`5e-4`
  (`recon/analysis.py:399,405,410`), which will now fail (or silently
  mis-validate, since normalization shifts the data-fidelity/regularization
  balance itself, not just a scale factor that cancels in the comparison)
  on any real dataset. Predates the `recon/` file consolidation but is
  still live in the merged `recon/analysis.py` today. Fix: pass
  `normalize_noise=False` in `validate()`'s call to `run_recon`, or
  rescale the reference dc/reg costs before comparing.
  Resolved 2026-10-09 (backlog sweep): fixed; `run_sense` has `normalize_noise` and `recon.utils.validate` passes `False`, matching the unscaled Julia reference.
- [x] **233. `recon/run_recon.py`'s `main_mslr_local` reads `omegas`
  directly from the recon `.h5` file with no fallback for a file written
  before that key existed, unlike its two sibling subcommands in the same
  module.** [measured 2026-09-23 against `8826101`] `main_mslr_local`
  (`recon/run_recon.py:372-373`) does `with h5py.File(fn_ksp, 'r') as f:
  omegas_yzt = f['omegas'][()]` with no existence check. Both sibling
  functions in the same file -- `main_mslr_ref` (via
  `_load_omega_broadcast`, `:192-217`) and `run_cgsense_b0` (via
  `recon.mslr._load_omega`) -- explicitly handle "a recon file written
  before `'omegas'` existed" by falling back to inferring the mask from
  exact-zero k-space values, and `recon/mslr.py`'s own `_load_omega`
  docstring treats this as a real, expected legacy case, not a
  hypothetical one. `main_mslr_local` will instead crash with a raw
  `KeyError` on such a file. Fix: route `main_mslr_local` through
  `_load_omega_broadcast` (or `recon.mslr._load_omega`) like the other two
  subcommands, rather than reading the dataset directly.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **234. `preprocessing/preprocess.py`'s STEP 6 checkpoint/resume
  logic has no recovery path if interrupted between opening the checkpoint
  file and finishing `ksp_epi_zf`'s pre-allocation -- the next run crashes
  with a raw `KeyError` instead of resuming or erroring clearly.**
  [measured 2026-09-23 against `8826101`] `preprocess()` decides whether
  it's resuming purely from `os.path.exists(paths.recon)`
  (`preprocess.py:433`). If the process is interrupted (OOM-kill, SIGKILL,
  power loss -- exactly the failure modes this streaming/checkpointed
  design exists to survive, per its own "checkpointed for resume" comment
  at `:426`) after `h5py.File(paths.recon, 'w')` opens the file but before
  `mf.create_dataset('ksp_epi_zf', ...)` (`:434-447`) finishes, the next
  run sees the file exists, takes the `resuming=True` branch, and
  `resume_start_frame` (`:241-260`) returns `start_frame=0` with no
  fast-forward, since `mf.attrs.get('last_completed_frame', -1)` (`:250`)
  finds nothing and defaults to `-1 + 1 = 0` -- `resume_start_frame` never
  checks whether `'ksp_epi_zf' in mf`. The per-frame loop then does
  `mf['ksp_epi_zf'][:, :, :, :, frame] = ...` (`:468`) against a file with
  no such dataset, raising a raw h5py `KeyError`
  ("Unable to synchronously open object... doesn't exist") instead of an
  actionable error, leaving the user to manually diagnose and delete the
  corrupt checkpoint file. Fix: in `resume_start_frame` (or right before
  calling it), check `'ksp_epi_zf' in mf` and treat a file lacking it the
  same as a missing file (reopen in `'w'` mode and re-pre-allocate), or
  raise a clear `RuntimeError` naming the corrupt-checkpoint scenario.
  Resolved 2026-10-09 (backlog sweep): re-checked against the current tree; already fixed (or covered by tests) by earlier work.
- [x] **235. `main.py`'s `--ge` feasibility pre-check only ever surfaces
  the first infeasible sequence, not all four, despite its own comment
  claiming to check all four up front.** [measured 2026-09-23 against
  `8826101`] The comment at `main.py:65-68` says "Check all four sequences
  for GE hardware/PNS/acoustic-resonance feasibility before writing any
  `.pge` file, so an infeasible sequence is caught up front." The
  implementation, `checked = {name: check_ge_feasibility(seq_path, params)
  for name, seq_path in seq_paths.items()}` (`main.py:69-71`), is a dict
  comprehension, and `check_ge_feasibility` itself
  (`ge/ge_export.py:19-53`) raises `RuntimeError` immediately
  (`ge/ge_export.py:52-53`) on the first infeasible sequence it checks
  (`ArbEPI`, `EPIcal`, `noise`, `deGRE` in that order, per
  `main.py:61-64`'s dict construction) -- comprehension evaluation stops at
  the first raised exception. A build with, say, both `EPIcal` and
  `deGRE` infeasible only ever reports `EPIcal`'s failure, requiring a
  second full rebuild-and-check cycle to discover `deGRE`'s. No `.pge` is
  written either way, so the literal "before writing any `.pge` file"
  holds, but "check all four sequences ... up front" overstates what
  actually happens. Fix: catch and collect each sequence's exception (or
  call the non-raising `check_seq_feasibility` directly and inspect
  `.ok`), evaluating all four before reporting/raising once.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **236. `sample/external_mask.py`'s `load_external_mask` silently
  accepts any nonzero value -- including `NaN` -- as a sampled point,
  despite its own docstring's "0/1 array" contract, with no validation.**
  [measured 2026-09-23 against `8826101`] `mask = np.asarray(data[key
  ]).astype(bool)` (`sample/external_mask.py:44`). The docstring
  (`:21-23`) promises the `.mat` variable holds "a 0/1 array," but nothing
  checks that. `.astype(bool)` treats *any* non-zero float as `True`,
  including negative numbers, fractional density weights, and `NaN`
  (`np.array([0, 1, 2, -1, np.nan, 0.5]).astype(bool)` ->
  `[False, True, True, True, True, True]`). Concrete failure scenario: a
  collaborator's own MATLAB pipeline exports a variable that is a
  density/weight map rather than a strict binary mask, uses a sentinel
  like `-1`/`NaN` for "not yet decided," or the wrong variable is picked
  out of the `.mat` file under the same `key` -- `load_external_mask` will
  produce a badly-wrong, over-full sampling mask with no error, and
  `resolve_custom_omegas`'s downstream checks (equal per-frame count, ETL
  divisibility) won't catch it, since a systematically-wrong-but
  internally-consistent mask still passes those. Fix: validate
  `np.all((mask_raw == 0) | (mask_raw == 1))` (or an integer-dtype-aware
  equivalent) before casting, and raise a clear `ValueError` naming the
  offending file/key otherwise.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **247. `sequences/deGRE.py`'s `te_min` omits `gy_pre`/`gz_pre` from
  the prephase block's duration, unlike its own `tr_min` a few lines
  below -- the same asymmetry item 36 already fixed for `tr_min` alone.**
  [measured 2026-09-24 against `66a6c4d`] `te_min` (`:179-185`) credits
  the prephase block's duration as `pp.calc_duration(gx_pre)` alone, but
  the block actually played is `seq.add_block(gx_pre,
  pp.scale_grad(gy_pre, y_step), pp.scale_grad(gz_pre, z_step))` (`:258`)
  -- its real duration is `max(pp.calc_duration(gx_pre),
  pp.calc_duration(gy_pre), pp.calc_duration(gz_pre))`, exactly what
  `tr_min` already computes for the identical block a few lines later
  (`:214`, item 36's fix). At the shipped default `crt=4e-6` (==
  `grad_raster_time`) all three prephasers land on the same duration
  (each built with an explicit `duration=params.Tpre`), so this is inert
  today -- but at `crt=20e-6` (the one alternate value CLAUDE.md itself
  names as a plausible future Siemens-dual-raster setting, see
  `lib/trap4ge.py`'s docstring), building the real deGRE prephasers gives
  `gx_pre` duration 1.000 ms vs. `gy_pre`/`gz_pre` 1.020 ms; the assembled
  block actually takes 1.020 ms while `te_min` only credits 1.000 ms -- a
  20 us undercount that would make the realized `TE_degre` run late by
  that amount, the same class of TE-lateness bug CLAUDE.md documents
  fixing for the `gro1` lead-in bug (POPE paragraph) and already tracked
  for other blocks under items 142/170/181 (inert at today's default,
  live once `crt` or resolution diverges). Fix: change `te_min`'s `+
  pp.calc_duration(gx_pre)` term to `+ max(pp.calc_duration(gx_pre),
  pp.calc_duration(gy_pre), pp.calc_duration(gz_pre))`, matching
  `tr_min`'s existing pattern, plus a `crt`-varied regression test.
  Resolved 2026-10-09 (backlog sweep): fixed; `te_min` (and the echo-0 back-off loop) use the longest of `gx_pre`/`gy_pre`/`gz_pre`. The item's `crt=20e-6` example does not reproduce (`gx_pre` is already longest); `crt=12e-6` does (echo 12 us late before). Default `.seq` and saved `TE_degre` unchanged.
- [x] **248. `sample/pd_sample.py`'s Poisson-disc core never marks its
  own seed point occupied in `mask`, letting later points land inside the
  seed's exclusion radius.** [measured 2026-09-24 against `66a6c4d`]
  `_poisson_disc_core_jit` (`:176-184`) sets `pxs[0]`/`pys[0]` to the
  rejection-sampled seed `(x0, y0)` and uses it as a valid growth center,
  but never sets `mask[y0, x0] = 1` for it -- contrast every
  subsequently-accepted point, which does get `mask[floor(qy),
  floor(qx)] = 1` (`:228`). Since the collision check (`:216-221`) only
  tests `mask[yy, xx] == 1`, a point grown from an unrelated branch of the
  active-point tree can later land inside the seed's own exclusion
  ellipse without being rejected. Reproduced directly: isolating the core
  loop (identical numba code, instrumented to return `x0, y0`) on a
  40x40 grid at radius=2px, 163/200 seeded trials placed another accepted
  point inside the seed's exclusion ellipse -- a direct violation of the
  minimum-spacing invariant Poisson-disc sampling exists to guarantee.
  `sampling_method='pd'` is this repo's shipped default, so every
  `pd_sample()` call (once per frame, e.g. 30x for the default
  `Nframes=30`) has exactly one such unprotected location, silently
  baking a small number of closer-than-intended sample pairs into the
  shipped default masks every run. Verified this is an inherited upstream
  quirk, not a porting regression: real `sigpy==0.1.27`'s
  `sigpy/mri/samp.py::_poisson` has the identical gap (its own initial
  active point is never marked in `mask` either) -- but this module's own
  docstring already establishes precedent for auditing and fixing
  sigpy's algorithm rather than trusting it blindly ("three independent
  bugs found in both `../ArbEPI/lib/pd_sample.m` and real SigPy", per
  CLAUDE.md's README cross-reference), so this fits the established
  pattern rather than being out of scope. No existing test
  (`tests/test_pd_sample.py`) checks a minimum-spacing invariant, so
  there's no regression coverage either way. Fix: add `mask[y0, x0] = 1`
  immediately after the seed's rejection-sampling loop, mirroring how
  every other accepted point is recorded.
  Resolved 2026-10-09 (backlog sweep): fixed (user decision); the Poisson-disc core now marks its seed point occupied.
- [x] **251. `preprocessing/calibrate_delay.py` estimated the odd/even
  phase in a different pixel frame than production applies it in (odd Nx
  only).** [measured 2026-09-27 against `0f2dc9a`] The delay sweep
  reimplemented `preprocess.compute_oephase` inline with the MATLAB
  `ifftshift(ifft(fftshift(.)))` spelling, while `compute_oephase` and
  `oephase.epiphasecorrect` use `fftshift(ifft(ifftshift(.)))`. Identical
  for even Nx (every dataset so far: 40, 90, 240, 270); for odd Nx the
  two land one pixel apart, so the sweep's `a[0]` is biased by `a[1]/Nx`
  relative to the frame `epiphasecorrect` applies it in (synthetic Nx=63,
  `a1`=2: residual `a0` after correction 0.0315 = 2/63; Nx=64: 0). `a[1]`,
  the term `select_best_delay` minimizes, is unaffected, so this never
  changed a chosen delay on real data. Fixed: `compute_oephase` returns
  `(a, th)`, the cal-data preparation both sites duplicated is factored
  into `preprocess.prepare_cal_data`, and the sweep calls both;
  `test_oephase_estimate_and_correction_share_a_pixel_frame` (Nx 63/64)
  guards it. Same pass: `gre_diagnostics._ift3`, `r2star_map._ift3` and
  `julia/b0map.jl`'s `ifft3c` moved from toppe's fftshift-on-both-sides
  spelling to the standard pairing (every consumer cancelled the odd-axis
  phase ramp -- magnitude, echo ratio, echo phase difference -- so no
  output changes; the julia tests re-validate it).
- [x] **252. Every `preprocess()` run estimated ESPIRiT maps twice, and
  the EPI-grid `smaps` depended on which code path ran first.**
  [measured 2026-09-27 against `0f2dc9a`, by reading the cache-validity
  logic] STEP 3 calibrated independently on the compressed `ksp_gre` and
  wrote `smaps_<seq>_sigpy.h5` with only an `Nvcoils` attr;
  `smaps.load_smaps` (called by `run_b0map`) then saw `cc_matrix` in the
  GRE cache but no `Ncoils` attr and invalidated the whole cache,
  re-estimating via the single-calibration projection path -- a second
  ESPIRiT run, and a different `smaps` than the one STEP 3 had just
  exported to NIfTI. Fixed: STEP 3 calls `load_smaps`.
- [x] **255. The fat-sat pulse from `lib/make_fatsat_rf.py` substantially
  excites water, and that is the main source of the temporal fluctuation
  in static scans.** [measured 2026-09-28, `20260924ball`, against
  `0bba28c`] The pypulseq Gaussian (90°, 4 ms, TBW 3, at −447 Hz) stands in
  for the MATLAB original's min-phase SLR pulse (see the module docstring).
  A Bloch simulation of the exact pulse `make_fatsat_rf` returns tips
  water by **26° on resonance** (larger than the 17° excitation at
  TR 58 ms), 42° at −100 Hz, 60° at −200 Hz and 77° at −300 Hz. It plays
  every shot with a constant phase, and its crusher shares that shot's
  random spoiler draw. Measured on the fully sampled, static 5.4 mm ball
  protocol: turning the pulse off (RF replaced by an equal-length delay,
  `FatsatParams.enabled=False`; everything else identical) raised mean
  signal 1.56× (C/A ratio 1.32 above +30 Hz, 1.46–1.60 near 0 Hz, 1.97
  below −60 Hz) and cut the median voxel CV from 3.20% to 0.58% (tSNR 31
  → 177, RSS on one common mask). In k-space, the stimulated-echo ghosts
  predicted from the per-shot spoiler draws explain 34% of A's
  frame-to-frame residual (3.6% null), and the same fit explains nothing
  with fat-sat off (2.3% vs 3.0% null), even though nearly every shot
  still has a pathway landing inside the readout window. So the coherence
  that refocuses is created by this pulse. Widening the random spoiler
  range to 3–8 cycles/voxel stops it refocusing inside the readout
  (51/1080 shots have an in-window pathway, vs 1045/1080 at 3–4) but only
  reaches 1.83% CV. What remains is mostly a per-shot signal level that
  changes each frame (0.70% std, twice A's and the no-fat-sat run's),
  still fat-sat-dependent. The same pathway correlation, with a null
  shuffled control, was also found in `20260918ball/1_1x_5.4mm` (44%) and
  `20260912xiaokai/01_fullsamp` (42%). Full numbers and scripts:
  `/StorageRAID/rexfung/20260924ball/analysis/README.md`. Fix: a spectral
  profile that leaves water alone. Candidates are a longer pulse, an SLR
  design (port or precompute the MATLAB original's `makeslr` waveform), a
  frequency offset or flip chosen against the measured profile, or
  water-selective excitation instead. Re-run the Bloch check above and
  repeat the A/C comparison. Next steps are tracked in `docs/TODO.md`.
  **Fixed in code 2026-09-29** (scan confirmation still pending, see
  `docs/TODO.md`): `make_fatsat_rf` now plays a 90° min-phase SLR pulse
  (`lib/slr.py`, a scipy-only port of sigpy's `dzrf` 'ex' path, matching it
  to ~1e-5), TBW 2 over 6 ms (a 333 Hz band). Bloch-simulated: water
  ≤ 1.6° over −150..+150 Hz and ≤ 3.8° down to −200 Hz; fat ≥ 81° within
  ±50 Hz and ≥ 60° within ±100 Hz, no overshoot. The MATLAB original's own
  parameters (min-phase SLR, TBW 3, 4 ms) would not have fixed this: 9° on
  resonance, 28° at −100 Hz. The "water down to −300 Hz" above was the
  whole field map; inside the object (ESPIRiT support), 99% of voxels are
  within −57..+35 Hz in this phantom and −144..+79 Hz in vivo
  (`20260922xiaokai`), which is what the stop band is sized against. The
  +2 ms fits the per-shot TR slack of both the default protocol (6.2 ms)
  and this session's 5.4 mm one (2.85 ms; 1.46 ms with B's 8-cycle
  spoiler). `tests/test_make_fatsat_rf.py` locks in the profile, and checks
  that the old Gaussian fails it (26° on resonance).
- [x] **258. `preprocess/grid_resize.py` misplaced maps in z whenever the
  deGRE and EPI z-FOVs didn't differ by a whole number of deGRE voxels per
  side, and required equal x/y FOVs.** [measured 2026-09-30, found while
  making preprocessing accept a deGRE with a larger x/y FOV] The z crop
  kept whole deGRE voxels (`matlab_round` of the fractional crop) and then
  zoomed the kept slab onto the EPI grid, so a fractional crop shifted every
  map by up to half a deGRE voxel: 1.5 mm at the new 3 mm deGRE default (153
  vs 144 mm, 1.5 voxels per side). The `zero_pad_z` path (items 196, 203)
  was worse: it zoomed the *whole* source slab onto the inner target slices,
  compressing it in z -- 144 mm onto 25 x 5.4 = 135 mm at the 5.4 mm config,
  up to 4.3 mm off toward the slab edges. Measured by re-resizing the stored
  deGRE-grid maps with the old and new code: `20260915ball` and
  `20260918ball`'s `1_1x_5.4mm` (zero-padded) differ by 1.9 Hz rms / 38 Hz
  max in B0 and 22% (rel. L2) in smaps; `20260924ball`/`20260929ballfat`
  (154 vs 145.8 mm, 2.05 voxels per side) by 0.12 Hz rms, negligible; the
  equal-FOV datasets are unchanged (smaps 2e-14). Fixed:
  `resize_to_epi_grid` maps each EPI voxel center to its continuous
  position on the deGRE grid (same edge-aligned convention as item 12) and
  interpolates there (`ndimage.affine_transform`), on all three axes, so any
  deGRE FOV >= the EPI's works; `zero_pad_z` now zeroes the uncovered target
  slices of that exact resample. `coils.gcc_calibration` likewise evaluates
  the deGRE's inverse kx transform at the EPI's x positions instead of
  cropping kx (identical, to 2e-15, when the FOVs match). `load_params()`'s
  equal-x/y check (added earlier the same day) is gone. Tests:
  `test_resize_to_epi_grid_crops_every_axis_to_the_physical_epi_grid`,
  `..._z_crop_is_not_rounded_to_whole_voxels`,
  `..._zero_pad_z_places_inner_slices_at_their_physical_positions` (the old
  code fails the last two by 1.5 and 4.3 mm),
  `test_gcc_calibration_evaluates_a_larger_source_fov_at_the_target_x_positions`,
  and `test_degre_with_a_larger_xy_fov_than_the_epi` (end to end). The two
  `1_1x_5.4mm` datasets need re-preprocessing for correctly registered
  maps (Stage A is skipped if its cache was kept).
- [x] **259. Isolated voxels in the B0 fit mask diverged to megahertz values
  and disabled the recon's B0 correction for the whole volume.** [measured
  2026-10-01 on `20260922xiaokai`] The fit mask (magnitude > 0.1 x peak AND
  ESPIRiT eigenvalue > crop) had 600-1300 6-connected components on this
  head scan (one per earlier phantom session). In 4-8 deGRE voxels per map,
  all in 1-18-voxel islands in the slab's outermost slice, MRIFieldmaps' NCG
  ended at up to -4.7 MHz while `finit` there was -120..+15 Hz: the
  roughness penalty barely holds a voxel with 0-2 masked neighbours and the
  data term is periodic in 1/dTE. The cubic resize spread them to 10-50 EPI
  voxels, and `mri_exp_approx` builds its segmentation histogram over the
  map's full range, so 128 bins became tens of kHz wide and the real
  -160..+95 Hz spread fell in one bin: CG-SENSE with `SENSE_B0` differed
  from plain `SENSE` by 80% (rel. L2) vs 15-27% on `20260920ball` (same
  protocol, clean maps). Every mask component of >= 64 voxels stayed
  within +-650 Hz. Fixed: `b0map.jl` drops components smaller than
  `min_component` (`PreprocessConfig.b0map_min_component`, default 64)
  before unwrapping and fitting; `b0map.fit_mask` (the no-julia R2* mask)
  applies the same rule. Phantom sessions' masks are single components, so
  they are unaffected. Two safety nets on top: (1) `b0map.reset_diverged`
  resets voxels the fit moved more than 2 wraps (2/dTE, ~900 Hz) from
  `finit` back to it. A first version reset at half a wrap and would have
  been wrong: the fit legitimately moves voxels by ~1 wrap where ROMEO
  unwrapped them wrong -- 82-229 voxels in large components per
  20260922xiaokai map and 27 on 20260929ballfat, up to 566 Hz (1.26 wraps),
  each within 8-46 Hz of the local median of the fit while `finit` was
  240-312 Hz from it; no clean phantom session moved any voxel more than
  101 Hz. (2) recon's `clip_b0_outliers` clips the map to its 0.1-99.9
  percentile range (order statistics, so small test grids keep their
  extremes) before `build_sense_b0`/`build_sense_b0_r2star`. Tests:
  `test_fit_mask_drops_small_components`,
  `test_b0map_jl_drops_mask_islands_like_fit_mask`,
  `test_reset_diverged_keeps_one_wrap_corrections_and_resets_runaways`,
  `test_clip_b0_outliers_keeps_small_maps_and_clips_rare_extremes`,
  `test_build_sense_b0_is_robust_to_a_few_diverged_voxels` (two diverged
  voxels: operator 30%+ off unclipped, < 5% clipped).
- [x] **260. `getoephase` silently returned no odd/even correction on a long,
  decayed echo train, and fit an arbitrary subset of echoes.** [measured
  2026-10-01 on `20260930ballfat`, against `ca6e0c7`] The ported
  getoephase.m fit `a0 + a1·x` only to echo pairs ETL/4..ETL/2-1 (echoes
  ETL/2..ETL-1), masked by `mask[:, etl//2:]` -- i.e. pair j by echo
  ETL/2+j, not its own echoes -- at 10% of the peak over the whole train.
  On the 1x radial run (ETL 60, 784 us echo spacing, slowed for PNS) echoes
  45-59 were 6.5-9.6% of the first echo in the central half of x, the mask
  was empty, and `np.linalg.lstsq` on zero rows returned `a = [0, 0]` with no
  error, at every one of the 241 candidate delays; `select_best_delay` then
  took the first wrap-free delay (−1.15, vs −0.30 on every other run), and
  the frames were gridded with no ghost correction. The 1x laminar run (672
  us) kept 59 pixels. Fitting each pair alone shows the phase drifts along
  the train, the same way in every run (a0 by 0.05-0.09 rad and a1 by up to
  ~0.1 rad/fov from the first to the last pair), so any single value is
  biased toward the echoes it is fit on. Fixed: `getoephase` fits every pair
  by signal-power-weighted least squares (central half of x), with a0 and a1
  linear in echo-pair index (`echo_order`), returns `a` as `(ETL//2, 2)`,
  and raises `ValueError` when fewer than `min_pixels` pixels carry signal;
  `epiphasecorrect` applies pair j to even echo 2j+1 (`(2,)` still accepted);
  `sweep_delay`'s `a1`/`a2` are the mid-train values. The off-resonance
  accrual removed before the fit is now estimated from the odd echoes: the
  even echoes carry the odd/even offset, so a drifting offset leaked half
  into it (0.001 rad per 0.002 rad/pair of drift on synthetic data). Effect
  on images is small: grid one frame of each fully sampled run with each
  correction, RSS, and the FOV/2 ghost band (object rolled by Ny/2, outside
  the dilated object) was 8.85/8.81% of the object with the old/new
  correction on 1x laminar (16.49% with none; background floor 5.2%), and
  28.27/28.24% on 1x radial (30.46% with none), whose plain-IFFT band is
  dominated by off-resonance artifact from radial ordering, not odd/even
  phase. So the fix is for robustness. The ~3.6% residual ghost above the
  floor on 1x laminar is not explained by this phase model and is still
  open. Tests: `test_getoephase_recovers_echo_dependent_drift`,
  `test_getoephase_estimates_a_strongly_decayed_train`,
  `test_getoephase_raises_without_signal`,
  `test_epiphasecorrect_applies_a_per_echo_pair`. `20260930ballfat` was
  preprocessed before this fix, with a per-run mask threshold of 0.05 for
  1x radial (its `preprocess_all.py`).
- [x] **261. The B0 map was 0 Hz outside the fit mask, but the recon applies
  it over the larger smaps support; with laminar ordering the resulting field
  step made B0-SENSE nearly singular at the object edge.** [measured
  2026-10-01 on `20260930ballfat`, against `ef7da12`] Symptom: the
  unregularized and MSLR B0-SENSE recons of 6_1x_laminar had a static
  cluster at (60, 7-9, 42-53) 3.5-4.1x the 99.9th percentile (RSS,
  wavelet-TV and every 5_1x_radial recon: ~1.3x), and CG hit its 150-
  iteration cap (residual 4.7e-5 vs 27 iterations to 7.5e-7 on 1x radial).
  MRIFieldmaps returns `embed(fhat, mask)`, 0 outside the fit mask, and
  `resize_to_epi` zeroed it again (`b0_map * mask`, meant to stop the cubic
  spline blending in background -- it blended in 0 Hz instead), so the EPI-grid
  map ramped 0 -> 45 Hz over 1-2 voxels at the edge (e.g. `[0, 0, -1, 5, 25,
  43, 46]` along y). The fit mask (ESPIRiT eigenvalue > 0.95 AND first-echo
  magnitude > 10% of peak) is 18% smaller than the smaps support (eigenvalue
  alone): 170k vs 206k EPI voxels, and the recon, which never reads
  `b0_mask`, modeled those 36k low-signal voxels as on resonance. In
  6_1x_laminar echo time is exactly linear in ky (429 us/line), so B0 is a
  pure y shift of 0.039 px/Hz and the step moved edge voxels ~1.7 px onto
  background ones (two unknowns, one measurement); in 5_1x_radial echo time
  barely tracks ky (12 us/line, 11 ms spread per ky row), so B0 blurs instead.
  Wavelet-TV penalizes the resulting spatial spike; MSLR's temporal low-rank
  penalty does not (the spike is static, i.e. rank 1). Fixed:
  `b0map.extend_harmonic` replaces the values outside the fit mask with the
  discrete harmonic extension of the fit (7-point Laplacian zero outside the
  mask, zero flux at the volume edge, Jacobi-PCG, 7-16 s at 72x72x51) before
  the resize; `b0_mask` still marks the fitted voxels. Verified by CG-SENSE
  (B0, 150 iterations, frames 1-2) on maps rebuilt from each file's stored
  `degre/b0_map`/`degre/mask` (the old code reproduces the stored `b0_map`
  exactly): voxels above 1.5x the 99.9th percentile within 3 voxels of the
  mask edge went 22/40/55 -> 0/0/0 on 6_1x/4_6x/2_10x laminar, steepest
  in-support |dB0/dy| 174 -> 60 Hz/voxel. Nearest-value fill (done on the
  deGRE grid, same resize) also gave 0/0/0 at the edge but overshot the fitted
  range after the cubic resize (-259..+122 Hz from a -218..+92 Hz fit; harmonic
  -208..+81). Not fixed by either, and open: hotspots of 2.0-2.7x near the
  oil tub of that phantom (tub side 11/12/26 voxels harmonic, 0/11/24
  nearest), inside the tub (1x) or where its residual, chemical-shift-
  displaced signal lands after wrapping in y (6x/10x; 5-15% of the oil
  survives water excitation, displaced 20-28 px by the -446 Hz shift plus the
  local field, which the B0 model does not include), and the fitted field
  crosses the tub at ~23 Hz/voxel, a near-zero y-shift Jacobian at 1x.
  CG still hits its cap on laminar runs with either fill. Tests:
  `test_extend_harmonic_keeps_the_fit_and_is_harmonic_outside_it`,
  `test_extend_harmonic_exact_one_dimensional_cases`,
  `test_extend_harmonic_trivial_masks`,
  `test_resize_to_epi_has_no_field_step_at_the_fit_mask_edge` (fails on the
  old zero fill).
- [x] **262. The temporal high-pass penalty slowed the joint wavelet-TV
  solver's convergence in proportion to its weight.** [found 2026-10-02 in
  the recon sweep on `20260930ballfat`'s radial testbed, while developing
  `--hp-weight`, before it merged] As first written, `(mu/2)||P x||^2` was
  part of PDHG's smooth term, so the primal step was 1/(1 + mu). At mu = 30
  and the default 100 iterations the data-consistency cost ended 20x above
  the mu = 0 run (8323 vs 411), and the result looked like a worse prior
  (in-band fluctuation 0.39% -> 1.09%, mean-image error 4.3% -> 9.9%) when
  it was an unconverged solve. Fixed: the penalty is a dual block of
  `SpatioTemporalWaveletTV` (G gains P, `SectionProx` applies its closed-form
  prox v / (1 + alpha mu)), so the step no longer depends on mu; undersampled,
  mu = 30, 100 iterations, the objective is 3x lower (323 vs 1097). CG solves
  its normal equations exactly, so it was unaffected. MSLR still takes the
  penalty as a gradient term (POGM's prox is the low-rank one), so its step
  is 1/(Nscales (1 + mu)): keep mu modest there or raise `--niter`. Test:
  `test_hp_penalty_as_a_dual_block_converges_faster_than_as_a_smooth_term`.
- [x] **263. `preprocess/grid_resize.py` places the deGRE maps on the EPI
  grid up to half an EPI voxel from where the EPI data put the object: 1.2 mm
  in z and 0.3 mm in x and y at the default protocol.** [measured 2026-10-04,
  found by running preprocess on a simulated session, `simulate_fmri/`]
  `resize_to_epi_grid` assumes both fields of view are edge-aligned on
  isocenter: voxel i centered at (i + 0.5) FOV/N - FOV/2 (items 12, 258). A
  centered inverse FFT (`utils.ift3c` for the deGRE, the gridding plus
  `recon/operators.py`'s `SENSE` for the EPI) instead puts voxel N // 2 at
  isocenter: voxel i at (i - N // 2) FOV/N. The two agree for odd N and
  differ by half a voxel for even N, so mapping an even EPI grid (90 x 90 x
  60) from the deGRE is off by 0.5 d_epi when the deGRE's N is odd (z: 51,
  1.2 mm) and by 0.5 (d_epi - d_degre) when it is even (x, y: 72, 0.3 mm).
  Measured with a 12 mm sphere at a known position, simulated as a deGRE
  (`simulate_fmri.forward.gre_kspace`, an exact Fourier sum over spins),
  reconstructed with `ift3c` and resized: on the deGRE grid its center is at
  the DFT-convention index to 0.004 voxel and 0.5 voxel from the
  edge-aligned one; on the EPI grid it is (0.30, 0.29, -1.20) mm from the
  index at which the EPI reconstructs that point (72 x 72 x 51 deGRE), (0.30,
  0.29, 0.30) mm with 48 slices, (-0.23, -0.20, -0.20) mm with a 2 mm 108 x
  108 x 72 deGRE. The same offsets appear end to end: the deGRE image of a
  simulated session, resized by preprocess, sits (0.20, 0.22, -1.21) mm from
  the simulation's EPI-grid object. Sensitivity, B0 and R2* maps all go
  through this resize. Not yet confirmed on scanner data: comparing the
  resized deGRE with a zero-filled EPI mean on `20260930ballfat` gave -0.6 to
  +0.7 mm in z depending on the threshold, too coarse to tell; a fully
  sampled EPI run with a sharp-edged phantom would. Fix: map EPI voxel j to
  source index (j - N_epi // 2) d_epi / d_degre + N_degre // 2 (one line in
  `resize_to_epi_grid`; `zero_pad_z`'s slice range and the tests of items 12
  and 258, which encode the edge-aligned convention, change with it), then
  re-preprocess to re-register existing maps. Test (expected to fail until
  then): `test_degre_maps_land_where_the_epi_puts_the_object` in
  `tests/test_simulate_fmri_session.py`.
  Resolved 2026-10-09 (backlog sweep): fixed (user decision); `resize_to_epi_grid` uses the centered-FFT convention (voxel N // 2 is isocenter on both grids). Synthetic-sphere offset (x, y, z) mm: (+0.35, +0.25, -1.25) -> (+0.05, -0.05, -0.05). `test_degre_maps_land_where_the_epi_puts_the_object` lost its xfail but needs `snake`, so it was not run when fixing.

- [x] **263. Temporal TV in the joint wavelet-TV solver didn't converge in
  100 iterations, so its weight barely mattered.** [found 2026-10-04 in the
  20260930ballfat recon sweep] `--lamb-ttv` 0.04 and 0.16 gave identical
  images on a static testbed (0.01 differed by 0.02%). Temporal TV was a dual
  block of PDHG's G; its dual starts at 0 and grows by sigma ||D_t x|| per
  iteration (sigma = 1/||G||^2 ~ 0.056), and for a near-static image the
  frame differences are ~1% of an O(1) image, so in 100 iterations the dual
  never reached the clipping bound lam and every lam above it followed the
  same iterates. Reproduced on a noisy 16x16x12x40 ball: at 100 iterations lam
  0.04 / 0.16 gave median fluctuation 0.47% / 0.44% and objective 657.2 /
  666.5, against 0.33% / 0.017% and 655.3 / 656.1 after 3000. Fixed:
  `TemporalTVProx`, the prox of lam ||D_t x||_1 (1D TV denoising per voxel by
  FISTA on its dual, warm-started across outer iterations, 10 inner steps), as
  FBPD's proximable term (`solvers.pdhg(prox_g=...)`); at 100 iterations it
  reaches 655.3 / 655.9 and 0.334% / 0.000%. Found while writing it: mirtorch's
  `Prox.__call__` applies `_apply` to |v| and restores each element's phase,
  exact only for elementwise proxes (`SectionL1`/`SectionProx` are fine); a
  coupled prox must override `__call__` (a first version left frame-to-frame
  phase changes untouched). All temporal-TV results from before this fix
  describe 100 unconverged iterations. Tests:
  `test_temporal_tv_prox_solves_1d_tv_denoising_of_complex_series`,
  `test_temporal_tv_prox_warm_start_improves_over_repeated_calls`,
  `test_temporal_tv_weight_matters_within_100_iterations` (fails on the
  dual-block form).

## Consistency & documentation

- [x] **17.** Resolved: `lib/trap4ge.py`'s docstring no longer claims a
  "both Siemens (10us) and GE (4us) raster" dual-raster rationale --
  states plainly that `crt` is GE-only now, that the round-up is a
  measured no-op at `crt == grad_raster_time` (today's setting), and
  cross-references CLAUDE.md's own `trap4ge` paragraph for the fuller
  story. Kept the function itself unchanged (right net if `crt` ever
  reverts to `20e-6`). Did not add a dedicated no-op-pinning test -- the
  claim is now stated as measured fact in the docstring rather than
  needing a regression guard of its own.
- [x] **32.** Closed as investigated, accepted as-is -- no code change.
  Item 29 already eliminated the actual duplicate computation this
  worried about; the one remaining angle (sub-`Sequence` extraction) is
  the approach `plot/plotting.py`'s own module docstring already
  documents as tried and abandoned. Nothing further to do.
- [x] **33.** Closed as kept deliberately, not a bug -- no code change.
  `lib/make_readout_grads.py` already carries the comment explaining
  `ReadoutGrads.max_blip_area`'s pre-POPE load-bearing use and why it
  stays for a possible future revert.
- [x] **50.** Resolved: `preprocessing/preprocess.py`'s module docstring
  now leads with the real end-to-end validation (`wb_2.4mm`, GE_UHP,
  0.19% rel. L2 error, r=0.999997 against a MATLAB/BART reference)
  instead of disclaiming it as never run. Also fixed a stale test-name
  typo found while rewriting it: the docstring cited
  `test_preprocess_scatter_frame_places_data_at_correct_indices`, which
  doesn't exist -- the real name is
  `test_scatter_frame_places_data_at_correct_indices`.
- [x] **51.** Resolved: added a bullet to CLAUDE.md's GE `.pge` export
  section describing `ge/coppe.py` (SSH-copies `.pge` files to the
  scanner, auto-allocates `pge2`/v7 entry numbers, UM-lab-internal, not
  part of `main.py --ge`) and pointing at `ge/README.md` for usage/SSH
  setup.
- [x] **52.** Resolved via the documentation option (not wired in as a
  fifth `sampling_method` -- that would need a path parameter on `Params`
  and is a larger change than this item's scope): added a bullet to
  CLAUDE.md's architecture notes and a line in README's directory tree
  describing `sample/external_mask.py` as a deliberate manual escape
  hatch for a collaborator-supplied mask, used by calling
  `generate_arbepi(omegas, ...)` directly rather than through
  `gen_sampling_masks`.
- [x] **53.** Resolved: added a paragraph to CLAUDE.md's B0
  off-resonance correction subsection connecting `grid_resize.py`'s
  `grid_mode=True` alignment fix to its concrete target --
  `GatheredSenseB0.c_phasors`/`demodulate_smaps`'s phasor are both
  per-voxel functions of `b0map_hz` on the (resized) EPI grid, so a future
  alignment regression there would silently mis-register the field map
  against the encoding operator, not just against the diagnostics
  `grid_resize.py`'s own docstring measures.
- [x] **54.** Resolved: `params.py`'s `seed` comment now correctly states
  that `seed = 0` (int, reproducible) is the actual default, and `None`
  (unseeded, fresh mask each run) is the alternative -- matching
  `main.py`'s already-fixed copy (item 20).
- [x] **55.** Resolved: `params.py`'s `PNSwt` comment now says "see the
  'PNS-driven slew limits' comment above", matching where it actually is.
- [x] **56.** Resolved by `30f7873`: `noise.py`'s `sys_seq` now builds
  from `copy.deepcopy(params.sys)` (full hardware), matching
  `ArbEPI.py`/`EPIcal.py`, with a comment explaining the choice has no
  observable effect here (no gradients) but avoids the gratuitous
  divergence. Folded in with item 13's fix in the same commit.
- [x] **65.** Resolved by `30f7873`, folded in with items 13/56:
  `noise.py` now calls `seq.set_definition('FOV', params.fov)` +
  `seq.set_definition('Name', seqname)` before `seq.write(...)`. Verified
  in a fresh build: `output/noise.seq`'s `[DEFINITIONS]` block now has
  both keys.
- [x] **66.** Resolved: both `ge/check.py`'s module docstring and
  CLAUDE.md's matching paragraph now extend the disclaimer around
  `ArbEPI.seq: 0.028146 here vs MATLAB's 0.02814424` to cover the POPE
  readout change (5.3x, to 0.1484), not just the `GRE.seq` -> `deGRE.seq`
  rename -- both now point at `docs/review-findings.md`'s "Current
  baseline" table for the current number, and state the window-duration
  half of the reproduction still holds exactly.
- [x] **67.** Resolved: `preprocessing/nifti_io.py`'s module docstring now
  says the field map is written on the EPI grid (`fov`, not `fov_degre`),
  matching what `run_b0map.py` actually does and its own adjacent comment.
- [x] **68.** Resolved alongside item 46: both smoke tests now call
  `check_seq_feasibility(seq, load_params().spec)` instead of hardcoding
  `SCANNERS['GE_UHP']`, matching the scanner the fixture-built sequences
  actually use (and the sibling PNS regression test's own pattern).
- [x] **69.** Resolved via the docstring option (not a functional change):
  `estimate_smaps`'s `cal_size` docstring now says the resize is a crop
  only on axes where the source is larger, explicitly names that z is
  zero-padded at this repo's real dims (`Nz_degre=21 < 24`), and
  qualifies the "EspiritCalib's own crop becomes a no-op" claim as
  holding only for x/y. No functional change (still not a geometry bug --
  k-space zero-padding preserves FOV).
- [x] **79. `b0map.jl`'s `l2b`/`niter` recording gap.** Resolved by
  `8f0936a`: those CLI arguments were removed outright, the writer no
  longer emits an `l2b` attribute, and `config.py` documents the choice
  as deliberate (backed by an actual sweep, `precon=:diag` identified as
  the real fix). No further action.
- [x] **80. `l2b`/`niter` unreachable from `run_b0map.py`.** Resolved by
  the same `8f0936a` commit that fixed item 79 -- nothing is unreachable
  because nothing is exposed to reach.
- [x] **81.** Resolved: all three sites fixed. `recon/b0_correction.py`'s
  module docstring now names the time-segmented stage as implemented
  (`recon/operators_b0.py`'s `GatheredSenseB0`) rather than
  "not-yet-implemented"; its sign-convention paragraph now says the
  convention *was* verified against a real reconstruction (via
  `run_b0_recon.py`'s real runs, see CLAUDE.md's recon/ B0 subsection --
  item 83) instead of claiming it wasn't;
  `tests/test_recon_b0_correction.py`'s matching phrase was fixed in the
  same edit as item 92's Fable removal (same paragraph). Kept the static
  stage itself unchanged -- still worth keeping as the cheap sign/scale
  check.
- [x] **82.** Resolved: `L=32` is now the default in all four places
  (`operators_b0.py`'s `build_encoding_operator_b0`, `reconstruct.py`'s
  `run_recon`'s `L_b0`, `run_b0_recon.py`'s `main`'s `L_b0`, and its `--L`
  CLI default). Replaced the three docstrings that asserted the sweep
  never happened with the sweep's actual numbers (BT~=27, sharp
  phase-transition at L=27-32, L=6 only ~35% error reduction vs. L=32's
  <1% forward-model error) and a pointer to `recon/sweep_time_segments.py`
  instead of a dangling CLAUDE.md reference. Verified with the real
  `torch`/`mirtorch` extras: all 32 `tests/test_recon_*.py` cases still
  pass with the new default (including the operator-construction and
  adjoint-consistency checks). Interacts with item 75 (already fixed --
  the per-frame `b_weights` redundancy this would have cost at L=32 no
  longer applies, since that item removed the materialization entirely).
- [x] **83.** Resolved: CLAUDE.md's pre-existing "B0 off-resonance
  correction" subsection (it already covered the two-stage design and the
  `L` sweep in detail) now also covers the `nbins` finding (the real
  root-cause of the signal-loss/incoherent-noise failure, previously
  undocumented in CLAUDE.md despite two source-code pointers to it) and a
  sign-convention/`mri_exp_approx` Hz-vs-milliseconds-calling-convention
  paragraph. Fixed the stale "overriding `operators_b0.py`'s own `L=6`
  default" phrasing now that item 82 made `L=32` the direct default in
  all four places, not an override. All source-code "see CLAUDE.md's
  recon/ section" pointers (`operators_b0.py` x4, `run_b0_recon.py`,
  `b0_correction.py`, `benchmark_b0_cost.py`) now resolve to real content
  in that subsection -- confirmed by re-reading each one against the
  updated section. Also fixed a stale `echo_times_s` parameter name in
  the subsection's own prose (item 90 renamed it to `echo_times_yz`).
- [x] **84.** Resolved: `pyproject.toml`'s `recon` extra comment now
  points only at CLAUDE.md's `recon/` section (and says explicitly that
  no `recon/README` exists), dropping the dangling "see recon/README"
  half.
- [x] **85.** Resolved, all three parts. Renamed
  `test_more_segments_reduces_error_in_the_realistic_regime` to
  `test_more_segments_reduces_error_in_a_toy_grid`, with a docstring that
  explicitly says it's not the realistic regime and points at the new
  real-scale test. Added `test_more_segments_reduces_error_at_real_scale`,
  which imports `recon/sweep_time_segments.py`'s own
  `_setup_real_scale`/`_build_operator` helpers directly (real ETL=60,
  real field-map range -300 to +70 Hz -- not a fourth copy of that ground
  truth) and asserts `L=32` keeps forward-model error under 1% while
  `L=6` is at least 5x worse, turning the sweep's one-off finding into a
  regression guard. Added `test_production_nbins_avoids_row_sum_warning`,
  asserting `nbins=128` (production default) doesn't trip
  `_check_b_weight_row_sums`' ill-conditioning warning at real scale
  (using `recwarn`, not just eyeballing stdout). Verified with the real
  `torch`/`mirtorch` extras: all 34 `tests/test_recon_*.py` cases pass
  (was 32 -- the two new tests both pass on first try, no flakiness
  observed).
- [x] **92.** Resolved: all four "Fable" citations removed. Three were
  covered by item 82's docstring rewrites (`operators_b0.py`'s module
  docstring and its `GatheredSenseB0` docstring -- the latter rewritten
  already by item 89's subclass/delegate change -- and `run_b0_recon.py`'s
  module docstring), each replaced with the real reasoning
  (`recon/sweep_time_segments.py`'s sweep for the L bound). The fourth,
  `tests/test_recon_b0_correction.py:137`, was separate -- fixed alongside
  item 81 in the same docstring edit (both were the same paragraph).
- [x] **95.** Resolved: removed both inert `# noqa: BLE001` codes from
  `preprocessing/run_b0map.py`, keeping the explanatory comments they were
  attached to (`:94`'s "optional input, degrade gracefully" and `:108`'s
  "mirrors the sibling batch drivers' try/catch"). `BLE` was never added
  to `pyproject.toml`'s `select` (item 48's ruleset decision stayed
  narrow, only the two concretely-actionable `B023`/`ARG001` findings),
  so there was nothing left for these codes to suppress.
- [x] **100.** Closed as superseded -- item 84 above is the corrected,
  now-resolved version; nothing further to point at.
- [x] **101.** Resolved, both parts. (a) `preprocessing/matio.py`'s module
  docstring now quotes the current shapes (`h5py raw (3, 60, 20, 30)` ->
  logical `(30, 20, 60, 3)`) and explains the third channel is
  `sequences/ArbEPI.py`'s appended echo-time column -- `lib/mask2epi.py:75`'s
  own "ETL x 2" comment is untouched, since it correctly describes the
  array before that channel is appended. (b) README's core-dependency
  sentence now lists `tqdm` alongside pypulseq/numpy/scipy/matplotlib/
  hdf5storage/numba.
- [x] **106.** Resolved: `preprocessing/calibrate_delay.py`'s
  `_matlab_round` docstring now says "also duplicated in grid_resize.py",
  the real third copy, instead of `smaps.py` (which has no such
  function).
- [x] **111. `deGRE.seq`'s acoustics number is stale in both CLAUDE.md and
  this file's own "Current baseline" table -- real is 0.2556, not
  0.2456.** [measured] This pass's fresh `main.py --ge` build (reproduced
  twice, deterministic under the fixed `seed=0`) measures `deGRE.seq`
  acoustics as **0.2556**, not the 0.2456 the previous "Current baseline"
  table (and CLAUDE.md's matching "today's `deGRE.seq` measures acoustics
  0.2456" claim in its GE-export section) both cited. This isn't a
  regression: item 57's own re-verification text elsewhere in this file
  already recorded "0.1484/0.1484/0.2556/0.0000" for exactly this
  four-sequence build after landing that item's vectorization fix -- so
  0.2556 has been the real number since at least item 57's commit, and
  0.2456 was a stale/typo'd figure that the "Current baseline" table
  (created afterward) and CLAUDE.md both independently carried forward
  without cross-checking against item 57's own text. This file's baseline
  table above is now corrected to 0.2556; CLAUDE.md's copy is out of this
  run's scope to edit (only `docs/review-findings.md` may be modified this
  pass) but should be updated to match the next time CLAUDE.md itself is
  touched.
  Resolved 2026-09-28: CLAUDE.md no longer quotes a number; it says `deGRE.seq` is under the 0.3 threshold and points at the "Current baseline" table (0.2556 again at this date).
- [x] **112. `recon/analysis.py`'s `sweep` subcommand still describes `L=6`
  as "the current production default" and cites a test name item 85
  renamed.** [measured; citation updated 2026-09-22 against `9eaee07` --
  `recon/sweep_time_segments.py` merged into `recon/analysis.py`'s `sweep`
  subcommand in the `recon/` 25-modules-to-7 consolidation (filenames in
  the surrounding prose were updated by the merge, but not the stale
  `L=6`/old-test-name claims themselves); still open, unchanged in
  substance. Note: item 179 below is a near-duplicate of this same claim
  (same file, same stale-`L=6` text) -- kept as separate items per this
  doc's never-reuse-a-number convention, but treat as one fix. Also found
  this pass: the same file's `NBINS = 128` comment (`recon/analysis.py:139`)
  still cites `run_b0_recon.py`'s production default as its source --
  `run_b0_recon.py` no longer exists (merged into `recon/run_recon.py`),
  worth fixing in the same pass] The docstring (`recon/analysis.py:19-24`) says "...L=6 (the current
  production default, params.py-adjacent choice in
  operators.py/run_recon.py)..." and the `sweep()` function's own printed
  marker (`recon/analysis.py:240`, `marker = "  <- current default" if L == 6 else ""`)
  labels the `L==6` row as current -- but item 82 changed the default to
  **`L=32`** in all four places (now `recon/operators.py:333`,
  `recon/mslr.py:357`, `recon/run_recon.py:232,349,502`), confirmed still
  the case by reading
  the current code. Separately, the same file's docstring
  (`recon/analysis.py:19`) still points at
  `tests/test_recon_operators_b0.py::test_more_segments_reduces_error_in_the_realistic_regime`,
  which item 85 renamed to
  `test_more_segments_reduces_error_in_a_toy_grid` (confirmed: no test of
  the old name exists anywhere in the repo). Both drifts look like this
  script was simply missed when items 82 and 85 updated every other
  doc/code reference, and survived the later `recon/` file merge unchanged
  -- worth one pass over `recon/analysis.py` to bring its docstring and
  printed marker in line with both.
  Resolved 2026-10-09 (backlog sweep): re-checked against the current tree; already fixed (or covered by tests) by earlier work.
- [x] **113. Dangling `docs/review-findings.md` item-number
  cross-references in source comments: item 28 (and, previously flagged
  but still unresolved, item 12) don't exist in this file.**
  [measured] `lib/make_prephasers.py:10`'s module docstring says "a real,
  if not previously live, consistency bug in this port -- see
  `docs/review-findings.md` item 28" -- but this file's item numbers run
  8, 13, 15, 17, 32, 33, 36-106 (now extending to 117); 28 is simply
  absent. The fix itself is real and correct (confirmed `make_prephasers`
  does share one duration across all three axes, matching the comment's
  description), so this is a broken citation, not a live bug. Root cause,
  traced through git history: when the review backlog was split out of
  CLAUDE.md (`36a1ca2`), only still-open items were migrated into this
  file -- items already closed beforehand in CLAUDE.md's own history
  (28 among them, and also 12) were dropped rather than carried forward as
  resolved, contradicting both CLAUDE.md's "Numbering... never reused"
  claim and this file's own header ("a closed-as-not-a-bug item stays
  listed... so the reference stays resolvable"). The same gap affects
  `preprocessing/grid_resize.py`'s and
  `tests/test_preprocessing_grid_resize.py`'s "item 12" citations, and
  this file's own internal "item 20" cross-reference (in item 54's entry
  above) -- none of items 12/20/28 can be looked up here. Fix direction:
  either restore stub entries for the dropped-but-cited numbers (`[x]
  12.`, `[x] 20.`, `[x] 28.`, each with a one-line "closed pre-migration,
  see git history at <commit>" note) so every source-code citation
  resolves, or replace the four source-code citations with a description
  of the fix in prose instead of a dangling item number.
  Resolved 2026-10-09 (backlog sweep): `lib/make_prephasers.py`'s dangling cite now points at `tests/test_make_prephasers.py`; `preprocess/grid_resize.py` and `tests/test_preprocess_grid_resize.py` still cite item 12 on purpose.
- [x] **114. `README.md`'s `--plot` file list is missing `PNS_one_tr.png`.**
  [measured; citation updated 2026-09-17 against `e5f58a2` -- shifted from
  `README.md:48` to `:57` (Getting Started step 4 now, after the
  custom-mask-flow/config-table reorg), substance unchanged]
  `README.md:57` says `--plot` writes
  "diagnostic plots (`mask.png`, `psf.png`, `trajectory.png`,
  `one_tr.png`)" -- four files. But `plot/plot_last_run.py:27-58`
  (which `main.py --plot` calls) writes a fifth: `PNS_one_tr.png`, from
  `plot_pns_one_tr` (added alongside the PNS-driven slew-limit work
  documented in CLAUDE.md's "PNS finding history"). Confirmed by grepping
  the whole README: `PNS_one_tr.png` is never mentioned anywhere in it,
  even though it's part of every `--plot` run's actual output and part of
  `plot_last_run`'s own printed confirmation message.
  Resolved 2026-09-28: README's Getting started step 4 now lists `PNS_one_tr.png`.
- [x] **123. `ge/check.py`'s module docstring quotes the same stale
  `deGRE.seq` acoustics figure (0.2456) that item 111 already found and
  corrected in CLAUDE.md and this file's own baseline table -- a third,
  previously-unflagged occurrence.** [measured] `ge/check.py`'s module
  docstring (around line 39) says "today's `deGRE.seq` measures acoustics
  0.2456 (under the 0.3 threshold...)". Item 111 already established the
  real, reproducible number is **0.2556** (this file's own "Current
  baseline" table now reflects that), and that 0.2456 was a stale/typo'd
  figure independently carried by CLAUDE.md's GE-export section -- but
  item 111's text never mentions `ge/check.py`, and this docstring is a
  third, distinct occurrence of the same wrong number, this time inside
  the source tree rather than in docs. Fix: update `ge/check.py`'s
  docstring to 0.2556, or better, point at this file's "Current baseline"
  table the way the surrounding paragraph already does for the `ArbEPI`
  number, so it can't drift out of sync again.
  Resolved 2026-09-28: `ge/check.py`'s docstring no longer quotes current magnitudes (0.2456, or the stale ArbEPI 0.1484); it labels the MATLAB-reproduction numbers historical and points at the "Current baseline" table.
- [x] **124. `recon/mslr.py`'s `run_recon` docstring still claims
  `echo_times` gets "broadcast across Nx here," directly contradicting the
  actual post-item-90 implementation in the same file.** [measured;
  citation updated 2026-09-22 against `9eaee07` -- `reconstruct.py` renamed
  to `recon/mslr.py` in the `recon/` 25-modules-to-7 consolidation, the
  stale docstring text now at `recon/mslr.py:369`, still unfixed; also
  found this pass: `recon/operators.py:222`'s own docstring still says
  "...no change to GatheredSense/build_encoding_operator/reconstruct.py at
  all" -- one more stale `reconstruct.py` reference the rename missed,
  worth fixing in the same pass]; citation updated 2026-09-16 against `4e23f9a` -- write site shifted from
  `:169-171` to `:172`; citation updated again 2026-09-18 against `aefe126`
  -- item 213's `recon/hdf5_chunked_io.py` extraction shifted it again, to
  `:163`, substance unchanged]
  `run_recon`'s docstring (`recon/mslr.py:369`) says the `echo_times`
  dataset is "`(Ny,Nz,Nt)`, broadcast across Nx here since kx doesn't
  affect echo time." But `run_recon` actually gets `echo_times` via
  `_load_echo_times(fn_ksp, device)` (same file, `:97`), whose own
  docstring says the opposite: it exists precisely so neither call site
  duplicates "the broadcast-to-`(Nx,Ny,Nz,Nt)` pattern
  `build_encoding_operator_b0` no longer needs" -- and its body just
  returns the native `(Ny,Nz,Nt)` array with no broadcast. That array is
  passed straight into `build_encoding_operator_b0`, whose own docstring
  (`operators_b0.py:159-166`) is explicit that `echo_times_yz` is read
  directly at `(Ny,Nz,Nt)` "rather than broadcast to a dense
  `(Nx,Ny,Nz,Nt)` tensor first ... see docs/review-findings.md item 90" --
  item 90 is exactly the fix that *removed* the Nx broadcast this stale
  sentence in `run_recon`'s own docstring still describes as current
  behavior. So there are three descriptions of the same data in one
  codebase, two consistent (`_load_echo_times`, `build_encoding_operator_b0`)
  and one stale (`run_recon`, in the very same file as the first) -- a
  maintainer reading only `run_recon`'s docstring would believe a dense
  `(Nx,Ny,Nz,Nt)` echo-time tensor is materialized inside it, which is
  exactly the memory blowup item 90 fixed and no longer happens. Items 90's
  and 83's (CLAUDE.md) writeups both mention updating docstrings that
  referenced the old broadcast, but neither touched this specific sentence.
  Fix: reword `reconstruct.py:163-164` to match `_load_echo_times`'s/
  `build_encoding_operator_b0`'s accurate phrasing.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **128.** Superseded, 2026-09-22 against `9eaee07`: `recon/recon_frames.py`
  (the module whose docstring this item quotes) was deleted outright in the
  `recon/` 25-modules-to-7 consolidation. Repo-wide grep confirms
  `load_smaps()` today has exactly one caller (`preprocessing/run_b0map.py`),
  and no current `recon/`/`preprocessing/` module carries an equivalent
  "legacy-format branch is unreachable" claim to correct. (This closure
  doesn't resolve the underlying `smaps.py`/`preprocess.py` cache-format
  documentation gap itself -- see item 117, still open.)
- [x] **133. The `<seqname>_gre.h5`/`smaps_<seqname>_sigpy.h5` cache paths
  are hand-built with the identical f-string independently in many
  separate files instead of being `SeqPaths` fields, and the count of
  independent call sites keeps growing.** [citations updated 2026-09-22
  against `9eaee07` -- `recon/cg_sense_b0.py` and `recon/lowres_calib_recon.py`
  (the two `recon/`-side sites this item last tracked) both merged in the
  `recon/` 25-modules-to-7 consolidation, but the pattern reappeared
  *more* times in the merged files rather than being deduplicated: the
  smaps-cache f-string is now independently re-derived at
  `recon/run_recon.py:238,356,518` (three of its own subcommands) and
  `recon/lowres_calib.py:393,562,802` (three more) -- 6 independent
  recon/-side sites post-merge vs. 2 pre-merge, none reading `SeqPaths`.
  `preprocessing/`-side citations (`preprocess.py:319,358`,
  `run_b0map.py:78,100`) reconfirmed unchanged; `smaps.py`'s two sites
  drifted `:451`->`:468` and `:453`->`:466`; `gre_diagnostics.py`'s site
  drifted `:39`->`:56`; `r2star_map.py:81-82` still not folded into this
  item's own citation list as its text below says it should be] [citations corrected 2026-09-19
  against `ddb962a` -- the 2026-09-17 note below overstated
  `recon/cg_sense_b0.py`'s duplication: that file never builds a
  `<seqname>_gre.h5` path at all (its `:129` is the *already-tracked*
  `<seqname>_epi_zf.h5` path, item 165's territory, not a GRE-cache site),
  so it should not have been counted as a 10th GRE-cache site below --
  only its smaps-cache path is real, now at `recon/cg_sense_b0.py:130`
  (not `:128`, which is `fn_b0map`). `recon/lowres_calib_recon.py`'s
  smaps-cache site also shifted from `:182` to `:170` (an unrelated
  docstring trim). Every other citation in this item was re-verified and
  still matches.] [measured; citations updated
  2026-09-17 against `e5f58a2` -- `smaps.py`'s two sites shifted again from
  `:376`/`:374` to `:451`/`:453` (the `dd77792` single-calibration
  rewrite); `run_b0map.py`'s GRE-cache site shifted from `:76` to `:78`
  and its smaps-cache site to `:100`; `preprocessing/lowres_calib_recon.py`
  moved to `recon/lowres_calib_recon.py:182` (commit `75a6dd3`, pure
  `git mv`, +3 lines from an unrelated docstring edit); `preprocess.py`/
  `gre_diagnostics.py` unchanged. **New sites found this pass** (not
  previously counted): `recon/cg_sense_b0.py:129-130` independently
  re-derives both the GRE-cache and smaps-cache path patterns (a 10th and
  4th site respectively), and also re-derives the `<seqname>_epi_zf.h5`
  path already tracked by item 165 despite `preprocessing/config.py`'s
  `SeqPaths.recon` already holding it -- see item 165's own update below]
  [measured; citations updated
  2026-09-16 against `4e23f9a` -- `smaps.py`'s two sites shifted from
  `:234`/`:232` to `:376`/`:374` by the crop/mask/GPU/smoothing rewrite;
  `run_b0map.py`'s site is now `:76`; `preprocess.py`/`gre_diagnostics.py`
  unchanged] `<datdir>/recon/<seqname>_gre.h5`'s
  path is independently constructed via `os.path.join(cfg.datdir, 'recon',
  f'{paths.seqname}_gre.h5')` (or the equivalent with a bare `seqname`) in
  `preprocess.py:319`, `smaps.py:451`, `run_b0map.py:78`, and
  `gre_diagnostics.py:39` (not `recon/cg_sense_b0.py`, see the 2026-09-19
  correction above);
  `<datdir>/recon/smaps_<seqname>_sigpy.h5`'s path
  independently in `preprocess.py:358`, `smaps.py:453`,
  `run_b0map.py:100`, and `recon/cg_sense_b0.py:130`. `SeqPaths`
  (`preprocessing/config.py`) already centralizes every *other*
  per-sequence path (`scan_info`, `cal`, `noise`, `epi`, `recon`) for
  exactly this reason, but conspicuously omits these two. Two files added
  by commit `0a3679c` compound this further, rather than
  reusing `SeqPaths`: `recon/lowres_calib_recon.py:182`
  independently re-derives the sigpy smaps path (now an 11th site, counting
  `cg_sense_b0.py` above), and
  `preprocessing/r2star_map.py:81-82` independently re-derives *both* the
  GRE cache path (now a 12th site) and the `<seqname>_b0map.h5` path (a 3rd
  site for item 188's separate cache-path pattern). Currently harmless --
  confirmed every site still uses the identical format string -- so this
  remains a latent-drift risk, not a live bug: distinct from item 130 (the
  batch-driver *skeleton* duplication) and item 117 (duplicated cache-
  *validity* logic, not path construction). A future rename of either
  cache file's naming convention would require remembering to update
  every one of these independent call sites; a missed one would silently
  break the pipeline (e.g. `smaps.py` looking for a GRE cache at a path
  `preprocess.py` no longer writes to) with no error until a downstream
  stage fails to find its input. Fix: add `gre_cache`/`smaps_cache` fields
  to `SeqPaths` (computed once in `set_seq_paths`, the same place the
  other five paths are built) and update all 12+ call sites (plus item
  165's `recon/` trio, and item 188's `b0map_cache` sites) to read them
  instead of re-deriving the filename.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **140. `preprocessing/nifti_io.py`'s module docstring caller list is
  stale on three counts now (was two): it names a module that no longer
  calls `save_recon_nifti`, and omits several that do and contradict its
  "always the EPI grid" claim.** [citation updated 2026-09-22 against
  `9eaee07` -- caller count now **11**, spread across both
  `preprocessing/`
  (`preprocess.py:385`, `gre_diagnostics.py:91` -- still passes
  `fov=sp.fov_degre` at `:92`, still contradicting the docstring's blanket
  "always EPI grid" claim, `run_b0map.py:165`, `smaps.py:543,612`) and
  `recon/` (`L1-wavelet_TV_B0_SENSE.py:383`, `lowres_calib.py:436,676,961`,
  `mslr.py:641`, `run_recon.py:595`) -- none of the docstring's four named
  modules (`run_rss.py`/`run_cg_sense.py`/`run_recon_sigpy.py`/
  `recon_frames.py`) exist any more, all four deleted outright in the
  `recon/` 25-modules-to-7 consolidation; citation updated 2026-09-19 against
  `ddb962a` -- the call-site count grew again, to 13: `recon/
  lowres_calib_recon_b0.py` and `recon/lowres_calib_recon_b0complex.py`
  (both new since the 2026-09-17 note below) also call `save_recon_nifti`
  and aren't in the docstring's caller list either; every other citation
  below still matches] [measured; citation updated 2026-09-17
  against `e5f58a2` -- `smaps.py`'s two calls shifted again from
  `:415,448` to `:528,591` (the `dd77792` single-calibration rewrite); the
  caller list is now additionally stale beyond what was previously
  tracked, see below] [measured; citations updated 2026-09-12
  against `0510ce8`] `nifti_io.py:2-9` names
  callers as "run_rss.py/run_cg_sense.py/run_recon_sigpy.py ...
  preprocess.py/recon_frames.py (sensitivity maps ...), and
  run_b0map.py (the field map itself ... on the EPI grid, same as every
  other NIfTI this pipeline writes ...)". [citation updated 2026-09-16
  against `4e23f9a` -- `smaps.py`'s two calls shifted from `:273,306` to
  `:415,448` by the crop/mask/GPU/smoothing rewrite, substance unchanged]
  A repo-wide grep of
  `save_recon_nifti(` calls shows: (a) `recon_frames.py` never calls
  `save_recon_nifti` -- that responsibility moved to `smaps.py`
  (`smaps.py:528,591`) per `smaps.py`'s own docstring ("was
  `recon_frames.py`'s private `_load_smaps` -- moved here"), so the
  docstring names the wrong module; (b) `gre_diagnostics.py:75` also
  calls `save_recon_nifti` and isn't mentioned at all -- and it passes
  `fov=sp.fov_degre` (`gre_diagnostics.py:76`, the deGRE grid), directly
  contradicting the same sentence's blanket claim that every NIfTI this
  pipeline writes is "on the EPI grid". (c) **New this pass**: the caller
  list also predates the `preprocessing/` -> `recon/` file move (the four
  named `run_*.py` drivers all now live under `recon/`, still unqualified
  bare names in the docstring) and three more real callers that didn't
  exist when this docstring was last touched -- `recon/save_result.py`,
  `recon/lowres_calib_recon.py`, and `recon/cg_sense_b0.py` (confirmed via
  `grep -rn "save_recon_nifti(" preprocessing/ recon/`: 11 real call sites
  today vs. the 4 modules the docstring names). Severity is low (documentation
  only) -- this is the same docstring item 67 already touched for a
  different sentence in the same file. Fix: replace "recon_frames.py"
  with "smaps.py" in the caller list, prefix every driver name with
  `recon/`, and add `gre_diagnostics.py` (deGRE-grid GRE-echo images,
  the one caller not on the EPI grid), `save_result.py`,
  `lowres_calib_recon.py`, and `cg_sense_b0.py`.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **141. Addendum to item 117: `preprocess.py`'s STEP 3 never writes
  `smaps_degre`/`emap_degre`, so `smaps.py`'s "legacy cache" backfill
  branch fires on every fresh full-pipeline run, not just an occasional
  older cache.** [measured; citation updated 2026-09-17 against `e5f58a2`
  -- STEP 3's fresh-estimation branch shifted again from `:335-347` to
  `:369-381` and `smaps.py`'s canonical `load_smaps` from `:427-444`/
  `:370-372` to `:395-450`/`:423-437` (the `dd77792` single-calibration
  rewrite); substance and liveness confirmed unchanged -- see item 206
  below for a related, sharper finding from the same pass] [measured; citations updated 2026-09-15 against `255bdf8`,
  substance and liveness confirmed unchanged] Item 117 (still open)
  already flags that
  `preprocess.py`'s STEP 3 hand-rolls a narrower copy of `smaps.py`'s
  `load_smaps()` caching logic instead of calling it directly. A
  concrete, previously-undocumented consequence of that narrowness:
  STEP 3's fresh-estimation branch (`preprocess.py:369-381`) writes only
  `smaps_raw`/`emap`/`smaps` + `Nvcoils` -- it never computes or writes
  `smaps_degre`/`emap_degre`. `smaps.py`'s canonical `load_smaps`
  (`smaps.py:395-450`) always
  computes and writes both
  alongside a fresh
  estimate, and its own docstring (now at `smaps.py:446-448`, drifted from
  the `:423-437` cited 2026-09-17) describes the
  no-`smaps_degre` case as "an older cache written before these existed"
  that gets "backfilled in place" -- language implying an occasional,
  legacy case. Reproduced directly: writing a cache with exactly STEP 3's
  4-key shape (no `smaps_degre`/`emap_degre`) and then calling
  `smaps.load_smaps()` on it prints "Backfilling deGRE-grid smaps/emap
  into ..." and recomputes them via a second
  `process_smaps`/`resize_to_epi_grid` pass -- every time, for every
  fresh full-pipeline run today, not a rare legacy-cache case. Severity:
  low (the backfill recomputes correctly, so this is wasted duplicate
  work plus a misleadingly-scoped docstring, not a wrong result), but it
  sharpens item 117's own framing ("left to `load_smaps()`'s documented
  backfill path the first time `recon_frames.py` or `run_b0map.py` runs
  later") -- the backfill isn't an occasional fallback, it's the normal
  path on every fresh run. Fix: resolved together with item 117 --
  calling `smaps.load_smaps()` directly from STEP 3 instead of
  duplicating its cache-writing logic fixes both the Nvcoils-check drift
  item 117 already flags and this omission at once.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **142. `lib/make_spoilers.py` doesn't share one duration across its
  x/y/z trapezoids, unlike the structurally-identical
  `lib/make_prephasers.py` (already fixed for exactly this reason -- see
  the dangling-but-real item 28, item 113).** [measured, low severity,
  not live at the shipped default; re-verified/updated 2026-09-12 against
  `0510ce8` -- `lib/make_spoilers.py` was reworked by commit `420653a`
  (the cycles/voxel redesign) to take `res`+`n_cycles_spoil` instead of
  `Nx`/`Ny`/`Nz`/`fov`/a scalar, but the underlying gap is unchanged]
  `lib/make_spoilers.py:23-46` still
  builds `gx_spoil`/`gy_spoil`/`gz_spoil` independently in a loop, each
  via its own `pp.make_trapezoid(axis, ..., area=...)` call with **no
  shared `duration=`** -- the exact pattern `make_prephasers.py` was fixed
  for (item 28/113). The rework changes *when* durations diverge only
  quantitatively, not qualitatively: `area = n_cyc / res_ax` now, and
  since every axis is currently built at the same `n_cyc =
  params.spoil_cycles_max` (see `sequences/ArbEPI.py`'s/`EPIcal.py`'s
  `make_spoilers(params.res, [params.spoil_cycles_max] * 3, ...)` call),
  the three durations still coincide exactly whenever `res` is isotropic
  -- measured then at **4.428 ms** each (up from the old commit's 2.588 ms,
  since `spoil_cycles_max=4.0` replaced the old flat `n_cycles_spoil=2`).
  Reproduced the divergence again by varying only `res` to `[0.9, 0.9,
  1.8] mm`: z-axis spoiler duration drops to **2.340 ms** while x/y stay
  at **4.428 ms** -- same "inert at isotropic default, live under
  anisotropic resolution" situation as before, just with updated absolute
  numbers. (Note, 2026-09-19: those absolute numbers were measured against
  a `res=[0.9,0.9,0.9]mm`-era default; the shipped default has since moved
  to 2.4mm isotropic, so the specific millisecond figures above are now
  illustrative-only, not reproducible as-is -- the structural bug
  (no shared `duration=`) and the "inert at isotropic, live under
  anisotropic `res`" reproduction method are unaffected and still hold.)
  Still no `test_make_spoilers.py`. Fix: apply the same
  shared-`duration` construction `make_prephasers.py` uses, and add an
  analogous anisotropic-`res` regression test (this could share
  infrastructure with item 170's fix, which needs the same anisotropic-
  resolution scenario for a related `calc_te_tr_delays` bug).
  Resolved 2026-10-09 (backlog sweep): fixed (user decision): `lib/make_spoilers.py` builds all three channels with one shared duration, set by the channel with the largest area, as `make_prephasers.py` does. Isotropic default `.seq` byte-identical; anisotropic builds change (smaller-area channels play slower).
- [x] **152.** Resolved: `gre_diagnostics.py`'s module docstring now names
  the actual keys read (`finit_hz`/`b0map_hz_degre`/`mask_degre`) and
  states the dependency on `run_b0map.py`'s post-processing having
  completed, not just `b0map.jl` itself; added an explicit `KeyError`-
  avoiding check mirroring the existing `TE_degre`-missing guard.
- [x] **153.** Resolved: CLAUDE.md's data-flow diagram's first arrow now
  reads `resolve_omegas(params)` instead of the stale
  `gen_sampling_masks(R, params)`, matching `main.py`'s actual call.
- [x] **156.** Resolved: added a `discard_duration` row to README's USER
  CONFIGURATION table, between `T1` and `ETL` (matching `load_params()`'s
  real field order).
- [x] **157.** Resolved: CLAUDE.md's `sample/external_mask.py` paragraph
  now distinguishes the two real `Params` dataclass fields
  (`custom_mask_path`/`custom_omegas`) from the `load_params()`-local
  `custom_mask_key` variable, instead of listing all three as dataclass
  fields.
- [x] **160. `sample/caipi_sample.py`'s `balanced_factors` docstring (and
  `tests/test_caipi_sample.py`'s matching comment) mislabels a hypothetical
  example as "this repo's default."** [measured, low severity; substance
  updated 2026-09-17 against `e5f58a2` -- the comparison baseline below is
  itself now stale: commit `946aeeb` switched the default protocol to
  "ABCD" (`params.py`: `res = [2.4, 2.4, 2.4]` mm, `N = [90, 90, 60]`,
  `R = 6`), so the repo's actual shipped default is now `(Ny, Nz, R) =
  (90, 60, 6)`, not `(240, 45, 9)` -- the core finding is unaffected (if
  anything reinforced: neither `(240, 60, 4)` nor `(240, 45, 9)` nor
  `(90, 60, 6)` line up), but whoever fixes this item should use the
  current `(90, 60, 6)` figure, not the `(240, 45, 9)` one below, when
  rewording] Both
  `sample/caipi_sample.py:36-37` and `tests/test_caipi_sample.py:35` say
  "At (Ny, Nz, R) = (240, 60, 4) (this repo's default `res`)...". The
  repo's actual shipped default at the time this item was written was
  `(Ny, Nz, R) = (240, 45, 9)`
  (`params.py`: `N = [240, 240, 45]`, `R = 9`) -- `(240, 60, 4)` appears
  nowhere else in the codebase; it's a synthetic example chosen, per item
  147's own resolution note, specifically because it "does survive the
  restriction and still demonstrates non-square reweighting" (unlike the
  real `(240, 45, 9)`, which collapses to the less-illustrative `(3, 3)`).
  The parenthetical "(this repo's default `res`)" is presumably meant to
  say only the voxel resolution constant (0.9mm at the time, now 2.4mm,
  which does inform the
  FOV-weighting math the example demonstrates) matches the shipped
  default, but as written it reads as claiming the whole `(Ny, Nz, R)`
  tuple is the shipped default, which is false and could mislead a future
  reader into thinking the real `Nz`/`R` aren't the shipped config. Fix: reword to
  something unambiguous, e.g. "(at this repo's default 0.9mm `res`, with a
  hypothetical Nz/R chosen to survive the restriction)", in both
  `caipi_sample.py` and the test file's matching comment.
  Resolved 2026-09-28: `caipi_sample.py`'s docstring and the test comment now call (240, 60, 4) a hypothetical config at 0.9 mm voxels.
- [x] **176. `sequences/ArbEPI.py` and `sequences/EPIcal.py` both seed their
  per-shot spoiler-randomization RNG with the identical literal `0`,
  undocumented as to whether the sharing is intentional.** [verified, low
  severity, design-choice rather than clearly a bug] Commit `420653a`
  added `spoil_rng = np.random.default_rng(0)` at both
  `sequences/ArbEPI.py:203` and `sequences/EPIcal.py:85`. Since both are
  freshly seeded with the same constant, the two sequences draw the *same*
  sequence of `(cx, cy, cz)` cycles/voxel triples, just consumed at
  different starting points in their respective per-shot loops (ArbEPI's
  draw index corresponds to `(frame=i//Nshots, shot=i%Nshots)` starting at
  frame 0/shot 0; EPIcal's corresponds to `shot = i - Ndummyshots`
  starting at the first *dummy* shot) -- e.g. EPIcal's dummy shot 0 gets
  the exact same triple ArbEPI's frame-0/shot-0 got. This isn't flagged as
  a correctness bug -- there's no apparent reason EPIcal's spoiler draws
  need to be decorrelated from ArbEPI's for the stated purpose (breaking a
  residual coherence pathway within *one* sequence's own repeated TR
  structure, per `params.py`'s `spoil_cycles_min`/`max` comment) -- but
  it's undocumented, so a future reader could easily mistake the
  duplicated literal `0` for copy-paste residue rather than a deliberate
  choice. Fix: add a short comment beside each `spoil_rng =
  np.random.default_rng(0)` line (or in `params.py`'s
  `spoil_cycles_min`/`max` docstring) stating explicitly that sharing seed
  0 across the two generators is intentional and why.

  Resolved 2026-09-18, differently than either fix direction above: per
  explicit user request ("would it be possible to only seed the sampling
  patterns but not the spoiler cycles?"), both `spoil_rng`s are now
  unseeded (`np.random.default_rng()`, fresh entropy every run) rather
  than documented as intentionally sharing seed 0. This was already
  trivially possible -- `spoil_rng` was never coupled to `params.seed`
  (the sampling-mask RNG) in the first place, they're two fully
  independent `Generator` instances -- so the fix is a one-line change per
  file plus a comment explaining *why* reproducibility isn't wanted here
  (no test or downstream consumer depends on a specific spoiler draw, and
  a fixed seed only invites accidentally relying on one) while
  `params.seed` continues to make the sampling mask itself fully
  reproducible as before. Verified: `tests/test_ge_check.py`'s peak-PNS
  regression test only asserts a threshold (`< 80%`), not an exact value,
  so it isn't sensitive to run-to-run spoiler variation; confirmed by
  running a fresh `main.py --ge` build twice back to back --
  `ArbEPI.seq`'s peak PNS varied by about 1 percentage point between runs
  (e.g. 70.3% vs 70.1%) while `deGRE.seq`'s stayed bit-identical (it has no
  per-shot spoiler randomization to begin with), both runs comfortably
  `OK`. Full test suite (154 passed) unaffected.
- [x] **177.** Closed as superseded, 2026-09-15 against `255bdf8`: the
  code this item cited no longer exists in that form.
  `preprocessing/smaps.py`'s `crop`/mask redesign (`255bdf8`) removed the
  pre-resize masking step this item's `# 1. Eigenvalue support mask...`
  comment used to label (see the new comment at `smaps.py:259-266`
  explaining why that step became unnecessary) and rewrote the z-crop/
  resize step's comment (now `smaps.py:268-270`) without a leading number
  either -- so the `# 1.`/`# 2+3.` comments this item quoted are gone
  verbatim, not just shifted. See item 192 for the fresh, differently-shaped
  finding this left behind (a single orphaned `# 4.` with no `1`/`2`/`3`
  anywhere above it, which is arguably a worse inconsistency than the one
  this item originally described, not a fix).
- [x] **178. `preprocessing/smaps.py`'s `_masked_gaussian_smooth` uses
  `scipy.ndimage.gaussian_filter`'s default `mode='reflect'` boundary
  handling, inconsistent with `preprocessing/grid_resize.py`'s documented
  `mode='nearest'` convention for the same pipeline -- confirmed to have
  no live effect, but undocumented.** [verified, very low severity;
  citation updated 2026-09-17 against `e5f58a2` -- shifted by one line
  again to `smaps.py:195-218`/`:211,215-216` (the `dd77792`
  single-calibration rewrite); substance unchanged] [citation updated
  2026-09-15 against `255bdf8` -- `_masked_gaussian_smooth`
  moved to `smaps.py:194-217` and its three unset-`mode` calls to
  `smaps.py:210,214-215` after the surrounding crop/mask redesign;
  substance unchanged] `smaps.py:211,215-216` (originally added by
  `48a562e`) call
  `ndimage.gaussian_filter(weight, sigma_vox)` and the matching call on
  the numerator array with no explicit `mode=`, so reflect-padding applies
  at the outermost voxels of the target grid. `grid_resize.py`'s module
  docstring (`grid_resize.py:36-39`) explicitly chose `mode='nearest'`
  over reflect/wrap for the resize step specifically because those "mix in
  wrap-around or reflected samples that make even less physical sense for
  a truncated anatomical/field-map volume" -- the same reasoning would
  apply here. Verified this has no live effect by construction, not just
  by assumption: the object essentially never touches the outer edge of
  the acquisition FOV, and where the mask is 0 at the array edge,
  `_masked_gaussian_smooth`'s `denom` clamps to 1 and `num` is 0, giving
  exactly 0 regardless of padding mode. Fix: pass `mode='nearest'`
  explicitly for consistency with `grid_resize.py`'s stated convention, or
  add a one-line comment explaining why reflect is fine here.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **192. `preprocessing/smaps.py`'s `process_smaps` now has a single
  orphaned `# 4. Normalize` comment with no `1`/`2`/`3` anywhere above it
  -- the successor to item 177, left behind by the same crop/mask redesign
  that closed it.** [measured, very low severity; citation updated
  2026-09-17 against `e5f58a2` -- `process_smaps` shifted again from
  `:220-342` to `:221-352`, module docstring from `:229` to `:231`, and
  the orphaned `# 4. Normalize` comment from `:337` to `:347` (the
  `dd77792` single-calibration rewrite added lines above this function
  without touching its internals); substance unchanged, still confirmed
  by direct reading] `255bdf8`'s rewrite of
  `process_smaps` (`smaps.py:221-352`) removed the pre-resize masking step
  item 177's `# 1. Eigenvalue support mask...` comment used to label
  (replaced by an unnumbered explanatory comment further down about why
  that step is no longer needed) and left the z-crop/resize
  comment (`was # 2+3. Crop z...interpolate...`)
  unnumbered too -- but `# 4. Normalize...` (`smaps.py:347`) survived
  verbatim, still carrying its old number. The module docstring
  (`smaps.py:231`) still advertises five stages ("Mask, z-crop, resize,
  smooth, and RSS-normalize"), and the two stages between resize and
  normalize -- the post-resize re-mask and the
  Gaussian-smoothing block -- are both unlabeled, same
  as item 177 already found. What's new: a lone "4." with nothing before
  it reads as though three steps were deleted by mistake (or that there
  are only 4 steps total), which is a more actively misleading signal than
  177's original "numbering undercounts the steps" framing. Fix: either
  drop the leftover "4." (matching the other four now-unnumbered stage
  comments, which is the simpler fix given how much this function has
  already been restructured) or renumber all five stages consistently.
  Resolved 2026-10-09 (backlog sweep): re-checked against the current tree; already fixed (or covered by tests) by earlier work.
- [x] **179. `recon/sweep_time_segments.py`'s module docstring and its own
  printed sweep-table marker both still call `L=6` "the current production
  default," stale since item 82 changed the default to `L=32`.**
  [measured, low severity, self-referentially ironic; re-verified
  2026-09-16 against `4e23f9a`, still open, unchanged. Note: this is the
  same claim as item 112 above (same file) -- see that item's note] The module docstring
  (`recon/sweep_time_segments.py:9-11`) says "...L=6 (the current
  production default, params.py-adjacent choice in
  operators_b0.py/run_b0_recon.py)..." and the sweep report's own printed
  marker (`:148`, `marker = "  <- current default" if L == 6 else ""`)
  labels the `L==6` row as current -- but `recon/operators_b0.py:152`
  (drifted from `:151`), `recon/reconstruct.py:152` (drifted from `:161`),
  and `recon/run_b0_recon.py:96,199` (drifted from `:69,149`) all
  default `L`/`L_b0` to **32**, matching CLAUDE.md's explicit statement
  that this exact sweep script is what established L=32 as the correct
  choice over the old L=6 default. Both the docstring sentence and the
  `L == 6` marker condition were evidently never updated once that
  conclusion took effect. Severity is low (a one-off analysis script, not
  part of any pipeline or test), but the mislabeled `<- current default`
  marker appears in the script's actual printed output, not just a
  comment, so anyone re-running the sweep today gets a table flagging the
  wrong `L` as current. Fix: update both the docstring sentence and the
  `L == 6` marker condition to `L == 32` (or read the production default
  from a single named constant so this can't re-drift the next time it
  changes). **Closed 2026-09-23 as superseded, no code change needed here
  either**: `recon/sweep_time_segments.py` no longer exists anywhere in
  the tree (confirmed by `git log` -- last present at `581d220`/`d901d01`,
  fully removed by the `recon/` 25-modules-to-7 consolidation); its
  content is now inside `recon/analysis.py`'s `sweep` subcommand, whose
  own stale-`L=6`-description problem is already tracked under item 112.
  This item's own cited path is now unfindable and there is nothing left
  at it to fix independently.
- [x] **180. `recon/analysis.py`'s `validate` subcommand module docstring
  documents
  only the three radial-dataset validation configs, omitting the three
  matching laminar-dataset configs CLAUDE.md documents as validated via
  this same script.** [measured, low severity, documentation only;
  citation updated 2026-09-22 against `9eaee07` -- `validate_against_mslr.py`
  merged into `recon/analysis.py`'s `validate` subcommand in the `recon/`
  25-modules-to-7 consolidation; results table now `recon/analysis.py:97-109`
  (still radial-only), tolerance-setting comment now `:401-403` (still
  references "both real G+L runs (radial and laminar)"); substance
  unchanged]
  `recon/analysis.py:97-109`'s "Validated results (2026-08-25,
  RTX A6000, 20260822ball_radial dataset...)" paragraph lists only the
  radial L/G/G+L rows. CLAUDE.md's `recon/` section documents six configs
  from the same 2026-08-25 validation run -- the same three radial rows
  plus three matching laminar rows (`20260822ball_laminar`) -- explicitly
  stating "all six run via `recon/analysis.py`'s `validate` subcommand
  (formerly `recon/validate_against_mslr.py`)." This isn't
  just a stale copy-paste: the script's own inline comment
  (`recon/analysis.py:401-403`, "Multi-scale reg_cost...
  accumulates more floating-point noise... measured ~1-2e-4 on both real
  G+L runs (radial and laminar)") already references the laminar run's
  measured tolerance directly -- i.e. the laminar validation was
  incorporated into the script's tolerance-setting logic but never added
  to its own results-table docstring. A maintainer reading only this
  file's docstring would incorrectly believe laminar was never validated
  against real MSLR output. Fix: add the three laminar rows (or a pointer
  to CLAUDE.md's fuller six-row table) to
  `recon/analysis.py:97-109`.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **185. CLAUDE.md's "Plotting" paragraph undercounts
  `plot/plot_last_run.py`'s functions -- "four" should be "five" -- and
  has been wrong since the sentence was written.** [measured, low severity]
  `CLAUDE.md`'s Plotting paragraph says "`plot/plot_last_run.py` drives
  all four plotting functions against the most recent `output/` run." But
  `plot_last_run.py:19-23,36-53` actually calls five: `plot_sampling_mask`,
  `plot_psf`, `plot_trajectory`, `plot_one_tr`, and `plot_pns_one_tr`,
  writing `mask.png`, `psf.png`, `trajectory.png`, `one_tr.png`, and
  `PNS_one_tr.png`. Git-blaming both the CLAUDE.md sentence and
  `plot_pns_one_tr`'s definition shows they were introduced in the *same*
  commit (`f7fdf0c`, 2026-08-20) -- so this wasn't a later addition making a
  previously-true "four" go stale, the claim was already off-by-one the
  moment it was written. Distinct from item 114 (README's separate,
  already-tracked omission of `PNS_one_tr.png` from its own file list) --
  this is CLAUDE.md's function-count claim, a different sentence in a
  different file. Fix: change "four" to "five", optionally naming
  `plot_pns_one_tr` alongside `plot_one_tr` the way the paragraph already
  singles out `plot_one_tr`.
  Resolved 2026-09-28: CLAUDE.md now says five plotting functions, naming `plot_pns_one_tr`.
- [x] **188. `<seqname>_b0map.h5`'s cache path is hand-built independently in
  two files -- a third, previously-untracked instance of item 133's already-
  documented pattern.** [measured; citation updated 2026-09-17 against
  `e5f58a2` -- `run_b0map.py`'s site shifted from `:76` to `:85`;
  `gre_diagnostics.py:40` unchanged; substance unchanged. `preprocessing/
  r2star_map.py:81-82` is a third site for this same pattern (already
  cross-referenced from item 133's own text above, but not yet folded into
  this item's own citation list -- worth doing together with item 133's
  fix)] `preprocessing/run_b0map.py:85`
  (`output_path = os.path.join(cfg.datdir, 'recon', f'{seqname}_b0map.h5')`)
  and `preprocessing/gre_diagnostics.py:40` (`fn_b0map = os.path.join(
  recon_dir, f"{seqname}_b0map.h5")`) each independently construct the same
  filename pattern, the same way item 133 already documents for
  `<seqname>_gre.h5`/`smaps_<seqname>_sigpy.h5` across `preprocess.py`/
  `smaps.py`/`run_b0map.py`/`gre_diagnostics.py` -- but item 133's own
  citation list doesn't mention `_b0map.h5` at all, and a repo-wide check
  confirms this file's own numbering has never recorded it before now.
  Currently harmless (both sites use the identical `f'{seqname}_b0map.h5'`
  format string) -- the same "latent-drift risk, not a live bug" class item
  133 already describes: a future rename of the b0map cache convention that
  updates one site but not the other would silently break
  `gre_diagnostics.py`'s consumption of a file `run_b0map.py` no longer
  writes there, with no error until that downstream read fails to find its
  input. Fix: fold into item 133's own resolution -- add a `b0map_cache`
  field to `SeqPaths` alongside the `gre_cache`/`smaps_cache` fields that
  item proposes, computed once in `set_seq_paths`, and update both call
  sites above to read it instead of re-deriving the filename.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **190. `preprocessing/preprocess.py`'s new gzip compression on
  `ksp_epi_zf` carries no in-code rationale, and the sibling module that
  documents this exact dataset's read performance now silently describes
  data from before the change.** [measured, low-medium severity; citation
  updated 2026-09-22 against `9eaee07` -- substance fully unchanged
  through the `recon/` restructuring: `preprocess.py:445-446` unchanged;
  `recon/hdf5_chunked_io.py`'s docstring still has no compression mention;
  `tests/test_recon_hdf5_chunked_io.py` still writes its fixture
  uncompressed (plain `f.create_dataset(key, data=full, chunks=chunks)`,
  no `compression=`); citation
  updated 2026-09-19 against `ddb962a` -- item 213's 2026-09-16 refactor
  (predating this item's own 2026-09-17 citation update, but apparently
  not accounted for by it) split `_load_array` into a thin wrapper at
  `recon/reconstruct.py:46-57` around a new `recon/hdf5_chunked_io.py`
  module, which now carries the "~7 MB/s vs ~500 MB/s" read-performance
  text this item describes (around `hdf5_chunked_io.py:16-44`); the
  citation below should point there instead of at `reconstruct.py:45-57`]
  `preprocess.py:445-446` (`compression='gzip', compression_opts=4`, added
  by `255bdf8` to the `ksp_epi_zf` dataset's `create_dataset` call) carries
  no comment at all -- but the commit that added it states a concrete,
  measured justification ("a real 210GB file compresses ~117x with gzip
  level 4 (measured on a real frame chunk: 231MB -> 2MB)") that appears
  nowhere in the source tree: not in `preprocess.py` itself, not in
  CLAUDE.md's `.mat`/`.h5` file-format paragraphs (`grep -n
  "gzip\|compress" CLAUDE.md` finds only unrelated "coil compression"
  hits), and not in `recon/hdf5_chunked_io.py`'s (formerly
  `recon/reconstruct.py:45-57`'s) `_load_array`/`read_frames_cropped`
  docstring, which documents this exact dataset's own read-performance
  characteristics ("~500 MB/s reading one same-sized chunk slice at a
  time") on data that predates this compression change and doesn't
  mention it's now compressed at all. This repo's own established
  convention (visible throughout CLAUDE.md and nearly every design
  decision in `smaps.py`/`grid_resize.py`) is to record measured rationale
  for exactly this kind of choice directly in code so it survives
  independent of git history -- here a real, well-justified number is
  invisible to anyone reading the source. `tests/test_recon_hdf5_chunked_io.py`'s
  fixtures also write `ksp_epi_zf` uncompressed and unchunked, so
  `_load_array`'s chunk-by-chunk read path is untested against real
  gzip-compressed data. Fix: add a short comment at `preprocess.py:443-446`
  carrying the ~117x/231MB->2MB measurement (or a pointer to `255bdf8`),
  and a one-line caveat in `recon/hdf5_chunked_io.py`'s `_load_array`/
  `read_frames_cropped` docstring noting the dataset is now
  gzip-compressed and that the cited throughput figure predates that
  change.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **191. README.md's Architecture file tree omits `ge/validate_pns.py`
  from its `ge/` subsection, even though CLAUDE.md cites it by name as
  `ge/pns.py`'s MATLAB-validation script.** [measured, low severity]
  `README.md:209-221` lists all 12 other `ge/*.py` modules with a one-line
  description each (`ge_export.py`, `ceq.py`, `blocks.py`, `seq2ceq.py`,
  `writeceq.py`, `read_pge.py`, `pns.py`, `acoustics.py`, `check.py`,
  `validate_against_matlab.py`, `coppe.py`), but `ge/validate_pns.py`
  (present in the repo -- `ls ge/*.py` lists 13 files, this is the only
  one absent from README's tree) is never mentioned anywhere in README.md
  (`grep -n validate_pns README.md` returns nothing). CLAUDE.md's PNS
  section names it in the same breath as `read_pge.py`/
  `validate_against_matlab.py`: "Both `ge/pns.py` and `ge/acoustics.py`
  match real MATLAB output to float64/float32 precision on identical
  input (`ge/validate_pns.py` + the since-removed
  `dump_pns_test.m`/`dump_acoustics_test.m`)". Severity is low
  (documentation completeness only, same class as item 185's "four should
  be five"), but it's a real, verified gap, not a duplicate (grepped this
  file for `validate_pns`/`ge/ tree` -- no hits). Fix: add a line after
  `read_pge.py` or `pns.py` in `README.md`'s `ge/` tree, e.g.
  `validate_pns.py   Validates ge/pns.py against real MATLAB pge2.pns.m
  output (not a pytest test)`.
  Resolved 2026-09-28: README's `ge/` tree now lists `validate_pns.py`.
- [x] **201.** Closed as resolved (no longer applicable) 2026-09-18: this
  item flagged `preprocessing/r2star_map.py`'s module docstring for citing
  `recon/lowres_calib_recon_b0complex.py` as an in-repo consumer without
  the "(unmerged)" qualifier every other reference to that filename used
  at the time, since the file was genuinely absent from this checkout when
  the item was filed (2026-09-16, against `4e23f9a`). Commit `aefe126`
  (2026-09-17, "add complex-field (phase + magnitude) B0-corrected low-res
  calibration reconstruction") added a real `recon/lowres_calib_recon_b0complex.py`
  to this tree -- adapted from, but not identical to, the exploratory
  branch's file of the same name (different `GatheredSenseB0` call
  contract; see that commit's own message). `r2star_map.py:3`'s citation is
  now simply correct as written, no qualifier needed. **This does not
  close out the underlying staleness, though**: `CLAUDE.md`,
  `recon/operators_b0.py`, `recon/run_b0_recon.py`, and
  `tests/test_recon_operators_b0.py` still describe
  `recon/lowres_calib_recon_b0complex.py` exclusively as living on the
  "(unmerged) worktree-lowres-calib-recon branch" -- now ambiguous/stale
  in a different way, since a file of that exact path now exists in this
  tree too, with different (corrected-sign) behavior from the branch file
  they're describing. See item 214 for that broader, still-open problem.
- [x] **204. `params.py`'s PNS-slew-tuning comment documents the superseded
  pre-`946aeeb` default protocol's measured numbers, not the currently
  shipped default's -- the same staleness CLAUDE.md's "PNS finding
  history" already carries, but a separate, not-yet-cited location.**
  [measured; found 2026-09-17 against `e5f58a2`] `params.py:299-325` (the
  comment block directly above `slew_derate = 100.0`/`ro_slew_rise =
  100.0`/`ro_slew_fall = 120.0`/`blip_slew = 105.0`) states, as measured
  fact: "the full seed=0 build measures 79.8% peak PNS at min TE 34.86
  ms... `blip_slew = 105` is a deliberate ride-the-line choice... only
  ~0.2% margin to the 80% line... re-verify... after ANY change to
  seed/mask/R/ETL/resolution." Confirmed via `git show 946aeeb~1:params.py`
  that these numbers describe the *pre-protocol-switch* default
  (`res=[0.9,0.9,0.9]mm`, `N=[240,240,45]`, `TE=34.9e-3`), exactly matching
  CLAUDE.md's documented old-protocol sweep. Commit `946aeeb` ("switch
  default protocol to ABCD [2.4mm iso, 90x90x60, R=6, TE=30ms]") changed
  `res`/`N`/`R`/`TE` but left this comment untouched. Freshly reproduced
  the *current* default's real numbers (`uv run python main.py --ge`, full
  rebuild): `ArbEPI.seq` -- `OK peak PNS: 69.3% (within normal mode)`, no
  TE-feasibility warning anywhere in the build log -- a **10.7-percentage-
  point margin to the 80% line**, not "~0.2%," and the realized TE matches
  the prescribed 30 ms, not "34.86 ms." Same underlying staleness the
  "Current baseline" section's closing paragraph already flags for
  CLAUDE.md's own "PNS finding history" section ("carried forward for the
  next pass that touches CLAUDE.md"), but that note names only CLAUDE.md,
  not this separate, source-level comment in `params.py` itself -- the
  file a user actually edits when configuring a scan, and the one whose
  comment explicitly instructs a reader to "re-verify... after ANY change
  to... resolution," ironically the exact change that made it stale. Fix:
  replace the specific old-protocol numbers with either (a) a pointer to
  this file's "Current baseline" table (so it can't re-drift), or (b)
  fresh numbers for the current default (69.3% peak PNS / TE=30ms
  achievable / ~10.7pp margin), while keeping the *qualitative* tuning
  rationale (why `ro_slew_rise`!=`ro_slew_fall`!=`blip_slew`, the
  RSS-hotspot mechanism, etc.), which remains valid design reasoning
  independent of the specific protocol -- fix alongside CLAUDE.md's own
  copy the next time either file is touched, so the two don't keep
  drifting apart independently.

  Resolved 2026-09-18, neither (a) nor (b) as originally framed but the
  same underlying instinct as (a): per explicit user instruction ("remove
  the specific numbers in that comment as these change all the time
  depending on sequence"), the comment no longer quotes ANY measured
  percentage/TE/margin, current or historical -- not even the fresh 69.3%/
  30ms/10.7pp numbers option (b) proposed, since those would just as
  surely go stale on the next protocol change and reintroduce this exact
  item. It now points a reader at two things that can't drift independently
  of the code: docs/review-findings.md's "Current baseline" table (refreshed
  each review pass) and `tests/test_ge_check.py`'s
  `test_arbepi_default_params_peak_pns_under_normal_mode_limit` (which
  regression-guards the actual <80% property on every test run regardless
  of protocol). The qualitative tuning rationale (why rise < fall, why
  `blip_slew` is swept as its own axis rather than matched to rise/fall,
  the RSS-hotspot mechanism from the y/z blips landing on the POPE fall
  ramp's end) is kept, framed explicitly as "true regardless of protocol"
  language rather than tied to specific numbers. CLAUDE.md's own "PNS
  finding history" section still carries the old-protocol numbers as
  historical record (that section is explicitly framed as history, unlike
  this source comment) -- out of scope here, not touched.
- [x] **207.** Resolved, confirmed 2026-09-22 against `9eaee07`:
  README.md's Architecture file tree was rewritten as part of the `recon/`
  25-modules-to-7 consolidation (commits `581d220`..`df31c63`) to match the
  current layout. Repo-wide check confirms zero remaining references
  anywhere in README.md to any of the files this item (or item 214's/215's
  neighboring findings) named as removed (`recon_sigpy.py`, `recon_frames.py`,
  `run_cg_sense.py`, `run_rss.py`, `run_recon_sigpy.py`, `cg_sense_b0.py`
  under that name, `lowres_calib_recon.py`), and README's current `recon/`
  tree (lines ~222-265) lists exactly the seven real files
  (`operators.py`, `mslr.py`, `hdf5_chunked_io.py`, `run_recon.py`,
  `L1-wavelet_TV_B0_SENSE.py`, `lowres_calib.py`, `analysis.py`) with
  accurate one-line descriptions including subcommand names. (A different,
  pre-existing gap survives in the *`preprocessing/`* half of the same
  tree -- see item 225 below.)
- [x] **208.** Resolved, confirmed 2026-09-22 against `9eaee07`: CLAUDE.md's
  `recon/` section was rewritten as part of the `recon/` 25-modules-to-7
  consolidation; the dangling `cg_sense_b0.py`-specific "see below" promise
  no longer exists (`cg_sense_b0.py`'s content is now folded into
  `recon/run_recon.py`'s `cg` subcommand, mentioned plainly in the
  module-mapping list with no unmet forward-reference). `grep -n "see
  below" CLAUDE.md` shows no unresolved case tied to CG-SENSE.
- [x] **209. CLAUDE.md's `preprocessing/`/`grid_resize.py` discussion has no
  mention of the new `zero_pad_z` resize feature (item 203) at all.**
  [measured; found 2026-09-17 against `e5f58a2`] A `grep -n "zero_pad\|item
  196\|item 203\|grid_resize" CLAUDE.md` finds only the pre-existing,
  unrelated `grid_mode=True` alignment-fix paragraph -- nothing about the
  z-padding capability `07cb59e` added and item 203 closed with a
  substantial design writeup in this backlog. Given CLAUDE.md's own stated
  role (architecture/design-decision context, consulted by default) and
  the amount of reasoning already captured in item 203's closed entry, this
  is a real documentation gap -- doubly relevant given item 205 above (the
  feature as actually wired doesn't do what item 203's closure claims).
  Fix: add a short paragraph to CLAUDE.md's `preprocessing/`/
  `grid_resize.py` discussion once item 205 is resolved (documenting both
  the real capability and, if left unfixed, the `load_smaps`/`process_smaps`
  gap item 205 describes).
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **214. Four in-repo cross-references to "item 204" in `recon/`
  source comments actually mean item 213 -- item 204 is an unrelated
  `params.py` finding.** [measured; citation updated 2026-09-22 against
  `9eaee07` -- `recon/lowres_calib_recon.py` and `recon/lowres_calib_recon_b0.py`
  merged into `recon/lowres_calib.py` in the `recon/` 25-modules-to-7
  consolidation; the three wrong citations now live at
  `recon/lowres_calib.py:358`, `:412`, and `:643` (still "item 204,"
  should be "item 213"), alongside `recon/hdf5_chunked_io.py:14`
  (unchanged/still wrong) -- still 4 wrong sites total. The one correct
  citation (formerly `lowres_calib_recon_b0complex.py:339`) is now at
  `recon/lowres_calib.py:928` and still correctly says "item 213"] Item 213
  (added directly by commit `dbb3e87`, not by an automated
  review pass) documents the fix for loading the full dense `ksp_epi_zf`
  array into memory (~201GB) just to read a few hundred calibration-region
  samples, via `recon/hdf5_chunked_io.py`. CLAUDE.md's own numbering
  convention exists specifically because "source files cite item
  numbers... never reused" -- a wrong number here silently points a future
  reader at the wrong finding (item 204 is `params.py`'s stale
  PNS-slew-tuning comment, unrelated to HDF5 reads). Fix: s/item 204/item
  213/ at all four sites.
  Resolved 2026-10-09 (backlog sweep): re-checked against the current tree; already fixed (or covered by tests) by earlier work.
- [x] **215.** Resolved, confirmed 2026-09-22 against `9eaee07` -- ironically
  re-resolved by the second (`recon/`-wide) merge: the standalone
  `recon/lowres_calib_recon_b0complex.py` this item was about no longer
  exists in this tree at all, folded into `recon/lowres_calib.py`
  ("Formerly `recon/lowres_calib/lowres_calib_recon_b0complex.py`" at
  `:196`), and every cross-reference was cleaned up during the merge to
  correctly and unambiguously describe the *other* branch's *own* copy:
  `CLAUDE.md:1290-1291` now says "(its path on that branch)";
  `recon/operators.py:421`, `recon/run_recon.py:28,226`, and
  `tests/test_recon_operators_b0.py:278-280` all correctly attribute the
  flipped-sign file to "the worktree-lowres-calib-recon branch" without
  implying it's absent from this tree. No remaining ambiguity.
- [x] **220. `lib/make_excitation_pulse.py`'s new item-168 explanatory
  comment cites the wrong backlog item number for its own claim.**
  [measured; found 2026-09-19 against `ddb962a`, in the fix commit for
  item 168 itself] `lib/make_excitation_pulse.py:41-46` (added by the same
  commit that resolved item 168) reads: "`trap4ge` always resets
  `gz_ss.delay` to 0 (it rebuilds the trapezoid from scratch via
  `pp.make_trapezoid` regardless of whether raster-rounding changed
  anything), so this resync is needed every time, not just when `crt`
  actually perturbs the timing -- see this module's own git history/
  docs/review-findings.md item 63." But item 63 (this file, above) is
  unrelated -- it documents a blip-rounding (`round` vs `floor`) comment
  fix in `lib/make_readout_grads.py`, not anything about `trap4ge`
  resetting `.delay`. The fact actually being cited (`trap4ge` always
  resets `.delay` to 0) is documented by item **168** itself (the very
  item this comment's surrounding code belongs to, and which the same
  comment correctly cites two sentences later for the negative-delay
  assert) -- `sequences/deGRE.py:89`'s matching comment gets this right
  ("docs/review-findings.md item 168"), so this is an isolated citation
  slip in the `lib/make_excitation_pulse.py` copy only, not a
  copy-pasted-everywhere error. Severity: low (no runtime/behavioral
  impact, purely a misleading cross-reference), but exactly the kind of
  broken-pointer this backlog's own numbering convention ("items are
  never renumbered or reused... source files and this document
  cross-reference each other by item number") is designed to prevent, and
  cheap to fix. Fix: change "item 63" to "item 168" at
  `lib/make_excitation_pulse.py:45` (or drop the citation entirely, since
  the surrounding prose already explains the mechanism inline).
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **225. README.md's Architecture file tree for `preprocessing/` omits
  two real modules: `grid_resize.py` and `r2star_map.py`.** [measured]
  `ls preprocessing/*.py` shows 17 files (excluding `__init__.py`);
  README's tree (lines ~222-244) lists 15, and `grep -n
  "grid_resize\|r2star_map" README.md` returns nothing -- neither module
  is mentioned anywhere in the file. Both are substantial,
  CLAUDE.md-documented modules (`grid_resize.py`'s `grid_mode=True` fix is
  called "directly load-bearing" for B0-corrected reconstruction in
  CLAUDE.md's `recon/` section; `r2star_map.py` computes the R2* map that
  feeds the optional T2*-decay-correction path). By contrast, README's
  `recon/` tree is fully accurate (all 7 current files present, correct
  one-line descriptions, subcommand names verified against `_COMMANDS`
  dicts in `run_recon.py`/`analysis.py`/`lowres_calib.py` --
  `mslr-ref`/`mslr-local`/`cg`, `sweep`/`benchmark`/`validate`,
  `calib`/`stability`, all exact matches) -- this is a narrower,
  pre-existing gap in the `preprocessing/` half of the same tree that the
  recent `recon/`-tree rewrite (item 207) didn't happen to touch (`r2star_map.py`
  predates that rewrite by some margin). Fix: add one line each to
  README's `preprocessing/` tree block.
  Resolved by the 2026-09-27 `preprocess/` restructure: README's `preprocess/` tree lists `grid_resize.py` and `r2star.py` (the successor of `r2star_map.py`).
- [x] **226. `recon/L1-wavelet_TV_B0_SENSE.py`'s "Formerly
  `run_recon_sigpy_b0.py`" docstring section is garbled from a bad
  merge-time search/replace, listing the same filename three times where
  three distinct removed drivers belong, and separately conflates two
  different files under one name two lines later.** [measured]
  `recon/L1-wavelet_TV_B0_SENSE.py:107-108` reads: "Unlike sigpy_recon.py's
  other Stage-2 drivers (sigpy_recon.py, sigpy_recon.py, sigpy_recon.py --
  all .venv-preprocessing, sigpy-only), this needs torch/mirtorch..." --
  nonsensical as written (a driver cannot be one of "its own" other
  drivers) and demonstrably wrong: `git show
  c3aad6d:recon/sigpy_b0/run_recon_sigpy_b0.py` shows the pre-merge
  original text was "Unlike recon_frames.py's other Stage-2 drivers
  (run_rss.py, run_cg_sense.py, run_recon_sigpy.py -- all
  .venv-preprocessing, sigpy-only)" -- every one of those four filenames
  was replaced with the single string "sigpy_recon.py" at some point in
  the `c3aad6d`->`df31c63` merge chain, destroying the actual list of
  sibling drivers. Separately, two lines above (`:103-104`), "the
  regularized-recovery counterpart to recon/run_recon.py (unregularized)
  and recon/run_recon.py (nuclear-norm regularized), all three sharing the
  same B0-corrected GatheredSenseB0 encoding operator" cites the identical
  path `recon/run_recon.py` twice with contradictory parenthetical
  descriptions -- this should almost certainly distinguish
  `recon/run_recon.py`'s `cg` subcommand (unregularized) from
  `recon/mslr.py`'s `run_recon` (nuclear-norm regularized MSLR), not name
  the same file twice. Both defects sit in the same docstring paragraph
  and both look like mechanical, unreviewed renames during the module
  consolidation. Also found in the same file family: `recon/analysis.py:139`'s
  `NBINS = 128` comment still cites `run_b0_recon.py`'s production default
  as its source -- that file no longer exists (merged into
  `recon/run_recon.py`), same class of drift, worth fixing in the same
  pass (see also item 112/179, which already tracks a related staleness in
  this same file). Fix: reword `L1-wavelet_TV_B0_SENSE.py:103-104,107-108`
  to name the real current files/subcommands, and fix `analysis.py:139`'s
  comment.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **227. `preprocessing/epi_gridding.py`'s module docstring overstates
  its own regression test's coverage.** [measured] The docstring (added by
  the `a1567ff` absolute-scale fix) claims the test "measures this exact
  sqrt(nx) gap to 4 significant figures across nx in `{32,64,128,256}`"
  (`epi_gridding.py:46`), but the actual test,
  `test_rampsamp2cart_absolute_scale_matches_ortho_fft_for_uniform_kx`
  (`tests/test_preprocessing_epi_gridding.py:145-180`), only loops `for nx
  in [32, 64, 128]` (`:162`) -- `256` is not tested at all. Either the
  docstring overstates coverage or a swept value was dropped when the test
  was finalized. Fix: add `256` to the loop, or correct the docstring's
  claimed range.
  Resolved 2026-10-09 (backlog sweep): re-checked against the current tree; already fixed (or covered by tests) by earlier work.
- [x] **228. `pyproject.toml`'s `recon` extra comment cites a file deleted
  by the `recon/` consolidation, and CLAUDE.md's `recon`-extra dependency
  list is now incomplete.** [measured] `pyproject.toml`'s comment on the
  `recon` extra's `sigpy>=0.1.26` dependency ("...see
  `recon/sigpy_torch_bridge.py`'s module docstring") cites a file that no
  longer exists: `recon/sigpy_torch_bridge.py` was added by commit
  `8eaa7e9` and merged into `recon/L1-wavelet_TV_B0_SENSE.py` by the later
  `df31c63` consolidation (the `TorchLinopBridge` class and the
  cupy-avoidance rationale both now live at
  `recon/L1-wavelet_TV_B0_SENSE.py:28-41,187`). Companion issue:
  `CLAUDE.md`'s `recon/` section still explicitly lists the `recon`
  extra's dependencies as "`torch`, `mirtorch`, `h5py`, `nibabel`" --
  omitting `sigpy`, which `pyproject.toml` added to that same extra when
  `sigpy_torch_bridge.py` was first introduced. Fix: retarget the
  `pyproject.toml` comment at `recon/L1-wavelet_TV_B0_SENSE.py`, and add
  `sigpy` to CLAUDE.md's recon-extra dependency list.
  Resolved by the 2026-09-25 `recon/` restructure: the `recon` extra no longer lists `sigpy`, so neither the comment nor CLAUDE.md's list refers to the deleted bridge module. The extra's comment was reworded again on 2026-09-28 to point at `recon/README.md`.
- [x] **229. Three `preprocessing/` docstrings still cite deleted `recon/`
  files (`sigpy_recon.py`, `recon_frames.py`) unqualified, as if they
  still exist.** [measured] `recon/sigpy_recon.py` and
  `recon/recon_frames.py` were both deleted outright (not moved) in the
  `recon/` 25-modules-to-7 consolidation. Every sibling reference to
  `sigpy_recon.py` was correctly updated to say "the removed
  `recon/sigpy_recon.py`" during the same consolidation
  (`preprocessing/cg_sense.py:59`, `grid_resize.py:45`, `run_b0map.py:3,20,27,109`,
  `nifti_io.py:3`, `smaps.py`'s docstring, `preprocess.py`'s docstring,
  `sequences/deGRE.py:23`) -- `preprocessing/oephase.py:116-117`'s
  "`sigpy_recon.py`'s `_ift3`" is the one unqualified straggler repo-wide
  (`_ift3` itself now lives in `preprocessing/gre_diagnostics.py`, per
  item 199). Separately, `preprocessing/nifti_io.py:4` and
  `preprocessing/config.py:156` both still cite "`recon_frames.py`"
  unqualified as a still-existing sibling module -- CLAUDE.md itself
  already qualifies every one of its own `recon_frames` references as
  historical ("(since removed) `recon_frames`", "the removed
  `sigpy_recon.py`'s...`recon_frames` loop"); these two `preprocessing/`
  docstrings are the only unqualified survivors repo-wide. Fix: reword all
  three sites to say "the removed `recon/<file>.py`," matching the
  convention every other sibling reference already follows.
  Resolved 2026-10-09 (backlog sweep): re-checked against the current tree; already fixed (or covered by tests) by earlier work.
- [x] **237. `params.py`'s `TE = 30e-3` comment claims TE "sits close to
  the minimum achievable" for the default config -- true for the old
  240x240x45 protocol this comment was written for, not the current
  90x90x60 ABCD default.** [measured 2026-09-23 against `8826101`:
  `load_params()` + a real `mask2epi_radial` schedule +
  `calc_te_tr_delays` at the shipped defaults gives `min_te = 22.94 ms`
  vs. prescribed `TE = 30 ms` -- a 7.06 ms / 23.5% margin, not "close"]
  `params.py:191-193`: "Nominal echo time, s. NOTE: this sits close to the
  minimum achievable TE for the default ETL/R/scanner/slews below (see
  CLAUDE.md's 'PNS finding history') -- raising ETL, lowering R, or
  changing resolution can make this value unreachable." This is a
  leftover from before commit `946aeeb`'s ABCD-protocol switch
  (240x240x45, TE~34.9ms, where min_te really was close to TE) -- the
  resolution/ETL/R change that followed opened a large margin, but this
  comment (distinct from the neighboring slew-derate comment item 204
  already fixed) was never updated to match. Fix: drop the "close to
  minimum" framing, or point at a measured number/regression test the way
  the now-fixed slew comment does.
  Resolved 2026-09-28: `params.py`'s TE comment drops the "close to the minimum" framing and says the minimum is well under 30 ms at the current defaults.
- [x] **238. `sequences/ArbEPI.py`'s `derated_sys()` comment cites
  pre-ABCD-protocol PNS sweep numbers (125.9% -> 124.6% -> 84.3%) as if
  descriptive of the current build, with no staleness disclaimer.**
  [measured 2026-09-23 against `8826101`; grepped repo-wide for "125.9"/
  "84.3" -- no other hits, not previously flagged under any item number]
  `sequences/ArbEPI.py:108-115`'s comment justifying the slew-only derate
  says "measured on a full build: capping max_grad alone barely moved
  peak PNS, 125.9% -> 124.6%, while a symmetric max_slew=100 T/m/s brought
  it to 84.3%." These exact figures match CLAUDE.md's documented
  *pre-ABCD, GE_UHP* sweep history ("an interim symmetric derate to
  100 T/m/s ... brought ArbEPI to ~84.3%"), not anything measured on the
  currently-shipped GE_MR750/90x90x60/ETL=60 default (which this file's
  own "Current baseline" table above measures at 69.9% peak PNS). Unlike
  the `params.py` slew comment item 204 already fixed -- which now
  explicitly disclaims "protocol-dependent, goes stale on every
  resolution/R/ETL change" instead of quoting hardcoded numbers -- this
  comment has no such disclaimer and presents the old numbers as current
  fact. Fix: either drop the specific numbers (matching item 204's
  resolution) or date/qualify them as historical.
  Resolved 2026-09-28: the comment now says those numbers come from the earlier 240x240x45 GE_UHP protocol.
- [x] **239. CLAUDE.md's "PNS finding history" section still quotes
  pre-ABCD-protocol numbers (79.8% peak PNS at min TE 34.86 ms) as
  current, a staleness items 169's and 204's own closure notes already
  flagged as needing a fix but that was never carried out across at least
  two prior passes.** [measured 2026-09-23 against `8826101`] CLAUDE.md's
  "PNS finding history" paragraph states "the tuned defaults in
  `params.py` ... measure 79.8% peak on the full ArbEPI build (GE_MR750,
  seed=0) at min TE 34.86 ms" and later "baseline peak PNS 78.9%, matching
  the 79.84% figure above." Both numbers are from the superseded
  pre-`946aeeb` 240x240x45 protocol; this pass's re-measured "Current
  baseline" table above shows 69.9% peak PNS with TE=30ms fully achievable
  (no `calc_te_tr_delays` warning fired), not "min TE 34.86 ms." This exact
  staleness is already acknowledged in this document's own item 169/204
  closure notes ("Same underlying staleness CLAUDE.md's 'PNS finding
  history' already carries," "fix alongside CLAUDE.md's own copy the next
  time either file is touched") but was never given its own tracked item
  number and has now been carried forward unfixed across at least two
  review passes. Recorded here as its own item so it doesn't keep getting
  silently deferred. Fix: update CLAUDE.md's "PNS finding history"
  section's specific numbers to the current baseline, or qualify them
  explicitly as historical the way several *other* paragraphs in the same
  CLAUDE.md section already do for their own superseded numbers.
  Resolved 2026-09-28: CLAUDE.md's "PNS finding history" and "Investigated and closed" paragraphs now say their numbers come from the 240x240x45, R=9, TE 34.9 ms protocol, note that the current protocol kept the slews without a re-sweep, and point at the "Current baseline" table for today's numbers.
- [x] **240. `recon/run_recon.py`'s `_nominal_te_s` docstring says its
  duplicate lives on an "unmerged worktree branch," but that duplicate has
  been committed to this tree since commit `3493054`.** [measured
  2026-09-23 against `8826101`] `recon/run_recon.py:220-228`'s
  `_nominal_te_s` docstring says it's "matching `recon/lowres_calib.py`'s
  own `nominal_te_s` on the `worktree-lowres-calib-recon` branch." But
  `recon/lowres_calib.py:688-696` now has its own `nominal_te_s` (a
  near-identical body: `schedules[0, 0, (etl-1)//2, 2]`) committed to this
  same tree, added by `3493054` ("merge the B0 variants in ... --r2star"),
  not left on an unmerged branch. The docstring is stale from before that
  merge and now misleadingly implies there's no live duplication to fix
  in-repo. Fix: reword to point at the real in-tree duplicate
  (`recon/lowres_calib.py`'s `nominal_te_s`), and consider actually
  deduplicating the two functions -- a small, uncontroversial conciseness
  fix once the reference is correct.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **241. README.md's Demo section caption still says the shown
  default-params run used `R = 9`, but the shipped default has been
  `R = 6` since commit `946aeeb` (2026-09-15's ABCD-protocol switch).**
  [measured 2026-09-23 against `8826101`; `git log --follow -p --
  README.md` shows this line unchanged since it was first written, never
  touched by the `946aeeb` default-protocol switch] `README.md:105`:
  "Diagnostic plots from a default-params run (`main.py --plot`; see
  `plot/plot_last_run.py`), R = 9, `sampling_method='pd'`." `params.py`'s
  current default (non-custom-mask) path sets `R = 6` (`N = [90, 90, 60]`,
  the ABCD protocol). This is a different location from item 160 (which
  is about `caipi_sample.py`'s and one test file's docstring wording, not
  this README caption), and unlike several CLAUDE.md paragraphs that
  explicitly flag old numbers as historical, this one presents `R = 9` as
  current fact. Fix: update to `R = 6` (or drop the specific number and
  just say "at the shipped default params").
  Resolved 2026-09-28: README's Demo section and its `docs/demo/` images were removed, replaced by `demo.ipynb`, which plots the current defaults.
- [x] **242. Extends item 160: two more test-file comments claim
  "(Ny, Nz, R) = (240, 45, 9)" is "the repo's own shipped default,"
  uncited by item 160's own file list.** [measured 2026-09-23 against
  `8826101`] Item 160 currently cites only `sample/caipi_sample.py:36-37`
  and `tests/test_caipi_sample.py:35`. The same stale-default claim also
  appears, uncited, at `tests/test_caipi_sample.py:64-70`
  (`test_balanced_factors_and_caipi_sample_at_shipped_default_dims`: "the
  repo's own shipped default (Ny, Nz, R) = (240, 45, 9)") and
  `tests/test_ticaipi_sample.py:28-30`
  (`test_ticaipi_sample_does_not_raise_at_shipped_default_dims`: "at the
  repo's own shipped default (Ny, Nz, R) = (240, 45, 9)"). Both tests
  hardcode `N=[240, 45], R=9` as literals disconnected from `params.py`,
  so they'll keep silently "passing" and keep making this stale claim
  regardless of future default changes. Fix: fold into whichever pass
  fixes item 160 -- the fix should touch these two additional locations
  too, not just the two currently named there.
  Resolved 2026-09-28: both regression tests are renamed `..._at_former_default_dims` and say (240, 45, 9) was the default at the time. New `test_caipi_sample_at_current_default_dims` and `test_ticaipi_sample_does_not_raise_at_current_default_dims` read the dims from `load_params()`, so they follow the shipped default.
- [x] **243. `preprocessing/preprocess.py`'s comment justifying
  `ksp_gre_uncompressed`'s explicit `.astype(np.complex64)` cast
  misattributes the reason -- `apply_whitening` never actually promotes
  dtype.** [measured 2026-09-23 against `8826101`: ran this repo's own
  `preprocessing/coils.py` whitening/compression chain
  (`compute_whitening_matrix`/`apply_whitening`/`compute_coil_covariance`/
  `coil_compression_matrix`/`apply_coil_compression`) end to end under the
  numpy version this repo's own `uv.lock` resolves (2.4.6) -- all five
  preserve `complex64` throughout, no promotion to `complex128` anywhere
  in the chain] `preprocessing/preprocess.py:305-306`'s comment reads:
  "complex64, not complex128 (`apply_whitening`'s Cholesky solve promotes
  dtype) -- matches `ksp_gre`/`ksp_gre_echoes`' own precision..." (justifying
  `ksp_gre_uncompressed = ksp_gre.astype(np.complex64)` at `:309`). Since
  nothing upstream promotes precision, the explicit cast at `:309` is a
  no-op today, and the comment misattributes why `ksp_gre`/`ksp_gre_echoes`
  end up `complex64` (they're `complex64` simply because nothing in the
  pipeline ever promotes them, not because of a promote-then-downcast
  dance) -- misleading for a future maintainer reasoning about precision
  in this pipeline. Fix: correct the comment (e.g. "kept complex64 for
  clarity/defensiveness, even though nothing upstream currently promotes
  it") or drop the now-unfounded parenthetical.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **249. `recon/run_recon.py`'s `_cli_mslr_ref` CLI has no `--device`
  flag, unlike its two siblings in the same file, silently pinning
  `mslr-ref` to `cuda`.** [measured 2026-09-24 against `66a6c4d`]
  `main_mslr_ref(datdir, name, L_b0=32, nbins_b0=128, device='cuda',
  r2star=False)` (`:231-234`) accepts a `device` parameter, but
  `_cli_mslr_ref`'s `argparse.ArgumentParser()` (`:330-341`) only
  registers `datdir`, `name`, `--L`, `--nbins`, `--r2star` -- no
  `--device` -- and calls `main_mslr_ref(args.datdir, args.name,
  L_b0=args.L_b0, nbins_b0=args.nbins_b0, r2star=args.r2star)`, so
  `device` is silently pinned to its `'cuda'` default regardless of what
  the caller wants. Its siblings `_cli_mslr_local` (`:432-448`) and
  `_cli_cg` both register `--device` and thread it through unchanged;
  `_cli_mslr_ref` also omits the `description=__doc__` its siblings pass
  to `argparse.ArgumentParser()`. Concrete failure scenario: a user on a
  machine where `cuda:0` is busy or absent (or debugging on CPU before a
  full GPU run) can run `python -m recon.run_recon mslr-local ...
  --device cpu` or `cg ... --device cpu`, but the identical request
  against `mslr-ref` has no CLI way to override the device -- they'd have
  to call `main_mslr_ref` from Python directly, bypassing the documented
  `python -m recon.run_recon mslr-ref <datdir> <name>` usage in the
  module docstring. Fix: add `parser.add_argument('--device',
  default='cuda')` (and `description=__doc__`) to `_cli_mslr_ref`, and
  thread `device=args.device` into its `main_mslr_ref(...)` call,
  matching `_cli_mslr_local`/`_cli_cg`.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **253. Three copies of `_matlab_round`, two of them different.**
  [measured 2026-09-27 against `0f2dc9a`] `oephase.py`'s handled negative
  values (half away from zero both ways); `grid_resize.py`'s and
  `calibrate_delay.py`'s were `floor(x + 0.5)`, wrong for negative ties
  (only ever called on non-negative values, so no live bug). Fixed: one
  public `oephase.matlab_round` (the general version), imported by the
  other two.
- [x] **254. The readout delay was a fixed config value (default −1.0) that
  was wrong on every session checked.** [measured 2026-09-27/28 against
  `9760af5`, one sequence per session, `calibrate_delay`'s sweep on the
  whitened, uncompressed calibration scan] Calibrated delays: 20260912xiaokai
  −0.25, 20260915ball −0.15, 20260918ball −0.10, 20260920ball +1.00,
  20260922xiaokai −0.10, 20260924ball +0.35 -- 0.75 to 2 samples from the
  default. At −1.0 the odd/even phase wraps on 20260920ball and 20260924ball
  (getoephase's no-wrap linear fit then fails); on 20260915ball the ghost
  level was the same at −1.0 and −0.15, so the other sessions were off but
  unharmed. Fixed: `PreprocessConfig.delay` removed; Stage A always
  calibrates the delay per sequence (`preprocess.sweep_delay`/
  `select_best_delay`, folded in from `calibrate_delay.py`), warns when every
  candidate wraps or the pick is at the sweep's edge, and stores the sweep as
  `delay_sweep/` in the cache and output. Test:
  `test_readout_delay_is_calibrated_from_the_cal_scan` (synthetic cal scan
  with a known delay). Separate, still open: a FOV/2 ghost in the
  20260924ball RSS images persists at the calibrated delay (outside/inside
  intensity ratio 0.305 at −1.0 vs 0.203 at +0.35, frame 5 of Series 4), so
  it has another cause.
- [x] **257. Repo-wide documentation consistency pass: docs that had drifted
  from the code.** [2026-09-29, against `529f187`] A scripted cross-check
  (every backticked path/identifier, CLI flag, `params.*`/`cfg.*` field and
  markdown link/anchor in the READMEs, CLAUDE.md and docs/TODO.md against the
  tree), then a read of each doc against its code. All CLI flags and config
  fields named in the docs exist, and `tests/test_pipeline_diagram.py`
  passed. Drift found and fixed:
  (a) CLAUDE.md's `recon/` table listed a nonexistent
  `estimate_operator_noise_factor` in `recon/utils.py`; (b) CLAUDE.md cited
  `seq2ge/validate_against_matlab.py` (now `ge/`); (c) CLAUDE.md's opening
  layout sentence omitted `preprocess/`/`recon/`; (d) `ge/README.md` linked
  twice to a root-README anchor (`#ge-export-pge`) that no longer exists;
  (e) README's USER CONFIGURATION table lacked `excitation`; (f) `params.py`'s
  `volume_tr` comment quoted min_tr 60.224 ms/shot, from before the 6 ms SLR
  fat-sat (item 255) -- [measured] 61.864 ms/shot x 15 = 927.96 ms in fat-sat
  mode, 54.532 ms/shot in water mode (seed=0 defaults); (g) `params.py` and
  `lib/make_spoilers.py` pointed at a "CLAUDE.md RF-spoiling section" that
  never existed (`git log -S` finds none); (h) `params.py`'s `custom_omegas`
  comment said `main.py` reads it directly (it goes through
  `resolve_omegas`); (i) `preprocess/README.md` omitted the `r2star_n_echoes`
  and `seqname` attrs and `test_preprocess_delay.py`, and its test command
  synced the main `.venv` instead of using `.venv-preprocessing` as its own
  Setup section does; (j) `recon/README.md` didn't document `--b0map` (whose
  output shares `sense_<reg>_b0/` with a default-map run); (k) the pipeline
  diagram called W the "noise covariance matrix" (it is the whitening matrix)
  and put the readout-delay sweep in `oephase.py` (it is `preprocess.py`'s
  `calibrate_odd_even`/`sweep_delay`); (l) `preprocess/demo.ipynb` no
  longer ran: `063611b` (PCA removal) dropped a parameter from
  `calibrate_odd_even`/`prepare_cal_data`, but cell 7 still passed the old
  `None` (TypeError), and its saved output still listed the pre-2026-09-28
  names (`b0map_hz`, `cc_matrix`, `cc_method`). Fixed and re-executed
  (outputs to a scratch outdir): 15 virtual coils, `noise_var` 0.9345,
  17x11 calibration region, delay −0.35 -- consistent with
  `preprocess/README.md`. A static check of every repo-function call in
  `demo.ipynb` and `recon/demo.ipynb` against the current signatures found
  nothing else.

## Test & tooling health

- [x] **15.** Closed as superseded -- see item 86's breakdown instead.
- [x] **46.** Resolved: added `tests/conftest.py`'s session-scoped
  `built_seq_dir` fixture, which builds `ArbEPI.seq`/`noise.seq`
  (`Nframes=1` for speed) into a tmp dir once and is shared across all 5
  previously-gated cases in `test_ge_check.py`/`test_seq2ceq.py`, instead
  of each test independently reading (and `pytest.skip`ping on) `output/`.
  Folded in item 68's fix in the same edit (both files now pass
  `load_params().spec` instead of hardcoding `SCANNERS['GE_UHP']`).
  Verified: `rm -rf output && uv run pytest` -> same 126 passed/15 skipped
  as with `output/` present -- the 5 cases now always run instead of
  being environment-dependent, at a total cost of ~11s for all of them
  (the fixture's build is amortized across every dependent test).
- [x] **47.** Closed as superseded -- read the pytest baseline from the
  Current Baseline section, not this item.
- [x] **48.** Resolved the two actionable findings: `lib/mask2epi.py`'s
  `max_excl` now binds `top_idx`/`top_vals` as default arguments instead
  of relying on the enclosing loop's closure (B023 -- was safe today,
  fixed the footgun anyway); `ge/writeceq.py`'s `_max_realized_slew` no
  longer takes the unused `parent_by_id` parameter (ARG001), and its one
  call site updated to match. Left the rest (45 total `B` findings minus
  these two) as-is -- `B905`/`B028`/test-double `ARG`s -- since adding `B`
  to `[tool.ruff.lint] select` wholesale is a separate decision this item
  didn't ask for. Verified: full test suite unaffected, and a live
  `main.py --ge` run (which exercises `_max_realized_slew` via
  `writeceq`) still writes all four `.pge` files correctly.
- [x] **49.** Closed as superseded -- both halves resolved: item 93 (`run_
  recon`'s `sigma1A` fallback) is fixed, item 89's `poweriter` duplication
  is fixed (only the `GatheredSenseB0`/`GatheredSense` half remains open
  under item 89 itself).
- [x] **70.** Closed as superseded/informational -- the 5-cases-across-3-
  functions count is folded into item 46's fix below; read baselines from
  the Current Baseline section.
- [x] **86.** Resolved the two real (non-`E501`) findings:
  `recon/benchmark_b0_cost.py` no longer imports unused `GatheredSense`,
  and the discarded `A.apply(x0)` timing result is now named `_` (matching
  the adjoint call's own `_ = A.adjoint(y0)` two lines down) instead of
  a silently-unused `y`. `E501` debt (29 errors, unchanged in count and
  files) is untouched -- pure line-length style across many files, out of
  this item's scope. Verified: `uv run ruff check .` -> 29 errors, all
  `E501`, matching the pre-B0-commit baseline exactly (`F401`/`F841` both
  gone).
- [x] **87.** Closed: this item asked for a decision between "CI installs
  the extras" (out of scope for a local code-review pass -- no CI config
  exists in this repo to change) and "this doc says plainly which
  fraction of the suite a plain `uv run pytest` exercises" -- the latter
  is already done, in this file's own "Current baseline" section above
  ("Skip composition at full richness: 6 torch-gated ... = most of the
  skip count is opt-in extras working as intended, not broken tests").
  No further action.
- [x] **88.** Resolved: `benchmark_b0_cost.py`'s docstring now says
  `build_mem` is dominated by `c_phasors` (linear in L, 664 MB at L=32),
  with only the small per-frame `pos` index arrays (item 75's fix, 69 MB
  total) being genuinely L-independent -- not "static, L-independent"
  overall.
- [x] **115. `plot/` has zero test coverage -- including no regression
  guard for item 96's real, previously-shipped PSF bug.** [measured; citation
  sharpened 2026-09-13 -- one supporting sub-claim went stale, substance
  unchanged] `tests/test_plotting.py` now exists (added for items 127/149,
  importing `plot.plotting.nominal_te_value`) so this item's original
  "no file under `tests/` ... imports `plot.plotting` at all" clause is
  no longer literally true. But that file only tests the standalone
  `nominal_te_value` helper -- it does not smoke-test or regression-guard
  any of the five actual plotting *functions*, so a repo-wide grep still
  confirms none of `plot_psf`, `plot_trajectory`, `plot_sampling_mask`,
  `plot_one_tr`, `plot_pns_one_tr` is referenced by any test, and this
  item's substantive finding is entirely unaddressed. This matters
  concretely because item 96 documents a real, previously-shipped
  correctness bug in `plot_psf` (wrong FFT-shift convention, fixed by
  switching to `fftshift(ifft2(ifftshift(omega)))`,
  `plot/plotting.py:197`) that was verified only by a one-off manual
  measurement ("PSF magnitude now peaks at exactly `(Ny//2, Nz//2)`"), not
  captured as a regression test -- nothing in the suite would catch that
  bug coming back (e.g. a future edit that "simplifies" the shift calls
  back to a single `fftshift`). A cheap, high-value addition: a
  `tests/test_plotting.py` asserting `plot_psf`'s PSF peaks at the DC
  location for a synthetic all-ones mask, plus basic smoke tests (a
  figure is produced, right title/`frame_idx` handling) for the other
  plotting functions.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **116.** Closed as superseded, no code change needed here. This item
  asked for a `pytest.raises(ValueError)` regression test exercising
  `sample/ticaipi_sample.py:39-46`'s divisibility guard via its own
  cited repro, `ticaipi_sample([240, 45], 4, 0)`. Item 147's later fix to
  `balanced_factors` (restricting it to only ever return a `(Ry, Rz)` pair
  that evenly divides `(Ny, Nz)`, or raise first) removed the only path by
  which `ticaipi_sample` could reach its own guard with a non-dividing
  pair: `ticaipi_sample([240, 45], 4, 0)` no longer raises at all
  (`balanced_factors([240, 45], 4) == (4, 1)`, which now divides evenly),
  so the guard is provably unreachable through the public API today (the
  code already carries a comment acknowledging this, added alongside item
  147's fix: "kept as cheap defense-in-depth against a future regression
  in that guarantee"). The equivalent invariant this item cared about --
  that a non-dividing split gets rejected somewhere, not silently
  double-sampled -- is already covered by item 147's own
  `test_balanced_factors_raises_when_no_factor_pair_divides`. A test
  targeting `ticaipi_sample`'s own guard directly would need to
  monkeypatch `balanced_factors` to force a non-dividing pair through,
  which tests the guard's existence but not anything a real caller can
  trigger -- not worth the complexity for defense-in-depth code.
- [x] **129. `recon/mslr.py`'s `save_result` function has zero test coverage
  anywhere in the
  repo, including no regression guard for the exact GPU-tensor-ordering
  bug its own docstring says previously destroyed a completed
  reconstruction.** [measured; citation updated 2026-09-22 against
  `9eaee07` -- `recon/save_result.py` (standalone file) merged into
  `recon/mslr.py` as the `save_result` function (`:616-653`, same body,
  same CPU/GPU-boundary comment intact at `:617-625`) in the `recon/`
  25-modules-to-7 consolidation; still zero test coverage -- confirmed
  `grep -rn save_result tests/` finds nothing outside `recon/mslr.py`
  itself, and `tests/test_recon_mslr.py` (the renamed test file) doesn't
  call it either] Its own module docstring and inline comment
  (`recon/mslr.py:617-625`) explain a fix baked into the current code:
  `result.X_recon.detach().cpu().numpy()` and the raw-complex `.h5` write
  must both happen *before* handing data to
  `preprocessing/nifti_io.save_recon_nifti` -- "getting that boundary
  wrong once already lost a completed real reconstruction." This is
  distinct from item 115 (plot/'s coverage gap) and from
  `save_recon_nifti` itself (which *is* tested, in
  `tests/test_preprocessing_nifti_io.py`) -- what's untested is
  `save_result()`'s own orchestration: the CPU/GPU boundary, the `.h5`
  dataset/attrs construction (`X`, `X_recon`, `omega`, `dc_costs`,
  `reg_costs`, `restarts`, `rel_changes`, plus four scalar attrs), and the
  `**result.meta, **extra_attrs` merge into the JSON sidecar (a future
  field added to both `ReconResult.meta` and a caller's `extra_attrs`
  would silently collide as a duplicate-kwarg `TypeError`, also
  untested). Nothing in the suite would catch a future edit that
  reintroduces the CUDA-tensor-into-`save_recon_nifti` ordering bug, or
  reorders the writes, or breaks the meta/extra_attrs merge. Fix: add
  `tests/test_recon_save_result.py` with a small synthetic `ReconResult`
  (gated via `pytest.importorskip("torch")` like the rest of `recon/`'s
  tests, using a CUDA tensor when available and CPU otherwise) asserting
  the `.h5`/`.json`/`.nii.gz` triplet is written correctly and that a CUDA
  `ReconResult.X_recon` doesn't crash the nifti write.
  Resolved 2026-10-09 (backlog sweep): re-checked against the current tree; already fixed (or covered by tests) by earlier work.
- [x] **134. `ge/writeceq.py`'s `write_ceq` (the .pge binary writer) and
  `ge/read_pge.py`'s `read_pge` (its read-back counterpart) have zero
  pytest coverage anywhere in the repo -- including no regression guard
  for item 126's confirmed-live bug, which lives inside `write_ceq`
  itself.** [measured] A repo-wide grep (`grep -rln "write_ceq\|writeceq"
  tests/ ge/`) finds `write_ceq` referenced only in `ge/ceq.py` (the
  dataclass it consumes), `ge/ge_export.py` (its one production caller),
  `ge/read_pge.py`/`ge/validate_against_matlab.py` (round-trip
  read-back/MATLAB-comparison tooling) -- never in any file under
  `tests/`. Confirmed by reading `tests/test_ge_check.py` (the only test
  file that imports from `ge.*`) and `tests/test_seq2ceq.py` (the only
  other one) in full: neither imports `ge.writeceq`, `ge.read_pge`, or
  `ge.ge_export`, and `tests/conftest.py`'s `built_seq_dir` fixture (used
  by both) only calls `generate_arbepi`/`generate_noise`, never
  `export_to_ge`/`write_ceq`. The only things that have ever exercised
  `write_ceq` end to end are `main.py --ge` (a full manual CLI run, not
  part of the pytest suite) and `ge/validate_against_matlab.py` (needs a
  local MATLAB install and a fresh MATLAB-generated reference `.pge`,
  neither available in this environment or CI). This matters concretely,
  not just as a coverage-percentage gap: item 126 (still open) documents
  a real, confirmed-reproducible off-by-one bug inside `write_ceq` itself
  (the `NMAXBLOCKSFORGRADHEATCHECK` sliding-window block count, silently
  wrong for any segment whose block count divides 40000 evenly) that no
  test would catch today or after a fix -- the exact same "no regression
  guard for a known bug" pattern already flagged for `plot/` (item
  115) and `recon/save_result.py` (item 129, directly above). Fix: add
  `tests/test_ge_writeceq.py` with a synthetic small `Ceq` (a handful of
  parent blocks/segments/loop rows, no need for a real `.seq` file) that
  round-trips through `write_ceq` -> `read_pge` and asserts the read-back
  fields match the input `Ceq` -- this would also directly regression-test
  item 126's fix once applied (construct a synthetic `Ceq` whose segment
  block count divides `NMAXBLOCKSFORGRADHEATCHECK` evenly, matching that
  item's own repro).
  Resolved 2026-10-09 (backlog sweep): fixed; `tests/test_ge_writeceq_roundtrip.py` round-trips real and synthetic Ceqs through `write_ceq` -> `read_pge`.
- [x] **135. `recon/mslr.py`'s entire `fn_b0map` branch in
  `run_recon` -- including the item-93 `sigma1A` auto-measurement and its
  `ValueError` guard -- has zero test coverage.** [measured; citation
  updated 2026-09-22 against `9eaee07` -- `reconstruct.py` renamed to
  `recon/mslr.py` in the `recon/` 25-modules-to-7 consolidation; branch now
  `recon/mslr.py:453-488` (`b0map_hz.shape` assert `:456-458`, `ValueError`
  guard `:478-484`, auto-sigma1A power iteration `:485-488`); test file
  renamed to `tests/test_recon_mslr.py`; confirmed all three `sigma1A=`
  call sites (`:134,191,260`) still pass it explicitly and never set
  `fn_b0map`; substance fully unchanged; citation
  updated 2026-09-16 against `4e23f9a` -- the branch grew from
  `:202-227` to `:213-247` after commit `1b7bb33`'s r2star_map/t_ref_s
  shape-assert block was inserted; citation updated again 2026-09-18
  against `aefe126` -- item 213's `recon/hdf5_chunked_io.py` extraction
  shifted it to `:204-240`, substance and test-coverage gap re-confirmed
  unchanged] `tests/test_recon_reconstruct.py` is the only test file
  exercising `run_recon`, and every one of its calls passes `sigma1A`
  explicitly (`sigma1A=1.0`) with no `fn_b0map` argument at all (confirmed
  by reading the file in full, and by `grep -rn
  "_load_echo_times\|_load_normalized_smaps\|fn_b0map" tests/` finding no
  hits outside `recon/reconstruct.py`/`recon/run_b0_recon.py`
  themselves). So none of the following -- all inside
  `reconstruct.py:204-240` -- are exercised by any test: the
  `b0map_hz.shape == (Nx,Ny,Nz)` assert, the `run_recon`-side call into
  `build_encoding_operator_b0` (as opposed to
  `tests/test_recon_operators_b0.py`'s standalone direct calls to that
  function), the `ValueError` raised when both `sigma1A` and `fn_b0map`
  are `None` (item 93's fix), and the auto-`sigma1A`-via-power-iteration
  branch taken when `fn_b0map` is set and `sigma1A` is `None` (also item
  93). The only thing that has ever run this branch end to end is the
  one-off production driver `run_b0_recon.py` against real, uncommitted
  acquisition data -- never in the test suite. Distinct from item 129
  (`save_result.py`, no test file at all) and item 115 (`plot/`, no
  test file at all) in that here the *surrounding* function (`run_recon`'s
  plain, non-B0 path) is well covered
  (`test_run_recon_smoke`/`test_run_recon_recovers_signal_without_regularization`)
  -- it's specifically the B0-correction branch item 93 added real
  failure-mode/auto-estimate logic to that has no equivalent coverage, so
  a future refactor of that branch (the shape assert, the `ValueError`
  condition/message, or the auto-estimate call) could silently break any
  of the four behaviors above with nothing to catch it. Fix: add a test
  building a small synthetic `fn_ksp`/`fn_smaps`/`fn_b0map` fixture (the
  existing `test_run_recon_smoke` fixture extended with a synthetic
  `b0map_hz` dataset) and asserting `run_recon(..., fn_b0map=...,
  sigma1A=None)` both raises the documented `ValueError` when `fn_b0map`
  is also `None` and successfully auto-measures `sigma1A` and completes
  when `fn_b0map` is set.
  Resolved 2026-10-09 (backlog sweep): the `fn_b0map` branch is covered by `tests/test_recon_sense.py`; only sigma1A auto-measure with B0 is untested (minor).
- [x] **143.** Closed 2026-09-10: this item's own stated purpose was
  logging a correction already made in the same pass, as a guard against a
  stale cached copy of the old (wrong) claim misleading a future reader --
  not an outstanding code or doc fix. Re-checked this pass: no other file
  in the repo, including CLAUDE.md, ever made the "11 skips are
  GERecon+julia-gated" claim this item corrected (grepped for
  `GERecon`/`skip` across CLAUDE.md -- no matching claim found), so there
  is no stale copy left anywhere for a reader to be misled by. The
  "Current baseline" section above continues to carry the corrected skip
  breakdown every pass. Original text, for the historical record: This
  item's own "Current baseline" skip-count breakdown was misattributed --
  corrected in place [the originating pass], logged here so a
  cached/historical copy doesn't mislead a future reader. [measured]
  Previous "Current baseline" sections here stated the pytest suite's 11
  skips (`--extra preprocessing` synced) are "gated on the real `GERecon`
  SDK and a `julia` executable, neither available in this environment,"
  with `recon` extras (`torch`/`mirtorch`) called out as "not
  re-measured" separately -- implying the 11 are GERecon+julia-only.
  Running `uv run pytest -q -rs` (the same sync) and reading every skip
  reason directly shows this was wrong on both counts: of the 11 skips,
  **6** are `could not import 'torch'` (all six `tests/test_recon_*.py`
  files -- i.e. the `recon` extra, already inside the "11" being
  described) and **5** are `julia executable not found on PATH` (all in
  `tests/test_preprocessing_run_b0map.py`). **Zero** are GERecon-gated --
  a repo-wide grep confirms there is no test file for `raw_io.py` and no
  `pytest.importorskip("GERecon")` anywhere under `tests/`, so GERecon is
  never exercised by the suite at all, skipped or otherwise, not merely
  "unavailable in this environment." This pass also installed the
  `recon` extras fresh (`uv sync --extra recon` succeeds cleanly:
  `torch==2.13.0+cu130` CPU-only, `mirtorch==0.3.1`) and confirmed all 34
  `tests/test_recon_*.py` cases pass with them active -- see the
  "Current baseline" section above for the corrected figures. Logged as
  a numbered item, matching item 111's precedent (a stale baseline
  figure gets both a table correction and a backlog entry), since a
  reader citing the old sentence from git history would draw the wrong
  conclusion about what `uv sync --extra recon` additionally covers.
- [x] **144. `lib/calc_te_tr_delays.py`'s documented warn-not-raise
  fallback -- a load-bearing design decision CLAUDE.md calls out
  explicitly -- has zero test coverage anywhere in the suite.**
  [measured] CLAUDE.md states: "`calc_te_tr_delays.py` only warns, never
  raises, if the prescribed `TE`/`TR` are unachievable -- it silently
  falls back to zero padding delay, so the sequence still builds with
  the *wrong* TE/TR baked in." `lib/calc_te_tr_delays.py:51-57` and
  `:70-76` are the two `warnings.warn(...)` + zero-delay-fallback sites
  this describes, confirmed still exactly matching that description by
  direct manual exercise (`TE=1ms` against default params correctly
  warns "Minimum achievable TE (32.104 ms) exceeds prescribed TE (1.000
  ms)." and falls back to `te_delay=0.0`). [citation updated 2026-09-22
  against `9eaee07`: the "zero `pytest.warns` matches" sub-claim is now
  stale -- a grep finds exactly one hit repo-wide,
  `tests/test_recon_operators_b0.py:453` (`pytest.warns(UserWarning,
  match="not unitary")`, added by the `recon/` restructuring's test
  rewrite), which is unrelated to `calc_te_tr_delays`; the substantive
  finding (nothing exercises either of `calc_te_tr_delays.py`'s two
  warn-and-fallback branches) is unchanged] But a repo-wide grep for
  `pytest.warns` across the entire `tests/` directory otherwise finds
  nothing -- no test anywhere in this suite asserts on
  `calc_te_tr_delays`'s own `warnings.warn` calls, and there is no dedicated
  `tests/test_calc_te_tr_delays.py` at all; every existing
  sequence-generation test uses default or otherwise-achievable timing,
  so neither the TE nor the TR warn-and-fallback branch is ever
  exercised. This matters concretely: CLAUDE.md's very next paragraph
  tells a reader not to "hand-derive feasibility... call
  `calc_te_tr_delays` directly (or scan across candidate `ETL` values)
  to check" -- i.e. this warn-not-raise behavior is meant to be relied
  on directly by callers sweeping parameters, exactly the kind of
  documented-but-unguarded behavior items 115/116/129/134/135 already
  flag elsewhere in this codebase. A future refactor could silently flip
  this to raise, or break the zero-delay fallback, with nothing in the
  suite to catch it. Fix: add `tests/test_calc_te_tr_delays.py` with
  `pytest.warns(UserWarning, match=...)` cases for both the TE- and
  TR-unachievable branches, asserting the returned `te_delay`/`tr_delay`
  is `0.0` in each case.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **161. `preprocessing/run_b0map.py`'s item-151 fix (widening the
  per-sequence try/except to wrap the whole batch-driver body, not just
  the julia subprocess call) has no regression test, despite the pattern
  now being testable without either Julia or GERecon.** [measured; citation
  updated 2026-09-17 against `e5f58a2` -- the try/except now spans
  `run_b0map.py:114-173`, was `:105-162` (unrelated edits above it added
  lines); substance unchanged] All 5
  tests in `tests/test_preprocessing_run_b0map.py` carry a module-level
  `pytestmark = pytest.mark.skipif(shutil.which('julia') is None, ...)`,
  and none exercises a *post*-subprocess failure (e.g. `resize_to_epi_grid`
  or the `.h5`/NIfTI write raising) to confirm the batch driver catches it
  and continues to the next sequence, rather than crashing the whole batch
  -- exactly the behavior item 151 changed (previously only
  `subprocess.CalledProcessError` was caught around the julia call itself;
  now the entire per-sequence body is, `run_b0map.py:114-173`). Verified
  directly with a Julia-independent reproduction (mocking
  `shutil.which`/`subprocess.run`/`resize_to_epi_grid`/`load_smaps`, no
  real Julia or GERecon needed): `run_b0map()` prints `ERROR [seq1]:
  boom\nSkipping...` when `resize_to_epi_grid` raises, and still completes
  the batch (`Batch complete.`) rather than propagating the exception --
  so the fix is real and correct, but entirely unguarded, the same "no
  regression test for a just-fixed real behavior" pattern items 129/134/135
  already flag elsewhere in this repo. Severity: low (doesn't change
  current behavior, since the fix is already correct) -- cheap to fix: add
  a Julia-independent test to `tests/test_preprocessing_run_b0map.py` (or
  a new file outside the `julia`-skip gate) that monkeypatches
  `subprocess.run`/`resize_to_epi_grid`/`load_smaps` the way the repro
  above does and asserts the batch survives a mid-sequence failure and
  prints the expected `ERROR .../Skipping...` message.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **162. `preprocessing/gre_diagnostics.py`'s `ValueError` guard clauses
  and `main()` have no test coverage** [reworded 2026-09-22 against
  `9eaee07` -- the "zero test coverage anywhere" claim is now false:
  `tests/test_preprocessing_ift3.py` exists and imports/tests
  `gre_diagnostics._ift3` in isolation (added when `_ift3` was relocated
  into `gre_diagnostics.py` after `recon/run_rss.py` was deleted in the
  `recon/` consolidation -- see item 199's update). That test covers only
  `_ift3`; the two `ValueError` guard clauses (now `gre_diagnostics.py:65-70`
  for `TE_degre`, `:99-105` for `b0map_hz_degre`, drifted from
  `:82-89`) and `main()` itself remain completely untested] [measured, low
  severity] A repo-wide grep
  confirms no `tests/test_preprocessing_gre_diagnostics.py` exists and no
  other test file imports the guard clauses or `main()`. Item 152's fix
  added a `KeyError`-avoiding check for `TE_degre` (already existed,
  copied from item 78's pattern) and a brand-new one for
  `b0map_hz_degre` -- neither is exercised by
  any test. Same "one-off diagnostic script with no test file" gap item
  115 already documents for `plot/`, not yet flagged for this file.
  Fix direction: a small synthetic-fixture test (mirroring
  `run_b0map.py`'s own test fixtures) asserting both `ValueError` guards
  fire on malformed inputs, and that `main()` completes and writes the
  expected PNG/NIfTI files on well-formed ones.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **163. `recon/operators.py`'s frame-shared `c_phasors`/`b_by_echo`
  tensors -- the fix for a documented real CUDA-OOM bug -- have no
  regression test for the sharing/object-identity property that fix
  depends on.** [measured; citation updated 2026-09-22 against `9eaee07`
  -- `operators_b0.py` merged into `recon/operators.py` in the `recon/`
  25-modules-to-7 consolidation; docstring now `recon/operators.py:397-405`
  (`build_encoding_operator_b0`), `GatheredSenseB0` construction
  `:270-297`; substance and gap fully unchanged, still no `data_ptr()`
  test anywhere in `tests/test_recon_operators_b0.py`]
  `recon/operators.py:397-405`'s docstring
  explains: an earlier version built an independent `(L,*N)` `c_phasors`
  copy per frame, and at this repo's real scale that redundancy alone was
  large enough (`L=16`) to push a real reconstruction into a CUDA OOM. The
  fix (current code) constructs `c_phasors`/`b_by_echo` once in
  `build_encoding_operator_b0` and passes the *same object* into every
  frame's `GatheredSenseB0`. Verified this sharing currently holds:
  `all(f.c_phasors.data_ptr() == A.A[0].c_phasors.data_ptr() for f in
  A.A)` and the same for `b_by_echo` both come back `True` for a freshly
  built operator. But no test anywhere checks `data_ptr()`/tensor-identity
  across frames -- `test_build_encoding_operator_b0_matches_manual_per_frame_construction`
  and its siblings only check output *values* match, which would pass
  equally well if a future refactor accidentally cloned `c_phasors`/
  `b_by_echo` per frame and silently reintroduced the OOM this fix exists
  to prevent. Same "documented real bug, no test guards the fix" pattern
  as items 129/134/135/161/162. Fix: add an assertion in an existing
  `build_encoding_operator_b0` test that every frame's
  `.c_phasors`/`.b_by_echo` share `data_ptr()` with frame 0's.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **164. `recon/operators.py`'s `_check_b_weight_row_sums` --
  the detector for a real, documented signal-loss/incoherent-noise bug --
  is never tested actually firing on a bad input.** [measured; citation
  updated 2026-09-22 against `9eaee07` -- `operators_b0.py` merged into
  `recon/operators.py` in the `recon/` 25-modules-to-7 consolidation,
  `_check_b_weight_row_sums` now `recon/operators.py:301-324`; substance
  unchanged, still only the negative case (`test_production_nbins_avoids_row_sum_warning`)
  is tested, no `pytest.warns` test at a known-bad `nbins`]
  `recon/operators.py:301-324`'s docstring explains this check exists
  specifically because `nbins=20` was confirmed as the root cause of a
  real ill-conditioned-segmentation-fit failure on real reconstructions
  (see CLAUDE.md's `nbins` paragraph). The only test that touches it,
  `test_production_nbins_avoids_row_sum_warning`, asserts the warning does
  *not* fire at `nbins=128` (the production default) -- it never asserts
  the warning *does* fire at a known-bad `nbins` (e.g. 20, the exact value
  the docstring blames). Every other test in the file builds operators via
  a local `_build_b0_operator` helper that calls `mri_exp_approx` directly
  and never reaches `build_encoding_operator_b0`/`_check_b_weight_row_sums`
  at all. Confirmed the detection logic does still work today (reproduced
  the warning firing with a small `nbins=10` synthetic case at real-scale
  field-map range), but a future change that weakens or inverts the
  threshold (e.g. a `tol` sign flip, or the check silently becoming a
  no-op) would pass the entire suite undetected -- the same
  "fix exists, positive case untested" gap as item 163 just above. Fix:
  add a test building `build_encoding_operator_b0(..., nbins=20)` (or
  similarly coarse) at a scale reproducing the asymmetric in-object range
  from CLAUDE.md's `nbins` paragraph, asserting `pytest.warns` fires.
  Resolved 2026-10-09 (backlog sweep): closed as covered; the toy-map warning test exists and the item's `nbins=20` real-scale case no longer reproduces.
- [x] **172. The new per-shot spoiler-cycles randomization and
  `gx_residual` net-kx cancellation (`sequences/ArbEPI.py`/`EPIcal.py`,
  commit `6237867`) has zero test coverage despite real, non-trivial
  arithmetic.** [measured -- verified correct by hand/script this pass,
  but unguarded] `grep -rn "spoil_cycles|gx_residual|spoil_rng" tests/`
  returns nothing. This is exactly the kind of gradient/blip-logic change
  CLAUDE.md says `tests/test_trajectory_matches_schedule.py` exists to
  guard ("this is the test to extend when changing gradient/blip logic"),
  yet that file wasn't extended here. This pass independently verified two
  key correctness properties by direct calculation against
  `Sequence.calculate_kspace()` (not just by reading the code): (a)
  `gx_residual = gx_pre.area * rg.gx_pre_scale * (1 if ETL % 2 == 0 else
  -1)` matches the true net kx position after `gx_pre + gro1 + the full
  readout train` exactly (to float precision) for both even and odd `ETL`;
  (b) `pp.scale_grad(gx_spoil, (x_scale * gx_spoil.area - gx_residual) /
  gx_spoil.area)` is algebraically self-consistent -- it delivers physical
  area `x_scale*gx_spoil.area - gx_residual`, which added to the
  pre-spoiler kx position (`gx_residual`) lands exactly at the intended
  `x_scale*gx_spoil.area`, in both `ArbEPI.py:295` (drifted from the
  `:276` cited 2026-09-17, by item 138's own fix landing just above it)
  and `EPIcal.py:160` (drifted from `:154`).
  So there's no live bug today, but none of this is guarded by a
  regression test -- a future edit to any of these formulas (a sign flip,
  an off-by-one in the scale-factor derivation) would not be caught by the
  existing suite. Fix: add (a) a k-space-based test asserting the
  post-readout-spoiler-block kx/ky/kz position matches the intended
  `x_scale`/`y_scale`/`z_scale * area` targets (item 138's y/z off-by-one
  is now fixed, so this no longer needs a "modulo" carve-out) for a couple
  of `ETL` parities, and (b) a
  `make_spoilers.py`-level duration/area unit test per item 142.
  Resolved 2026-10-09 (backlog sweep): fixed; `tests/test_spoiler_kspace.py` checks the k-space position after the spoiler for even and odd ETL (ArbEPI and EPIcal, both excitation modes).
- [x] **173.** Resolved by `6998fd4` and `87f9323`:
  `tests/test_coppe_transfer.py` runs the real `_TRANSFER_SCRIPT` under bash
  against a fake `scp` (checking the prompts reach stderr, the entry files
  install, and the askpass is removed on success and on failure), and
  unit-tests `_ssh_env()`. `BatchMode=yes`/`PreferredAuthentications=publickey`
  is gone from the hop-2 `scp`: since 2026-09-25 phobos requires publickey +
  Okta keyboard-interactive, so the scp now answers Okta through a
  throwaway askpass that prints each prompt, including the number to tap.
  The test also guards against `BatchMode=yes` coming back. Item 171 (`-q`
  on the other hops) is separate and still open.
- [x] **174. `preprocessing/preprocess.py`'s STEP 3 smaps branch --
  including the new `smooth_sigma_mm` threading added by `48a562e` -- has
  no dedicated test.** [measured, low severity; citation updated
  2026-09-17 against `e5f58a2` -- write site shifted from `:341` to
  `:375`, substance unchanged] A repo-wide grep confirms
  `tests/test_preprocessing_preprocess.py` has zero references to
  `smaps`/`process_smaps`/`estimate_smaps` -- STEP 3's cache-validity
  check, its `process_smaps` call (now including
  `smooth_sigma_mm=cfg.smaps_smooth_sigma_mm`, `preprocess.py:375`), and
  its narrower write (see item 117's sharpened entry above) are entirely
  untested in isolation; they only run implicitly whenever `preprocess()`
  itself is exercised end-to-end (GERecon-gated, so effectively never in
  this suite). This means the new `smooth_sigma_mm` threading was verified
  by code reading this pass, not by any test. Fix: a light regression test
  the way `tests/test_preprocessing_recon_frames.py` covers `load_smaps`'s
  call sites, or -- better -- fold into whatever eventually resolves item
  117 (calling `load_smaps` directly from STEP 3 would make this moot).
  Resolved 2026-10-09 (backlog sweep): fixed; `tests/test_preprocess_smaps_stage.py` covers the smaps stage's threading of `smooth_sigma_mm`/`zero_pad_z`.
- [x] **175. `preprocessing/smaps.py`'s two new Gaussian-smoothing tests
  don't exercise an anisotropic target grid, the one shape of bug the
  physical-mm sigma conversion could plausibly hide.** [measured, low-
  medium severity; citation updated 2026-09-22 against `9eaee07` --
  correction to a mischaracterization: `tests/test_preprocessing_smaps.py:104-142`
  is actually `test_process_smaps_background_is_exactly_zero_after_resize`
  (a resize/background-masking regression test, not a dedicated smoothing
  test -- though it does run with the default `smooth_sigma_mm=6.0`
  active, so it does exercise the smoothing code path incidentally). The
  real, dedicated smoothing test is only `:145-198`. The
  underlying finding (no anisotropic-grid test for the `sigma_vox`
  conversion) still holds, since both tests use isotropic grids; citation
  updated 2026-09-17 against `e5f58a2` -- the
  `vox_mm`/`sigma_vox` lines shifted again from `:332-333` to `:342-343`
  (the `dd77792` single-calibration rewrite); test file citations
  unchanged, still exactly `:104-142`/`:145-196`; substance unchanged]
  [citation updated 2026-09-15 against `255bdf8` -- the
  two tests moved to `tests/test_preprocessing_smaps.py:104-142`/`:145-196`
  (was `:100-133`/`:136-187`) and the `vox_mm`/`sigma_vox` lines moved to
  `smaps.py:332-333` (was `:190-191`) after the surrounding crop/mask
  redesign; substance unchanged] Both new tests (`tests/test_preprocessing_smaps.py:104-142`,
  `:145-196`, added by `48a562e`) use isotropic `fov`/`n_target`
  (`(0.2,0.2,0.2)`/`(40,40,40)` and `(0.18,0.18,0.18)`/`(91,91,91)`).
  `smaps.py:342-343`'s `vox_mm = np.array(fov) / np.array(n_target) *
  1000; sigma_vox = smooth_sigma_mm / vox_mm` is only meaningfully tested
  when x/y/z voxel size is identical -- a per-axis mix-up (e.g. swapping
  `fov`/`n_target` order, or using the wrong tuple) would silently pass
  both current tests. This repo's own real acquisitions are *not*
  isotropic (e.g. CLAUDE.md's `240,240,45` grids -- z is coarser than x/y
  by ~5x), so this is exactly the untested regime. Checked the arithmetic
  by hand for a realistic case (`fov=(0.24,0.24,0.1013)`,
  `n_target=(240,240,45)` -> `vox_mm~=(1.0,1.0,2.25)` -> `sigma_vox~=
  (6.0,6.0,2.67)`, physically sensible -- larger index-space sigma on the
  finer axis to keep the same mm-scale blur) -- no live bug today, just an
  untested axis-order assumption. Fix: add one anisotropic-grid test
  (e.g. asserting the fitted/observed smoothing extent in physical units
  is similar across axes despite differing voxel size, or directly
  asserting `sigma_vox` per-axis via a stub).
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **187. `sample/gen_sampling_masks.py`'s `'rand'` sampling method has
  zero test coverage through its actual dispatch path.** [measured] The
  `'rand'` branch (`gen_sampling_masks.py:70-72`, including the
  `rand_gaussian_sigma = np.array([Ny, Nz]) / 6` default at `:45-47`) wires
  `gen_gaussian_pdf`'s weight map into `rand_sample` -- but
  `tests/test_gen_sampling_masks.py` only ever sets `sampling_method` to
  `'caipi'`, `'ticaipi'`, `'pd'`, or a deliberately-invalid `'bogus'` (for
  the unknown-method error case); a repo-wide grep confirms no call
  anywhere (not in `tests/`, not in `main.py`) ever exercises
  `gen_sampling_masks(..., params)` with `params.sampling_method ==
  'rand'`. `rand_sample.py`/`gen_gaussian_pdf.py` each have their own
  dedicated unit tests (`tests/test_rand_sample.py`,
  `tests/test_gen_gaussian_pdf.py`), so the individual building blocks are
  covered, but the actual integration through `gen_sampling_masks` --
  including the `rand_gaussian_sigma=None` default-fallback path -- is not.
  `'rand'` isn't the shipped default (`'pd'` is), so this is latent, not
  live, but it's a real, documented, user-selectable config option running
  with no regression coverage at all, unlike its three siblings. Fix: add
  a `test_gen_sampling_masks_rand_*` case to `tests/test_gen_sampling_masks.py`
  analogous to the existing `caipi`/`ticaipi`/`pd` ones (shape, dtype,
  sample count, and that the default `rand_gaussian_sigma=None` path
  doesn't crash).
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **189. `preprocessing/smaps.py`'s new `_default_device()` GPU/CPU
  auto-selection has zero test coverage.** [measured, low severity;
  citation updated 2026-09-17 against `e5f58a2` -- shifted by one line to
  `smaps.py:32-46`, substance unchanged]
  `_default_device()` (`smaps.py:32-46`, added by `255bdf8`) decides
  GPU-vs-CPU dispatch for every real ESPIRiT calibration call via
  `sp.config.cupy_enabled` + `cupy.cuda.runtime.getDeviceCount()`, and is
  now the implicit default (`estimate_smaps(..., device=None)`) for the
  entire sensitivity-map pipeline. `grep -n "_default_device\|device="
  tests/test_preprocessing_smaps.py` finds no reference -- neither branch
  (cupy-enabled-with-a-visible-device vs. the CPU fallback) is exercised
  by an explicit test; `estimate_smaps`'s own tests call it only with the
  default `device=None`, implicitly running whichever branch this
  environment happens to hit (almost certainly the no-cupy/CPU fallback)
  with no assertion on which path was taken. Severity is low (a short,
  straightforward function), but it's the entry point that decides GPU
  dispatch for every real ESPIRiT run in the pipeline, and a regression
  here (e.g. a typo in the `cupy.cuda.runtime.getDeviceCount()` call)
  could silently always fall back to CPU, or crash on a machine with cupy
  installed but no visible device, without any test catching it -- the
  same "no regression test for a just-added real behavior" pattern items
  161/174/175/178 already flag elsewhere in this same file/module. Fix:
  add tests that monkeypatch `sp.config.cupy_enabled`/a stub `cupy` module
  and assert `_default_device()` returns `sp.cpu_device` when cupy is
  disabled and `sp.Device(0)` when a device is reported present.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **198. `lib/readout_from_params.py`'s new acoustic-resonance-band
  dwell-avoidance code (`find_min_feasible_dwell`/
  `_echo_spacing_in_forbidden_band`) has zero test coverage despite real
  physical-safety framing.** [measured; found 2026-09-16 against
  `4e23f9a`, commit `4e23f9a` itself (item 194's fix)] This is a
  substantial feature (+105 lines) motivated by "a genuine hardware-damage
  risk on real scanner gradient coils, not just a modeling nicety, per
  explicit user information" (CLAUDE.md's item-194 paragraph), but
  `grep -rn "find_min_feasible_dwell\|_echo_spacing_in_forbidden_band\|
  ACOUSTIC_MARGIN_US" tests/` finds no direct test -- only incidental
  mentions in `test_trajectory_matches_schedule.py`'s docstrings. No test
  exercises the acoustic-band-skipping branch itself (e.g. constructing a
  case where the geometrically-cheapest dwell lands in a forbidden band
  and asserting the search steps past it), matching this repo's own
  recurring "fix/feature landed, no regression test" pattern (items
  129/134/135/161-164/172/173/189). Fix direction: add a test with a
  synthetic `params.spec.ge_coil`/band table (or monkeypatched
  `_ESP_BANDS_US`) where the first feasible dwell's `gro` duration falls
  inside a forbidden band, asserting `find_min_feasible_dwell` returns the
  next dwell instead.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **202. `recon/lowres_calib.py` (all five merged calibration-recon
  variants) and `preprocessing/
  r2star_map.py` have zero test coverage.** [measured; citation updated
  2026-09-22 against `9eaee07` -- all five previously-tracked files
  (`lowres_calib_recon.py`, `lowres_calib_recon_b0.py`,
  `lowres_calib_recon_b0complex.py`, `lowres_temporal_stability.py`)
  merged into `recon/lowres_calib.py` in the `recon/` 25-modules-to-7
  consolidation; gap consolidated, not closed -- confirmed **no test file
  exists at all** for `recon/lowres_calib.py` (`ls tests/` has no
  `test_recon_lowres_calib.py`; the only reference is two incidental
  comment lines in `tests/test_recon_operators_b0.py:279,330`). Every
  function this item previously listed is confirmed still present and
  still untested: `compute_calib_mask` (`:315`), `native_calib_grid`
  (`:322`), `_build_calib_operator_b0` (`:478`), `gather_calib_ksp`
  (`:531`), `run_b0_corrected_calib_recon` (`:548`),
  `_build_calib_operator_b0_complex` (`:699`), `nominal_te_s` (`:688`),
  `object_mask` (`:1009`), `temporal_stability` (`:1018`).
  `preprocessing/r2star_map.py`'s own portion is unchanged -- still zero
  tests (note: `tests/test_recon_operators_b0.py` mentions `r2star_map`
  but only tests `recon/operators.py`'s `r2star_map` *parameter*, not
  `preprocessing/r2star_map.py`'s functions at all -- a false negative if
  someone greps naively). Substance below unchanged, only file/line
  citations drifted; found 2026-09-16
  against `4e23f9a`, commit `0a3679c`; broadened 2026-09-18 against
  `aefe126`] No
  `tests/test_recon_lowres_calib.py`/
  `test_preprocessing_r2star_map.py` exists, and no other test imports
  either module (confirmed by grep). Same "no regression test for
  just-added real behavior" pattern items 161/162/174/175/178/189/198
  already document elsewhere in `preprocessing/`. Given item 199 above,
  a test on an odd-sized synthetic grid asserting the plain calib recon's
  magnitude output is correct (and ideally regression-locking that fix)
  would be the highest-value addition. `tests/test_recon_hdf5_chunked_io.py`
  (item 213's own new test file) only covers the shared chunked-read
  helper `recon/lowres_calib.py` calls into, not its own logic.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **210. `preprocessing/smaps.py`'s `process_smaps`'s own `zero_pad_z`
  parameter (item 203) has no direct test.** [measured, low severity;
  found 2026-09-17 against `e5f58a2`] `tests/test_preprocessing_smaps.py`
  has no test exercising `process_smaps(..., zero_pad_z=True)` directly --
  only the lower-level `resize_to_epi_grid`'s `zero_pad_z` is tested, in
  `tests/test_preprocessing_grid_resize.py` (confirmed via `grep -rn
  zero_pad_z tests/`). Same "no regression test for a just-added real
  behavior in this file" pattern items 161/174/175/178/189 already
  document for `smaps.py`. [Cross-reference to item 205 corrected
  2026-09-22: `load_smaps()` now *does* expose `zero_pad_z` (commit
  `ffcb97a`), it's just still completely untested --
  `tests/test_preprocessing_load_smaps.py` has zero references to
  `zero_pad_z` either.] Low priority on its own, but directly relevant
  to item 205: a test calling `process_smaps(..., zero_pad_z=True)` at the
  EPI-grid target, and one calling `load_smaps(..., zero_pad_z=True)`
  directly, would lock in commit `ffcb97a`'s fix and catch a future
  regression of the `run_b0map()` silent-fallback bug item 205 originally
  found. Fix: add such tests, ideally alongside item 205's remaining
  `preprocess.py` fix.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **212. `recon/run_recon.py`'s `run_cgsense_b0` (the orchestration
  function, not the tested `cg_sense_solve` solver) has zero test
  coverage, matching the established items 129/135 pattern exactly.**
  [measured; citation updated 2026-09-22 against `9eaee07` --
  `cg_sense_b0.py` merged into `recon/run_recon.py` in the `recon/`
  25-modules-to-7 consolidation, `run_cgsense_b0` now `recon/run_recon.py:497`;
  `grep -rn run_cgsense_b0 tests/` still finds zero hits; substance
  unchanged]
  `tests/test_recon_cg_sense_b0.py`'s two tests both call `cg_sense_solve`
  directly with hand-built operators/k-space; nothing calls
  `run_cgsense_b0` itself. Untested: the
  `use_b0`/`fn_b0map=''` branching, the `b0map_hz.shape == (Nx,Ny,Nz)`
  assert, the `assert not r2star` guard, the r2star-map wiring, and the
  `.h5`/`.nii.gz`/`.json` write triplet (mirroring `save_result`'s own
  untested write pattern, item 129) -- a future refactor could silently
  break any of these with nothing to catch it. Fix: extend
  `tests/test_recon_cg_sense_b0.py` with a small synthetic-fixture test of
  `run_cgsense_b0` itself (small `ksp_epi_zf.h5`/`smaps_...h5`/
  `scan_info.mat`/optional `b0map.h5`), the same style item 135's
  suggested fix proposes for `recon/mslr.py`'s `fn_b0map` branch.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **216. `tests/test_recon_operators_b0.py` builds its `omega` sampling
  mask from an unseeded `torch.rand()` in four tests, unlike every other
  random tensor in the file -- genuinely flaky, reproduced directly this
  pass.** [measured; citation updated 2026-09-22 against `9eaee07` -- all
  four line numbers drifted +1 from the `recon/` restructuring's test-file
  churn: `:175` (was `:174`), `:202` (was `:201`), `:251` (was `:250`),
  `:292` (was `:291`); substance fully unchanged -- still 4 unseeded
  `torch.rand(Nx,Ny,Nz,...)` calls, no `torch.manual_seed`/generator
  anywhere in the file; found and reproduced 2026-09-18 against `aefe126`]
  `test_build_encoding_operator_b0_matches_manual_per_frame_construction`
  (`:202`), `test_r2star_zero_map_matches_phase_only_operator` (`:251`),
  and two more (`:175`, `:292`) all build their sampling mask via
  `torch.rand(Nx, Ny, Nz, device=DEVICE) > 0.4` (or `> 0.5`) with no
  `torch.manual_seed` anywhere in the file and no seed argument -- unlike
  every *other* random tensor in this file, which goes through
  `tests.test_recon_b0_correction`'s shared `_complex_randn(..., seed=N)`
  helper (a per-call, reproducible seed). Reproduced directly: running
  `uv run pytest tests/test_recon_*.py -q` failed once
  (`test_build_encoding_operator_b0_matches_manual_per_frame_construction`,
  `torch.testing.assert_close` mismatch between the shared-fit batched
  operator and the per-frame manually-built one, both at `atol=1e-5,
  rtol=1e-4`) across 7 consecutive runs of the same command in this
  session -- an intermittent failure with no code change between runs,
  isolated to this one unseeded `torch.rand` call. Mechanism: this test's
  own comment (`:206-212`) already flags that the shared vs. per-frame
  `mri_exp_approx` fits are only guaranteed to agree when every frame's
  sampled echo times are a subset drawn from the same small pool
  (`n_distinct=5`) -- which of `omega`'s random `(iy,iz)` cells happen to
  be sampled, and hence which of the 5 pooled echo times a given frame
  actually exercises, is exactly what the unseeded draw randomizes run to
  run, occasionally landing on a combination where the coarse `nbins=10`
  histogram fit (already observed, in this same session's test output, to
  produce `b_weights` row sums as low as 0.217 against a "want close to
  1.0" target -- see `operators_b0.py`'s own ill-conditioning warning) the
  shared and per-frame fits diverge past the `1e-5`/`1e-4` tolerance. Not
  reproducible on demand (no seed to fix and rerun against), but this
  session's 1-in-7 observed rate is high enough to be a real, recurring CI
  annoyance, not a theoretical concern -- and unlike a "real" flake (an
  infra/timing issue), the fix is trivial and permanent: seed `omega`'s
  construction the same way every other random tensor in this file already
  is (e.g. thread a `seed` through a local `torch.Generator`, matching
  `_complex_randn`'s own pattern) at all four sites (`:175`, `:202`,
  `:251`, `:292`).
  Resolved 2026-10-09 (backlog sweep): re-checked against the current tree; already fixed (or covered by tests) by earlier work.
- [x] **230. `preprocessing/smaps.py`'s `load_smaps()` `zero_pad_z`
  parameter has zero test coverage.** [measured] Commit `ffcb97a` gave
  `load_smaps()` a real, behavior-changing `zero_pad_z` parameter (see
  item 205's partial resolution above), but `grep -n zero_pad_z
  tests/test_preprocessing_load_smaps.py` finds nothing, and no other test
  file exercises `load_smaps(..., zero_pad_z=True)`. Distinct from (and
  narrower than) item 210, which only covers `process_smaps`'s own
  `zero_pad_z` parameter -- `load_smaps`'s parameter didn't exist yet when
  item 210 was written. Fix: add a test mirroring
  `tests/test_preprocessing_grid_resize.py`'s real-5.4mm-config test, but
  through `load_smaps()` itself, to lock in commit `ffcb97a`'s fix and
  catch a future regression of the `run_b0map()` silent-fallback bug item
  205 originally found.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **256. `recon/utils.py`'s `tsnr_report` builds a separate object mask
  for each input, so its numbers aren't comparable across runs.**
  [measured 2026-09-28, `20260924ball`, against `0bba28c`] Each file gets
  `object_mask(img, thresh_frac)`, which thresholds at a fraction of *that
  file's* own maximum. The three RSS runs of one static phantom got masks
  of 5603, 4725 and 13100 voxels. The no-fat-sat run's larger mask came
  from its higher signal (item 255), not a bigger object. The reported
  median tSNRs (37, 56, 172) were therefore taken over different voxel
  sets. On one common mask the three runs read 31, 55 and 177, and in
  general the median over a mask that changes size is biased toward
  whatever voxels it gains or loses. Fix: build one mask for all inputs
  in `tsnr_report` (e.g. the intersection of each file's own mask, or an
  optional caller-supplied mask), and print its size once. **Fixed
  2026-09-29:** `tsnr_report` takes an optional `mask`, else uses the
  intersection of every input's own `object_mask` (how the
  20260924ball analysis built its common mask, at 0.1 of max rather than
  the default 0.2), prints its size once, and raises on inputs
  of different grids; `test_tsnr_report_uses_one_mask_for_all_inputs`.

## Conciseness & performance

- [x] **57.** Resolved, with a correction to this item's own attribution
  along the way. Both suggested wins landed: (b) `span_has_pinned` now
  does a single `bisect.bisect_left` lookup against a `pinned` array
  sorted once outside the hot loop, instead of building/iterating a fresh
  `any(...)` generator on every call. (a) The orientation test itself is
  vectorized -- but profiling first (`cProfile` on
  `_compute_one_frame_schedule` for the real worst frame, params.py
  defaults) showed **`_count_crossings` was not the dominant caller this
  item's own text named** -- it's called only ~26 times per frame
  (negligible). The actual source of the 289k-call figure is
  `_euclidean_uncross_refine`'s Stage-2 crossing-*detection* loop (a
  separate `for i: for j: if _segments_cross(...): break` scan that reran
  on every one of up to 40 passes) -- confirmed by re-profiling after
  vectorizing only `_count_crossings`, which left the scalar `ccw` call
  count essentially unchanged (133,400 -> still triggered by the
  detection loop). Fix: factored the vectorized all-pairs orientation
  test into a shared `_crossing_matrix(pts)` helper, used by both
  `_count_crossings` (`np.count_nonzero`) and a new
  `_find_first_crossing(pts)` (`np.argmax` on the flattened boolean
  matrix returns the same first-(i,j)-in-row-major-order result the
  scalar early-break scan found) -- the latter now replaces the Stage-2
  detection loop directly. `_segments_cross`/scalar `ccw` are unchanged
  and still used by `tests/test_mask2epi.py` as an independent oracle
  (kept, not deleted). Verified both vectorized functions equivalent to
  the original scalar loop on 5000+ random trials (small-integer grids
  with shared endpoints/collinear points, plus continuous coordinates up
  to m=80) before touching production code. All 37
  `tests/test_mask2epi.py` cases pass, and a full `main.py --ge` build
  reproduces the exact recorded PNS/acoustics baseline (79.8/78.1/77.4/
  0.0% peak PNS, 0.1484/0.1484/0.2556/0.0000 acoustics) -- the schedule
  computation is unchanged in output, only faster. Measured on the real
  worst frame (frame 10, default params): single-frame cost 0.474s ->
  0.332s (-30%); full 30-frame `_compute_schedules` (parallel, 4 workers):
  0.976s -> 0.565s (-42%) -- both real before/after timings on this
  environment's current hardware, not the item's original (now stale)
  "~18s/7.6s" figures, which predate several other optimizations already
  landed by earlier passes.
- [x] **58.** Resolved, via a smaller change than "merge into one
  function": factored the duplicated `schedules[frame, :, :,
  0/1].ravel()` indexing out into a shared `_iy_iz(schedules, frame)`
  helper both `_build_omegas` and `_build_echo_times` now call, rather
  than fully merging the two into a single function. Kept the two public
  functions and their independent call sites/tests unchanged (both are
  separately unit-tested with different fixtures, and the call site
  writes `omegas`/`echo_times` as two separate HDF5 datasets) -- the
  actual duplication this item flagged (the index computation, not the
  scatter-target dtype/shape) is now single-sourced, which is what makes
  the two grids structurally unable to drift apart. Verified against the
  real `preprocessing` extras venv (`uv sync --extra test --extra
  preprocessing`): both `test_build_omegas_marks_scheduled_locations` and
  `test_build_echo_times_places_values_at_scheduled_locations` pass.
- [x] **59.** Resolved by `30f7873`: `rampsampepi2cart` now allocates `dc`
  with `dtype=np.result_type(dco, dce)` instead of hardcoded `complex`
  (complex128).
- [x] **60.** Resolved by `30f7873`: `EPIcal.py`'s shot loop is now
  `range(-params.Ndummyshots, params.Nshots)` with `is_dummy = shot < 0`,
  0-based like the rest of the repo. Confirmed `shot` is used for nothing
  else in the loop body before making the change.
- [x] **71.** Resolved by item 43's fix in `30f7873`: `trap4ge.flat_area`
  is now always kept correct, so this is no longer a live prerequisite
  gating a future item-17 `crt` revert -- it's simply fixed.
- [x] **72(a).** Resolved by `30f7873`: `sequences/deGRE.py` now reads
  `pe2_steps[iZ - 1]`, dropping the dead `max(0, ...)`.
- [x] **73.** Resolved: deleted the `pcount` parameter from both
  `patches2img` and `patchSVST` (confirmed no caller -- production or
  test -- ever passed one; `patches2img` now always allocates its own
  count buffer, same as the old default-`None` path). Chose deletion over
  threading a persistent buffer through `run_recon`, since nothing
  measured the allocation as a real cost (PyTorch's caching allocator
  already makes it near-free) -- unlike item 89's `poweriter`, where the
  duplication was a second *implementation*, not just an unused
  parameter.
- [x] **89.** Fully resolved (the `estimate_spectral_norm`/`poweriter`
  half was already fixed by `30f7873`, item 76). `GatheredSenseB0` now
  `class GatheredSenseB0(GatheredSense)`, delegating to
  `GatheredSense._apply`/`_apply_adjoint` (via `super()._apply(x *
  self.c_phasors[il])` / `super()._apply_adjoint(y * b_il)`) for the
  per-segment FFT/gather and scatter/IFFT/coil-combine, instead of a
  second copy of that code with `c_phasors[il]`/`b_by_echo` inserted --
  `__init__` also delegates (`super().__init__(smaps, samp)`) rather than
  duplicating the `idx`/`N`/`Nc`/`dims`/`LinearMap.__init__` setup. Also
  moved the function-body `import warnings` to module level (item 89's
  minor note). Verified with the real `torch`/`mirtorch` extras (`uv sync
  --extra test --extra recon`): all 32 `tests/test_recon_*.py` cases pass,
  including `test_build_encoding_operator_b0_matches_manual_per_frame_
  construction` (the exact check that the delegated math matches the
  original inline math) and `test_adjoint_is_self_consistent`.
- [x] **90.** Resolved: `build_encoding_operator_b0` now takes
  `echo_times_yz` at its native `(Ny,Nz,Nt)` shape and looks up each
  sampled location via `echo_times_flat[idx % (Ny*Nz), it]` (torch's
  C-order flatten of the `(Nx,Ny,Nz)` mask means `idx % (Ny*Nz)` is
  exactly the `(Ny,Nz)` index, since echo time is constant across `ix`) --
  no more `.expand(Nx,-1,-1,-1).contiguous()` materialization. Both call
  sites (`reconstruct.py`, `run_b0_recon.py`) now share one
  `_load_echo_times(fn_ksp, device)` helper (added next to `_load_omega`,
  same duplication class as item 74) instead of duplicating the load+
  broadcast. Verified the indexing identity numerically (`idx %
  (Ny*Nz)`-based lookup vs. the old dense-broadcast-then-index result,
  exact match on synthetic data) and updated
  `tests/test_recon_operators_b0.py`'s fixture/assertions to match the
  new signature. Later confirmed with the real `torch`/`mirtorch` extras
  (`uv sync --extra test --extra recon`, installed successfully in this
  environment after all): `test_build_encoding_operator_b0_matches_
  manual_per_frame_construction` passes, along with all 32
  `tests/test_recon_*.py` cases.
- [x] **91.** Resolved (the Python half -- `preprocessing/julia/b0map.jl`'s
  Julia copy is a separate language, not mergeable): `gre_diagnostics.py`
  now does `from preprocessing.run_rss import _ift3` instead of keeping a
  verbatim copy, so item 64's docstring fix (already applied to
  `run_rss.py`) now covers this consumer too automatically. Verified no
  circular import (`run_rss.py` doesn't import `gre_diagnostics`) and no
  new lint/test regressions.

  **Regressed 2026-09-22, found while re-verifying item 199**: `recon/run_rss.py`
  -- the shared import target this fix relied on -- was deleted outright
  in the `recon/` 25-modules-to-7 consolidation. `gre_diagnostics.py` now
  defines its own local `_ift3` copy again (still inert -- magnitude-only
  usage, so no live bug), but the "imports a shared function" fix this
  item describes no longer holds. Kept `[x]` (the fix was real and correct
  at the time) rather than reopened, per this file's "closed items stay
  marked, don't delete" convention -- see item 199 for the live tracking
  of this regression and its fix direction (import from
  `preprocessing/gre_diagnostics.py` itself now, in-package).
- [x] **94.** Resolved: added `recon/reconstruct.py`'s
  `_load_normalized_smaps(fn_smaps, device) -> (smaps, smaps_chw)` helper
  (next to `_load_omega`/`_load_echo_times`), called by both `run_recon`
  (here) and `run_b0_recon.py` instead of each duplicating the load +
  RSS-normalize + permute. Removed `run_recon`'s now-redundant second
  `smaps_chw = smaps.permute(...)` computation further down (it was
  computed twice in the same function even before this fix). Also fixed
  an E501 regression from item 90's rename (`echo_times_s` ->
  `echo_times_yz` pushed one line over 100 chars in
  `run_b0_recon.py`) noticed while re-running ruff here. Verified: `uv
  run ruff check .` back to 29 errors, `uv run pytest` unchanged at
  126/15.
- [x] **102.** Resolved: deleted `reconecho()` from
  `preprocessing/epi_gridding.py` (confirmed zero callers anywhere in the
  repo or its tests before removing). `_density_compensation` and
  `rampsamp2cart`/`rampsampepi2cart` -- the functions actually used --
  are untouched; the module docstring's "ports ... reconecho.m" and
  `_density_compensation`'s own "ports reconecho.m" both still refer to
  the *original MATLAB* file this port's DCF logic came from, not the
  deleted Python function, so left as-is.
- [x] **105.** Resolved: `preprocessing/recon_frames.py`'s `use_parfor=True`
  path now passes `recon_fn`/`smaps` via
  `ProcessPoolExecutor(initializer=_init_worker, initargs=(recon_fn,
  smaps))` -- set once per worker process at pool startup, stored in a
  module-level `_worker_state` dict, read back by
  `_recon_one_frame_worker` -- instead of binding them into the per-task
  callable via `functools.partial` (which `executor.map` re-pickled once
  per dispatched frame). The unused `functools` import was removed.
  Verified functionally with a standalone `ProcessPoolExecutor` +
  `_init_worker`/`_recon_one_frame_worker` reproduction (real
  multiprocessing, not just imports): results match a plain serial
  computation exactly across 5 dispatched frames. Serial
  (`use_parfor=False`) path unchanged.
- [x] **117. `preprocessing/preprocess.py`'s STEP 3 duplicates
  `smaps.py`'s `load_smaps()` caching logic instead of calling it, and the
  duplicate is already narrower and drifting.** [verify; citation updated
  2026-09-22 against `9eaee07` -- `smooth_sigma_mm` threading citation
  drifted `:341`->`:375`; `recon_frames.py:76` (the "used by" citation
  below) is stale -- that file was deleted outright in the `recon/`
  25-modules-to-7 consolidation, and `load_smaps()` today has exactly one
  real caller, `preprocessing/run_b0map.py:102`; `preprocess.py:355`'s own
  comment ("backfilled lazily by smaps.py's load_smaps() the first time
  something (recon_frames.py, run_b0map.py) actually needs them") likewise
  still cites the now-deleted `recon_frames.py` -- same class of drift,
  fix together; substance of the core duplication finding fully unchanged]
  [verify; citation updated
  2026-09-17 against `e5f58a2` -- STEP 3 shifted from `:323-353` to
  `:352-388` and its `Nvcoils` check from `:330` to `:364` after the
  `dd77792` smaps.py rewrite (single-calibration projection design);
  substance unchanged, sharpened further by item 206 (Correctness section
  above), found the same
  pass] [verify; citation updated
  2026-09-15 against `255bdf8` -- item 41's `Nvcoils` check moved to
  `smaps.py:386-392` (was `:244-250`) after the crop/mask/GPU/smoothing
  redesign; substance unchanged] `preprocess()`'s
  STEP 3 (`preprocess.py:352-388`) hand-rolls the same "check cached
  `Nvcoils` attr, load-or-estimate-and-cache" pattern
  `smaps.load_smaps()` (used by `run_b0map.py:102`, its only remaining
  caller now that `recon_frames.py` is gone) already implements
  -- but narrower: it never computes/writes `smaps_degre`/`emap_degre`
  (the deGRE-grid maps `run_b0map.py` needs), leaving that to
  `load_smaps()`'s documented backfill path the first time
  `run_b0map.py` runs later. Not a correctness bug
  today (the backfill path is real and tested), but it's duplicated
  cache-validity logic in two places that can already drift: item 41's
  fix made `smaps.py:386-392` compare `int(f.attrs['Nvcoils'])`
  against a freshly-read `ksp_gre.shape[-1]`, while `preprocess.py:364`
  still compares `f.attrs.get('Nvcoils') == Nvcoils` -- similar but not the
  same check, with no test pinning them to identical behavior. Since
  `paths.recon`'s GRE cache (read by `load_smaps`) is the very file STEP 2
  just wrote moments earlier, `preprocess.py` could call `load_smaps(cfg,
  paths, seq_params)` directly instead -- which would also produce a
  complete cache (with `smaps_degre`/`emap_degre`) on the very first run
  rather than deferring that to a later backfill.

  **Sharpened 2026-09-12** (`0510ce8`): `smaps.py`'s new
  edge-smoothing feature (`process_smaps`'s `smooth_sigma_mm` parameter,
  added by `48a562e`) makes this duplication concretely worse, not just
  theoretically riskier. `preprocess.py`'s STEP 3 is now a **fourth**
  call site (on top of `load_smaps`'s three) that has to be kept in sync
  with `process_smaps`'s growing signature by hand -- `preprocess.py:341`
  does correctly thread `smooth_sigma_mm=cfg.smaps_smooth_sigma_mm`
  through today (verified: all 4 production `process_smaps(` call sites
  repo-wide pass it consistently, so a fresh STEP 3 estimate's
  smoothing/masking behavior is currently functionally identical to one
  produced via `load_smaps`), but this is a demonstrated instance of
  exactly the drift risk this item already warns about -- the
  `Nvcoils`-check divergence noted above has already persisted through
  this change unnoticed, and a future `process_smaps` parameter could
  just as easily be missed in one of the 4 sites next time. `preprocess.py`'s
  STEP 3 smaps branch itself also has no dedicated test
  (`tests/test_preprocessing_preprocess.py` has zero references to
  `smaps`/`process_smaps`/`estimate_smaps`), so nothing would catch such a
  miss either -- see item 174.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **118. `sample/pd_sample.py`'s `dtype` parameter
  (`'logical'`/`'double'`/`'complex'`) is dead in production and
  untested.** [measured; citation updated 2026-09-21 against `b89cc43` --
  shifted from `:389-394` to `:390-395`, substance unchanged; citation
  updated 2026-09-17 against `e5f58a2` -- shifted from `:295-300` to
  `:389-394`, substance unchanged] `pd_sample`'s `dtype` branch (`:390-395`) is only
  ever called with the default `'logical'` throughout the codebase
  (`gen_sampling_masks.py` never passes `dtype=`), and
  `tests/test_pd_sample.py` never exercises the `'double'`/`'complex'`
  paths either. Low severity -- this is MATLAB-parity surface carried over
  from the port, not a wrong result -- flagged only because it's untested
  code that could silently break without anyone noticing were it ever
  used. Either add a couple of parametrized `dtype=` cases to
  `test_pd_sample.py`, or drop the untested branches if nothing is
  expected to ever pass a non-default `dtype`.
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **130. The Stage-2 batch-driver "outer" skeleton is duplicated
  across the remaining batch drivers; the "inner" per-recon duplication it
  used to also describe no longer has a home, but a smaller-scoped version
  of the same duplication class re-emerged inside `recon/run_recon.py`
  itself.** [measured; substantially narrowed 2026-09-22 against `9eaee07`
  -- `run_rss.py`, `run_cg_sense.py`, and `run_recon_sigpy.py` (the three
  files carrying this item's "inner" duplication: shared `set_seq_paths`/
  `load_seq_params`/`recon_frames`/`save_recon_nifti` pattern) were deleted
  outright, not merged, in the `recon/` 25-modules-to-7 consolidation (the
  sigpy-only RSS/CG-SENSE/plain-L1-wavelet+TV drivers were dropped
  entirely, and `recon_frames()` itself no longer exists), so that half of
  this finding is moot. The "outer" `Batch: N sequence(s)...`/per-sequence
  try-except/`Batch complete.` skeleton survives in exactly 3 files:
  `preprocessing/run_preprocessing.py:11-19` (unchanged),
  `preprocessing/run_b0map.py:75,77,172` (line drift only), and a new
  fourth-generation instance, `recon/lowres_calib.py:468-475`'s `calib`
  subcommand (confirmed via grep -- carries the identical `# noqa: BLE001`
  comment, explicitly says "mirrors run_preprocessing.py's"). Separately,
  a smaller-scoped version of the *inner* duplication class re-emerged
  within `recon/run_recon.py` itself: `main_mslr_ref` (`:231-321`),
  `main_mslr_local` (`:344-432`), and `run_cgsense_b0`/`main_cg`
  (`:497-600`) each independently repeat `cfg = load_config(...)`, `paths
  = set_seq_paths(cfg, ...)`, `sp = load_seq_params(paths)`, spectral-norm
  power-iteration setup, `os.makedirs(out_dir, exist_ok=True)`, and a
  `save_result`/`save_recon_nifti` call -- three near-duplicate ~40-90
  line function bodies in one file (see also item 211, which tracks a
  related but narrower duplication within this same trio).] Fix
  direction: a
  shared helper (e.g. a `_run_batch(cfg, ...)` in a small shared module,
  or a decorator/context-manager wrapping the per-sequence try/except+prints)
  could factor out the 3-file outer skeleton, and a separate shared
  setup/output helper could factor out `run_recon.py`'s own three-subcommand
  inner duplication.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **145. `recon/`'s `_complex_randn` test helper is still duplicated
  verbatim in two test files, despite the `recon/`-side copies
  deduplicating naturally as a side effect of the module consolidation.**
  [measured, low severity; citation updated 2026-09-22 against `9eaee07`
  -- the `recon/`-side half of this finding is **resolved**: the two
  script copies (`sweep_time_segments.py`, `benchmark_b0_cost.py`) merged
  into `recon/analysis.py`, and the merge naturally deduplicated into a
  single `_complex_randn` definition at `recon/analysis.py:142`, shared by
  both the `sweep` and `benchmark` subcommands -- a good outcome of the
  merge, nothing to fix there any more. The `tests/`-side half is
  unchanged and still open: `tests/test_recon_operators.py:15-19` and
  `tests/test_recon_b0_correction.py:32` (not `:30-34`) still each define
  an independent copy]
  `tests/test_recon_operators.py:15-19`,
  `tests/test_recon_b0_correction.py:30-34` each independently define the
  identical 4-line function:
  ```python
  def _complex_randn(*shape, seed):
      g = torch.Generator(device=DEVICE).manual_seed(seed)
      real = torch.randn(*shape, generator=g, device=DEVICE)
      imag = torch.randn(*shape, generator=g, device=DEVICE)
      return (real + 1j * imag).to(torch.complex64)
  ```
  Meanwhile `tests/test_recon_operators_b0.py:19` already does
  `from tests.test_recon_b0_correction import DEVICE, _complex_randn,
  _setup` -- i.e. this file set has already established cross-file
  import (not redefinition) as its own convention for this exact helper,
  making the other three copies an inconsistency with that established
  pattern, not merely incidental similarity. The two `recon/` script
  copies (`sweep_time_segments.py`, `benchmark_b0_cost.py`) each carry an
  explicit, defensible comment for why they don't import from `tests/`
  (staying a standalone analysis script with no test-suite dependency) --
  those two are fine as-is and shouldn't change. The two `tests/`-side
  copies have no such stated reason. Verified all four bodies are
  byte-identical (no behavioral risk either way) and that the full
  `tests/test_recon_*.py` suite (34 cases) passes with the real
  `torch`/`mirtorch` extras installed. Fix: have
  `tests/test_recon_operators.py` import `_complex_randn`/`DEVICE` from
  `tests/test_recon_b0_correction.py`, the same way
  `test_recon_operators_b0.py` already does, eliminating the one
  unjustified duplicate.
  Resolved 2026-10-09 (backlog sweep): fixed; `DEVICE` and `complex_randn` live in `tests/_helpers.py` (three copies, not two, were found).
- [x] **154.** Resolved: dropped `ScannerSpec.psd_rf_wait`/`psd_grd_wait`
  and their per-scanner values/comments (zero readers anywhere in the
  repo, no near-term consumer found in `scanners.py`'s own comments).
- [x] **155.** Resolved: dropped `N`/`N_degre`/`res_degre`/`T1`/`duration`
  from the `Params` dataclass (and the matching `Params(...)` constructor
  kwargs) -- `load_params()` still computes them as plain local variables
  to derive `fov`/`Nx`/`Ny`/`Nz`, `fov_degre`/`Nx_degre`/etc., `fa`/
  `alpha_degre`, and `Nframes`. Verified `load_params()` still runs and
  the full test suite still passes.
- [x] **158.** Resolved: `ge/seq2ceq.py`'s pass-1 loop now uses
  `get_block_type(b).has_trid` for the TRID-presence check instead of a
  duplicated `if b.label is not None:` scan (the value-extraction loop
  itself is unchanged).
- [x] **165. `recon/run_recon.py`'s (formerly `run_b0_recon.py`'s)
  `ArbEPI_epi_zf.h5`/
  `smaps_ArbEPI_sigpy.h5` cache-path construction is duplicated in three
  places within the merged file, plus a fourth, independent inline read.**
  [measured, low severity;
  citation updated 2026-09-22 against `9eaee07` -- `run_b0_recon.py`,
  `validate_against_mslr.py` (now `recon/analysis.py`'s `validate`), and
  `cg_sense_b0.py` all merged into `recon/run_recon.py`/`recon/analysis.py`
  in the `recon/` 25-modules-to-7 consolidation, but none of the three
  call sites were switched to read `paths.recon` despite `set_seq_paths`
  already being called immediately after in every case:
  `recon/run_recon.py:237` (`main_mslr_ref`, formerly `run_b0_recon.py`),
  `recon/run_recon.py:517` (`run_cgsense_b0`/`main_cg`, formerly
  `cg_sense_b0.py`), and `recon/analysis.py:431` (`validate`, formerly
  `validate_against_mslr.py`). A **fourth, newly-found** site:
  `main_mslr_local` (`recon/run_recon.py:355-356`, formerly the untracked
  `run_mslr_local.py`, now committed) independently re-derives the same
  pattern too, using a bare `h5py.File(fn_ksp,'r')` inline read with no
  fallback -- a third distinct omega/path-loading implementation now
  coexists alongside the shared `_load_omega` helper (see item 186); citation
  updated 2026-09-21 against `b89cc43` -- the `run_b0_recon.py`
  citation below (still quoted as `:72-73`) had already drifted to `:101-102`
  by the time of the very next paragraph's own `:101` reference, apparently
  missed by every "citation updated" pass since; corrected here, substance
  unchanged; citation updated 2026-09-17 against `e5f58a2` -- the brand-new
  `recon/cg_sense_b0.py:129` (`fn_ksp = os.path.join(recon_dir,
  f'{seqname}_epi_zf.h5')`) re-derives this exact path pattern too, despite
  it already being centralized as `SeqPaths.recon`
  (`preprocessing/config.py:149`) and despite `cg_sense_b0.py` itself
  calling `set_seq_paths(cfg, seqname)` two lines later without using
  `paths.recon` -- the same unnecessary redundancy `run_b0_recon.py:101`
  already carries against the same existing field, per item 133's own
  "new sites" update above]
  `run_b0_recon.py:101-102` and `validate_against_mslr.py:132-133` each
  independently build `os.path.join(recon_dir, "ArbEPI_epi_zf.h5")` /
  `os.path.join(recon_dir, "smaps_ArbEPI_sigpy.h5")` from a
  locally-derived `recon_dir`, instead of sharing a helper or reading from
  `preprocessing/config.py`'s `SeqPaths`. Same flavor as item 133
  (preprocessing-side cache-path duplication across `preprocess.py`/
  `smaps.py`/`run_b0map.py`/`gre_diagnostics.py`), just on `recon/`'s own
  one-off driver scripts, not previously flagged there. Severity is low:
  both are standalone, uncommitted-real-data-dependent scripts (not part
  of any automated pipeline), and the two copies are currently
  byte-for-byte consistent -- but a future rename of either cache file's
  naming convention (the same risk item 133 already documents for its own
  call sites) would need remembering to update this trio too. Unlike items
  133/188 (which need a *new* `SeqPaths` field added first), this one is
  the simpler case: `SeqPaths.recon` already holds exactly this path --
  `run_b0_recon.py`/`cg_sense_b0.py` just aren't reading it. Fix:
  have all three call sites read `paths.recon` (already computed by
  `set_seq_paths`, which both already call) instead of re-deriving the
  filename, and separately fold the `ArbEPI_epi_zf.h5` case into item
  133's fix if `SeqPaths` grows `gre_cache`/`smaps_cache` fields for the
  other two patterns.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **186. `recon/run_recon.py`'s `main_mslr_ref` (formerly
  `run_b0_recon.py`) still carries its own independent omega-loading copy
  instead of importing `recon/mslr.py`'s `_load_omega` -- and a *third*,
  independent, no-fallback implementation has now joined the pair.**
  [measured, low severity -- not a live bug, item 74 already fixed the
  correctness issue in every copy; citation updated 2026-09-22 against
  `9eaee07` -- `run_b0_recon.py` and `cg_sense_b0.py` both merged into
  `recon/run_recon.py` in the `recon/` 25-modules-to-7 consolidation.
  `main_mslr_ref`'s local `_load_omega_broadcast`
  (`recon/run_recon.py:192-215`) is now explicitly justified in its own
  docstring as deliberate (avoiding a second full ~11GB/~23s
  `ksp_epi_zf` read before `run_recon()` itself loads it), which the
  pre-merge version didn't state as clearly -- a real improvement, though
  the duplication itself is unchanged. `main_cg`/`run_cgsense_b0`
  (formerly `cg_sense_b0.py`) does import and use the shared `_load_omega`
  directly (`recon/run_recon.py:180,536`), confirming the "already does it
  right" observation from a prior pass. **New this pass**: `main_mslr_local`
  (formerly the untracked `run_mslr_local.py`, now committed,
  `recon/run_recon.py:372-377`) uses a *third*, independent, no-fallback
  inline read (`with h5py.File(fn_ksp,'r') as f: omegas_yzt =
  f['omegas'][()]`) -- three different omega-loading implementations now
  coexist in the same file]
  `recon/run_recon.py:180` already imports
  `_load_array, _load_echo_times, _load_normalized_smaps, run_recon` from
  `recon.reconstruct` -- three helpers items 90 and 94 each added "next to
  `_load_omega`" specifically so both driver scripts would share one
  implementation. But `_load_omega` itself is not among the imports;
  `run_b0_recon.py:56-80` instead defines its own separate function whose
  own docstring says "Mirrors `recon/reconstruct.py`'s own `_load_omega`" --
  one returns a `torch.Tensor` already on-device (`reconstruct.py:69-103`),
  the other a `numpy.ndarray` (`run_b0_recon.py`, converted to a tensor by
  its caller at `:93`). Item 74's own resolution text (still describing this
  as fixed) explicitly frames the change as making `run_b0_recon.py`'s copy
  "mirror `reconstruct._load_omega`'s non-fallback path" -- i.e. it kept two
  parallel implementations in sync by hand, even as items 90/94 eliminated
  the equivalent duplication for the two functions sitting right next to it
  in the same file. Same duplication class item 74 itself named for this
  exact function, just never finished. Fix: have `run_b0_recon.py` import
  `_load_omega` from `recon.reconstruct` (converting to numpy at the call
  site if needed) the same way it already imports the other three helpers,
  removing its own copy -- or, if the torch/numpy return-type difference is
  deliberate, factor out one shared core (read `omegas` + fallback) with a
  thin per-caller wrapper.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **193.** Resolved: `sample/pd_sample.py`'s `_poisson_disc_core_jit`
  drew its single initial active point uniformly over the *whole* grid,
  including the pre-filled calibration region -- a seed landing inside it
  collides on every one of its `max_attempts` tries (everything nearby is
  already "occupied"), the active list drops to zero on the first outer
  iteration, and the function returns `calib_mask` completely unchanged.
  Because `pd_sample` reuses the *same* fixed seed across every
  binary-search iteration (by design, see the module docstring's point 1),
  this silently killed genuine Poisson-disc placement for the entire call,
  not just one unlucky iteration -- `pd_sample`'s exact-count step then
  filled the whole non-calibration budget via uniform-random selection
  instead of density-tapered placement, with no error or warning. [measured,
  medium severity] Confirmed by direct reproduction: a seed landing inside a
  ~13%-area calibration region returned zero grown points every time.
  Probability of triggering scales with the calibration region's area
  fraction, which was about to grow under the same change that surfaced
  this (see `sample/pd_sample.py`'s `calib_frac` redefinition from an
  area-matched ellipse to a per-axis fraction-of-kmax rectangle). Fixed by
  rejection-sampling the initial seed against `calib_mask` (module
  docstring point 4); verified the fix eliminates the failure across 2000
  seeds at a deliberately large (~18%) calibration-region fraction where
  the old code failed on the very first seed tried.
- [x] **194.** Resolved 2026-09-15: `lib/readout_from_params.py`'s
  `find_min_feasible_dwell` (item 146/193) only checked the "triangular
  lobe" geometric feasibility of a candidate dwell, not whether the
  resulting echo spacing lands in the scanner coil's forbidden
  acoustic-resonance band (`ge/acoustics.py`'s `_ESP_BANDS_US`, e.g.
  `xrm`'s x/y band 410-510us, z band 360-440us) -- `ge/check.py`'s real
  FFT-based acoustics check only *warns* on this (matching MATLAB's own
  non-blocking `check_grad_acoustics.m` behavior, see the GE export
  section above), but exceeding it is a genuine hardware-damage risk on
  real scanner gradient coils, not just a modeling nicety, per explicit
  user information. [measured, real risk] Reproduced building a
  fully-sampled (R=1) 5.4mm-isotropic ArbEPI variant
  (`Nx=Ny=40,Nz=27,ETL=60,Nshots=18`): the auto-selected minimal-feasible
  dwell (6us) gave a 484us echo spacing, landing squarely inside `xrm`'s
  410-510us forbidden band -- measured acoustics 0.6203, over twice the
  0.3 threshold (vs. 0.023-0.066 for every other sequence generated this
  session). Fixed by extending `find_min_feasible_dwell` to also reject
  any dwell whose `pp.calc_duration(rg.gro)` echo spacing falls within
  `ACOUSTIC_MARGIN_US` (20us) of any of `params.spec.ge_coil`'s forbidden
  bands (checked against the union of all three axes' band lists, matching
  `check_grad_acoustics.m`'s own cross-product check rather than just the
  x-axis list) -- landed on dwell=8us (echo spacing 544us, clear of the
  band with margin) for the reproducing config, dropping acoustics to
  0.0666 with PNS essentially unchanged (69.0%/63.2%, both still well
  under the 80% normal-mode line). Verified the default R=6/2.4mm config's
  own dwell selection (4us, echo spacing 680us, already clear of the band)
  is unaffected. Full test suite still passes (146 passed, 15 skipped).
  Not addressed: `ACOUSTIC_MARGIN_US` is a single flat margin applied
  uniformly, not derived from any measured sensitivity to how close is
  "close enough" -- tighten or loosen it if a future measured acoustics
  number sits uncomfortably close to 0.3 despite clearing the band by more
  than the margin, or vice versa.
- [x] **195.** Resolved 2026-09-15: `sample/pd_sample.py`'s calibration
  region (`fa9078d`, "redefine calibration region as a per-axis
  kmax-fraction rectangle") sized `calib_mask` as a *fixed fraction of
  k-space* (`side_frac**2 * Ny*Nz` pixels), independent of `accel`/
  `target_samples` -- a deliberate change at the time, but a real
  regression at high acceleration: `target_samples` shrinks much faster
  than the grid does as R grows, so a fixed-k-space-fraction region can
  end up holding nearly the *entire* sample budget, leaving almost no
  samples for actual incoherent variable-density coverage outside it.
  [measured, real quality impact] Reported directly by the user after
  inspecting the generated 1.6mm/0.8mm sampling-mask plots for this
  session's `ball` protocol ("we pretty much only get a low-res calib
  region with a handful of samples outside"); confirmed numerically at
  the real 0.8mm/R~94 config (`Ny=270,Nz=180`, `pd_calib_frac=0.2`): the
  fixed-kmax-fraction region held 487 of 520 target samples (93.6%),
  leaving only 33 for the entire rest of k-space. This was the deeper
  cause of that config needing `pd_calib_frac` dropped to 0.1 as a
  workaround (see item 194's neighboring conversation) -- a workaround,
  not a fix, since it only shrank the problem rather than removing its
  R-dependence.

  Fixed by `_calib_side_frac(target_samples, nx, ny, calib_frac)`: derives
  the rectangle's per-axis side fraction from `calib_frac * target_samples
  / (nx*ny)` (restoring the *original* pre-`fa9078d` semantics --
  `calib_frac` = fraction of the R-dependent sample budget, not of
  k-space -- see `2a7ec06`, which `fa9078d` had superseded) instead of
  treating `calib_frac` itself as the rectangle's side fraction. Keeps
  `fa9078d`'s rectangle *shape* (and its real seed-rejection-sampling
  fix, item 193, which is independent of region shape) -- only how the
  rectangle's *size* is computed changes. Verified: at the same 0.8mm/R~94
  config, `pd_calib_frac=0.2` (the actual default, no override needed
  anymore) now gives a calibration region of 117 of 520 samples (22.5%,
  matching the requested fraction) instead of 487 (93.6%); regenerating
  that session's 0.8mm ArbEPI sequence with the fix and the default
  `pd_calib_frac=0.2` (no longer needing the 0.1 workaround) dropped peak
  PNS from 95.0% to 84.2% as a side effect (a denser non-calibration
  region gives `mask2epi_radial` shorter average consecutive-sample steps
  to work with). `tests/test_pd_sample.py`'s new
  `test_calib_side_frac_scales_with_sample_budget_not_grid` locks in the
  core invariant (side_frac, and hence realized calib pixel count, must
  shrink as accel grows at fixed `calib_frac`); full test suite (147
  passed) and this session's four resolution variants (5.4mm R=1,
  2.4mm R=6, 1.6mm R~14.5, 0.8mm R~93.5) all regenerated clean after the
  fix.
- [x] **200.** Resolved 2026-09-17 (superseding the analysis below, which
  independently reconfirmed the same fix direction from a concurrent
  session): `preprocessing/lowres_calib_recon.py`'s `_load_chunked`
  duplicated `recon/reconstruct.py`'s `_load_array` chunking algorithm.
  [measured, low severity; found 2026-09-16 against `4e23f9a`, commit
  `0a3679c`; citation updated 2026-09-17 against `e5f58a2` --
  `lowres_calib_recon.py` moved from `preprocessing/` to `recon/`, commit
  `75a6dd3`, mooting the original cross-package-coupling objection to
  fixing this, since both functions now live in the same `recon/`
  package] Both implemented identical "read chunk-by-chunk along the last
  axis when `d.chunks[-1] < d.shape[-1]`" logic to avoid the documented
  HDF5 chunk-cache pathology (`recon/reconstruct.py`'s own docstring
  describes measuring ~7 MB/s vs. ~500 MB/s for this exact fix). Item
  213's new shared `recon/hdf5_chunked_io.py` module (no torch/mirtorch
  import, so both `.venv-preprocessing`-only and `.venv-recon`-only
  consumers can import it) replaces both `_load_chunked` and
  `_load_array`'s own copies of the loop with one implementation.
- [x] **203.** Resolved 2026-09-16: `preprocessing/grid_resize.py`'s
  `resize_to_epi_grid` (used by both `smaps.py`'s `process_smaps` and
  `run_b0map.py`'s field-map resize) unconditionally raised whenever the
  *target* (EPI) z-FOV exceeded the *source* (deGRE) z-FOV, with no
  fallback -- correct in general (there's no real coil-sensitivity/field
  data to resize *from* for a z-extent deGRE never covered), but a real,
  already-acquired dataset this session hit exactly that case: deGRE's
  fixed 144mm z-FOV (72 partitions @ 2mm) vs. the 5.4mm-resolution EPI
  variant's own 145.8mm z-FOV (`Nz=27` from `round(144mm/5.4mm)`, which
  rounds *up* past the 144mm target -- flagged proactively before
  scanning ("is the deGRE FOV matching the EPI scan?"), then confirmed
  live once real data landed and `process_smaps` actually raised on it).
  Since both acquisitions are already on disk, neither retroactive fix
  (shrinking the EPI z-extent, or re-acquiring a taller deGRE) is
  possible -- the practical options were skip smaps/B0-correction for
  that one resolution entirely, or accept a zero (not fabricated) value
  at the ~0.9mm-per-side edge deGRE never measured. Explicit user
  decision: zero-pad it.

  Fixed by a new `zero_pad_z: bool` parameter on `resize_to_epi_grid`
  (default `False`, preserving the existing raise for every other
  caller): when set, resizes onto only the inner target-grid z-slices
  within the source's real coverage (computed conservatively -- ceil the
  inner start, floor the inner end, so a boundary slice straddling real/
  fake coverage is zeroed entirely rather than credited with partial real
  data) and zero-fills the rest, rather than raising. Zero, not edge-
  replication, is the correct fill: real coil sensitivity/field values
  vary fastest right at a slab's edge, the worst place to fake constancy.
  Threaded through as an opt-in parameter on `process_smaps` and
  `run_b0map` (not a new `PreprocessingConfig` field -- this is a
  per-dataset condition, not a general scan setting) so every other
  resolution's behavior is byte-identical to before. Verified on the real
  5.4mm case (`tests/test_preprocessing_grid_resize.py`'s
  `test_resize_to_epi_grid_zero_pad_z_matches_real_5p4mm_config`): exactly
  slices 0 and 26 of 27 zeroed, matching the actual cache files built for
  this dataset (`smaps_1_1x_5.4mm_sigpy.h5`, `1_1x_5.4mm_b0map.h5`) --
  both of which now exist and were consumed successfully by downstream
  RSS and B0-informed CG-SENSE reconstructions of real data, not just
  unit-tested in isolation. 2 new tests total; full suite (149 passed)
  unaffected.
- [x] **211. `recon/run_recon.py`'s `run_cgsense_b0` (formerly
  `cg_sense_b0.py`) duplicates several
  substantial chunks of `recon/mslr.py`'s
  `run_recon` and its own sibling `main_mslr_ref`, rather than reusing
  them -- a broader and more concrete instance of the pattern items
  130/165/133/188 already track piecemeal.** [measured; citation updated
  2026-09-22 against `9eaee07` -- `cg_sense_b0.py`, `reconstruct.py`, and
  `run_b0_recon.py` all merged into `recon/mslr.py`/`recon/run_recon.py`
  in the `recon/` 25-modules-to-7 consolidation. **Point 1
  (`_nominal_te_s`) is now RESOLVED**: it's a single shared function at
  `recon/run_recon.py:220`, called from both `main_mslr_ref` (`:264`) and
  `run_cgsense_b0`/`main_cg` (`:550`) -- a real improvement from the
  merge. **Points 2-4 are still duplicated**, just now within the same
  file: compare `run_cgsense_b0` (`recon/run_recon.py:536-552`) against
  `main_mslr_ref`'s near-identical block (`:258-268`) and
  `recon/mslr.py`'s `run_recon` (`:453-488`) -- three near-identical
  copies of the same ~15-line block now live across two files instead of
  three. The path-duplication note below (`fn_ksp` not reading
  `paths.recon`) still applies -- see item 165's own update, which found a
  fourth site too] Three separate near/exact-verbatim copies survive:
  1. **The r2star_map/t_ref_s wiring block** (`recon/run_recon.py:544-550`) is
     functionally identical to `main_mslr_ref`'s block (`:262-268`).
  2. **The B0-map-loading preamble** (`recon/run_recon.py:539-543`: the print,
     `_load_array(fn_b0map, 'b0map_hz')` call, `b0map_hz.shape ==
     (Nx,Ny,Nz)` assert, `_load_echo_times` call) is near-identical to
     `main_mslr_ref`'s equivalent block (`:258-261`) and `recon/mslr.py`'s
     `run_recon` (`:453-488`)'s own version.
  3. **`R = (Nx*Ny*Nz)/omega[:,:,:,0].sum().item()` plus its print**
     (`recon/run_recon.py:536-537`) is a near-verbatim copy of
     `main_mslr_ref`'s equivalent (`:256-257`).

  On top of this, `fn_ksp = os.path.join(recon_dir, f'{seqname}_epi_zf.h5')`
  (`recon/run_recon.py:518`) re-derives a path that's already centralized as
  `SeqPaths.recon` (`preprocessing/config.py:149`, the identical f-string)
  -- and `run_cgsense_b0` even calls `set_seq_paths(cfg, seqname)` two
  lines earlier without using `paths.recon` (`main_mslr_ref`
  has the identical unnecessary redundancy against the same already-
  existing field, and item 165 now tracks a fourth site,
  `main_mslr_local`). `fn_b0map`/`fn_smaps` construction also
  adds sites to items 188's and 133's already-tracked
  `<seqname>_b0map.h5`/`smaps_<seqname>_sigpy.h5` cache-path duplication.
  This is distinct from item 130 (the outer batch-driver
  skeleton) -- `run_cgsense_b0` is one subcommand of a single-dataset CLI
  script (`datdir, seqname` args, no per-sequence loop/try-except), not
  like the batch drivers item 130 describes --
  so it doesn't extend that item, it's a new duplication class of its own.
  Fix direction: factor a shared helper (or several smaller ones --
  path-construction via `SeqPaths`, the B0-map-loading preamble as its
  own function) that all three of `recon/mslr.py`'s `run_recon`,
  `main_mslr_ref`, and
  `run_cgsense_b0` call; this would resolve items 133/165/186/188's
  `recon/`-side instances in one pass, not just `run_cgsense_b0`'s new
  copies.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **213.** Resolved 2026-09-16: `recon/reconstruct.py`'s `_load_array`
  and `recon/lowres_calib_recon.py`'s `_load_chunked` (see item 200) both
  read the *entire* dense `[Nx, Ny, Nz, Nc, Nt]` zero-filled k-space array
  into memory before any cropping/gathering happened, regardless of how
  sparse the actually-needed region was -- chunk-by-chunk reads (the fix
  for a separate, earlier HDF5-chunk-cache-throughput bug, see item 200)
  only avoided a ~7 MB/s I/O pathology; they didn't reduce peak memory,
  since the chunk-by-chunk loop still accumulated every frame into one
  full-size output array. This matters most for the calibration-region-only
  consumers (`recon/lowres_calib_recon.py`/`recon/lowres_calib_recon_b0.py`),
  which only ever need a few hundred (ky, kz) samples out of the full
  volume: measured directly on this session's real 0.8mm/R~93.5 dataset
  (`ksp_epi_zf` shape `(270, 270, 180, 32, 60)` complex64), loading the
  full array costs ~201GB, while the calibration region reconstructs onto
  a native grid of just `(13, 13, 9)` voxels -- on a shared 8-user, 750GB
  lab server with its own documented history of other users' MATLAB/Julia
  processes spiking to 47-200GB+ RSS unpredictably, a single-process
  ~201GB allocation was judged too risky to run without checking free
  memory and asking first (this session held off running the 0.8mm
  B0-corrected calibration recon for exactly this reason, running only
  the 5.4mm/2.4mm/1.6mm variants).

  Root cause once traced: `ksp_epi_zf` is chunked one full frame
  (`(Nx, Ny, Nz, Nc, 1)`) per HDF5 chunk, so *reading* any calibration-
  region sample still requires decompressing that frame's entire chunk --
  chunk granularity can't be avoided -- but nothing required *keeping*
  every frame's full decompressed volume in memory *simultaneously*. Fix:
  new `recon/hdf5_chunked_io.py` (no torch/mirtorch import, so it's
  importable from both `.venv-preprocessing`-only
  `recon/lowres_calib_recon.py` and `.venv-recon`-only
  `recon/lowres_calib_recon_b0.py`/`recon/reconstruct.py` without either
  picking up the other's dependency -- see item 200) exposes
  `read_frames_cropped(fn, key, spatial_slices=None)`, which crops each
  frame down to `spatial_slices` immediately after decompressing it,
  before moving to the next frame, when a crop is given -- `_load_array`
  itself now delegates to it with `spatial_slices=None` (full array,
  unchanged behavior, since `run_recon` genuinely processes every frame).
  Both calibration-region consumers were reordered to compute
  `native_calib_grid`'s bounding box *before* reading k-space (from
  `omegas`/`echo_times`, already loaded first) so the crop can be passed
  into the read itself rather than applied after loading the full array;
  `lowres_calib_recon.py`'s `lowres_calib_recon()` function signature
  changed to accept the already-cropped k-space array and a precomputed
  `grid` dict instead of the full array (no external callers on `main`
  depend on the old signature -- the only other callers are in the
  unmerged, exploratory `worktree-lowres-calib-recon` branch, not kept in
  sync, same as `GatheredSenseB0`'s signature divergence documented
  elsewhere in this file).

  Verified end to end on the real 0.8mm/R~93.5 dataset this was measured
  against: `recon/lowres_calib_recon_b0.py` now runs to completion with a
  peak RSS of ~18.6GB (`ps` polling every 3s during the run, so a lower
  bound on the true peak, not a HWM read -- still, more than 10x under the
  previous ~201GB, and comfortably within this server's several-hundred-GB
  free headroom regardless of other users' activity), writing a correct
  `4_93.5x_0.8mm_recon_lowres_calib_b0.nii.gz` (native grid `(13, 13, 9)`,
  matching the 117/48600-sample calibration region printed at construction
  time). The residual gap between that measurement and the ~3.4GB
  theoretical minimum (one frame's decompressed chunk, `270*270*180*32*8`
  bytes) wasn't tracked down further -- likely gzip inflate buffers and/or
  allocator fragmentation from repeatedly allocating and freeing
  same-sized multi-GB buffers -- since the fix already resolves the
  practical problem (0.8mm is no longer a special, riskier case to launch
  on shared infrastructure). 5 new tests
  (`tests/test_recon_hdf5_chunked_io.py`, a location-encoding synthetic
  dataset in the same style as `scatter_frame`'s in
  `test_preprocessing_preprocess.py`, covering both the chunked/cropped
  and unchunked/full-array code paths) plus the existing `test_recon_
  reconstruct.py` suite (4 passed) and full suites in both venvs (154
  passed/16 skipped in the base env, 195 passed/7 skipped in `.venv-recon`
  excluding one pre-existing, unrelated sigpy-import collection error in
  `test_preprocessing_run_b0map.py`) all pass; ruff clean on every touched
  file.
- [x] **217. `recon/lowres_calib.py`'s B0/B0complex calibration-recon
  variants re-RSS-normalize smaps on load, which
  `preprocessing/smaps.py`'s `process_smaps` already guarantees -- almost
  certainly an inert no-op in practice, but an undocumented inconsistency
  with the plain calib-recon path, which loads smaps
  directly with no such step.** [measured, low severity; citation updated
  2026-09-22 against `9eaee07` -- `lowres_calib_recon.py`,
  `lowres_calib_recon_b0.py`, and `lowres_calib_recon_b0complex.py` all
  merged into `recon/lowres_calib.py` in the `recon/` 25-modules-to-7
  consolidation. The plain path (`_recon_one`, `:387`+) still loads smaps
  directly with no renormalization; the B0 path
  (`run_b0_corrected_calib_recon`) still re-derives
  `smaps_rss`/divides again, now at `:573-574`; the B0complex path
  (`run_b0complex_corrected_calib_recon`) does the same at `:813-814` --
  same inconsistency, same three functions, now in one file; found
  2026-09-18
  against `aefe126`] `process_smaps` (`preprocessing/smaps.py:347-352`)'s
  own step 4 already divides by the cross-coil RSS so `sum_c|s_c|^2 == 1`
  at every voxel inside its object mask (`== 1` exactly by construction,
  not just "`<= 1`" as `lowres_calib_recon.py`'s own module docstring
  describes it -- its docstring's "<=1" phrasing is technically true (1
  and 0 both satisfy `<=1`) but undersells that it's a hard RSS-normalize-
  then-binary-mask, not a softly-varying eigenvalue weighting) and exactly
  `0` outside it. `lowres_calib_recon.py` (`:159-160`) uses this loaded
  `smaps` array directly with no further normalization -- consistent with
  its own docstring's "is the correct linear estimate directly" claim.
  `lowres_calib_recon_b0.py` (`:195-197`) and `lowres_calib_recon_b0complex.py`
  (`:223-225`) instead both re-derive `smaps_rss = smaps_raw.abs().pow(2).sum(-1).sqrt()`
  and divide by it again, at the full EPI-grid resolution, *before*
  resizing to the native calibration grid -- byte-for-byte the same
  pattern `recon/reconstruct.py`'s pre-existing `_load_normalized_smaps`
  (`:106-121`) and `recon/benchmark_b0_cost.py`/`recon/sweep_time_segments.py`
  already use. Since `process_smaps`' own output is already unit-RSS
  inside the mask (and exactly zero outside, so dividing by `rss + eps`
  there stays `0`), this second normalization changes nothing at the
  pre-resize stage -- confirmed by reading `process_smaps` directly rather
  than assumed, since the alternative (an intermediate cache written by an
  older `process_smaps` without step 4, or values that drifted off exactly
  1.0 through the HDF5 round trip) would make it a real, silent
  discrepancy between `lowres_calib_recon.py` and its two B0-corrected
  siblings' otherwise-identical calibration-region reconstructions
  (directly compared against each other by `recon/lowres_temporal_stability.py`,
  which CLAUDE.md's own measured tSNR/fluctuation/drift comparisons in the
  "B0 off-resonance correction" section are built from). [verify] whether
  it's ever non-inert in practice (e.g. against a smaps cache written
  before `process_smaps` gained step 4); either way, the inconsistency
  between the three sibling scripts is real and undocumented -- worth
  either dropping the redundant re-normalization from the two B0 scripts
  to match `lowres_calib_recon.py`, or adding it to `lowres_calib_recon.py`
  too for defensive consistency with the rest of `recon/`'s established
  convention, with a one-line comment either way explaining the choice.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **218. `recon/lowres_calib.py`'s B0complex driver function
  duplicates essentially all of its B0 sibling
  driver, not just the operator-building helper its own docstring already
  discusses.** [measured; citation updated 2026-09-22 against `9eaee07` --
  both files merged into `recon/lowres_calib.py` in the `recon/`
  25-modules-to-7 consolidation. Re-diffed directly: `run_b0_corrected_calib_recon`
  (`:548-661`) and `run_b0complex_corrected_calib_recon` (`:781-944`) still
  share the smaps-load+RSS-normalize block, B0-map load+shape-assert,
  omegas/echo_times load, `native_calib_grid`/`voxel_mm`,
  `resize_to_epi_grid` calls, `idx_full` consistency loop, and
  `read_frames_cropped`+`gather_calib_ksp`+adjoint-recon block almost
  verbatim, with only R2*-specific logic genuinely new; `main_b0`
  (`:662`)/`main_b0complex` (`:945`) still share the same duplicated
  `out_dir`/`os.makedirs` pattern -- now more glaring since both live in
  the same 1000+-line file; found 2026-09-17 against `aefe126`, the commit
  that added this file] The module docstring is explicit about *not*
  reusing `build_encoding_operator_b0` and about *not* copying the
  exploratory branch's operator-construction call verbatim -- but says
  nothing about the surrounding driver, which is a near-verbatim copy of
  `lowres_calib_recon_b0.py`'s `run_b0_corrected_calib_recon`
  (`lowres_calib_recon_b0.py:175-282`) inside the new file's
  `run_b0complex_corrected_calib_recon` (`lowres_calib_recon_b0complex.py:
  195-353`): identical smaps-loading + RSS-normalization block, identical
  B0-map load + shape assert, identical omegas/echo_times load +
  `compute_calib_mask`/`n_calib`/empty-region-check block, identical
  `native_calib_grid` + `voxel_mm` computation, identical
  `resize_to_epi_grid` calls for `smaps_native`/`b0map_hz_native`, identical
  `idx_full` cross-frame-consistency assertion loop, identical
  `read_frames_cropped` + `gather_calib_ksp` + adjoint-only reconstruction
  block. The two `main()` functions (`lowres_calib_recon_b0.py:285-307`,
  `lowres_calib_recon_b0complex.py:356-379`) are the same pattern again:
  identical `out_dir`/`os.makedirs` construction, differing only in the
  output filename suffix (`_b0` vs `_b0complex`), the `note=` string, and
  the b0complex version's extra `te_nominal_s` kwarg. The *only* genuinely
  new logic in the b0complex driver is R2* loading/estimation, TE-shifting
  `echo_times`, and the anti-aliased R2* resize -- a few dozen lines
  threaded into an otherwise-identical copy of the sibling's ~110-line
  body. This is the same duplication class item 211 just flagged for
  `cg_sense_b0.py` against `reconstruct.py`/`run_b0_recon.py`, now with a
  third sibling in the `lowres_calib_recon_b0*` family alongside the
  `compute_calib_mask`/`native_calib_grid`/`gather_calib_ksp` trio that
  `lowres_calib_recon_b0complex.py` already does import from
  `lowres_calib_recon_b0.py` rather than re-copying (so the file's author
  clearly knows the import-not-copy pattern; it just wasn't applied to the
  larger orchestration function). Fix direction: factor a shared
  `_load_calib_recon_inputs(datdir, seqname, device)` (or similar) covering
  everything through the `idx_full`/k-space-gather steps, parameterized by
  an operator-builder callback (`_build_calib_operator_b0` vs.
  `_build_calib_operator_b0_complex`) and an optional R2*/TE-shift hook,
  with `main()` similarly factored to take just the output-filename suffix
  and `note=` string as the two per-variant knobs.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **219. `recon/mslr.py`'s `run_recon` already implements the
  exact power-iteration sigma1A estimate `main_mslr_local` was
  forced to duplicate, gated behind a restriction whose stated rationale
  doesn't hold.** [measured; citation updated 2026-09-22 against `9eaee07`
  -- **now fully independently verifiable again**: `run_mslr_local.py`
  (previously untracked/gitignored, uncheckable) is now committed as
  `main_mslr_local` inside tracked `recon/run_recon.py` in the `recon/`
  25-modules-to-7 consolidation. The `ValueError` gate is now
  `recon/mslr.py:477-482`; `estimate_spectral_norm` is now
  `recon/operators.py:529-532` ("delegates to poweriter... A: any
  mirtorch LinearMap/BlockDiagonal" -- fully generic, confirmed still
  true); `main_mslr_local` (`recon/run_recon.py:344-432`) confirmed still
  reimplements the identical power-iteration block (building `A` via
  plain `build_encoding_operator`, `x0 = torch.randn(...)`,
  `estimate_spectral_norm(A, x0)`, `del`/`torch.cuda.empty_cache()`) at
  `:381-401` instead of calling `run_recon(..., sigma1A=None)` directly --
  substance fully unchanged, fix direction unchanged; found 2026-09-17
  against the untracked
  `recon/run_mslr_local.py`] `recon/mslr.py:477-482` raises
  `ValueError` whenever `sigma1A is None` and `fn_b0map is None`, with the
  message "the plain SENSE operator's spectral norm has no cheap
  closed-form estimate wired up here, so auto-estimation only covers the
  B0-corrected path." That's not actually true of the code two lines below
  it (`reconstruct.py:236-240`): `estimate_spectral_norm(A, x0)` is a
  generic power iteration over any mirtorch `LinearMap`/`BlockDiagonal`
  (its own docstring, `operators_b0.py:366`: "A: any mirtorch
  LinearMap/BlockDiagonal") -- nothing about it is B0-specific, and `A` has
  already been built via the plain `build_encoding_operator` branch
  (`reconstruct.py:226`) by the time the gate is checked. `run_mslr_local.py`
  confirms this directly: it calls the *same* `estimate_spectral_norm` on
  the *same* `build_encoding_operator` output successfully
  (`run_mslr_local.py:84-88`), because it has no Julia-derived reference
  sigma1A to pass in (its own docstring: "No Julia reference exists for
  this patch config on this dataset"). Every existing plain-operator
  (`fn_b0map=None`) caller of `run_recon` -- `validate_against_mslr.py:76`
  (`sigma1A=float(ref["sigma1A"])`, a Julia reference value) and both
  `tests/test_recon_reconstruct.py` smoke tests (`sigma1A=1.0`, explicitly
  commented as a safe over-estimate) -- happens to already have a
  known-good value in hand and was never exercising the auto-estimate path
  for the plain operator, so the gate was never tested against a caller
  that actually needed it; `run_mslr_local.py` is the first one that does,
  and it had to reimplement `reconstruct.py:237-240`'s
  `x0 = torch.randn(...); sigma1A = estimate_spectral_norm(A, x0); print(...)`
  plus the `del`/`torch.cuda.empty_cache()` cleanup
  (`reconstruct.py:243-245`) verbatim at `run_mslr_local.py:83-92` instead
  of just calling `run_recon` with `sigma1A=None`. Fix direction: drop the
  `fn_b0map is None` half of the guard (the power iteration doesn't care
  which branch built `A`) and let `run_mslr_local.py` call `run_recon`
  directly without pre-measuring sigma1A itself -- likely eliminating the
  file's `estimate_spectral_norm`/`build_encoding_operator` imports and the
  `smaps`/`omega`-loading preamble entirely, since `run_recon` already
  loads both internally.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **221. `recon/lowres_calib.py`'s `temporal_stability`
  fancy-indexes the same masked array twice instead of reusing the first
  result.** [measured, low severity; citation updated 2026-09-22 against
  `9eaee07` -- `lowres_temporal_stability.py` merged into
  `recon/lowres_calib.py` in the `recon/` 25-modules-to-7 consolidation;
  substance unchanged] `temporal_stability()` computes `voxels = img[mask]` at
  `recon/lowres_calib.py:1032` (`[Nvox, Nframes]`, used for
  `mean_t`/`std_t`/`tsnr_map`), then separately recomputes the identical
  `img[mask]` a second time at `:1038` (`roi_signal = img[mask].mean(axis=0)`)
  instead of reusing `voxels.mean(axis=0)` -- both index the full
  `[Nx, Ny, Nz, Nframes]` array with the same boolean `mask` and produce
  the same `[Nvox, Nframes]` intermediate. Not a correctness bug (the two
  results are identical), and cheap at this script's calibration-region-
  only scale (CLAUDE.md/item 213's context: this whole module exists to
  compare calibration-region-only reconstructions, native grids like
  `(13, 13, 9)`), but a redundant full-array boolean-mask gather for no
  reason. Fix: replace `roi_signal = img[mask].mean(axis=0)` with
  `roi_signal = voxels.mean(axis=0)`.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **223. `preprocessing/run_b0map.py`'s `run_b0map()` has no
  caching/skip logic for its own primary output, unlike every other
  expensive cacheable artifact in this pipeline.** [measured; citation
  updated 2026-09-22 against `9eaee07` -- line drift only, substance fully
  live: `subprocess.run(...)` call still effectively at `run_b0map.py:114`,
  the per-sequence try body now spans `:113-171` (was `:114-172`);
  `smaps.py`'s analogous cache-validity guard drifted `:495-502`->`:510-517`;
  still zero matches for `os.path.exists(output_path)` in `run_b0map.py`;
  found
  2026-09-21 against `b89cc43`] `run_b0map()`'s per-sequence body
  (`run_b0map.py:113-171`) unconditionally calls `subprocess.run([julia_bin,
  ..., output_path, ...], check=True)` (`:114-121`) every time it runs for a
  given `seqname` -- there is no `os.path.exists(output_path)` check
  anywhere in the function (confirmed by grep: zero matches for
  `os.path.exists(output_path)` in this file). Every other expensive,
  reusable artifact in `preprocessing/` does check first: the GRE cache and
  ESPIRiT smaps cache in `preprocess.py`'s STEP 2/3 both gate on an
  `os.path.exists(...)`-plus-attr-match `*_valid` flag before recomputing
  (e.g. `preprocess.py:361-365`'s `smaps_valid = os.path.exists(fn_smaps)
  and f.attrs.get('Nvcoils') == Nvcoils`), `smaps.py`'s `load_smaps` has its
  own analogous cache-validity check (`:495-502`), and `preprocess()`'s
  STEP 6 explicitly checkpoints/resumes via `os.path.exists(paths.recon)`
  (`preprocess.py:433`) plus a `last_completed_frame` marker. `run_b0map()`
  itself already documents this "pay once" expectation for the sibling
  smaps estimation it triggers ("whichever stage runs first pays the
  (one-time) ESPIRiT cost," module docstring) -- but that framing doesn't
  hold for the b0map computation itself, which is the expensive step this
  function exists to run (an iterative regularized NCG solve inside
  MRIFieldmaps.jl) and which it always redoes from scratch. Impact:
  re-running `run_b0map(cfg)` on a batch that already has valid
  `<seqname>_b0map.h5` output for some or all of `cfg.seqnames` (e.g.
  because a later-added sequence needs it, or the script is rerun by
  mistake, or as part of an iterative multi-sequence workflow) always
  redoes the full Julia subprocess for every sequence in the batch, not
  just the ones actually missing output -- real, non-trivial wasted
  compute, and the one inconsistency in an otherwise-consistent
  caching-discipline pattern across this module and its siblings. Not a
  correctness bug -- rerunning still produces a correct, freshly-overwritten
  result each time. Fix: add an `os.path.exists(output_path)` check
  (optionally gated by a `force`/`overwrite` kwarg, mirroring the
  `*_valid` pattern `preprocess.py` already uses) before invoking the Julia
  subprocess and the smaps-loading preamble above it, skipping with a
  printed message when valid output already exists -- or, if
  always-recompute is actually the intended design (e.g. because a field
  map should never be silently reused across reruns), state that
  explicitly in the module or function docstring instead.
  Resolved 2026-10-09 (backlog sweep): moot -- the cited code was removed or rewritten by the later `preprocess/`/`recon/` restructures.
- [x] **244. `sequences/ArbEPI.py` and `sequences/EPIcal.py` duplicate a
  near-verbatim ~15-line per-shot spoiler-draw/fat-sat/RF-spoiling
  block.** [measured 2026-09-23 against `8826101`] The sequence (draw
  `cx,cy,cz` via `spoil_rng.uniform(...)`, derive `x_scale`/`y_scale`/
  `z_scale`, add the fat-sat+spoiler block, compute quadratic RF-spoiling
  phase and increment `rf_count`) is copied essentially unchanged between
  `sequences/ArbEPI.py:218-239` and `sequences/EPIcal.py:97-117` -- only
  the `TRID` label value differs. This is exactly the kind of duplication
  `lib/readout_from_params.py` was created to eliminate elsewhere ("the
  `sys.max_slew = 100 * sys.gamma` derate was hand-copied in three places"
  before that module existed), not yet flagged under any existing item.
  Fix: factor into a small shared helper (e.g. in `lib/make_spoilers.py`
  or a new `lib/`-level function) taking `(params, spoil_rng, rf, rg,
  gx_spoil, gy_spoil, gz_spoil, rfsat, trid, rf_count)` and returning the
  updated `rf_count`/scale factors.
  Resolved 2026-10-09 (backlog sweep): fixed; the spoiler-draw / fat-sat / RF-spoil block now lives in `lib/shot_start.py`, used by ArbEPI and EPIcal. `.seq` output byte-identical for a fixed rng.
- [x] **245. `sample/pd_sample.py`'s `pd_sample()` re-clamps a value
  `_calib_side_frac` already guarantees is clamped.** [measured 2026-09-23
  against `8826101`] `side_frac = _calib_side_frac(target_samples, nx, ny,
  calib_frac)` ... `rho_calib = min(max(side_frac, 0.0), 0.999)`
  (`sample/pd_sample.py:319`). `_calib_side_frac` already guarantees its
  return value is in `[0, 0.999]` (`math.sqrt(...)` of a non-negative
  quantity strictly less than `calib_frac`, then clamped via
  `min(..., 0.999)`, or exactly `0.0` when `calib_frac <= 0`) -- the
  second `min(max(side_frac, 0.0), 0.999)` at the `pd_sample` call site
  can never actually change `side_frac`'s value, duplicating a contract
  the callee already enforces. Low severity, but real duplication. Fix:
  drop the re-clamp and use `rho_calib = side_frac` directly (or, if
  belt-and-suspenders is wanted, an `assert` instead of a silent
  re-clamp).
  Resolved 2026-10-09 (backlog sweep): fixed in the current tree, with a regression test where the item called for one.
- [x] **246. `preprocessing/config.py`'s `PreprocessingConfig` dataclass
  carries seven fields with zero readers anywhere in the current tree.**
  [resolved 2026-09-27: config.py was removed in the `preprocess/`
  restructure; the new `preprocess.preprocess.PreprocessConfig` has none of
  the seven fields.]
  [measured 2026-09-23 against `8826101`: repo-wide grep for
  `cfg.<field>`/`config.<field>` patterns, including in
  `recon/lowres_calib.py` (the one `recon/` module that still takes
  `cfg: PreprocessingConfig`, via `_recon_one`, which only reads
  `cfg.datdir`/`cfg.seqnames`)] `show_epi_phase_diff`
  (`preprocessing/config.py:43`), `lamb_l1`/`lamb_tv`/`num_iter`/
  `Nframes` (`:70-74`, under a stale "sigpy wavelet+TV regularized recon /
  CG-SENSE" comment), and `use_parfor`/`interactive` (`:88-90`) are never
  read by any code in `preprocessing/` or `recon/`. Distinct from the
  already-tracked item 105/182 (`use_parfor` as a *local variable* in the
  now-deleted `recon/recon_frames.py`) -- this is the dataclass *field* on
  `PreprocessingConfig` itself, still present and still dead. Leftovers
  from the pre-consolidation MATLAB-`cfg`-struct port
  (`lamb_l1`/`lamb_tv`/`num_iter` now live as argparse flags on
  `recon/L1-wavelet_TV_B0_SENSE.py`/`recon/run_recon.py` instead;
  `use_parfor`/`interactive`/`show_epi_phase_diff` have no
  MATLAB-parfor/interactive-plotting equivalent anywhere in this port).
  Fix: delete the seven fields (and the stale comment block above them),
  or, if any are meant to gate future functionality, add a one-line note
  saying so.
- [x] **250. `preprocessing/cg_sense.py` has zero production callers
  anywhere in the current tree -- only its own unit test exercises it.**
  [resolved 2026-09-27: deleted with its test in the `preprocess/`
  restructure; recon/solvers.py's `cg` is the CG implementation.]
  [measured 2026-09-24 against `66a6c4d`] `grep -rn "cg_sense\|_fftc\|
  _ifftc" --include=*.py .` (excluding the module's own definitions)
  shows the only caller of `cg_sense()` is
  `tests/test_preprocessing_cg_sense.py`; `_fftc`/`_ifftc` have no
  callers outside the module itself. Its former production caller was
  the CG-SENSE driver inside the removed `recon/sigpy_recon.py` (per
  CLAUDE.md's `recon/` section: those sigpy-only sanity-check drivers
  "were removed when that module was merged into
  `recon/L1-wavelet_TV_B0_SENSE.py`"). `recon/run_recon.py`'s
  `cg_sense_solve` is a *separate* reimplementation targeting the
  `mirtorch` operator abstraction -- its own docstring says it "ports
  `preprocessing/cg_sense.py`'s exact CG algorithm onto
  `A.apply`/`A.adjoint`," i.e. a from-scratch port, not a caller into
  this module. Not a crash risk, but ~55 lines of numerically-live-looking
  code (with its own MATLAB-broadcasting-semantics docstring) sitting in
  the `preprocessing` venv's dependency surface and README's file listing
  ("CG-SENSE solver") with nothing in the current pipeline exercising it
  end-to-end except its own unit test -- unlike the
  `matlab_reference/`-removed scripts or `recon/`'s many "formerly X.py"
  notes, nothing signals to a future reader that this file is orphaned
  rather than load-bearing, so a maintainer changing `coils.py`'s
  conventions or the `[*spatial, Ncoils]` layout elsewhere could silently
  break it without any integration test noticing. Fix: either delete the
  module (and its test) now that `recon/run_recon.py` has its own
  independent CG-SENSE path, or add a one-line docstring note that it's
  kept only as the reference algorithm `cg_sense_solve` was ported from.

- [x] **264. `recon/` spent most of its time in the patch SVD and in two
  `fftshift` copies per operator apply; peak memory was set by the SVD
  workspace.** [resolved 2026-10-19] Measured on the lab server (see
  CLAUDE.md, "Performance on the lab server"): batched SVD of 216 x 120 patches
  4.9 ms/matrix on the GPU (gesvdj), 5.9 on the CPU with 32 threads; now `gesvda`
  with fallback (0.57) and a CPU thread pool (0.15-0.8). `SENSE` had two
  full-array shift copies (half its time). `_solve_mslr` applied A to the same
  iterate twice, `cg` built full-size temporaries, the power iteration restarted
  from random per frame, gzip k-space loaded on one core. Real-data result:
  82.4 -> 62.5 s/iteration, 30.3 -> 10.1 GB, images equal to 1.2e-5.

- [x] **265. Sequence generation (`sequences/`, `lib/`): the epsilon-ceil, the
  `params.sys` copies and loop-invariant `scale_grad` calls were repeated.**
  [resolved 2026-10-29, `/simplify` pass 1] `math.ceil(t / raster - 1e-9) *
  raster` (CLAUDE.md's `trap4ge` bug fix) existed in five places
  (`trap4ge`, `make_readout_grads`, `make_water_excitation`, `meGRE`, `deGRE`);
  now one `lib/trap4ge.ceil_to_raster`. The deepcopy-then-set-slew pattern
  (`derated_sys`, `blip_sys`, deGRE, meGRE) is `readout_from_params._sys_with_slew`
  (+ `degre_sys`), and the ADC-dead-time-0 Sequence system copied in
  ArbEPI/EPIcal/noise is `sequence_sys`. ArbEPI built three deep-copied
  `scale_grad` objects per echo (~190k per build) for a few dozen distinct
  values, and EPIcal rebuilt zero-scaled blips and the prephase per shot; both
  now build each once. All five generated `.seq` files (ArbEPI, EPIcal, noise,
  deGRE, meGRE; spoiler RNG seeded) are byte-identical to before.
  **Not done (open):** (a) vectorize `lib/mask2epi.py`'s
  `_euclidean_uncross_refine` / `_sum_2opt_refine` / `_bottleneck_2opt_order`
  candidate loops (est. 5-20x on the schedule step, ~21 s of a 47 s build), which
  needs exact tie-breaking and a randomized equivalence test against the loops;
  (b) a shared sequence epilogue (`check_timing`, `set_definition`, write) and
  `scan_info.mat` patch helper for the five sequence files; (c) shared prephaser
  stretching / rewinders for deGRE and meGRE; (d) `build_epi_shot_parts` merging
  ArbEPI's and EPIcal's setup; (e) `T1` as a `Params` field instead of
  re-deriving it from `alpha_degre` in meGRE, and `n_dummy_shots` as a property.

  **Update 2026-10-30 (follow-up pass on the open list).** (b) done: `lib/seq_io.py`
  (`finalize_sequence`, `patch_scan_info`, `load_blip_steps`). (c) done:
  `make_prephasers.stretched_prephasers`/`prephase_rewinders` for deGRE and meGRE.
  (d) done: `lib/epi_shot.build_epi_shot_parts` (and `new_spoil_rng`) for ArbEPI and
  EPIcal. (f) done: `Params.n_dummy_shots`, `readout_from_params.readout_kx_residual`.
  Each checked by the seeded `.seq` byte-compare (the five sequences, `scan_info.mat`
  keys and values, and for (c) the default plus four meGRE designs). (e) not done.
  **(a) declined, on a measurement:** one real default frame (90 x 60, ETL 54, 10 shots)
  takes 0.13 s in `mask2epi_radial` and 0.01 s in `mask2epi_laminar`, so 119 frames are
  about 16 s serial and the schedule step already runs on a process pool. The "21.7 s of
  a 46.8 s build" in `ArbEPI._compute_schedules`' docstring is the old 240 x 240 x 45
  protocol. `_euclidean_uncross_refine` is 0.1 s of the 0.16 s, so vectorizing it could
  save about 0.1 s per frame, not the estimated 5-20x of a multi-second step, and would
  need an oracle test for the tie-breaking. Revisit only if a protocol makes it slow.

- [x] **266. `preprocess/`: per-frame Python loops, full-size temporaries and
  restated defaults.** [resolved 2026-10-29, `/simplify` pass 2]
  `_build_omegas`/`_build_echo_times` looped over frames (`_iy_iz` now returns
  the index arrays for all frames and both builders are one fancy-index
  assignment; same last-write-wins order within a frame). `rss_echo_images`
  inverse-transformed the whole 5-D array (several full copies, ~15 GB for a
  20-echo meGRE); now per echo, with the output shift applied once to the RSS
  image (values identical, checked against the old formula). `load_gre` whitened
  the whole deGRE in complex128 (~5 GB transient for 20 echoes); now per echo.
  `ksp_calib` is chunked one frame per chunk like `ksp_epi_zf` (it was written a
  frame at a time into a contiguous last-axis layout). `batch_preprocess`'s
  `--cc-energy`/`--grid-method` defaults come from `PreprocessConfig`; the
  duplicated multi-echo `ValueError` is `_require_multi_echo`; `estimate_b0map`
  no longer copies already-complex64 arrays.
  **Not done (open):** (a) Stage A is serial read -> grid -> gzip write, and
  the gzip of a ~124 MB frame probably dominates (pre-compress in threads and
  `write_direct_chunk`); (b) Stage B coil compression transforms the full
  zero-filled frame though ~90% of (ky, kz) columns are empty (compress only
  `ksp[:, omegas[..., frame], :]`); (c) `compute_oephase` could average the
  calibration shots before gridding (linear; changes float rounding, so
  `select_best_delay` could in principle flip on a tie) and `sweep_delay`
  rebuilds two spline matrices per candidate (cache `maxsize=8`); (d) a shared
  centered x-FFT (`ifftc_x`/`fftc_x`) for `preprocess.py`, `oephase.py` and
  `coils.py` would make item 251's "same frame" guarantee structural;
  (e) an `EpiGrid(fov_degre, fov, n_epi, zero_pad_z)` object instead of threading
  `zero_pad_z` through five resize call sites, plus `resize_masked`; (f) splitting
  `grid_epi` (120 lines, cache state in three flags) and `write_output` into
  cache/output helpers; (g) one shared NIfTI+JSON writer for
  `preprocess/utils.py`, `analyze/io.py` and `postprocess/`.

  **Update 2026-10-30 (follow-up pass on the open list).** (b) done:
  `coils.apply_gcc_kspace_sampled` equals `apply_gcc_kspace` of the zero-filled frame bit
  for bit (unit test) and took 0.05 s against 0.4 s at 90 x 90 x 60 x 32 with 10% of the
  columns sampled. (d) done: `preprocess.utils.ifftc_x`/`fftc_x` (oephase estimate and
  correction, GCC), same operations so identical. **Evaluated, not done:** (c) the
  delay sweep's 241 candidates each have a different trajectory, so
  `_spline_matrix_cached` never hits and a larger `maxsize` would change nothing;
  (a) a gzip level-4 write of one 124 MB frame (10% of columns sampled) measures
  0.54 s, about 6 minutes over 660 frames, but overlapping it needs an ordered writer
  thread that keeps resume's `last_completed_frame` invariant, and the rest of Stage A
  cannot be timed without raw archives, so the gain is unproven; (e) `resize_masked`
  would save about four lines between two sites that differ in their pre/post steps;
  (f) `grid_epi`/`write_output` cache helpers. Also: the sigpy-gated preprocess tests
  (125, including the end-to-end pipeline) were skipped in the first round of this work
  for lack of `sigpy` and were run here (`uv pip install --python .venv/bin/python
  sigpy`); they pass on the pass-2 changes too.

- [x] **267. `recon/`: a duplicated DCT, inline `vdot`s and a transient k-space
  copy.** [resolved 2026-10-29, `/simplify` pass 3] `regularizers.dct_matrix`
  re-implemented `analyze.design.dct_matrix` (the high-pass penalty here and the
  GLM drift terms must be the same basis); it now converts that one. Two inline
  `torch.vdot(...).real.item()` calls in `solvers.py` use `_vdot`. `run_sense`
  divided the dense-path k-space by `sqrt(noise_var)` out of place, holding a
  second copy of the series (6.5 GB at 660 frames) while A was resident; both
  paths now divide in place (the loaders return fresh tensors). `patchSVST`
  divides its accumulator in place. 128 recon tests pass. Tried and reverted:
  `astype(np.complex64, copy=False)` in `utils.iter_frames` makes the tensor
  share a read-only HDF5 buffer on CPU, and torch warns.
  **Not done (open; the numerics-touching ones need a re-run against the Julia
  reference of "Validated against real ../mslr-recon", which matched to ~1e-5):**
  (a) the wavelet-TV path loops over frames in Python on every `W`/`D` apply and
  adjoint (~70k tiny kernels per apply at 660 frames; batch frames in
  `Wavelet3D._real`/`PerFrame`/`Diffnd`, est. 1-3 s per PDHG iteration);
  (b) `pogm_restart`'s update builds 7-9 series-sized temporaries per iteration
  (build it in one scratch buffer; peak memory is the binding constraint on run
  C); also CG's updates and the cost/gradient residual `Ax - ksp`, computed
  twice; (c) `run_sense` takes ~30 keyword arguments, most for one regularizer
  (per-regularizer config dataclasses behind the same `run_sense(**kwargs)`);
  its four `ReconResult(...)` constructions repeat the same boilerplate; its
  dense and chunked data-consistency paths duplicate the forward-cache logic;
  (d) `build_sense_b0`/`build_sense_b0_r2star` are near-identical and
  `SENSE_B0_R2star` has no logic of its own beyond `segment_phasors`;
  (e) the strided frame views reused L times in `SENSE_B0._apply`
  (`x.contiguous()`, measure first).

  **Update 2026-10-30 (follow-up pass on the open list).** (d) done: `_build_b0` behind
  both B0 builders, `ReconResult` defaults, CG's in-place updates; CG and both operators'
  forward/adjoint bitwise identical on CPU and on the GPU. (c) partly: `_build_operator`
  and `_make_highpass` are out of `run_sense` (six configurations, CG / mslr /
  wavelet-tv per frame and joint, with and without B0, R2* and the high-pass penalty:
  `X_recon`, cost traces and sigma1A bitwise identical on CPU and GPU); the per-
  regularizer option split is not done. **Tried or measured, not kept:** (b) a scratch-
  buffer `znew` in `pogm_restart` is bitwise identical (all of pogm/fpgm/pgm with gr/fr
  restart, CPU and GPU) but peak GPU memory is unchanged (17.22 GB in a 160 x 160 x 48 x
  100 toy with a cheap prox), so the one-line sum is not the peak and it was reverted;
  (a) the per-frame wavelet/TV loop costs 3.6 ms per frame against 4.8 ms for plain
  SENSE (23 coils, R = 10), i.e. 43% of a no-B0 evaluation but about 4% with B0 at
  L = 16, the production case, and batching frames risks bitwise differences in the
  batched `conv1d`.

- [x] **268. `postprocess/`: the FSL executable lookup was written twice.**
  [resolved 2026-10-29, `/simplify` pass 4] `find_mcflirt` and
  `brainmask.find_flirt` were the same PATH / `$FSLDIR/bin` / `~/fsl/bin` search
  for different names; both are now thin wrappers over `motion.find_fsl_tool`
  (the names stay, tests call them). `_estimate_fsl` builds its matrix list in one
  expression and `correct_motion` no longer copies an already-float32 magnitude.
  9 postprocess tests pass (the FSL-backed ones run only with the `analyze` extra
  installed; without it two fail at `import nibabel`, on `HEAD` too).
  **Tried and reverted:** hoisting the cubic spline prefilter out of
  `register_volume`'s residual (it is redone on every one of the ~7 evaluations
  per Jacobian). A review claimed filtering once with
  `ndimage.spline_filter(order=3, output=float64, mode='nearest')` and passing
  `prefilter=False` was bit-identical; it is not -- `affine_transform` pads the
  input before filtering, and the warps differ by up to 6.6e-3 on a random
  volume. A correct hoist has to reproduce that padding.
  **Not done (open):** (a) cache the per-level reference preparation (Gaussian
  downsample, percentile, dilation) across frames in `_estimate_python`;
  (b) thread-pool `apply_transforms` over frames (`ndimage` releases the GIL) and
  fill `comps` in place instead of `np.stack`-ing per scale; (c) run BET
  concurrently with motion correction (it depends only on the deGRE);
  (d) write the FSL input uncompressed (`FSLOUTPUTTYPE=NIFTI`) and skip mcflirt's
  unused `-out` series; (e) `apply_brain_mask` allocates a new series (multiply in
  place); (f) one `fsl_env`/`fsl_affine` pair for `motion`, `brainmask` and
  `analyze/mask.bet_fsl`; (g) `postprocess/__main__.py` imports the private
  `analyze.io._read_t` and re-inlines `brainmask.gre_brain_mask`.

  **Update 2026-10-30 (follow-up pass on the open list).** Done: (a) the per-level
  reference preparation is computed once per series (matrices and corrected series
  bitwise identical); (b) `apply_transforms` runs frames on a thread pool, and (c) the
  deGRE brain mask is estimated while the series is registered (`python -m postprocess`
  output, including the per-scale components, mask, registration matrix and motion
  parameters, bitwise identical on a synthetic moving head); (f) `find_fsl_tool`/
  `fsl_env`/`fsl_affine` in `analyze/mask.py`; (g) `analyze.io.read_frames` is public.
  Not done: filling `comps` in place, (d) uncompressed FSL input, (e) `apply_brain_mask`
  in place.

- [x] **269. `analyze/`: `report.py` carried its own copy of the AR(1) GLM.**
  [resolved 2026-10-29, `/simplify` pass 5] `fit_glm_segmented` and
  `_whiten_seg` (~45 lines) repeated `glm.fit_glm`'s pooled-rho iteration,
  prewhitening, pseudo-inverse and t/z computation, differing only in that the
  filter restarts at the start of each stretch of frames. `glm.whiten`,
  `_estimate_rho` and `fit_glm` now take `starts` (default `(0,)`, the old
  behavior), and `fit_cycle_groups` calls `glm.fit_glm(..., starts=starts)`; a
  fix to the GLM now reaches the cycle-group fits too. Checked against the old
  function on 300 synthetic AR(1) voxels with three stretches: z, rho and dof
  identical, t within 1e-6 (float32). Also: `report.alias` imports
  `simulate_fmri.analysis.alias` (the same formula), `score._dct` was an alias of
  `design.dct_matrix`, `glm.z_to_p` (no callers) and `glm.bonferroni_threshold`
  (`alpha / n`, only a test) are gone, and `read_recon` takes `|X_recon|` once.
  One caveat: `fit_glm` raises when a group has no more frames than regressors,
  where the old segmented fit returned a meaningless t with non-positive dof.
  47 analyze + postprocess tests pass.
  **Not done (open):** (a) `score.py` reads `X_recon` with a bare `[()]` (the
  ~7 MB/s HDF5 chunk-cache pathology CLAUDE.md documents; `analyze.io._read_t`
  reads chunk by chunk) and builds three float64 4-D arrays;
  (b) `read_recon` loads every scale of `X` even for `scales=(1,)`;
  (c) `_estimate_rho` makes ~10 float64 passes per chunk, the dominant GLM cost
  (the per-voxel variance is `nt` after normalization; skip the whitening at
  rho = 0); (d) `analyze_recon` mixes fitting and writing, per-scale fits run
  serially; (e) the `--tr/--onsets/--n-discard/...` options and the
  `ExperimentParams` construction are declared in both `analyze/__main__.py`
  and `compare.py` (drifted: no `--bet-frac` in compare); (f) `report.py` is a
  821-line script with a hard-coded dataset root, `make_report` is ~300 lines,
  and `Loaded` keeps attributes nothing reads (`pieces`, `names`, `X`, `params`,
  `_brain_spec`); per the one-off-investigation rule that dataset-specific
  tooling belongs in the dataset folder; (g) output file names are derived by
  hand in `run.py`, `report.py` and `postprocess/__main__.py`.

  **Update 2026-10-30 (follow-up pass on the open list).** (a) `score.py` reads
  `X_recon` chunk by chunk and (b) `read_recon` reads only the requested scale
  (`read_frames(scale=)`), bitwise identical on a chunked 5-D recon; (d) `analyze_recon`
  is `_resolve_brain` + `_fit_series` + `_write_maps` (maps, `series_psc`, NIfTIs and
  `summary.json` identical but for the temp path in `file`); (e) `params_from_args` and
  `parse_scale` are shared by both CLIs, whose `--help` output is byte-identical (the
  argparse declarations stay separate on purpose: `compare`'s have no help strings).
  Not done: (c) the `_estimate_rho` pass reduction (changes float rounding), (g) shared
  naming helpers, (f) `report.py`, which per the one-off-investigation rule is the
  user's call.

- [x] **270. Onboarding review (2026-12-01): four first-time users (a Siemens
  sequence developer, an fMRI analyst, a reconstruction researcher, a GE-site
  student) worked through the documentation and tools.** Fixed on the
  `onboarding-docs` branch, all reproduced first:
  - Wrong documentation: `start_here.md`/`glossary.md` said `--ge` refuses PNS
    over 80% (it warns at 80-100% and fails above 100%, `ge/check.py`);
    `analyze/` said the warm-up frames are not in a reconstruction (nothing
    drops them, so onsets were off by `n_frames_discard` frames for a
    nonzero setting); `recon.rss` was said to write an `.h5` (it does now);
    `volume_tr` was said to be in the preprocessed file (it is now, so
    `--hp-weight` works on real data without `--volume-tr`); recon's Lipschitz
    constant; "51.71 ms/shot" for laminar (measured 51.39).
  - `preprocess/demo.ipynb` raised at its odd/even figure (it still indexed `a`
    as the pre-item-260 `(2,)`) and calibrated with the NUFFT while the
    pipeline used the spline gridding.
  - A changed `N`/`R`/`ETL` died with `cannot reshape array` inside
    `mask2epi`; `load_params` now checks it and suggests values. It also takes
    the user configuration as keyword arguments.
  - `scan_info.mat` stored the prescribed `volume_tr` when the sequence played a
    longer one.
  - Missing archives were reported as `No module named 'GERecon'`; wrong patches,
    frames or inapplicable options of `recon.sense` failed after minutes of
    setup or were ignored; onsets outside the run, a missing voxel size and
    0/1 integer `roi_masks` passed silently or cryptically in `analyze/`.
  - `analyze.report` needed a sidecar key (`first_frame`) nothing here writes and
    had a lab path as its default root; `analyze*`/`postprocess*` were not in
    the installed packages, so `import recon.sense` failed outside the repo.

- [x] **271. Left open by the onboarding review (item 270).** Decided 2026-12-02 by
  the user and done (item 272), except (j).
  (a) `finalize_sequence` writes a `.seq` whose `check_timing` failed, and
  `main.py` exits 0 and would go on to `--ge`: raise instead? (b) `run_sense`'s
  `mom` default is `fpgm`, the command line's `pogm`; aligning them changes the
  result of drivers that rely on the default. (c) The recon `.h5` stores `omega`
  broadcast over kx (Nx times redundant; nothing here reads it). (d)
  `ge/validate_pns.py` and `ge/validate_against_matlab.py` need MATLAB reference
  files that no longer exist. (e) `simulate_fmri/ideal.py` and its SNAKE
  engine (650 lines) are the reason for the pinned GitHub dependency;
  `session.py` needs only SNAKE's phantom. (f) The gridding functions of
  `preprocess/` default to `'nufft'`, the config to `'spline'`. (g)
  `plot_one_tr`'s TE marker is measured from the RF center on an axis that
  starts at the block start, so it reads 32.3 ms for a 30 ms TE. (h) The pipeline
  diagram has no notebooks, `analyze.compare`, `report` or `score`.
  (i) `python -m analyze` has no way to read the TR from the files. (j) `recon/demo.ipynb`'s
  settings cell and CLI list were edited without re-running it (the GPU was busy);
  its saved outputs are the earlier ones.

- [x] **272. The decisions on item 271 (2026-12-02, user).**
  (a) A failed timing check no longer writes the `.seq`: `TimingCheckError` carries
  the sequence for inspection, `plot_timing_error` draws the first failing block,
  and `main.py` saves that plot. (b) `run_sense` and the command line share one
  default: the GPU, then the CPU, each with POGM, then FPGM, then PGM, falling back
  on running out of memory, reusing a measured sigma1A. (c) The recon `.h5` drops
  `omega` (a (Nx, Ny, Nz, Nt) bool mask, one byte per element: 420 MB for 516 frames
  of 136 x 136 x 44, though kx is always fully sampled). (d) `ge/validate_pns.py`
  and `ge/validate_against_matlab.py` deleted (git history). (e) SNAKE-fMRI removed
  with the ideal mode (`ideal.py`, `engine.py`, `sampler.py`, `handlers.py`,
  `export.py`, `tests/test_simulate_fmri.py`); `phantom.py` loads BrainWeb with
  brainweb-dl itself and resamples with scipy, and a small session of each phantom
  came out identical in all 62 datasets before and after. (f) The gridding functions
  default to `'spline'`. (g) The one-TR plot labels TE from the RF center. (h) The
  pipeline diagram shows `analyze.compare`, `report` and `score`. (i) `preprocess`
  records `volume_tr`, `recon` copies it into the `.json`, and `analyze`/`compare`
  use it when `--tr` is not given.
