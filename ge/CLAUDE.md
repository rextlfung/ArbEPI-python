# CLAUDE.md: `ge/`

Design notes for `ge/`, loaded when working in this folder. The documentation
site shows these sections by heading (`docs/design_*.md`), so keep the headings
in step with those markers. Repository-wide rules are in the root `CLAUDE.md`.

### GE `.pge` export -- fully ported to Python, no MATLAB round trip

`ge/` is a from-scratch Python port of PulCeq's `seq2ceq`/`writeceq`/
`pge2.pns`/`check_grad_acoustics` toolchain, and is now the operative path
for both `main.py --ge` and standalone use — `ge/ge_export.py` calls straight
into `ge.seq2ceq`/`ge.writeceq`/`ge.check`, with no `matlab -batch` shell-out
and no sibling `../pulseq`/`../toppe`/`../PulCeq`/`../ArbEPI` checkouts
required. MATLAB is only needed if re-validating this port against a fresh
`../PulCeq` checkout in the future (the one-off `dump_*.m` scripts used to
produce the reference data cited below no longer live in this repo — see
"matlab_reference/ removed" below).

`ge/seq2ceq.py` + `ge/blocks.py` port `seq2ceq.m`/`compareblocks.m`/
`getdynamics.m`/`getblocktype.m`; `ge/writeceq.py` ports `writeceq.m`'s
binary `.pge` writer. Validated field-by-field against real MATLAB output
(`ge/validate_against_matlab.py`, removed 2026-12 with the rest of the MATLAB
validation tooling and kept in git history, + the since-removed `dump_ceq.m`, which
dumped MATLAB's `ceq` struct for comparison) on all four generated sequences
**as they existed at validation time** (`GRE.pge`, the single-echo
predecessor to today's dual-echo `deGRE.pge` -- not re-validated against
MATLAB since that rename/upgrade):
`noise.pge`/`GRE.pge` come out byte-identical, `ArbEPI.pge`/`EPIcal.pge`
differ only in the `maxSlew` header float32's last bit (summation-order
noise, not a bug -- confirmed by matching every other field including the
full loop table exactly). This byte-for-byte/near-identical match was
re-confirmed after wiring `ge/ge_export.py` end to end (fresh MATLAB
references regenerated from the exact `.seq` files `main.py --ge`
produces, `noise`/`GRE` byte-identical, `ArbEPI`/`EPIcal` 1-float32-ULP on
`maxSlew` only, all four `loop` tables matching exactly) -- not just on
`ge/seq2ceq.py`/`ge/writeceq.py` in isolation. Two real bugs were caught
and fixed by this validation: a sign error in `_write_grad`'s waveform
normalization, and a wrong assumption that the `.pge` header's `maxSlew`
field echoes the scanner's hardware limit rather than (as MATLAB actually
does) the sequence's realized peak slew.

One deliberate, disclosed deviation: `seq2ceq.m`'s gradient-heating
`Emax` calculation sums stale 1-indexed loop columns 11:13 (`energy_gz,
recphs, blockDuration`, not the three gradient energies its variable names
imply) -- `ge/seq2ceq.py` sums the correct energy columns instead. This
produced identical `Emax_n` results on all four test sequences but is not
guaranteed to in general; consider reporting the indexing bug upstream to
PulCeq.

**PNS/acoustics/hardware checking is also ported**: `ge/pns.py` (GE's
IEC 60601-2-33:2022 PNS model, from `pge2.pns.m` -- not the same model as
pypulseq's own `pypulseq.utils.safe_pns_prediction`, which is Siemens'
different SAFE parameterization), `ge/acoustics.py` (`check_grad_acoustics.m`'s
FFT/forbidden-band check, per-coil tables copied verbatim), and `ge/check.py`
(`check_ge_feasibility()`, combining both plus gradient/slew/B1 hardware
limits, run directly on `seq.get_gradients()` -- no MATLAB round trip).
Both `ge/pns.py` and `ge/acoustics.py` match real MATLAB output to
float64/float32 precision on identical input (`ge/validate_pns.py`, removed
2026-12 and kept in git history, +
the since-removed `dump_pns_test.m`/`dump_acoustics_test.m`). `ge/check.py`'s
whole-sequence PNS convolution matches MATLAB's real per-segment-instance
computation (via the since-removed `dump_pns_peak.m`, which replicated
`checksegment.m`'s pipeline without its fail-fast throw) to within 0.02
percentage points on the full ArbEPI/GE_UHP sequence (114.7% vs 114.72%).

Acoustics is checked over a bounded window rather than the whole sequence
-- its FFT cost scales with window length, and a full ~60s/15M-sample
sequence takes minutes for no benefit. The window is not an arbitrary
fixed duration: `ge/check.py`'s `_blockrange_window_s` reproduces the
exact block-selection semantics of MATLAB's own check (`pge2.plot(ceq,
sys, 'blockRange', [1 10], ...)` inside `write_to_ge_from_seq.m` -- walk
`ceq.loop` rows in segment order starting at row 1, including whole
segments until the next segment's start row would be >= `block_range[1]`),
computed from this port's own `seq2ceq(seq)` rather than guessed at.
Reproduction against real MATLAB output (via the since-removed
`dump_acoustics_blockrange.m`) on this repo's four sequences **as they
existed at validation time** (`GRE.seq`, the single-echo predecessor to
today's dual-echo `deGRE.seq` -- not re-measured against MATLAB since that
rename/upgrade, so these numbers are a historical record of the method's
accuracy, not a current claim about `deGRE.seq`): window duration matches
to within one 4us raster sample (`GRE.seq`: 173766 vs MATLAB's 173767
samples; `ArbEPI.seq`: 25000 vs 25001), and the resulting acoustics number
matches to <0.04% relative error (`GRE.seq`: 0.4024 here vs MATLAB's
0.402213; `ArbEPI.seq`: 0.028146 here vs MATLAB's 0.02814424) -- the one
earlier open question (a fixed 1s window vs. MATLAB's shorter blockRange
window giving different magnitudes, `GRE.seq` 0.312 vs 0.402) is resolved:
matching MATLAB's window definition reproduces MATLAB's number directly,
it was purely a window-choice gap, not an algorithm mismatch. **The
window-duration half of this reproduction still holds exactly today; the
`ArbEPI.seq` acoustics *magnitude* does not** -- the switch to the
asymmetric POPE readout changed it 5.3x, to 0.1484 (see
`docs/review-findings.md`'s "Current baseline" table for the current
whole-sequence numbers), so `0.028146`/`0.02814424` here are historical
only, on both counts (the `GRE.seq` -> `deGRE.seq` rename *and* the POPE
readout change) -- not just the rename this paragraph originally flagged.
The residual gap (MATLAB's
per-segment `segment_dead_time`/`segment_ringdown_time` padding,
~117us/segment, a GE-Ceq-interpreter artifact with no Pulseq-timeline
equivalent) is deliberately not reproduced -- confirmed negligible above.
PNS and hardware limits are *not* windowed -- cheap enough to check in full.

**Real behavioral bug caught while wiring this in**: `check_grad_acoustics.m`
only ever calls MATLAB's `warning(...)` when `magb > threshold` (see its
source, line ~159 -- `if magb>threshold, warning(...); end`) -- it has
never once blocked a real MATLAB `--ge` export, unlike PNS
(`checksegment.m` really does `throw(MException(...))` above 80%, see
`lib/CLAUDE.md`). `ge/check.py`'s `FeasibilityReport.ok` originally folded acoustics
into the same hard gate as PNS/hardware limits; this would have made the
Python `--ge` path *reject* `GRE.seq` (acoustics 0.402, over the 0.3
threshold) even though the exact same sequence has always exported
successfully via the real MATLAB path. Fixed: `.ok` now excludes
acoustics, `.summary()` reports it as `WARN` (non-blocking) rather than
`FAIL` when over threshold -- matching MATLAB's real behavior, not a
guess. This gate-design decision is permanent regardless of any one
sequence's number (see `ge/check.py`'s `PNS_NORMAL_MODE_THRESHOLD`
comment for the same reasoning applied to PNS's 80/100% split). The
acoustics number that motivated it is now stale, though, since `GRE.seq`
became the dual-echo `deGRE.seq`: today's `deGRE.seq` measures *under*
the 0.3 threshold (see `docs/review-findings.md`'s "Current baseline"
table), so the WARN-not-FAIL distinction is not live for this repo's
current default sequences (re-check
after any sequence-timing change, since acoustics is scan-parameter-
dependent the same way PNS is).

**`matlab_reference/` removed** -- it held only the one-off validation
scripts used to produce the MATLAB reference data cited throughout this
section (`dump_ceq.m`, `dump_pns_test.m`, `dump_pns_peak.m`,
`dump_acoustics_test.m`, `dump_acoustics_blockrange.m`), none of which were
ever called by any Python code; their content is preserved in git history
for anyone re-deriving this port's validation record against a fresh
`../PulCeq` checkout. `write_to_ge_from_seq.m`/`ge_feasibility_check.m` (the
former MATLAB shell-out targets) were removed earlier, once `ge/ge_export.py`
no longer called them, for the same reason.

- **`ge/coppe.py`** SSH-copies a folder of `.pge` files (e.g. `output/*.pge`)
  to the scanner, auto-allocating unused `pge2`/v7 entry numbers (0-9999)
  and writing each file's `pgeN.entry` — the pull-based two-hop transfer
  TOPPEpsdSourceCode's UserGuide documents doing by hand. University of
  Michigan fMRI lab-internal (server names are lab-specific); not part of
  `main.py --ge`'s own export path, and not needed to generate or validate
  `.pge` files. See `ge/README.md` for usage and SSH key setup.
