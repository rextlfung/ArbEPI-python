# CLAUDE.md: `lib/`

Design notes for `lib/`, loaded when working in this folder. The documentation
site shows these sections by heading (`docs/design_*.md`), so keep the headings
in step with those markers. Repository-wide rules are in the root `CLAUDE.md`.

### Key design decisions (carried over from ../ArbEPI, still apply here)

**`lib/mask2epi.py`** holds the core partitioning algorithm, now as two
interchangeable variants that both turn a 2D `(Ny, Nz)` sampling mask into
`Nshots` EPI trajectories of length `ETL`: `mask2epi_laminar` (the
original) and `mask2epi_radial` (added later). `sequences/ArbEPI.py`
selects between them via `params.epi_trajectory` (`'laminar'` or
`'radial'`, default `'radial'`, set in `params.py`'s "Sampling
trajectory" section) — a config choice, not a hardcoded call.
`mask2epi_laminar`'s ordering
constraints: samples near ky = 0 are spread center-out across shots (via
`_center_out`, an `fftshift`-based interleave — MATLAB's `fftshift` and
`np.fft.fftshift` disagree for odd-length inputs, so `_center_out`
reimplements the left-rotate manually rather than calling
`np.fft.fftshift` directly; do not "simplify" this back to
`np.fft.fftshift` without re-deriving the odd-N case); ky is non-decreasing
within each echo train. `mask2epi_radial` instead gives every shot a spoke
through k-space center (deliberately giving up ky-non-decreasing — see its
own docstring for why that's safe for the reference-scan-based Nyquist
ghost correction this repo relies on, and for how it forces the
k-space-center sample to land at echo index `(ETL - 1) // 2`, matching
`calc_te_tr_delays.py`'s definition of the nominal TE echo).

**Radial golden-angle progression across frames** (`radial_golden_chain`,
`_radial_plan`, `mask2epi_radial`'s `tau0`/`shot_offset`): angles are in
physical k-space (index offsets × `deltak`), and `_compute_schedules`
chains the frames — frame f's wedge cut starts one golden angle after the
wedge acquired last in frame f−1, and the start-end flip counter is global
(`frame * Nshots + shot`). The chain is computed serially first (cheap), then
the expensive per-frame ordering runs in the process pool and asserts it
reproduced the chain's last-wedge angle. **`omegas` passed to
`_compute_schedules` must be the whole sequence** (a slice builds a different
chain). Wedge centers are means of *unwrapped* folded angles: a chunk that
straddles the 0/π fold must not be averaged naively. A bare
`mask2epi_radial(mask, ETL, Nshots)` (default `deltak`, no `tau0`) is
bit-identical to the pre-change per-frame behavior. Changing this alters
every radial build's blip steps, so re-check PNS and min TR after pulling it.

**Ordering within each shot** (both variants) is a two-pass optimization —
pass 1 minimizes total weighted path length (min-sum TSP), pass 2 refines
that tour to minimize the worst-case single step (bottleneck/min-max) —
plus a third crossing-cleanup pass for radial only. See
`lib/mask2epi.py`'s module docstring and `_bottleneck_2opt_order`'s /
`_euclidean_uncross_refine`'s own docstrings for the full derivation,
empirical results, and the literature this design is based on.

**`lib/make_readout_grads.py`** returns a `ReadoutGrads` dataclass with
pre-built gradient objects. Blips (`gy_blip`, `gz_blip`) are stored at *unit
amplitude* and scaled at assembly time via `pp.scale_grad(rg.gy_blip,
step_size)`. The readout trapezoid (`gro`) is circularly shifted so blips
fit within each Pulseq block boundary. `gro1`/`gro2` are the leading/trailing
half-trapezoids played outside/inside the echo loop respectively.

**The readout trapezoid is asymmetric (POPE)**: rise and fall slews are
independent (`params.ro_slew_rise`/`ro_slew_fall`, blips separately via
`params.blip_slew`), after Huber et al.'s "PNS Optimized Pulses for EPI"
(bioRxiv 2026, doi 10.64898/2026.07.22.739360) -- nerve-integration PNS
models peak at the *end* of each sustained slew event (fall of lobe n ->
blip window -> rise of lobe n+1), so the ramp-up is throttled while the
ramp-down runs faster. See `lib/make_readout_grads.py`'s module docstring
for the full geometry (a1/a_d/S notation, the -S/2 prephaser scaling via
`ReadoutGrads.gx_pre_scale`, and the parity-independent in-block kx = 0
crossing exported as `ReadoutGrads.echo_offset`), and the PNS section
below for the measured numbers and why the tuned asymmetry is milder than
the paper's. Two long-standing bugs (inherited from the MATLAB original)
were fixed as part of this change, both verified by measurement before and
by tests after: (1) the sampled kx window was off-center by `a1` (~21
lines at old defaults) because `gx_pre` pre-wound exactly -kmax while the
first sample sits `a1` past the wind -- an unintended one-sided partial
Fourier, now fixed by `gx_pre_scale` (test:
`test_arbepi_kx_coverage_and_nyquist`); (2) saved per-echo times
(`schedules[..., 2]`) and the realized TE ran ~0.6-0.7 ms late because
`calc_te_tr_delays`'s `min_te` omitted the `gro1` lead-in block, assumed
the echo sat at the composite block's center, and measured "RF center" as
the RF block's midpoint (dead-time/ringdown asymmetry included) -- now
anchored at the true kx = 0 crossing via `echo_offset` and
`pp.calc_rf_center` (test:
`test_arbepi_schedule_echo_times_match_measured_kx_zero_crossings`).

**`lib/trap4ge.py`** (ported from `../PulCeq/matlab/trap4ge.m`) rounds every
gradient's rise/flat/fall times up to `params.crt` via `math.ceil(t / crt -
1e-9) * crt`. Every gradient in the sequence passes through it before being
added to a block — this is a GE-hardware-timing requirement, not optional
cleanup — with one deliberate exception: the POPE readout trapezoid
(`make_readout_grads`'s `gro`) computes its rise/flat/fall directly as crt
multiples instead, because `trap4ge`'s area-preserving amplitude rescale
would perturb the `a1`/`a_d` ramp-area geometry the prephaser scaling and
echo timing are derived from (same raster guarantee, different route). The `- 1e-9` epsilon before `ceil` was added after finding that
float64 division noise (`0.002 / 4e-6` evaluates to `500.00000000000006`,
not `500.0`) could make `ceil` silently pad an already-on-raster time by one
extra raster step; for the excitation slice-select gradient this decentered
the RF pulse in its (now-longer) flat top and broke `gz_ssr`'s area-
cancellation assumption, leaving a nonzero residual kz at readout — caught
by `test_epical_trajectory_is_centered`. `params.crt` is `4e-6` (GE's raster
only) rather than `20e-6` (lcm of Siemens' 10µs and GE's 4µs): the lcm value
was originally chosen so gradient boundaries stayed valid on both rasters,
a precaution this repo no longer needs since it only targets GE hardware —
revert to `20e-6` if Siemens-dual-raster compatibility becomes relevant
again (the epsilon fix applies at either value).

**`calc_te_tr_delays.py` only warns, never raises**, if the prescribed
`TE`/`TR` are unachievable — it falls back to zero padding delay with a warning,
so the sequence still builds with the *wrong* TE/TR baked in. `generate_arbepi`
prints a summary with the achieved values, the minimums and a WARNING line
for each that was missed, and `scan_info.mat`'s `volume_tr` is the played one
(a prescribed one below the minimum used to be stored as is, and reached
`recon --hp-weight` and `simulate_fmri/`; `discard_duration` scales with it). Whether a
given `TE`/`TR`/`ETL` combination is achievable is a coupled, non-monotonic
function of `ETL` (shorter helps `min_te`, hurts `min_tr` since fewer
shots share the fixed `volume_tr` budget) and the actual per-shot ky/kz
blip requirements (which depend on the sampling mask, not just `ETL`) —
don't hand-derive feasibility, call `calc_te_tr_delays` directly (or scan
across candidate `ETL` values) to check. Its `echo_offset` parameter
(pass `ReadoutGrads.echo_offset`) anchors the prescribed TE at the true
kx = 0 crossing — see the POPE paragraph above for the TE-accuracy bugs
this fixed.

**`mask2epi_laminar`/`mask2epi_radial`'s `Nshots*ETL` must exactly equal
the sampling mask's total sample count** (asserted at the top of each) —
`load_params` raises (`_n_shots`) when `floor(Ny*Nz/R)` is not a multiple of
`ETL`, naming values that are.

### RF excitation: fat-sat and water excitation

- **Fat-sat RF pulse**: a 90° min-phase SLR pulse, like the MATLAB
  original's `toppe.utils.rf.makeslr`, designed by `lib/slr.py` (a
  scipy-only port of sigpy's `dzrf` 'ex' path, vendored rather than adding
  sigpy to the sequence side, like `sample/pd_sample.py`). Its parameters
  are *not* the original's: TBW 2 over 6 ms instead of TBW 3 over 4 ms, so
  the stop band covers in-object water (−200..+150 Hz). The fat-sat plays
  every shot, and any water it tips becomes coherence the random spoilers
  refocus differently each frame: the port's earlier pypulseq Gaussian
  tipped on-resonance water 26° and was the main source of temporal
  fluctuation in static scans (`docs/review-findings.md` item 255). Check
  any parameter change with `lib/make_fatsat_rf.py`'s `flip_profile` (a
  Bloch simulation); `tests/test_make_fatsat_rf.py` guards the default.
- **Water excitation** (`params.excitation = 'water'`, the default since
  2026-09-30; `'fatsat'` remains available): `lib/make_water_excitation.py`, a slab-selective binomial
  1-3-3-1 train (Hanning sinc subpulses, TBW 8, spaced half a fat period,
  1.12 ms at 3 T) replacing both the fat-sat block and its crusher in
  ArbEPI/EPIcal, via `lib/make_excitation_pulse.py`'s
  `make_excitation_from_params`. Design choices, all Bloch-simulated over
  slab position x frequency (`lib/bloch.py`, validated on the sinc
  excitation): **monopolar** lobes with triangular rewinders, not bipolar --
  bipolar lobes alternate the fat chemical-shift displacement between
  subpulses, leaving ~4° of fat (~24% of the water flip) in a band at each
  slab edge, independent of subpulse TBW; each rewinder is centered between
  subpulse centers so the gradient moment from `rf.center` (the train's
  weighted center, which anchors TE and the saved echo times) to the
  rephaser's end is zero, which pypulseq's `calculate_kspace` needs; one RF
  event for the whole train, so GE's RF dead time/ringdown are paid once;
  Hanning apodization (unapodized TBW 8 overshoots the slab profile 16%).
  Cost: water off resonance gets cos³(π f τ) of the flip (0.64 at −150 Hz).
  Saves 8.0 ms of per-shot min TR on the default protocol (7.3 ms on the
  2026-09 R=6/ETL=60 one), adds 1.1 ms to min TE; switching the default
  back to `'fatsat'` needs `volume_tr` >= 0.586 s. `scan_info.mat` records the mode as `water_excitation` (0/1).
  `tests/test_make_water_excitation.py` guards the profile;
  `tests/test_trajectory_matches_schedule.py` runs its sequence checks in
  both modes.

### PNS findings on the POPE readout

**PNS finding history (resolved 2026-08-27; kept because the numbers below
are cited elsewhere)**: `params.py`'s `PNSwt` default was `[0, 0, 0]` for
the entire lifetime of this port until 2026-08, which meant PNS was never
actually evaluated in any `--ge` run to date -- weight zero makes
`pge2.pns`'s per-channel contribution zero regardless of the real
waveform, and MATLAB's `checksegment.m` really does *throw* on PNS > 80%
(`../PulCeq/matlab/+pge2/checksegment.m`). With the IEC
60601-2-33:2022-recommended `wt = [0.8, 1.0, 0.7]` the original
full-hardware-slew sequences measured `EPIcal` 113.2%, `ArbEPI` 114.7%,
`GRE` 100.6% (on GE_UHP); an interim symmetric derate to 100 T/m/s
(hardcoded in the sequence files at the time) brought ArbEPI to ~84.3% --
still over the 80% normal-mode line. The resolution is the POPE
asymmetric readout (see `lib/make_readout_grads.py`'s paragraph above)
plus an empirical slew sweep (2026-08-27, ~600 rise/fall/blip candidates,
full-dims worst-frame ArbEPI builds scored by `ge/pns.py`'s RSS-combined
total, on the protocol shipped at the time: 0.9 mm, 240x240x45, R=9,
TE 34.9 ms): the defaults it produced
(`slew_derate=100`, `ro_slew_rise=100`, `ro_slew_fall=120`,
`blip_slew=105`; since re-swept, see below) measured **79.8% peak on the full ArbEPI build (GE_MR750,
seed=0) at min TE 34.86 ms**, vs 77.4% at min TE ~35.8 ms for the
symmetric-100 design through the same code -- POPE spends ~2.4% of PNS
margin to shorten TE by ~0.9 ms. `blip_slew=105` was a deliberate
ride-the-line choice (explicit user decision) leaving only ~0.2% margin
to the 80% limit on that protocol (`blip_slew=100` measured 78.3% at min
TE 35.10 ms). The 2026-09-15 switch to a 2.4 mm, 90x90x60, R=6, ETL=60,
TE 30 ms protocol (`946aeeb`) kept these slews without re-sweeping, and
ArbEPI peaked around 70% there. **Re-swept 2026-09-30** for the current
default protocol (same 2.4 mm 90x90x60, now R=10, ETL=54, water
excitation, 2-6 cycles/voxel spoilers; explicit user request: fastest
volume TR within PNS limits): ~9000 rise/fall/blip/`slew_derate`
candidates, each a worst-frame ArbEPI build with every shot's spoiler
forced to `spoil_cycles_max` (so the unseeded spoiler draws can't push a
real build above the swept number; the 2-frame worst-case build matched a
full 111-frame build to 0.1 points once the spoiler was forced), scored
by whole-sequence RSS PNS, objective shortest per-shot min TR at <= 79%.
Result: `slew_derate=120`, rise/fall/blip 155/190/200 -- echo spacing
680 -> 576 us, per-shot min TR 53.40 -> 50.52 ms (volume TR 0.506 s),
78.9% on the full 119-frame build. Findings: the readout sets the
peak, not the spoiler, up to `slew_derate` ~120; past that, the
post-readout spoiler takes over (125 -> 79.45%, 150 -> 87.7%) for only
tens of microseconds of TR; and `blip_slew` now sits at the hardware max
without being the limiter. Two sweep lessons worth keeping: (a) the
per-channel PNS maxima are badly misleading here -- the y/z blips play
centered on the kx turnaround, exactly where the readout fall ramp ends,
so aggressive fall/blip slews RSS-combine into a 3-channel hotspot (e.g.
rise/fall/blip 95/200/170 looks fine per-channel but totals 106%), which
is why the tuned fall/rise ratio is far milder than the POPE paper's
hardware-limit fall; (b) on that 240x240x45 protocol, a prescribed TE of
30 ms (a considered target) was unreachable under 80% -- every swept config at min TE <= 35.2 ms exceeded
the line, ~33 ms costs >85%, and ~30 ms well over 100%.
`test_arbepi_default_params_peak_pns_under_normal_mode_limit`
(tests/test_ge_check.py) now regression-guards the <80% property on every
test run, and `plot/compare_readout_pns.py` (`uv run python -m
plot.compare_readout_pns`) rebuilds the symmetric-vs-POPE comparison
-- two full ArbEPI sequences from the same seed=0 masks and identical
nominal parameters, per-variant PNS-over-one-TR figures plus a combined
overlay (`output/compare_pope/`), and a printed table (peak PNS, echo
spacing, realized TE). PNS remains scan-context-dependent: these numbers
are for `PNSwt = [0.8, 1.0, 0.7]` on GE_MR750 with the seed=0 mask of the
240x240x45 protocol, and
any change to scanner, mask seed, `R`/`ETL`, or resolution needs the
check re-run (the regression test and `main.py --ge` both do).

**Investigated and closed (2026-09-03): the POPE paper's *adaptive*
ramp (hardware-max slew until predicted PNS hits 99%, then throttle to a
constant "steady-state" slew for the rest of the ramp) does not help
here, and should not be retried without addressing the reason below
first.** The paper's own description (Methods, Fig. 2B) is a genuinely
different design from what this repo implements: `lib/make_readout_grads.py`
throttles the *entire* rise ramp to one constant slew
(`ro_slew_rise`, 100 at the time, 155 since 2026-09-30), whereas the paper only throttles the *tail* of the
ramp and lets the early part run at full hardware slew (250 T/m/s on
their Siemens system) -- worth trying since a nerve-integration PNS
kernel weights recent slew history much more than distant history, so
front-loading fast slew where it's furthest from the instant being
evaluated should, naively, lower PNS at that instant. A prototype tested
this directly against the real PNS model: took the actual full-dims
seed=0 `ArbEPI` build at the params shipped then (240x240x45, R=9;
rise=100, fall=120, blip=105, baseline peak PNS 78.9%, matching the 79.84% figure above), located every
one of the 1200 real rise ramps in the sampled `gx` waveform (uniformly
496us/124 samples, confirmed by `diff(gx)/dt`), and replaced each one --
at *fixed total duration and fixed endpoints*, so nothing downstream
(flat top, fall, blips) retimes -- with a two-piece ramp: GE_MR750's
200 T/m/s hardware-max slew for a leading fraction tau, then whatever
constant slew finishes the same delta-G in the remainder, i.e. exactly
the paper's shape. Result: peak PNS (evaluated as the true global max
over the whole sequence via `ge/pns.py`'s real IEC 60601-2-33 model, not
just at the original ramp-end instant) **increases monotonically for
every tau > 0 tested**, with no minimum away from tau=0 -- +0.16pp at
tau=25us, +0.33pp at 50us, a sharp knee to +11.3pp by 100us, +35pp by
200us. Mechanism: the naive "recent slew dominates" intuition is correct
*at the original evaluation instant*, but it says nothing about the rest
of the timeline -- concentrating any nontrivial duration of 200 T/m/s
slew creates a *new* competing PNS peak right at the end of that burst,
and in this repo's train that new peak wins immediately. The reason it
wins so fast is timing density: `chronaxie` (334us, GE_MR750) is
comparable to or longer than the entire rise/fall/blip cycle here (rise
496us ~= 1.5 chronaxie, fall 416us ~= 1.25 chronaxie, separated by only a
~54-58us blip window) -- there is no PNS-quiet stretch within one cycle
long enough to hide a hardware-max burst without it landing immediately
next to the already-hot fall+blip turnaround (the same RSS-hotspot
coupling the sweep lessons above already document). This is the likely
resolution of the discrepancy between this repo's own POPE gain (~3%
echo-spacing reduction, symmetric-100 1108us -> POPE 1076us) and the
paper's headlined 7-38.8% (their Fig. 2E, resolution-dependent): their
benefit comes from long flat-tops/readouts relative to ramp duration and
chronaxie, which this repo's ETL=60 tightly-packed 3D-EPI train does not
have. **Conclusion: do not implement the adaptive/bang-then-throttle
ramp shape as a standalone change** -- it is strictly worse than the
current constant-slew rise in this design's PNS/timing regime, not just
unproven. It could conceivably become viable if the cycle geometry
changes enough to open up a genuine quiet stretch (materially longer
flat top/lower ETL, or a much shorter chronaxie scanner profile) --
re-run this same prototype methodology against the real `ge/pns.py`
model and real generated sequence before trying again, rather than
re-deriving it from the paper's numbers alone, since those numbers come
from a different PNS model (Siemens SAFE) and a different timing regime.
