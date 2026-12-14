# CLAUDE.md: `sequences/`

Design notes for `sequences/`, loaded when working in this folder. The documentation
site shows these sections by heading (`docs/design_*.md`), so keep the headings
in step with those markers. Repository-wide rules are in the root `CLAUDE.md`.

### Data flow

```
params.py (load_params())  ──►  resolve_omegas(params)  ──►  omegas (Ny×Nz×Nframes bool)
                                                                        │
                                                                        ▼
                                                          sequences/ArbEPI.generate_arbepi(omegas, params)
                                                            │  mask2epi_{laminar,radial}() called per
                                                            │  frame (params.epi_trajectory selects)
                                                            │  schedules: Nframes×Nshots×ETL×3
                                                            │  (ky, kz, echo time), kxo/kxe, and a scan-
                                                            │  scalar snapshot all saved to
                                                            │  output/scan_info.mat
                                                            ▼
                                          sequences/EPIcal.generate_epical() / sequences/noise.generate_noise()
                                          ← both load scan_info.mat, so must run after generate_arbepi
```

`sequences/deGRE.generate_degre()` (deGRE: dual-echo GRE, written as
`deGRE.seq` -- coil sensitivity maps + B0 field map, see that module's
docstring) doesn't *need* `scan_info.mat` to run (it can be called
standalone), but does patch its `TE_degre` field with the realized
(not prescribed) echo-time pair when the file already exists, since
`main.py`'s call order always runs `generate_arbepi` first -- see
`docs/review-findings.md` item 62 for why the realized pair, not
`params.TE_degre`, is what needs to reach `b0map.jl`'s ΔTE scaling.
Its defaults (2026-09-30): 3 mm isotropic, FOV >= the EPI's on every
axis (whole deGRE voxels, rounded up; z +4 mm per side -- preprocessing
crops any axis, see `grid_resize.py`), `TE_degre` = [1, 2]/f_fat (fat and water in phase at both
echoes, as in writeB0.m), `TR_degre` 5.70 ms (the measured minimum; the
old 8 ms paid for 2 mm and a +0.8 ms TE offset), Ernst flip. Its
prephasers stretch to fill echo 0's TE padding rather than using a fixed
duration -- free, since TE is fixed, and it lowers PNS (85.5% -> 79.2%
at `slew_degre=175`).

`sequences/meGRE.py` is a **prototype, selected with `main.py --gre megre`**
(default stays `degre`; not in `params.py`; 2026-10-11, user request after a
collaborator's question: a monopolar multi-echo 3D GRE giving B0, R2\* and
coil maps within 5 min). It defaults to **20 echoes (267 s)** for the first
human scan, whose purpose is to measure how many echoes are really needed:
`PreprocessConfig.gre_n_echoes` / `batch_preprocess --gre-n-echoes K` fits
B0 and R2\* from only the first K echoes (use one `--outdir` per K; the
`degre/img_echoes` QA volume keeps all of them). It patches `scan_info.mat`'s
`*_degre` keys (geometry, realized TE/TR/flip, dwell, `n_echoes_degre`) the
way deGRE patches `TE_degre`, so `preprocess/` reads it unchanged; output is
`meGRE.seq`/`.pge`. Its
resolution and FOV default to the EPI's (`params.res`/`params.fov`: 2.4 mm,
216 x 216 x 144 mm), so the maps need no resize. One excitation reads out
`n_echoes` flyback-monopolar lobes at TE_n = n / f_fat (2.236 ms, the 4 us
raster multiple), so fat is in phase at every echo and there is no odd/even
correction; the 90-sample readout is stretched to half the spacing (12 us
dwell, 926 Hz/px, 9 mT/m) instead of deGRE's 4 us. Timing (GE_MR750, PNSwt
[0.8, 1.0, 0.7], whole sequence, `python -m sequences.meGRE --echoes ...
--pns`): TR = 2.236 x n + 2.4 ms and scan time = 5670 shots x TR (2 dummy
z-loops and the iZ = 0 gain-cal block included), so it is the *last TE*, not
the echo count, that costs time: 6 echoes 90 s, 8: 115 s,
12: 166 s, 16: 217 s, 20: 267 s (the default), 24: 318 s. Peak PNS is 51.8% at any echo
count with the spoiler at 70 T/m/s; at `slew_degre`=175 the x spoiler ramp is
the peak (84%), as in deGRE, and the readout train alone is 42%.
**How many echoes (user question, "do we need 20?"): fewer would do in
thermal-noise terms, but 20 is acquired to find out on real data.** Thermal-noise
Cramer-Rao bound per voxel (`precision_estimate`, SNR scaled from
`simulate_fmri/session.py`'s THERMAL_NOISE calibration, good to ~30%; T2\*
47 ms): sd of R2\* 0.60/s at 6 echoes, 0.36 at 8, 0.18 at 12, 0.08 at 20;
B0 0.1 Hz at 6 echoes -- twice that at half the SNR. Echo-1 SNR is 2.3x the
current 3 mm deGRE's at 8 echoes. So late echoes buy no precision
that is needed; what they would still buy is *coverage*: the EPI's echo
times span ~15-46 ms, and 8 echoes reach 17.9 ms, so R2\* at the EPI's TE is an
extrapolation that assumes mono-exponential decay (intravoxel dephasing near
the sinuses violates it) -- 12-14 echoes (166-191 s) reach the EPI's nominal
30 ms if real data show that matters. Its ADC layout (gain-cal block of Ny x
n_echoes readouts, then echo-fastest, iY, iZ) is what
`preprocess.unflatten_gre_echoes` already reads, and `r2star.fit_r2star`
fits every echo. Not done: `params.py` fields (the geometry is a
`generate_megre` argument defaulting to the EPI's), validation of the
B0/R2\* maps from a real 20-echo scan, and `simulate_fmri/` has not been run
on a meGRE scan_info. `tests/test_megre.py` reads the trajectory and echo times back out of
the assembled sequence.

### `sequences/`: EPIcal and timing failures

**`sequences/EPIcal.py`** mirrors `sequences/ArbEPI.py`'s gradient design
exactly (same readout-grads/derated-sys construction, via
`lib/readout_from_params.py` -- the single source of truth for
`params.slew_derate`/`ro_slew_rise`/`ro_slew_fall`/`blip_slew`, replacing
three formerly hand-copied `sys.max_slew = 100 * sys.gamma` derates; the
trajectory tests use the same factory) but sets all blip scale factors to
0, so it acquires unencoded lines at k-space center for EPI ghost
correction. Its `gx_pre` must carry the same `rg.gx_pre_scale` factor as
ArbEPI's (enforced by `test_arbepi_kxoe_matches_epical`). Its dummy
(ADC-off) shots are not a parameter of their own: it plays
`Params.n_dummy_shots` (`round(discard_duration / TR)`) of them, the same warm-up
ArbEPI acquires and discards (`Params.Ndummyshots` was removed
2026-10-06; it was that same value stored as a field, which went stale
under `dataclasses.replace(discard_duration=...)`). Likewise `n_frames_discard`
is the `params.py` setting (`discard_duration = n_frames_discard * volume_tr`),
read back by the `Params.n_frames_discard` property, never stored.

**A failed `seq.check_timing()` writes nothing** (2026-12-02, user decision):
`lib/seq_io.finalize_sequence` raises `TimingCheckError`, which carries the
sequence (`e.seq`) and the report; `plot.plotting.plot_timing_error` draws the
first failing block, and `main.py` saves that plot as
`output/<name>_timing_error.png` before exiting. `write=False` still only returns
the verdict.
