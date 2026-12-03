# Glossary

Terms used throughout the guides, grouped by where they appear.

## Acquisition

```{glossary}
shot
  One RF excitation followed by one echo train. A volume is built from
  `Nshots` shots, and the per-shot repetition time is `TR = volume_tr / Nshots`.

echo train, ETL
  The readout lines acquired after one excitation. `ETL` (echo train length)
  is how many; each echo sits at its own `(ky, kz)` location, reached by small
  phase-encode gradient pulses between readouts.

blip
  The small phase-encode gradient pulse between two consecutive readout lines
  that steps `(ky, kz)` to the next sample of the echo train.

frame, volume
  One complete acquisition of all `Nshots`. A scan is `Nframes` frames, each
  with its own sampling mask, taking `volume_tr` seconds.

volume TR, per-shot TR
  `volume_tr` is the time between frames, what an fMRI analysis calls the TR.
  `TR = volume_tr / Nshots` is the time between excitations.

`<seq>`, `<datdir>`
  The name you give one EPI run, shared by its archives and `seqs/<seq>/`
  folder, and the session folder that holds them. See {doc}`session`.

sampling mask, omegas
  The `(Ny, Nz)` boolean pattern of phase-encode locations acquired in a frame.
  `omegas` is the stack over frames, `(Ny, Nz, Nframes)`.

R, acceleration
  The factor by which the `(ky, kz)` plane is undersampled. A frame has
  `floor(Ny*Nz/R)` samples, which must be a multiple of `ETL`; `Nshots` is the quotient.

schedule
  For every frame, shot and echo, the `(ky, kz)` index pair and echo time.
  Saved in `scan_info.mat` as `schedules`, shape `Nframes x Nshots x ETL x 3`.

laminar, radial
  The two ways `lib/mask2epi.py` partitions a mask into echo trains. Laminar
  keeps `ky` non-decreasing along a train; radial gives every shot a spoke
  through k-space center. See {doc}`mask2epi`.

TE (nominal), echo offset
  The prescribed echo time. It is anchored at the readout's true `kx = 0`
  crossing, which for the radial ordering is echo index `(ETL - 1) // 2`.

fat-sat, water excitation
  Two fat-suppression modes (`params.excitation`): a fat-saturation pulse and
  crusher before a slab-selective excitation, or a binomial 1-3-3-1 water
  excitation that replaces both.
```

## The four sequences

```{glossary}
deGRE
  The dual-echo gradient-echo scan (`deGRE.seq`) that provides coil
  compression, sensitivity maps, the B0 field map and R2\*.

EPIcal
  The calibration scan (`EPIcal.seq`): the EPI readout with all blips off, so it
  acquires unencoded lines at k-space center for ghost correction.

noise scan
  The receive-only scan (`noise.seq`) whose covariance gives the whitening
  matrix.

scan_info.mat
  The HDF5 (v7.3) file written by `ArbEPI` holding the schedule, the odd/even
  k-space trajectories (`kxo`, `kxe`) and the scan scalars that preprocessing
  needs.

.seq, .pge
  `.seq` is the vendor-neutral Pulseq sequence file. `.pge` is the file the GE
  scanner runs, produced from it by `ge/`.
```

## Hardware limits

```{glossary}
PNS
  Peripheral nerve stimulation: the physiological limit on how fast and how
  often the gradients may switch. `ge/pns.py` implements GE's IEC 60601-2-33
  model. `main.py --ge` warns above 80% of the limit (over normal mode; the
  scanner may refuse it) and fails above 100%.

POPE
  "PNS Optimized Pulses for EPI": an asymmetric readout trapezoid with a
  throttled rising slew and a faster falling slew, because predicted PNS peaks
  at the end of each sustained slew event. See {doc}`design_sequences`.

acoustics
  The gradient waveform's energy in the scanner's mechanically resonant
  frequency bands. Over its threshold it warns but does not block an export.
```

## Preprocessing and reconstruction

```{glossary}
whitening
  Multiplying coil data by $W$ so receive noise is unit-variance and
  uncorrelated across coils. Mandatory whenever a noise scan exists.

odd/even (Nyquist ghost) correction
  A phase applied to alternate echoes to remove the ghost caused by the
  readout's alternating polarity, estimated from `EPIcal`.

ramp sampling, gridding
  The ADC samples while the readout gradient ramps, so samples are not
  uniform in `kx`; gridding resamples them onto a Cartesian grid.

zero-filled k-space
  The full `(Nx, Ny, Nz)` grid of a frame with zeros where it was not sampled.

noise variance (`noise_var`)
  The thermal-noise variance of a preprocessed k-space sample, about 1 after
  whitening. `recon.sense` divides the data by its square root.

GCC, virtual coils
  Geometric coil compression: a per-position linear combination of the
  physical coils into fewer virtual coils, with a controlled signal loss.

sensitivity maps (smaps)
  Each coil's spatial sensitivity, estimated by ESPIRiT from the deGRE.

B0 map, off-resonance
  The static field deviation $\Delta f(r)$ in Hz, from the deGRE's two echoes.
  It shifts and blurs EPI, so reconstruction models it.

R2\*
  The transverse relaxation rate, as a magnitude decay along the echo train.

time segmentation
  Approximating the per-sample off-resonance phase with $L$ phased copies of
  the image, combined with interpolation weights. See {doc}`recon`.

MSLR
  Multi-scale low-rank reconstruction (`--reg mslr`): the image is a sum of
  components, each low rank over patches of one size.

scale, component
  One of the components of an MSLR reconstruction (`scale0`, `scale1`, ... in
  `analyze/`, in the order of `recon.sense --patch`).

cycle spinning
  Shifting the patch grid by a random offset every iteration, so that
  non-overlapping patches leave no block pattern.

motion correction, MCFLIRT
  Rigid-body (three rotations, three translations) registration of every frame
  to a reference frame, `postprocess/`. MCFLIRT is FSL's tool for it; the
  middle frame is its default reference. See {doc}`postprocess`.

brain mask
  Binary mask of the brain voxels. `postprocess/` estimates it with FSL's `bet`
  on the T1-weighted deGRE (the EPI mean has no skull contrast), registers the
  deGRE to the corrected series' mean with `flirt`, and zeroes the series
  outside it. See {doc}`postprocess`.

framewise displacement (FD)
  Per-frame head motion summary: the summed absolute change in the six
  motion parameters from the previous frame, rotations scaled by a 50 mm head
  radius (Power et al. 2012).

PDHG, POGM, CG
  The solvers: primal-dual hybrid gradient (wavelet + TV), proximal optimized
  gradient method (low rank), and conjugate gradient (no regularizer).
```

## Analysis

```{glossary}
GLM, design matrix, contrast
  The general linear model fit to every voxel: its columns are the task
  regressors, slow drifts (DCT cosines) and a constant; the contrast picks the
  combination that is tested.

canonical HRF
  SPM's hemodynamic response function (peak at 5 s, undershoot at 15 s), convolved
  with the task blocks to make the regressor.

t, z, dof
  The t-score of the contrast, the z-score with the same tail probability, and
  the degrees of freedom (frames minus design columns).

AR(1), prewhitening, rho
  Residuals of neighboring frames are correlated. `analyze/` estimates one
  lag-1 autocorrelation `rho` over the brain and whitens with it, as SPM does.

percent signal change (psc)
  The contrast's coefficient as a percentage of the voxel's mean signal. The
  regressor reaches about 1 in a long block.

FDR
  False discovery rate (Benjamini-Hochberg): the threshold at which about 5% of
  the voxels called active are expected to be false.

truth file
  A file with a `truth` group (true mean image, regions, time courses) that
  `analyze.score` compares a reconstruction with. `simulate_fmri/` writes it.
```
