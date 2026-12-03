"""Simulate a scan session as raw data, for preprocess/ and recon/ to process.

simulate_session writes what a scan leaves behind, in the layout preprocess/
reads:

    <outdir>/scanarchives/<name>_noise.h5   noise scan
    <outdir>/scanarchives/<name>_cal.h5     EPIcal: blip-free echo trains
    <outdir>/scanarchives/<name>_epi.h5     ArbEPI: the fMRI run
    <outdir>/scanarchives/gre.h5            deGRE: dual-echo 3D GRE
    <outdir>/seqs/<name>/scan_info.mat      the sequence's own record
    <outdir>/<name>_truth.h5                what the simulation knows

The archives hold ADC readouts in acquisition order (preprocess.utils'
simulated-archive format, read by the same ArchiveReader as GE ScanArchives),
so

    python -m preprocess.batch_preprocess <outdir> <name>
    python -m recon.sense <outdir> <name> --reg ... --B0
    python -m analyze.score <outdir>/<name>_truth.h5 <recon>.h5

run the real pipeline end to end: noise whitening, readout-delay and odd/even
calibration, ramp-sample gridding, coil compression, ESPIRiT maps, the B0 and
R2* maps, and a B0-corrected reconstruction, each against a known answer.

What goes into the data (forward.py has the signal equation):

- the phantom on a grid finer than the acquisition's (grid_factor), with a
  susceptibility-derived field map (b0.py), T2* decay, and the slab profile;
- 32 loop coils (coils.py) and thermal noise with a coil covariance, at a
  level calibrated on a real head scan (THERMAL_NOISE);
- ramp-sampled readouts on scan_info.mat's kxo/kxe, played with a readout
  delay and an odd/even phase offset that drifts along the echo train;
- BOLD activation as a change of R2* (so it grows with echo time): by default
  a visual-motor block task (task.py), 20 s of flashing checkerboard and
  two-handed finger tapping then 20 s of rest, driving the visual (occipital)
  cortex and both hand motor areas, each responding with the canonical HRF
  after its own delay, at 3% of the signal; and physiological noise
  (physio.py). All updated at every excitation.
- optionally (SessionConfig.approach_to_steady_state), the approach to steady
  state of a run that starts from fully relaxed magnetization (transient.py);
  by default every excitation is at steady state.

The phantom (BrainWeb tissue maps, or an analytic one) is phantom.py's.
"""

from __future__ import annotations

import math
import os
import shutil
from dataclasses import dataclass, field

import h5py
import numpy as np
import torch
from numpy.typing import NDArray
from scipy.special import erf

from preprocess.utils import SIM_DATASET, create_simulated_archive, write_simulated_archive

from . import b0 as b0_model
from .coils import coil_maps, noise_covariance
from .forward import (
    Grid,
    Mode,
    Spins,
    band_limited,
    default_device,
    epi_readout,
    epi_readouts,
    gre_kspace,
)
from .phantom import Anatomy, Prop, brainweb_anatomy, ellipsoid_anatomy, ellipsoid_mask, place_fov
from .physio import PhysioConfig, physio
from .protocol import load_protocol
from .task import MOTOR_DELAY_S, VISUAL_DELAY_S, block_paradigm, bold_response
from .transient import transient_modes

# Thermal noise: the standard deviation of a raw ADC sample of one coil is
#   noise * THERMAL_NOISE / (voxel volume [mm^3] * sqrt(N voxels * dwell [s]))
# in the units of forward.py's signal (magnetization per unit proton density,
# orthonormal FFT), which is how thermal noise scales with a protocol: SNR of a
# fully sampled volume goes as voxel volume * sqrt(total sampling time).
# Calibrated on a 3 T, 32-channel head session (20260922xiaokai): its deGRE's
# coil-combined image is 56 times its background noise at 2 mm (TE 3 ms),
# which by the same scaling is an SNR of about 115 for a fully sampled volume
# of the default 2.4 mm ArbEPI protocol (TE 30 ms). Good to perhaps 30%.
THERMAL_NOISE = 0.0125

FAT_HZ_PER_T = 3.5e-6 * b0_model.GAMMA_BAR_HZ_PER_T  # fat-water shift, for water excitation


@dataclass(frozen=True)
class Activation:
    """One region's response to a block task: the gray matter inside
    Anatomy.rois[region] ('occipital' and 'motor' on both phantoms) changes its
    signal by `amplitude` times task.bold_response, the canonical HRF convolved
    with a paradigm that is +1 during the task and -1 during rest, `delay`
    seconds late. Scored by analyze.score as 'block_<region>'.

    amplitude is the response's largest excursion from the time average, as a
    fraction of the T2*-weighted signal at the nominal TE, in the region's
    median activated voxel: analyze.score's `amp`, the peak change of a
    zero-mean waveform scaled to peak 1 (voxels with less of the activated gray
    matter in them change less, pure ones more). The signal therefore swings
    about +-amplitude: 2 x amplitude from trough to peak. It is produced as a
    change of R2*, which the simulation derives.
    """

    region: str = 'occipital'
    task_s: float = 20.0  # s, duration of each task block
    rest_s: float = 20.0  # s, rest after each block
    onset: float = 0.0  # s, start of the first task block
    delay: float = 0.0  # s, haemodynamic delay on top of the canonical HRF's
    amplitude: float = 0.03
    n_cycles: int | None = None  # None = until the run ends


# A visual-motor block task: a flashing checkerboard and finger tapping with
# both hands for 20 s, rest for 20 s. Delays: task.py.
DEFAULT_ACTIVATIONS = (
    Activation('occipital', delay=VISUAL_DELAY_S),
    Activation('motor', delay=MOTOR_DELAY_S),
)

# A T1-weighted anatomical image to lay activation maps over: a spoiled
# gradient echo at this TR and flip angle (white matter brightest, CSF dark).
T1W_TR_S, T1W_FLIP_DEG = 0.020, 25.0


@dataclass
class SessionConfig:
    """What to put into the simulated session. The defaults describe a
    realistic 3 T head scan; each effect can be switched off on its own."""

    grid_factor: int = 2  # spins per voxel per axis, EPI
    degre_grid_factor: int | None = None  # deGRE; None = spins about 1 mm apart
    n_coils: int = 32
    coils_per_ring: int = 8
    b0_scale: float = 1.0  # multiplies the field map; 0 = a uniform field
    shim_order: int = 1  # spherical-harmonic order removed over the brain
    delay: float = -0.3  # readout delay, samples (preprocess calibrates it)
    oe_phase: tuple[float, float] = (-0.25, -0.32)  # odd/even phase, first and last echo pair, rad
    oe_linear: float = 0.0  # odd/even linear phase, rad/FOV, on top of the delay's
    noise: float = 1.0  # multiplies THERMAL_NOISE; 0 = noise-free
    noise_gain_spread: float = 0.06
    noise_correlation: float = 0.02
    physio: PhysioConfig | None = field(default_factory=PhysioConfig)  # None = off
    activation: bool = True  # False = a resting brain
    activations: tuple[Activation, ...] = DEFAULT_ACTIVATIONS  # one per region
    slab_tbw: float = 8.0  # sets the width of the slab profile's edges
    readout_order: int = 2  # Taylor order of the evolution during a readout
    # True: the run starts from fully relaxed magnetization and approaches the spoiled
    # steady state over its first excitations (transient.py); False: steady state throughout
    approach_to_steady_state: bool = False
    seed: int = 0


def steady_state(alpha: torch.Tensor, tr_s: float, t1_s: float) -> torch.Tensor:
    """Spoiled gradient-echo transverse magnetization right after the pulse."""
    e1 = math.exp(-tr_s / t1_s)
    return torch.sin(alpha) * (1 - e1) / (1 - torch.cos(alpha) * e1)


def slab_profile(z_mm: NDArray, thickness_mm: float, tbw: float) -> NDArray[np.float64]:
    """Relative flip angle across a slab of the given thickness: 1 inside,
    falling to 0 over an edge whose 10-90% width is 1.5 * thickness / tbw
    (a windowed sinc)."""
    w = 1.5 * thickness_mm / tbw / 1.812
    return 0.5 * (erf((z_mm + thickness_mm / 2) / w) - erf((z_mm - thickness_mm / 2) / w))


def gridding_noise_gain(kx: NDArray, nx: int, fov_x: float) -> float:
    """Variance of a gridded Cartesian kx sample per unit variance of the raw
    ramp samples, for preprocess/epi_gridding.py's density-compensated adjoint
    (dcf = |diff(kx)| / max, then / nx): the mean over output samples."""
    dcf = np.append(np.abs(np.diff(kx)), 0.0)
    dcf = dcf / dcf.max()
    x = (np.arange(nx) - nx // 2) * fov_x / nx
    k_out = (np.arange(nx) - nx // 2) / fov_x
    g = (np.exp(2j * np.pi * (kx[None, :, None] - k_out[:, None, None]) * x[None, None, :])
         .sum(-1) * dcf[None, :] / nx)
    return float((np.abs(g) ** 2).sum(axis=1).mean())


@dataclass
class _Scan:
    """One scan's spins and what was used to build them."""

    grid: Grid
    spins: Spins
    tissues: dict[str, torch.Tensor]
    affine: NDArray  # fine grid, voxel-to-world mm
    labels: tuple[str, ...]
    flip: torch.Tensor  # (X, Y, Z) flip angle of the spins, rad


def _build_scan(
    anatomy: Anatomy,
    b0_head: NDArray | None,
    grid: Grid,
    iso_mm: NDArray,
    flip_deg: float,
    tr_s: float,
    slab_mm: float,
    cfg: SessionConfig,
    device,
    k_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    water_excitation: bool = False,
    field_strength_t: float = 3.0,
) -> _Scan:
    """The phantom as one scan sees it, on that scan's fine grid."""
    res_mm = np.array(grid.res) * 1e3
    acq_affine = np.diag([*res_mm, 1.0])
    acq_affine[:3, 3] = iso_mm - (np.array(grid.shape) // 2) * res_mm
    affine = grid.fine_affine(acq_affine)
    fine = grid.fine_shape
    phantom = anatomy.phantom
    on_grid = phantom.resample(
        new_affine=affine.astype(np.float32), new_shape=fine, mode='constant')
    masks = torch.as_tensor(np.clip(on_grid.masks, 0, 1), dtype=torch.float32, device=device)
    labels = tuple(str(name) for name in phantom.labels)

    if b0_head is None:
        b0 = torch.zeros(fine, dtype=torch.float32, device=device)
    else:
        b0 = torch.as_tensor(
            b0_model.resample(b0_head, anatomy.head_affine, affine, fine), dtype=torch.float32,
            device=device,
        )

    coords_mm = [grid.coords(a) * 1e3 for a in range(3)]
    flip = math.radians(flip_deg) * torch.as_tensor(
        slab_profile(coords_mm[2], slab_mm, cfg.slab_tbw), dtype=torch.float32, device=device
    )[None, None, :] * torch.ones(fine, dtype=torch.float32, device=device)
    if water_excitation:
        # binomial 1-3-3-1: off-resonant water gets cos^3(pi f tau) of the flip
        tau = 1 / (2 * FAT_HZ_PER_T * field_strength_t)
        flip = flip * torch.cos(math.pi * b0 * tau) ** 3

    props = phantom.props
    mag = torch.stack([
        float(props[i, Prop.rho])
        * steady_state(flip, tr_s, float(props[i, Prop.T1]) / 1e3) * masks[i]
        for i in range(len(labels))
    ])
    r2s = torch.as_tensor(1e3 / props[:, Prop.T2s], dtype=torch.float32, device=device)

    smaps = coil_maps(coords_mm, cfg.n_coils, cfg.coils_per_ring)
    for a, off in enumerate(k_offset):
        if off:
            ramp = np.exp(-2j * np.pi * off * grid.coords(a) / grid.fov[a]).astype(np.complex64)
            smaps = smaps * ramp.reshape([-1 if i == a else 1 for i in range(3)])[None]
    spins = Spins(mag=mag, r2s=r2s, b0=b0, smaps=torch.as_tensor(smaps, device=device))
    return _Scan(grid, spins, dict(zip(labels, masks)), affine, labels, flip)


def t1w_image(scan: _Scan, props: NDArray) -> torch.Tensor:
    """A T1-weighted image of the scan's tissues on its fine grid: a spoiled
    gradient echo at T1W_TR_S and T1W_FLIP_DEG, uniform flip, no decay."""
    flip = torch.tensor(math.radians(T1W_FLIP_DEG))
    image = 0
    for i, label in enumerate(scan.labels):
        weight = float(props[i, Prop.rho]) * steady_state(
            flip, T1W_TR_S, float(props[i, Prop.T1]) / 1e3)
        image = image + float(weight) * scan.tissues[label]
    return image


def _block_average(x: torch.Tensor, g: int) -> torch.Tensor:
    """Mean over each acquisition voxel's g^3 fine voxels (last three axes)."""
    if g == 1:
        return x
    return torch.nn.functional.avg_pool3d(x[None, None].float(), g)[0, 0]


def _measured_field(spins: Spins, g: int) -> torch.Tensor:
    """The field a map of this scan can measure: the magnetization-weighted
    mean over each acquisition voxel's spins (0 where there are none). The
    plain mean would count the field in the air around the object."""
    weight = spins.mag.sum(0)
    total = _block_average(weight, g)
    mean = _block_average(spins.b0 * weight, g) / total.clamp_min(1e-12)
    return torch.where(total > 1e-6 * total.max(), mean, torch.zeros_like(mean))


def _copy_scan_info(src: str, dst: str, n_frames: int) -> None:
    """Copy scan_info.mat, keeping only the first n_frames frames of the
    per-frame arrays (hdf5storage stores them axis-reversed)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.samefile(src, dst):  # generated into the session folder
        with h5py.File(src, 'r') as f:
            if f['schedules'].shape[-1] != n_frames:
                raise ValueError(f'{src} is the session\'s own scan_info.mat: simulating only '
                                 f'{n_frames} frames would truncate it; use a copy elsewhere')
        return
    shutil.copyfile(src, dst)
    with h5py.File(dst, 'r+') as f:
        sched = f['schedules']
        if sched.shape[-1] == n_frames:
            return
        for key, axis in (('schedules', -1), ('parts', 0)):
            if key not in f:
                continue
            d = f[key]
            data = d[..., :n_frames] if axis == -1 else d[:n_frames]
            attrs = dict(d.attrs)
            del f[key]
            f.create_dataset(key, data=data)
            for k, v in attrs.items():
                f[key].attrs[k] = v


def simulate_session(
    scan_info: str,
    outdir: str,
    name: str = 'sim',
    *,
    anatomy: str | Anatomy = 'brainweb',
    cfg: SessionConfig | None = None,
    frames: int | None = None,
    fa_deg: float | None = None,
    device=None,
) -> dict[str, str]:
    """Simulate the session recorded in `scan_info` as raw data (see the
    module docstring). anatomy: 'brainweb', 'ellipsoid', or an Anatomy.
    frames: only the first N frames. Returns the paths written."""
    cfg = cfg or SessionConfig()
    device = torch.device(device) if device is not None else default_device()
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    protocol = load_protocol(scan_info, fa_deg=fa_deg, frames=frames)
    if protocol.kxo is None:
        raise ValueError('the raw-data simulation needs kxo/kxe from scan_info.mat')
    if isinstance(anatomy, str):
        makers = {'brainweb': brainweb_anatomy, 'ellipsoid': ellipsoid_anatomy}
        if anatomy not in makers:
            raise ValueError(f'anatomy={anatomy!r}, expected one of {sorted(makers)}')
        anatomy = makers[anatomy]()

    n_frames, n_shots, etl = protocol.n_frames, protocol.n_shots, protocol.etl
    n_exc = n_frames * n_shots
    nfid = len(protocol.kxo)
    shape = protocol.shape
    res_mm = np.array(protocol.res_mm)
    fov_m = tuple(f / 1e3 for f in protocol.fov_mm)
    te = protocol.te_ms / 1e3
    tr_shot = protocol.tr_shot_ms / 1e3
    slab_mm = 0.9 * protocol.fov_mm[2]  # lib/make_excitation_pulse.py, sequences/deGRE.py

    acq_affine = place_fov(anatomy.phantom, shape, tuple(res_mm)).affine.astype(np.float64)
    iso_mm = acq_affine[:3, 3] + (np.array(shape) // 2) * res_mm

    b0_head = None
    if cfg.b0_scale:
        b0_head = cfg.b0_scale * b0_model.head_field_hz(
            anatomy.head, anatomy.head_brain, anatomy.head_affine, anatomy.cavities,
            shim_order=cfg.shim_order,
        )

    def parity_offset(n: int) -> float:
        # the sequences step k as (i - N/2) dk; the DFT grid is (i - N//2) dk
        return n // 2 - n / 2

    # ---- the fMRI run and its calibration scan ----
    grid = Grid(shape, fov_m, cfg.grid_factor)
    scan = _build_scan(
        anatomy, b0_head, grid, iso_mm, protocol.fa_deg, tr_shot, slab_mm, cfg, device,
        k_offset=(0.0, parity_offset(shape[1]), parity_offset(shape[2])),
        water_excitation=protocol.water_excitation,
    )
    spins = scan.spins
    t_exc = np.arange(n_exc) * tr_shot

    # the noise-free image at TE on the acquisition grid, and where the tissue is
    x0c = band_limited(spins.image(te)[0], grid)
    x0_abs = x0c.abs()
    tissues_acq = torch.stack([_block_average(scan.tissues[lab], grid.g) for lab in scan.labels])
    full = tissues_acq.sum(0) >= 0.9
    brain = tissues_acq.sum(0) > 0.5
    denom = x0_abs.clamp_min(1e-12 * float(x0_abs.max())) ** 2

    def gain_of(mode: Mode, spins: Spins) -> torch.Tensor:
        """Fractional signal change at TE per unit of the mode's course. Zero
        outside the brain: x0 is band-limited, so it is nowhere exactly zero,
        and out there the ratio is ringing over ringing (it reached 4x the true
        activation on BrainWeb)."""
        return (x0c.conj() * band_limited(mode.image(spins, te), grid)).real / denom * brain

    modes: list[Mode] = []
    act_modes: list[Mode] = []
    act_gains: list[torch.Tensor] = []
    paradigms, responses, canonicals = [], [], []
    duration = n_frames * protocol.volume_tr_s
    if cfg.activation and 'gm' in scan.labels:
        gm_only = torch.tensor([1.0 if lab == 'gm' else 0.0 for lab in scan.labels])
        taken = np.zeros(grid.fine_shape, dtype=bool)
        t_signal = t_exc + te  # when each excitation's signal is acquired
        for act in cfg.activations:
            if act.region not in anatomy.rois:
                raise ValueError(f'no region {act.region!r} in this anatomy; it has '
                                 f'{sorted(anatomy.rois)}')
            if act.onset >= duration:  # negative: a block that began before the run
                raise ValueError(f'{act.region}: onset {act.onset} s is after the '
                                 f'{duration:.1f} s run')
            ellipsoids = anatomy.rois[act.region]
            ellipsoids = [ellipsoids] if isinstance(ellipsoids, dict) else list(ellipsoids)
            inside = np.zeros(grid.fine_shape, dtype=bool)
            for ellipsoid in ellipsoids:
                inside |= ellipsoid_mask(grid.fine_shape, scan.affine, **ellipsoid)
            if (inside & taken).any():
                raise ValueError(f'{act.region}: overlaps another activated region '
                                 '(one activation per region, and regions must be disjoint)')
            taken |= inside
            block = (act.task_s, act.rest_s, duration, act.onset)
            response = bold_response(t_signal, *block, delay=act.delay, n_cycles=act.n_cycles)
            mode = Mode('r2s', torch.as_tensor(inside, dtype=torch.float32, device=device),
                        np.zeros(n_exc), gm_only, name=f'block_{act.region}')
            # R2* change per unit response that gives `amplitude` in the median
            # activated voxel (the voxels at half the region's largest gain or more)
            gain = -gain_of(mode, spins)  # per unit DECREASE of R2*: positive
            if not full.any() or float(gain[full].max()) <= 0:
                raise ValueError(f'{act.region}: no gray matter of this region in the field of '
                                 'view')
            median_gain = float(gain[full & (gain >= 0.5 * float(gain[full].max()))].median())
            per_frame = response.reshape(n_frames, n_shots).mean(axis=1)
            excursion = float(np.abs(per_frame - per_frame.mean()).max())
            excursion = excursion if excursion > 1e-9 else 1.0  # a run with no change in it
            # relative to the time average, which the response's own mean shifts:
            # amplitude = k excursion gain / (1 + k mean gain), solved for k
            scale = act.amplitude / (
                median_gain * (excursion - act.amplitude * float(per_frame.mean())))
            mode.course = -scale * response
            act_modes.append(mode)
            act_gains.append(gain)
            paradigms.append(block_paradigm(t_signal, *block, n_cycles=act.n_cycles))
            responses.append(response)
            canonicals.append(bold_response(t_signal, *block, n_cycles=act.n_cycles))
        modes.extend(act_modes)
    frequency, courses = None, {}
    if cfg.physio is not None and cfg.physio.scale:
        p_modes, frequency, courses = physio(
            scan.tissues, grid.coords(2) * 1e3, tuple(res_mm / grid.g), t_exc, scan.labels,
            seed=cfg.seed + 1, cfg=cfg.physio,
        )
        modes += p_modes
    if cfg.approach_to_steady_state:
        props = anatomy.phantom.props
        present = np.array([bool(scan.tissues[lab].any()) for lab in scan.labels])
        t_modes = transient_modes(t_exc, tr_shot, scan.flip, props[:, Prop.T1] / 1e3,
                                  scan.labels, present)
        print(f'approach to steady state: {len(t_modes)} modes over '
              f'{int(present.sum())} tissues')
        modes += t_modes

    n_pairs = etl // 2
    readout = epi_readout(
        protocol.kxo, protocol.kxe, protocol.echo_times_ms / 1e3, protocol.adc_dwell_s, fov_m[0],
        delay=cfg.delay, a0=np.linspace(cfg.oe_phase[0], cfg.oe_phase[1], n_pairs),
        a1=cfg.oe_linear,
    )

    psi = noise_covariance(cfg.n_coils, rng, cfg.noise_gain_spread, cfg.noise_correlation)
    chol = torch.as_tensor(np.linalg.cholesky(psi), dtype=torch.complex64, device=device)
    voxel_mm3 = float(np.prod(res_mm))
    sigma = cfg.noise * THERMAL_NOISE / (
        voxel_mm3 * math.sqrt(math.prod(shape) * protocol.adc_dwell_s)
    )

    def noise(n: int, n_samples: int, std: float) -> torch.Tensor:
        """(n, Nc, n_samples) complex noise with covariance psi * std^2."""
        if std == 0:
            return torch.zeros(n, cfg.n_coils, n_samples, dtype=torch.complex64, device=device)
        z = torch.randn(n, cfg.n_coils, n_samples, 2, generator=gen, device=device)
        z = torch.view_as_complex(z) * (std / math.sqrt(2))
        return torch.einsum('cd,ndj->ncj', chol, z)

    arch = os.path.join(outdir, 'scanarchives')
    paths = {
        'datdir': outdir,
        'epi': os.path.join(arch, f'{name}_epi.h5'),
        'cal': os.path.join(arch, f'{name}_cal.h5'),
        'noise': os.path.join(arch, f'{name}_noise.h5'),
        'gre': os.path.join(arch, 'gre.h5'),
        'scan_info': os.path.join(outdir, 'seqs', name, 'scan_info.mat'),
        'truth': os.path.join(outdir, f'{name}_truth.h5'),
    }
    print(
        f'{n_frames} frames x {n_shots} shots x {etl} echoes of {nfid} samples, '
        f'{shape} at {tuple(round(float(r), 2) for r in res_mm)} mm, '
        f'R = {protocol.acceleration:.1f}; '
        f'{cfg.n_coils} coils, spins on a {grid.fine_shape} grid, {device}'
    )
    with create_simulated_archive(paths['epi'], n_exc * etl, cfg.n_coils, nfid,
                                  scan='ArbEPI') as f:
        dset = f[SIM_DATASET]

        def sink(e: int, data: torch.Tensor) -> None:
            dset[e::etl] = (data + noise(n_exc, nfid, sigma)).cpu().numpy()

        cal = epi_readouts(spins, grid, readout, protocol.schedules, sink, modes=modes,
                           frequency=frequency, order=cfg.readout_order)
    cal = cal[None].expand(n_shots, -1, -1, -1).reshape(n_shots * etl, cfg.n_coils, nfid)
    write_simulated_archive(
        paths['cal'], (cal + noise(n_shots * etl, nfid, sigma)).cpu().numpy(), scan='EPIcal'
    )
    n_noise = math.ceil(20 * cfg.n_coils**2 / nfid)  # sequences/noise.py
    write_simulated_archive(
        paths['noise'], noise(n_noise, nfid, sigma if sigma else 1.0).cpu().numpy(), scan='noise'
    )

    # ---- truth, on the acquisition grid ----
    eta = gridding_noise_gain(protocol.kxo, shape[0], fov_m[0])
    brain_signal = float(x0_abs[full].median()) if full.any() else float('nan')
    snr0 = brain_signal / (math.sqrt(eta) * sigma) if sigma else float('inf')
    print(f'thermal noise: SNR of a fully sampled volume {snr0:.0f} (median over brain voxels)')

    with h5py.File(paths['truth'], 'w') as f:
        f.attrs['volume_tr'] = protocol.volume_tr_s
        f.attrs['simulated'] = True
        g = f.create_group('truth')
        g.create_dataset('image_rest', data=x0_abs.cpu().numpy())
        g.create_dataset('tissues', data=tissues_acq.cpu().numpy())
        g.create_dataset('brain_mask', data=brain.cpu().numpy())
        g.attrs['tissue_labels'] = list(scan.labels)
        g.create_dataset('b0_map', data=_measured_field(spins, grid.g).cpu().numpy())
        acq_coords = [(np.arange(n) - n // 2) * r for n, r in zip(shape, res_mm)]
        g.create_dataset(
            'smaps',
            data=coil_maps(acq_coords, cfg.n_coils, cfg.coils_per_ring).transpose(1, 2, 3, 0),
        )
        g.create_dataset('noise_covariance', data=psi)
        g.create_dataset('oe_phase', data=np.stack([readout.phase[1::2],
                                                    np.full(n_pairs, cfg.oe_linear)], axis=1))
        g.attrs['approach_to_steady_state'] = cfg.approach_to_steady_state
        g.attrs.update(delay=cfg.delay, sigma_raw=sigma, snr0=snr0, gridding_noise_gain=eta,
                       TE=te, tr_shot=tr_shot, fa=protocol.fa_deg, grid_factor=grid.g,
                       b0_scale=cfg.b0_scale, isocenter_mm=iso_mm)
        for key, course in courses.items():
            g.create_dataset(f'physio/{key}', data=course)
        if frequency is not None:
            g.create_dataset('physio/frequency_hz', data=frequency)

        # Every perturbation is a mode: a map of fractional signal change at TE
        # per unit of its time course. Together they give the true, noise-free
        # signal of any voxel at any excitation:
        #   image_rest * (1 + sum_m gain[m] * course[m, e])
        gains = [-act_gain for act_gain in act_gains]
        gains += [gain_of(mode, spins) for mode in modes[len(act_modes):]]
        if modes:
            m_ = g.create_group('modes')
            m_.create_dataset('gain', data=torch.stack(gains).cpu().numpy().astype(np.float32),
                              compression='gzip')
            m_.create_dataset('course', data=np.stack([m.course for m in modes]))
            m_.attrs['names'] = [m.name for m in modes]
        a_ = g.create_group('anat')
        a_.create_dataset('t1w', data=t1w_image(scan, anatomy.phantom.props).cpu().numpy()
                          .astype(np.float16), compression='gzip')
        a_.attrs['factor'] = grid.g  # voxels of this image per acquisition voxel, per axis

        if act_modes:
            # Signal change = sum over regions of gain_r(r) * drop_r(t): the
            # fractional gain per unit decrease of R2* (positive: about TE
            # where the voxel is all activated gray matter) times that region's
            # decrease of R2* in each frame.
            drops = [-mode.course.reshape(n_frames, n_shots).mean(axis=1) for mode in act_modes]
            rest = 1 + sum(float(drop.mean()) * gain for gain, drop in zip(act_gains, drops))
            x0 = x0_abs * rest  # the time average
            amp_map = torch.zeros_like(x0_abs)
            roi_masks, waveforms, amps = [], [], []
            for gain, drop in zip(act_gains, drops):
                centered = drop - drop.mean()
                peak = float(np.abs(centered).max()) or 1.0
                amp_r = peak * gain / rest
                # half of this region's own largest change: a threshold shared
                # between regions would drop the weaker one
                cut = 0.5 * float(amp_r[full].max()) if full.any() else float('inf')
                mask = full & (amp_r >= cut)
                amp_map += amp_r
                roi_masks.append(mask.cpu().numpy())
                waveforms.append(centered / peak)
                amps.append(float(amp_r[mask].median()) if mask.any() else 0.0)
            union = np.any(roi_masks, axis=0)
            g.create_dataset('x0', data=x0.cpu().numpy())
            g.create_dataset('roi_masks', data=np.stack(roi_masks))
            g.create_dataset('waveforms', data=np.stack(waveforms))
            g.create_dataset('amp_map', data=amp_map.cpu().numpy())
            g.create_dataset('r2s_change', data=np.stack([mode.course for mode in act_modes]))
            g.attrs['roi_names'] = [mode.name for mode in act_modes]
            g.attrs['roi_kinds'] = ['block'] * len(act_modes)
            g.attrs['amps'] = amps  # per region; analyze.score.score prefers it to amp
            # the task as specified: per excitation, and (canonical, no regional
            # delay: what an analysis would model) per frame
            t_ = g.create_group('task')
            t_.create_dataset('paradigm', data=np.stack(paradigms))
            t_.create_dataset('response', data=np.stack(responses))
            t_.create_dataset('canonical', data=np.stack(canonicals).reshape(
                len(act_modes), n_frames, n_shots).mean(axis=2))
            t_.attrs['amplitudes'] = [act.amplitude for act in cfg.activations]
            t_.attrs['delays'] = [act.delay for act in cfg.activations]
            g.attrs['amp'] = float(np.median(amp_map.cpu().numpy()[union])) if union.any() else 0.0
        else:
            g.create_dataset('x0', data=x0_abs.cpu().numpy())
            g.create_dataset('roi_masks', data=np.zeros((0, *shape), dtype=bool))
            g.create_dataset('waveforms', data=np.zeros((0, n_frames)))
            g.attrs['roi_names'] = []
            g.attrs['roi_kinds'] = []
            g.attrs['amp'] = 0.0

    del spins, scan, modes, act_modes
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    # ---- the deGRE ----
    d = protocol.degre
    if d is not None:
        g_d = cfg.degre_grid_factor or max(1, round(min(d.res_mm)))
        grid_d = Grid(d.shape, tuple(v / 1e3 for v in d.fov_mm), g_d)
        # k steps as (i - N/2) dk on y and z; the readout's samples sit half a
        # sample off the echo ((n + 0.5) dwell on a symmetric flat top)
        k_off = (0.5, parity_offset(d.shape[1]), parity_offset(d.shape[2]))
        scan_d = _build_scan(anatomy, b0_head, grid_d, iso_mm, d.fa_deg, d.tr_s, slab_mm, cfg,
                             device, k_offset=k_off)
        ksp = gre_kspace(scan_d.spins, grid_d, np.asarray(d.te_s))  # (Nx, Ny, Nz, E, Nc)
        nx_d, ny_d, nz_d = d.shape
        n_e = len(d.te_s)
        image_block = ksp.permute(2, 1, 3, 4, 0).reshape(nz_d * ny_d * n_e, cfg.n_coils, nx_d)
        # the receive-gain block: every readout at ky = kz = 0 (blips off)
        gain_block = ksp[:, ny_d // 2, nz_d // 2].permute(1, 2, 0)[None].expand(
            ny_d, -1, -1, -1).reshape(ny_d * n_e, cfg.n_coils, nx_d)
        raw = torch.cat([gain_block, image_block])
        sigma_d = cfg.noise * THERMAL_NOISE / (
            float(np.prod(d.res_mm)) * math.sqrt(math.prod(d.shape) * d.dwell_s)
        )
        raw = raw + noise(raw.shape[0], nx_d, sigma_d)
        write_simulated_archive(paths['gre'], raw.cpu().numpy(), scan='deGRE')
        with h5py.File(paths['truth'], 'r+') as f:
            g = f['truth'].create_group('degre')
            g.create_dataset('b0_map', data=_measured_field(scan_d.spins, g_d).cpu().numpy())
            g.attrs['sigma_raw'] = sigma_d
        del scan_d, ksp, raw
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    _copy_scan_info(scan_info, paths['scan_info'], n_frames)
    print('Wrote ' + '\n      '.join(paths[k] for k in ('epi', 'cal', 'noise', 'gre', 'scan_info',
                                                         'truth')))
    return paths


def _cli() -> None:
    import argparse

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('scan_info', help='scan_info.mat written by sequences/ArbEPI.py')
    p.add_argument('outdir', help='session directory to write (the datdir of preprocess/recon)')
    p.add_argument('--name', default='sim', help='sequence name (the seqname of preprocess/recon)')
    p.add_argument('--phantom', default='brainweb', choices=('brainweb', 'ellipsoid'))
    p.add_argument('--frames', type=int, default=None, help='only the first N frames')
    p.add_argument('--fa', type=float, default=None, help='EPI flip angle, degrees')
    p.add_argument('--coils', type=int, default=32)
    p.add_argument('--grid-factor', type=int, default=2, help='spins per voxel per axis')
    p.add_argument('--noise', type=float, default=1.0,
                   help='thermal noise relative to the calibrated level; 0 for none')
    p.add_argument('--b0-scale', type=float, default=1.0, help='field map scale; 0 = uniform')
    p.add_argument('--shim-order', type=int, default=1, choices=(0, 1, 2))
    p.add_argument('--delay', type=float, default=-0.3, help='readout delay, samples')
    p.add_argument('--oe-phase', type=float, nargs=2, default=(-0.25, -0.32),
                   metavar=('FIRST', 'LAST'), help='odd/even phase along the echo train, rad')
    p.add_argument('--physio', type=float, default=1.0,
                   help='physiological noise relative to the calibrated level; 0 for none')
    p.add_argument('--no-activation', action='store_true')
    p.add_argument('--regions', nargs='+', default=['occipital', 'motor'],
                   help='activated regions (occipital = visual cortex; motor = both hand '
                        'areas)')
    p.add_argument('--delays', type=float, nargs='+', default=None,
                   help='haemodynamic delay of each region on top of the canonical HRF, s '
                        '(default: 0, except motor 0.6)')
    p.add_argument('--amplitude', type=float, default=0.03,
                   help='BOLD amplitude: the signal is 1 + amplitude x response, the response '
                        'running from -1 (rest) to about +1 (task)')
    p.add_argument('--block-on', type=float, default=20.0, help='task duration, s')
    p.add_argument('--block-off', type=float, default=20.0, help='rest duration, s')
    p.add_argument('--onset', type=float, default=0.0, help='start of the first task block, s')
    p.add_argument('--approach-to-steady-state', action='store_true',
                   help='start the run from fully relaxed magnetization (default: steady state)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default=None, help='default: cuda if available, else cpu')
    p.add_argument('--preprocess', action='store_true',
                   help='then run preprocess.batch_preprocess on the session')
    a = p.parse_args()
    default_delays = {act.region: act.delay for act in DEFAULT_ACTIVATIONS}
    delays = a.delays or [default_delays.get(region, 0.0) for region in a.regions]
    if len(delays) != len(a.regions):
        p.error('--delays needs one value per region')
    activations = tuple(
        Activation(region, a.block_on, a.block_off, a.onset, delay, a.amplitude)
        for region, delay in zip(a.regions, delays)
    )
    cfg = SessionConfig(
        grid_factor=a.grid_factor, n_coils=a.coils, b0_scale=a.b0_scale, shim_order=a.shim_order,
        delay=a.delay, oe_phase=tuple(a.oe_phase), noise=a.noise,
        physio=PhysioConfig(scale=a.physio) if a.physio else None,
        activation=not a.no_activation, activations=activations, seed=a.seed,
        approach_to_steady_state=a.approach_to_steady_state,
    )
    simulate_session(a.scan_info, a.outdir, a.name, anatomy=a.phantom, cfg=cfg, frames=a.frames,
                     fa_deg=a.fa, device=a.device)
    if a.preprocess:
        from preprocess.batch_preprocess import batch_preprocess
        from preprocess.preprocess import PreprocessConfig

        batch_preprocess(PreprocessConfig(datdir=a.outdir, seqnames=[a.name]))


if __name__ == '__main__':
    _cli()
