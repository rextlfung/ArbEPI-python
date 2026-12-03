"""Phantoms for the ArbEPI simulations.

- Phantom: tissue fraction maps with their properties and voxel-to-world
  matrix, and resampling onto another grid.
- brainweb_phantom: BrainWeb subject 4's white matter, gray matter and CSF
  (the "fuzzy" tissue fractions, downloaded by brainweb-dl on first use and
  cached), with 3 T relaxation times.
- ellipsoid_phantom: the same three tissues as nested ellipsoids, built
  analytically. Needs no download; used by the tests and for quick runs.
- ellipsoid_mask and the activation regions (occipital and motor cortex) of
  either phantom, in world mm.
- brainweb_anatomy, ellipsoid_anatomy: either phantom with the outline of its
  head and air cavities, for the field map.
- place_fov: places an acquisition field of view on a phantom's tissue.

BrainWeb: Collins DL et al., "Design and construction of a realistic digital
brain phantom", IEEE Trans Med Imaging 1998;17(3):463-468,
doi:10.1109/42.712135; the 20 anatomical models: Aubert-Broche B et al., "A new
improved version of the realistic digital brain phantom", NeuroImage
2006;32(1):138-145, doi:10.1016/j.neuroimage.2006.03.052. Until 2026-12 the
phantom came from SNAKE-fMRI (Comby PA et al., arXiv:2404.08282); this module
reproduces its BrainWeb loading and resampling exactly (same arrays).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import affine_transform, zoom
from scipy.spatial.transform import Rotation

CACHE_DIR = os.environ.get('ARBEPI_CACHE_DIR', os.path.expanduser('~/.cache/arbepi'))


class Prop(IntEnum):
    """Columns of Phantom.props."""

    T1 = 0  # ms
    T2 = 1  # ms
    T2s = 2  # ms
    rho = 3  # proton density
    chi = 4  # susceptibility, ppm


# snake.core.handlers.activations.roi.BRAINWEB_OCCIPITAL_ROI (center (185, 52,
# 145) and semi-axes (100, 20, 50) voxels of the 0.5 mm grid whose first voxel
# is at (-90.25, -126.25, -72.25) mm), converted to mm.
OCCIPITAL_CENTER_MM = (2.25, -100.25, 0.25)
OCCIPITAL_SEMI_AXES_MM = (50.0, 10.0, 25.0)
OCCIPITAL_EULER_ANGLES = (0.0, 0.0, -5.0)

# The hand area of the primary motor cortex, at its usual place in the
# stereotaxic frame BrainWeb's models are in: around (+-38, -22, 56) mm, on the
# central sulcus near the vertex. One ellipsoid per hemisphere, each holding
# 3.9 to 4.0 cm3 of subject 4's gray matter; not an anatomical parcellation.
MOTOR_CENTERS_MM = ((-38.0, -22.0, 56.0), (38.0, -22.0, 56.0))
MOTOR_SEMI_AXES_MM = (14.0, 12.0, 14.0)
MOTOR_EULER_ANGLES = (0.0, 0.0, 0.0)


def ellipsoid_mask(
    shape: tuple[int, int, int],
    affine: NDArray,
    center_mm: tuple[float, float, float],
    semi_axes_mm: tuple[float, float, float],
    euler_angles: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> NDArray[np.bool_]:
    """Voxels of a (shape, affine) grid whose centers lie inside an ellipsoid
    given in world mm. euler_angles: 'zyx' degrees."""
    idx = np.indices(shape).reshape(3, -1).T
    world = idx @ np.asarray(affine)[:3, :3].T + np.asarray(affine)[:3, 3]
    local = Rotation.from_euler('zyx', euler_angles, degrees=True).apply(world - center_mm)
    return (np.linalg.norm(local / np.asarray(semi_axes_mm), axis=1) <= 1).reshape(shape)

@dataclass
class Phantom:
    """Tissue fraction maps on one grid.

    masks: (n_tissues, X, Y, Z) fraction of each voxel that is each tissue.
    labels: (n_tissues,) tissue names. props: (n_tissues, 5), the Prop columns.
    affine: voxel index -> world mm.
    """

    name: str
    masks: NDArray[np.float32]
    labels: NDArray
    props: NDArray[np.float32]
    affine: NDArray[np.float32] = field(default_factory=lambda: np.eye(4, dtype=np.float32))

    def resample(self, new_affine: NDArray, new_shape: tuple[int, int, int],
                 mode: str = 'constant', order: int = 3) -> Phantom:
        """The phantom on the (new_affine, new_shape) grid, by spline interpolation
        of each tissue map (mode 'constant': air beyond the phantom's own grid).
        Cubic interpolation overshoots a little; clip the masks if that matters."""
        transform = (np.linalg.inv(np.asarray(self.affine, dtype=np.float32))
                     @ np.asarray(new_affine, dtype=np.float32)).astype(np.float32)
        if np.allclose(transform, np.eye(4)) and self.masks.shape[1:] == tuple(new_shape):
            masks = self.masks.copy()
        else:
            masks = np.stack([
                affine_transform(m, matrix=transform, output_shape=tuple(new_shape), mode=mode,
                                 order=order)
                for m in self.masks
            ])
        return Phantom(self.name, masks, self.labels, self.props, np.asarray(new_affine))


# name: (T1 ms, T2 ms, T2* ms, proton density, susceptibility ppm), the Prop
# columns. 3 T values from the literature:
# - T1 and T2: Wansapura et al., J Magn Reson Imaging 1999;9:531 (gray 1331 and
#   80 ms, white 832 and 110 ms).
# - T2*: Peters et al., Proc ISMRM 14 (2006) 926, the conference version of
#   Magn Reson Imaging 2007;25:748: cortical gray 59.7 ms and white 54.6 ms,
#   with the signal loss from through-slice dephasing fitted and removed
#   (47.1 and 44.0 ms without that correction). The corrected values are the
#   ones to use where the field inhomogeneity is simulated separately.
#   Other 3 T reports: Wansapura 1999, with no such correction, 41.6-51.8 ms
#   in gray and 44.7-48.4 ms in white matter; van der Zwaag et al., NeuroImage
#   2009;47:1425 imply R2* = 18 1/s (55 ms) in active motor cortex.
# - CSF, densities and susceptibilities: SNAKE-fMRI's tissue tables.
# Only T1, T2* and density enter the gradient-echo signal.
TISSUE_PROPS_3T = {
    'wm': (832.0, 110.0, 54.6, 0.77, -9.05),
    'gm': (1331.0, 80.0, 59.7, 0.86, -9.05),
    'csf': (4000.0, 2000.0, 2000.0, 1.0, -9.05),
}
TISSUES = ('wm', 'gm', 'csf')


def _props(labels) -> NDArray[np.float32]:
    return np.array([TISSUE_PROPS_3T[str(name)] for name in labels], dtype=np.float32)


def brainweb_phantom(sub_id: int = 4, output_res: float = 1.0) -> Phantom:
    """BrainWeb subject `sub_id`'s white matter, gray matter and CSF fractions at
    `output_res` mm (cubic spline zoom of the 0.5 mm originals), with
    TISSUE_PROPS_3T, on BrainWeb's own grid. Cached in CACHE_DIR."""
    cache = os.path.join(CACHE_DIR, f'brainweb_{sub_id:02d}_{output_res:g}mm.npz')
    if os.path.exists(cache):
        with np.load(cache) as f:
            masks, affine = f['masks'], f['affine']
    else:
        from brainweb_dl import BrainWebTissuesV2, get_mri

        classes, affine = get_mri(sub_id, contrast='fuzzy', with_affine=True)
        classes = np.ascontiguousarray(classes.astype(np.float32).T)  # (class, x, y, z)
        masks = classes[[BrainWebTissuesV2[name.upper()] for name in TISSUES]]
        affine = affine.astype(np.float32)
        if output_res != 0.5:
            z = 0.5 / output_res
            masks = np.stack([zoom(m, (z, z, z), order=3) for m in masks])
            affine[0, 0] = affine[1, 1] = affine[2, 2] = output_res
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.savez_compressed(cache, masks=masks, affine=affine)
    return Phantom(f'brainweb-{sub_id:02d}', masks, np.array(TISSUES), _props(TISSUES), affine)


def ellipsoid_phantom(
    shape: tuple[int, int, int] = (64, 64, 48), res_mm: float = 3.0
) -> Phantom:
    """A head-sized analytic phantom centered on the world origin: a white
    matter core inside a gray matter shell, with two CSF ventricles. Tissue
    fractions are 0 or 1 and sum to at most 1."""
    affine = np.diag([res_mm, res_mm, res_mm, 1.0]).astype(np.float32)
    affine[:3, 3] = -(np.array(shape) - 1) / 2 * res_mm
    half = np.array(shape) * res_mm / 2

    def ellipsoid(center, semi_axes):
        return ellipsoid_mask(shape, affine, center, semi_axes)

    brain = ellipsoid((0, 0, 0), 0.80 * half)
    core = ellipsoid((0, 0, 0), 0.62 * half)
    ventricles = ellipsoid((-0.18 * half[0], 0, 0), 0.10 * half * (1, 2.5, 1.5)) | ellipsoid(
        (0.18 * half[0], 0, 0), 0.10 * half * (1, 2.5, 1.5)
    )
    masks = {
        'wm': core & ~ventricles,
        'gm': brain & ~core,
        'csf': ventricles,
    }
    return Phantom(
        name='ellipsoid',
        masks=np.stack([masks[name] for name in TISSUES]).astype(np.float32),
        labels=np.array(TISSUES),
        props=_props(TISSUES),
        affine=affine,
    )


@dataclass
class Anatomy:
    """A phantom and what the raw-data simulation needs around it.

    phantom: the tissue maps (wm, gm, csf) on their own grid.
    head, head_affine: fraction of each voxel that is tissue of any kind
        (brain, skull, scalp; 0 = air), on a coarser grid, and that grid's
        voxel-to-world matrix. The susceptibility model (b0.py).
    cavities: air cavities to carve out of the head.
    rois: the regions that can be activated, by name: an ellipsoid
        (ellipsoid_mask's center_mm, semi_axes_mm, euler_angles)
        or a list of them (a bilateral region).
    """

    phantom: Phantom
    head: NDArray
    head_affine: NDArray
    cavities: tuple = ()
    rois: dict = field(default_factory=dict)

    @property
    def head_brain(self) -> NDArray:
        """Brain mask on the head grid."""
        from .b0 import resample

        brain = self.phantom.masks.sum(axis=0)
        return resample(brain, self.phantom.affine, self.head_affine, self.head.shape) > 0.5


def brainweb_anatomy(sub_id: int = 4, output_res: float = 1.0) -> Anatomy:
    """BrainWeb subject `sub_id`: brainweb_phantom plus the outline of the
    whole head at 2 mm (every tissue class of its 12-class model) and
    b0.BRAINWEB_CAVITIES."""
    from brainweb_dl import get_mri

    from .b0 import BRAINWEB_CAVITIES

    phantom = brainweb_phantom(sub_id, output_res)
    cache = os.path.join(CACHE_DIR, f'arbepi_head_{sub_id:02d}.npz')
    if os.path.exists(cache):
        with np.load(cache) as f:
            head, affine = f['head'], f['affine']
    else:
        classes, affine05 = get_mri(sub_id, contrast='fuzzy', with_affine=True)
        tissue = np.zeros(classes.T.shape[1:], dtype=np.float32)
        for c in classes.T[1:]:  # class 0 is background; (class, x, y, z)
            tissue += c
        f = 4  # 0.5 mm -> 2 mm
        nx, ny, nz = (n // f * f for n in tissue.shape)
        head = np.clip(tissue[:nx, :ny, :nz], 0, 1).reshape(
            nx // f, f, ny // f, f, nz // f, f).mean(axis=(1, 3, 5))
        affine = np.diag([0.5 * f, 0.5 * f, 0.5 * f, 1.0])
        affine[:3, 3] = np.asarray(affine05)[:3, 3] + 0.5 * (f - 1) / 2
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, head=head, affine=affine)
    rois = {
        'occipital': {'center_mm': OCCIPITAL_CENTER_MM,
                      'semi_axes_mm': OCCIPITAL_SEMI_AXES_MM,
                      'euler_angles': OCCIPITAL_EULER_ANGLES},
        'motor': [{'center_mm': center, 'semi_axes_mm': MOTOR_SEMI_AXES_MM,
                   'euler_angles': MOTOR_EULER_ANGLES} for center in MOTOR_CENTERS_MM],
    }
    return Anatomy(phantom, head, affine, BRAINWEB_CAVITIES, rois)


def ellipsoid_anatomy(
    shape: tuple[int, int, int] = (64, 64, 48), res_mm: float = 3.0
) -> Anatomy:
    """ellipsoid_phantom with a head 12% larger than its brain on every axis
    and one air cavity below the front of the brain."""
    from .b0 import Cavity

    phantom = ellipsoid_phantom(shape, res_mm)
    half = np.array(shape) * res_mm / 2
    head_shape = tuple(int(np.ceil(1.15 * s)) for s in shape)
    affine = np.diag([res_mm, res_mm, res_mm, 1.0])
    affine[:3, 3] = -(np.array(head_shape) - 1) / 2 * res_mm
    head = ellipsoid_mask(head_shape, affine, (0, 0, 0), 0.92 * half).astype(np.float32)
    cavity = Cavity((0.0, float(0.45 * half[1]), float(-0.86 * half[2])),
                    tuple(float(v) for v in (0.25, 0.3, 0.12) * half))
    return Anatomy(phantom, head, affine, (cavity,), ellipsoid_phantom_rois(shape, res_mm))


def ellipsoid_phantom_roi(
    shape: tuple[int, int, int] = (64, 64, 48), res_mm: float = 3.0
) -> dict[str, tuple[float, float, float]]:
    """An activation ellipsoid for ellipsoid_phantom(shape, res_mm): a patch of
    its posterior gray matter shell, as ellipsoid_mask arguments."""
    half = np.array(shape) * res_mm / 2
    return {
        'center_mm': (0.0, float(-0.71 * half[1]), 0.0),
        'semi_axes_mm': tuple(float(v) for v in (0.40, 0.12, 0.30) * half),
        'euler_angles': (0.0, 0.0, 0.0),
    }


def ellipsoid_phantom_rois(
    shape: tuple[int, int, int] = (64, 64, 48), res_mm: float = 3.0
) -> dict[str, dict]:
    """The regions of ellipsoid_phantom(shape, res_mm) by name, as
    brainweb_anatomy has them: 'occipital' (ellipsoid_phantom_roi) and 'motor',
    a patch of the gray matter shell up and to each side."""
    half = np.array(shape) * res_mm / 2
    motor = [{
        'center_mm': (float(side * 0.50 * half[0]), 0.0, float(0.50 * half[2])),
        'semi_axes_mm': tuple(float(v) for v in (0.25, 0.30, 0.25) * half),
        'euler_angles': (0.0, 0.0, 0.0),
    } for side in (-1, 1)]
    return {'occipital': ellipsoid_phantom_roi(shape, res_mm), 'motor': motor}


@dataclass
class FOV:
    """An axis-aligned acquisition field of view: size and voxel size (mm), and the
    world position of its first voxel's center."""

    size: tuple[float, float, float]
    res_mm: tuple[float, float, float]
    offset: tuple[float, float, float]

    @property
    def affine(self) -> NDArray[np.float32]:
        affine = np.eye(4, dtype=np.float32)
        affine[:3, :3] = np.diag(self.res_mm)
        affine[:3, 3] = self.offset
        return affine


def place_fov(
    phantom: Phantom, shape: tuple[int, int, int], res_mm: tuple[float, float, float]
) -> FOV:
    """The (shape, res_mm) field of view on a phantom, axis-aligned with it and
    centered on the bounding box of its tissue -- except along z when the
    tissue is taller than the field of view (BrainWeb's brain, brainstem and
    cord against a 144 mm slab): the slab then keeps the top of the head, one
    voxel clear of its upper edge, and loses the inferior end, the way a scan
    would be prescribed. Assumes +z is superior (BrainWeb, ellipsoid_phantom)."""
    occupied = phantom.masks.sum(axis=0) > 0.1
    res = np.asarray(res_mm, dtype=float)
    n = np.array(shape)
    offset = np.empty(3)
    for ax in range(3):
        idx = np.flatnonzero(occupied.any(axis=tuple(a for a in range(3) if a != ax)))
        step, origin = phantom.affine[ax, ax], phantom.affine[ax, 3]
        lo, hi = origin + idx[0] * step, origin + idx[-1] * step  # voxel centers, mm
        offset[ax] = (lo + hi) / 2 - (n[ax] - 1) / 2 * res[ax]
        if ax == 2 and hi - lo + step > n[ax] * res[ax]:
            top_edge = hi + step / 2 + res[ax]
            offset[ax] = top_edge - (n[ax] - 0.5) * res[ax]
    return FOV(
        size=tuple(float(v) for v in n * res),
        res_mm=tuple(float(r) for r in res),
        offset=tuple(float(o) for o in offset),
    )
