"""Root-sum-of-squares reconstruction: zero-filled inverse FFT per coil, then
sqrt(sum_c |x_c|^2). Non-iterative, no sensitivity maps -- a quick first look.

Frames are batched onto the GPU (as many per batch as fit in max_batch_bytes)
and transformed together.

    UV_PROJECT_ENVIRONMENT=.venv-recon uv run --extra recon python -m recon.rss <datdir> <seqname> [--device cpu]

Reads <datdir>/recon/<seqname>_preprocessed.h5 and writes
<datdir>/recon/rss/<seqname>_recon.{h5,nii.gz,json}.
"""

import argparse
import os
import time

import h5py
import numpy as np
import torch

from preprocess.utils import save_recon_nifti
from recon.utils import iter_frames, read_fov, resolve_device


def rss(ksp: torch.Tensor) -> torch.Tensor:
    """ksp: (Nx,Ny,Nz,Nc,Nb) zero-filled k-space -> (Nx,Ny,Nz,Nb) magnitude.
    Same image as the centered, ortho-normalized IFFT of recon/operators.py's
    SENSE. Shifting k-space before the IFFT only multiplies the image by a phase
    ramp, which the magnitude does not see, so the shifts are not applied to the
    (Nc-times larger) k-space: the coil-summed magnitude is shifted instead."""
    dims = (0, 1, 2)
    x = torch.fft.ifftn(ksp, dim=dims, norm="ortho")
    rss_img = x.abs().pow(2).sum(dim=3).sqrt()
    return torch.fft.fftshift(rss_img, dim=dims)


def run_rss(fn_ksp: str, device: str | None = None, max_batch_bytes: float = 4e9) -> np.ndarray:
    """(Nx,Ny,Nz,Nt) float32 RSS image of every frame in fn_ksp. device: default
    cuda if available, else cpu."""
    device = resolve_device(device)
    with h5py.File(fn_ksp, "r") as f:
        d = f["ksp_epi_zf"]
        Nx, Ny, Nz, Nc, Nt = d.shape
        frame_bytes = Nx * Ny * Nz * Nc * 8  # complex64
        batch = max(1, int(max_batch_bytes // (3 * frame_bytes)))  # input + FFT workspace
        img = np.empty((Nx, Ny, Nz, Nt), dtype=np.float32)
        for t0 in range(0, Nt, batch):
            t1 = min(t0 + batch, Nt)
            ksp_np = np.empty((Nx, Ny, Nz, Nc, t1 - t0), dtype=np.complex64)
            for i, frame in enumerate(iter_frames(d, range(t0, t1))):
                ksp_np[..., i] = frame
            ksp = torch.from_numpy(ksp_np).to(device)
            img[..., t0:t1] = rss(ksp).cpu().numpy()
            print(f"  frames {t0 + 1}-{t1}/{Nt} done")
    return img


def main(datdir: str, seqname: str, device: str | None = None) -> str:
    recon_dir = os.path.join(datdir, "recon")
    fn_pre = os.path.join(recon_dir, f"{seqname}_preprocessed.h5")
    fov = read_fov(fn_pre)
    with h5py.File(fn_pre, "r") as f:
        extra = {"volume_tr": float(f.attrs["volume_tr"])} if "volume_tr" in f.attrs else {}
    t_start = time.time()
    img = run_rss(fn_pre, device)
    runtime_s = time.time() - t_start
    out_dir = os.path.join(recon_dir, "rss")
    os.makedirs(out_dir, exist_ok=True)
    fn_out = os.path.join(out_dir, f"{seqname}_recon")
    save_recon_nifti(fn_out, img, fov=fov, seqname=seqname, runtime_s=runtime_s, **extra)
    with h5py.File(fn_out + ".h5", "w") as f:  # the layout analyze/ and postprocess/ read
        f.create_dataset("X_recon", data=img, chunks=img.shape[:3] + (1,))
    print(f"Wrote {fn_out}.h5 + .nii.gz + .json ({runtime_s:.1f}s)")
    return fn_out


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("datdir")
    parser.add_argument("seqname")
    parser.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    args = parser.parse_args()
    main(args.datdir, args.seqname, args.device)


if __name__ == "__main__":
    _cli()
