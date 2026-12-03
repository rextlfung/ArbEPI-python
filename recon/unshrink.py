"""Unshrink a multi-scale low-rank solution: refit its singular values to the data.

Soft-thresholding the singular values (the nuclear-norm prox) shrinks every kept
component by lambda, so a converged `--reg mslr` image is biased low, most for weak
components such as small activations. Following Mazumder, Hastie & Tibshirani,
"Spectral regularization algorithms for learning large incomplete matrices",
J. Mach. Learn. Res. 11:2287-2322 (2010), Section 7, eq. (25)
(https://www.jmlr.org/papers/v11/mazumder10a.html), the singular vectors of the
solution are kept and its singular values refit by least squares, without the
penalty:

    min_alpha  f( sum_k sum_b P_b^T U_kb diag(alpha_kb) V_kb^H )

with f the solver's smooth term (0.5 ||A x - y||^2, plus the temporal high-pass
penalty if any), U_kb diag(s_kb) V_kb^H the SVD of patch b of scale k of the
solution, on the patch grid its last thresholding step used, keeping the components
that step kept, and alpha real (a negative value flips a component's sign, as in
the paper). Their eq. (26), a full r x r matrix per patch instead of a diagonal, is
not used: it has many more parameters and, in their words, the potential for
over-fitting.

f is quadratic, so the refit is a linear least-squares problem, solved by conjugate
gradient on its normal equations from the shrunk values; each iteration costs one
gradient of f, i.e. one forward and one adjoint operator.

Measured before this was added (20261123_mslr_validation, a real human run with a
3% activation injected through the forward model, R = 10 and 6, lambda = 2 x the
noise floor, POGM): amplitude of a 123-voxel / 19-voxel activation 0.87 / 0.66 ->
0.99 / 0.83 at R = 10 and 0.91 / 0.75 -> 0.99 / 0.94 at R = 6, GLM t of the large
region down 8% and of the small one up 6-9%: it restores amplitude, not SNR.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from recon.regularizers import (
    MultiScaleLowRank,
    _all_patch_starts,
    _chunk_size_for_budget,
    _crop,
    _gather_patch_chunk,
    _mirror_pads,
    _svd,
    mirror_pad,
)

_CHUNK_BYTES = 1_000_000_000


class _ScaleBasis:
    """The kept singular vectors of one scale's component on its patch grid: the grid
    shifted_patchSVST used, on the component mirror-padded the same way. The component
    is modeled as the crop of the padded patch synthesis, so a patch's mirrored voxels
    are fitted nowhere. Mirroring the (already thresholded) component can give an edge
    patch a few more components than its threshold kept."""

    def __init__(self, comp: torch.Tensor, patch, stride, shift, rel_tol: float):
        self.shape = tuple(comp.shape[:3])
        self.Nt = comp.shape[-1]
        self.fronts, backs = _mirror_pads(self.shape, patch, stride, tuple(int(s) for s in shift))
        padded = mirror_pad(comp, self.fronts, backs)
        self.pshape = tuple(padded.shape[:3])
        self.starts, self.ps = _all_patch_starts(self.pshape, patch, stride)
        self.pcount = torch.zeros(self.pshape, dtype=torch.float32, device=comp.device)
        for sx, sy, sz in self.starts:
            px, py, pz = self.ps
            self.pcount[sx:sx + px, sy:sy + py, sz:sz + pz] += 1.0
        self.pcount.clamp_(min=1.0)
        chunk = _chunk_size_for_budget(self.ps, self.Nt, comp.element_size(), _CHUNK_BYTES,
                                       comp.device)
        Us, Ss, Vhs = [], [], []
        for i in range(0, len(self.starts), chunk):
            P = _gather_patch_chunk(padded, self.starts[i:i + chunk], self.ps)
            U, S, Vh = _svd(P)
            Us.append(U)
            Ss.append(S)
            Vhs.append(Vh)
        del padded
        S = torch.cat(Ss)
        keep = S > rel_tol * S[:, :1].clamp_min(torch.finfo(S.dtype).tiny)
        keep &= S > 0
        r = max(1, int(keep.sum(1).max()))
        self.U = torch.cat([u[..., :r] for u in Us])
        self.Vh = torch.cat([v[:, :r] for v in Vhs])
        self.mask = keep[:, :r].to(S.dtype)
        self.s0 = S[:, :r] * self.mask
        self.ranks = keep.sum(1)

    def synth(self, s: torch.Tensor) -> torch.Tensor:
        """Component image from the singular values s (P, r)."""
        out = torch.zeros(self.pshape + (self.Nt,), dtype=self.U.dtype, device=self.U.device)
        px, py, pz = self.ps
        sm = (s * self.mask).to(self.U.dtype)
        for i, (sx, sy, sz) in enumerate(self.starts):
            out[sx:sx + px, sy:sy + py, sz:sz + pz] += (
                (self.U[i] * sm[i]) @ self.Vh[i]).reshape(px, py, pz, self.Nt)
        out /= self.pcount[..., None]
        return _crop(out, self.fronts, self.shape).contiguous()

    def analysis(self, comp: torch.Tensor) -> torch.Tensor:
        """Adjoint of synth for the real inner product: (P, r) real. The crop's adjoint
        embeds comp in zeros (not a mirror)."""
        x = torch.zeros(self.pshape + (self.Nt,), dtype=comp.dtype, device=comp.device)
        fx, fy, fz = self.fronts
        nx, ny, nz = self.shape
        x[fx:fx + nx, fy:fy + ny, fz:fz + nz] = comp
        x = x / self.pcount[..., None]
        P = _gather_patch_chunk(x, self.starts, self.ps)
        return torch.einsum("pmr,pmt,prt->pr", self.U.conj(), P, self.Vh.conj()).real * self.mask


def unshrink(
    X: torch.Tensor,
    g: MultiScaleLowRank,
    grad_f: Callable[[torch.Tensor], torch.Tensor],
    max_iter: int = 30,
    tol: float = 1e-3,
    rel_tol: float = 1e-5,
) -> tuple[torch.Tensor, dict]:
    """Refit the singular values of the components X (Nx,Ny,Nz,Nt,Nscales).

    g: the regularizer that produced X (its patch sizes, strides and the grid shifts
    of its last prox, g.last_shifts). grad_f: the gradient of the smooth term with
    respect to the components (the solver's dc_grad), an affine map. A singular
    value counts as kept if it exceeds rel_tol times its patch's largest (the prox
    output has exact zeros; float32 SVDs return ~1e-7 there). CG stops after
    max_iter iterations or once the normal-equation residual is below tol times its
    initial value. Returns the unshrunk components and a summary."""
    shifts = getattr(g, "last_shifts", None) or [(0, 0, 0)] * g.Nscales
    bases = [_ScaleBasis(X[..., k], g.patch_sizes[k], g.strides[k], shifts[k], rel_tol)
             for k in range(g.Nscales)]

    def T(ss):
        return torch.stack([b.synth(s) for b, s in zip(bases, ss)], dim=-1)

    def Tt(comps):
        return [b.analysis(comps[..., k]) for k, b in enumerate(bases)]

    def dot(a, b):
        return sum(float((x * y).sum()) for x, y in zip(a, b))

    g0 = grad_f(torch.zeros_like(X))  # grad f(0) = -A^H y (+0): the affine part

    def hess(ss):  # (T^H H T) s, H the Hessian of f
        return Tt(grad_f(T(ss)) - g0)

    s = [b.s0.clone() for b in bases]
    r = [-v for v in Tt(grad_f(T(s)))]
    p = [v.clone() for v in r]
    rr = rr0 = dot(r, r)
    history = [1.0]
    for _ in range(max_iter):
        if rr0 == 0 or rr <= (tol ** 2) * rr0:
            break
        q = hess(p)
        a = rr / dot(p, q)
        s = [x + a * y for x, y in zip(s, p)]
        r = [x - a * y for x, y in zip(r, q)]
        rr_new = dot(r, r)
        history.append((rr_new / rr0) ** 0.5)
        p = [x + (rr_new / rr) * y for x, y in zip(r, p)]
        rr = rr_new
    ratio = [float((si * b.mask).sum() / b.s0.sum().clamp_min(1e-30)) for si, b in zip(s, bases)]
    info = dict(
        unshrink_iterations=len(history) - 1,
        unshrink_rel_residuals=history,
        unshrink_sv_ratio=ratio,  # refit / shrunk singular-value sum, per scale
        unshrink_mean_rank=[float(b.ranks.float().mean()) for b in bases],
        unshrink_max_rank=[int(b.ranks.max()) for b in bases],
    )
    return T(s), info
