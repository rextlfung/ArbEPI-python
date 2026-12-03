"""The approach to steady state of a spoiled gradient-echo train, as signal modes.

forward.py's spins carry the steady-state transverse magnetization of a spoiled
gradient echo (session.steady_state). A run that starts from rest (fully relaxed
magnetization), or one with silent gaps in it, departs from that: before
excitation n, with ideal spoiling and E_n = exp(-dt_n / T1) for the time dt_n
since the previous excitation,

    Mz(0) = M0,   Mz(n + 1) = M0 + (Mz(n) cos(alpha) - M0) E_n,

and the signal of excitation n is Mz(n) sin(alpha). For a uniform train this is
Mathew et al.'s eq. (1) ("Stimulus-modulated approach to steady state (SASS)",
Nature Methods 23:216-224, 2026, doi:10.1038/s41592-025-02902-0), which follows
from the Bloch equations (F. Bloch, Phys. Rev. 70:460, 1946). Relative to the
uniform-TR steady state Mz_ss = M0 (1 - E) / (1 - cos(alpha) E), the signal of
excitation n is scaled by f(n) = Mz(n) / Mz_ss, which depends on the tissue's T1
and on the local flip angle alpha(r) (slab profile, water excitation).

That scaling is exactly linear in the magnetization, so it fits forward.py's
'amp' modes, `base * (1 + sum_k a_k(n) w_k(r))` restricted to one tissue group:
for each group, (f(n, alpha) - 1) tabulated over excitations and a grid of flip
angles is factored by an SVD into a few terms u_k(n) v_k(alpha), and each term
becomes a mode with course u_k and map w_k(r) = v_k(alpha(r)). The rank is the
smallest that keeps the table's relative error below `rel_err`. Not modeled: the
cross terms of the transient with the other modes (BOLD and physiological
fluctuations scale with the transient magnetization too: second order, a few
percent of a few percent), imperfect spoiling, and B1 transmit inhomogeneity
beyond the slab profile.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

from .forward import Mode


def transient_ratio(t_exc: NDArray, tr_s: float, t1_s: float, alpha: NDArray) -> NDArray:
    """f(n, alpha) = Mz(n) / Mz_ss: (n_exc, n_alpha), for excitations at times t_exc (s,
    increasing; t_exc[0] is the first excitation after full relaxation) and flip angles
    alpha (rad). Mz_ss is the steady state of a uniform train at tr_s."""
    alpha = np.asarray(alpha, dtype=np.float64)
    cos = np.cos(alpha)
    e_tr = np.exp(-tr_s / t1_s)
    mz_ss = (1 - e_tr) / (1 - cos * e_tr)
    dt = np.diff(np.asarray(t_exc, dtype=np.float64))
    out = np.empty((len(t_exc), len(alpha)))
    mz = np.ones_like(alpha)
    for n in range(len(t_exc)):
        out[n] = mz / mz_ss
        if n < len(dt):
            e = np.exp(-dt[n] / t1_s)
            mz = 1 + (mz * cos - 1) * e
    return out


def transient_modes(
    t_exc: NDArray,
    tr_s: float,
    flip: torch.Tensor,
    t1_s: NDArray,
    labels: tuple[str, ...],
    present: NDArray,
    rel_err: float = 1e-3,
    n_alpha: int = 64,
) -> list[Mode]:
    """'amp' modes that turn steady-state spins into a run started from rest (or with
    gaps): one or a few per tissue group. flip: (X, Y, Z) flip angle map (rad) of the
    spins; t1_s: (G,) T1 of each group; present: (G,) bool, groups with any spins."""
    a_max = float(flip.max())
    grid = np.linspace(0.0, max(a_max, 1e-6), n_alpha)
    grid[0] = 1e-6  # Mz_ss / sin are fine at alpha -> 0, but keep it finite
    g_count = len(labels)
    modes = []
    for g in range(g_count):
        if not present[g] or not np.isfinite(t1_s[g]) or t1_s[g] <= 0:
            continue
        F = transient_ratio(t_exc, tr_s, float(t1_s[g]), grid) - 1.0
        if not np.any(F):
            continue
        U, S, Vt = np.linalg.svd(F, full_matrices=False)
        energy = np.cumsum(S[::-1] ** 2)[::-1]  # energy[k] = sum_{j >= k} S_j^2
        tail = np.append(energy[1:], 0.0)
        k = int(np.argmax(np.sqrt(tail / energy[0]) < rel_err)) + 1
        groups = torch.zeros(g_count)
        groups[g] = 1.0
        for j in range(k):
            v = torch.as_tensor(np.interp(flip.cpu().numpy(), grid, Vt[j]),
                                dtype=torch.float32, device=flip.device)
            modes.append(Mode('amp', v, U[:, j] * S[j], groups, name=f'transient_{labels[g]}_{j}'))
    return modes
