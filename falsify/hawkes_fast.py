"""Fast compiled CPU baselines for the exponential Hawkes log-likelihood and its exact gradients (float32).

Same model, outputs and conventions as hawkes_ref.py (alpha[k, p, q] = influence of source q on target p).
hawkes_ref._seq decays two dense K x M state vectors at every event. Here the decay is applied lazily:
per kernel k the source-indexed states are kept as  S = c * Shat,  U = c * ((t - a) * Shat + Vhat), where a is an
anchor time and c = exp(-gamma_k (t - a)). An event of node q at time t_j adds 1/c(t_j) to Shat[q] and
(a - t_j)/c(t_j) to Vhat[q], which is O(1). When c falls below `thr` (default e^-4), the state is folded back
to c = 1 at the current time (O(M)). So per event and kernel the work is two length-M dot products
(alpha[k, m_i, :] . Shat and . Vhat) and one length-M axpy for d L / d alpha, all contiguous and vectorizable.
Folding at c >= e^-4 bounds the cancellation in U: the error of gamma*Q is at most a few float32 ulps of R,
so d L / d gamma keeps float32 accuracy. State entries below 1e-30 are flushed to zero (float32 denormals
are ~100x slower on x86); their contribution is below float32 resolution of any non-empty state (validated in test_hawkes_fast.py against the float64 reference).

Functions:
  fast_seq(ti, mi, T, mu, alpha, gamma)        1 thread
  fast_par(ti, mi, T, mu, alpha, gamma)        numba threads over contiguous time chunks (exact chunk states)
Both return (L, d L/d mu [M], d L/d alpha [K,M,M], d L/d gamma [K], lambda at events [N]).
"""
import math

import numba as nb
import numpy as np

from hawkes_ref import _integral

THR = math.exp(-4.0)
TINY = np.float32(1e-30)  # contributions below this are < 1e-30 relative to an O(1) state; dropped


@nb.njit(cache=True, fastmath=True)
def _fast_seq(ti, mi, T, mu, alpha, gamma, thr):
    N = ti.shape[0]
    K, M, _ = alpha.shape
    f32 = np.float32
    Sh = np.zeros((K, M), dtype=np.float32)
    Vh = np.zeros((K, M), dtype=np.float32)
    anchor = np.zeros(K, dtype=np.float64)
    if N > 0:
        for k in range(K):
            anchor[k] = ti[0]
    g_mu = np.zeros(M, dtype=np.float32)
    g_alpha = np.zeros((K, M, M), dtype=np.float32)
    g_gamma = np.zeros(K, dtype=np.float32)
    lam_out = np.empty(N, dtype=np.float32)
    logsum = 0.0
    R = np.zeros(K, dtype=np.float32)
    Q = np.zeros(K, dtype=np.float32)
    C = np.zeros(K, dtype=np.float32)
    for i in range(N):
        p = mi[i]
        t = ti[i]
        lam = f32(mu[p])
        for k in range(K):
            g = gamma[k]
            el = t - anchor[k]
            c = f32(math.exp(-np.float64(g) * el))
            if c < thr:  # fold the lazy decay into the state at the current time
                elf = f32(el)
                for q in range(M):  # flush values below 1e-30 to zero: float32 denormals are very slow
                    vv = c * (elf * Sh[k, q] + Vh[k, q])
                    sv = c * Sh[k, q]
                    Vh[k, q] = vv if abs(vv) > TINY else f32(0.0)
                    Sh[k, q] = sv if sv > TINY else f32(0.0)
                anchor[k] = t
                el = 0.0
                c = f32(1.0)
            elf = f32(el)
            a = alpha[k, p]
            shk = Sh[k]
            vhk = Vh[k]
            s = f32(0.0)
            v = f32(0.0)
            for q in range(M):
                s += a[q] * shk[q]
                v += a[q] * vhk[q]
            R[k] = c * s
            Q[k] = c * (elf * s + v)
            C[k] = c
            lam += g * R[k]
        lam_out[i] = lam
        logsum += math.log(lam)
        inv = f32(1.0) / lam
        g_mu[p] += inv
        for k in range(K):
            g = gamma[k]
            g_gamma[k] += (R[k] - g * Q[k]) * inv
            w = g * C[k] * inv
            ga = g_alpha[k, p]
            shk = Sh[k]
            for q in range(M):
                ga[q] += w * shk[q]
            # event i joins the history of kernel k (age 0 at time t)
            ic = f32(1.0) / C[k]
            Sh[k, p] += ic
            Vh[k, p] += f32(anchor[k] - t) * ic
    integ = _integral(ti, mi, np.float64(T), mu, alpha, gamma, g_mu, g_alpha, g_gamma)
    return logsum - integ, g_mu, g_alpha, g_gamma, lam_out


def fast_seq(ti, mi, T, mu, alpha, gamma, thr=THR):
    return _fast_seq(np.ascontiguousarray(ti, np.float64), np.ascontiguousarray(mi, np.int64), float(T),
                     np.ascontiguousarray(mu, np.float32), np.ascontiguousarray(alpha, np.float32),
                     np.ascontiguousarray(gamma, np.float32), np.float32(thr))


@nb.njit(cache=True, fastmath=True)
def _chunk_states(ti, mi, M, gamma, i0, i1, thr):
    K = gamma.shape[0]
    f32 = np.float32
    Sh = np.zeros((K, M), dtype=np.float32)
    Vh = np.zeros((K, M), dtype=np.float32)
    anchor = np.zeros(K, dtype=np.float64)
    for k in range(K):
        anchor[k] = ti[i0]
    for i in range(i0, i1):
        p = mi[i]
        t = ti[i]
        for k in range(K):
            el = t - anchor[k]
            c = f32(math.exp(-np.float64(gamma[k]) * el))
            if c < thr:
                elf = f32(el)
                for q in range(M):
                    vv = c * (elf * Sh[k, q] + Vh[k, q])
                    sv = c * Sh[k, q]
                    Vh[k, q] = vv if abs(vv) > TINY else f32(0.0)
                    Sh[k, q] = sv if sv > TINY else f32(0.0)
                anchor[k] = t
                c = f32(1.0)
            ic = f32(1.0) / c
            Sh[k, p] += ic
            Vh[k, p] += f32(anchor[k] - t) * ic
    tl = ti[i1 - 1]
    S = np.empty((K, M), dtype=np.float32)
    U = np.empty((K, M), dtype=np.float32)
    for k in range(K):
        el = tl - anchor[k]
        c = f32(math.exp(-np.float64(gamma[k]) * el))
        elf = f32(el)
        for q in range(M):
            S[k, q] = c * Sh[k, q]
            U[k, q] = c * (elf * Sh[k, q] + Vh[k, q])
    return S, U


@nb.njit(parallel=True, cache=True, fastmath=True)
def _par_states(ti, mi, M, gamma, bounds, thr):
    nc = bounds.shape[0] - 1
    K = gamma.shape[0]
    FS = np.zeros((nc, K, M), dtype=np.float32)
    FU = np.zeros((nc, K, M), dtype=np.float32)
    for c in nb.prange(nc):
        S, U = _chunk_states(ti, mi, M, gamma, bounds[c], bounds[c + 1], thr)
        FS[c] = S
        FU[c] = U
    return FS, FU


@nb.njit(cache=True, fastmath=True)
def _chunk_eval(ti, mi, mu, alpha, gamma, i0, i1, S0, U0, t0, thr, g_alpha, lam_out):
    """Pass 2 for events [i0, i1), starting from the exact state (S0, U0) at time t0 (age form, includes all
    events before i0). Accumulates d L / d alpha into the private g_alpha; returns (logsum, g_mu, g_gamma)."""
    K, M, _ = alpha.shape
    f32 = np.float32
    Sh = S0.copy()
    Vh = U0.copy()            # with anchor = t0 and c = 1:  U = Vhat
    anchor = np.full(K, t0)
    g_mu = np.zeros(M, dtype=np.float32)
    g_gamma = np.zeros(K, dtype=np.float32)
    logsum = 0.0
    R = np.zeros(K, dtype=np.float32)
    Q = np.zeros(K, dtype=np.float32)
    C = np.zeros(K, dtype=np.float32)
    for i in range(i0, i1):
        p = mi[i]
        t = ti[i]
        lam = f32(mu[p])
        for k in range(K):
            g = gamma[k]
            el = t - anchor[k]
            c = f32(math.exp(-np.float64(g) * el))
            if c < thr:
                elf = f32(el)
                for q in range(M):
                    vv = c * (elf * Sh[k, q] + Vh[k, q])
                    sv = c * Sh[k, q]
                    Vh[k, q] = vv if abs(vv) > TINY else f32(0.0)
                    Sh[k, q] = sv if sv > TINY else f32(0.0)
                anchor[k] = t
                el = 0.0
                c = f32(1.0)
            elf = f32(el)
            a = alpha[k, p]
            shk = Sh[k]
            vhk = Vh[k]
            s = f32(0.0)
            v = f32(0.0)
            for q in range(M):
                s += a[q] * shk[q]
                v += a[q] * vhk[q]
            R[k] = c * s
            Q[k] = c * (elf * s + v)
            C[k] = c
            lam += g * R[k]
        lam_out[i] = lam
        logsum += math.log(lam)
        inv = f32(1.0) / lam
        g_mu[p] += inv
        for k in range(K):
            g = gamma[k]
            g_gamma[k] += (R[k] - g * Q[k]) * inv
            w = g * C[k] * inv
            ga = g_alpha[k, p]
            shk = Sh[k]
            for q in range(M):
                ga[q] += w * shk[q]
            ic = f32(1.0) / C[k]
            Sh[k, p] += ic
            Vh[k, p] += f32(anchor[k] - t) * ic
    return logsum, g_mu, g_gamma


@nb.njit(parallel=True, cache=True, fastmath=True)
def _par_eval(ti, mi, mu, alpha, gamma, bounds, IS, IU, thr, GA):
    nc = bounds.shape[0] - 1
    K, M, _ = alpha.shape
    N = ti.shape[0]
    GM = np.zeros((nc, M), dtype=np.float32)
    GG = np.zeros((nc, K), dtype=np.float32)
    LS = np.zeros(nc, dtype=np.float64)
    lam = np.empty(N, dtype=np.float32)
    for c in nb.prange(nc):
        GA[c][:] = 0.0  # reused workspace, zeroed by its own thread
        i0 = bounds[c]
        t0 = ti[i0 - 1] if i0 > 0 else ti[0]
        ls, gm, gg = _chunk_eval(ti, mi, mu, alpha, gamma, i0, bounds[c + 1], IS[c], IU[c], t0, thr, GA[c], lam)
        LS[c] = ls
        GM[c] = gm
        GG[c] = gg
    # reduction over chunks, parallel over all K*M rows (not only over K)
    g_alpha = np.zeros((K, M, M), dtype=np.float32)
    for r in nb.prange(K * M):
        k = r // M
        p = r - k * M
        for c in range(nc):
            for q in range(M):
                g_alpha[k, p, q] += GA[c, k, p, q]
    g_mu = np.zeros(M, dtype=np.float32)
    g_gamma = np.zeros(K, dtype=np.float32)
    logsum = 0.0
    for c in range(nc):
        g_mu += GM[c]
        g_gamma += GG[c]
        logsum += LS[c]
    return logsum, g_mu, g_alpha, g_gamma, lam


@nb.njit(cache=True)
def _combine(ti, gamma, bounds, FS, FU):
    """Exact initial state of every chunk: I[c] = state at ti[bounds[c]-1] including all earlier events."""
    nc, K, M = FS.shape
    IS = np.zeros((nc, K, M), dtype=np.float32)
    IU = np.zeros((nc, K, M), dtype=np.float32)
    for c in range(1, nc):
        dt = ti[bounds[c] - 1] - ti[bounds[c - 1] - 1] if c > 1 else 0.0
        for k in range(K):
            d = np.float32(math.exp(-np.float64(gamma[k]) * dt))
            dtf = np.float32(dt)
            for q in range(M):
                s_prev = IS[c - 1, k, q]
                IU[c, k, q] = d * (IU[c - 1, k, q] + dtf * s_prev) + FU[c - 1, k, q]
                IS[c, k, q] = d * s_prev + FS[c - 1, k, q]
    return IS, IU


_WS = {}  # per-chunk gradient workspace, allocated once and reused across epochs


def fast_par(ti, mi, T, mu, alpha, gamma, nchunks=None, thr=THR):
    """Multicore: the events are split into contiguous time chunks, one per thread. Pass 1 computes each chunk's
    final state from zero (O(1) per event); a short sequential combine gives every chunk its exact initial
    state; pass 2 evaluates every chunk in parallel with full-length dot products and private gradients."""
    ti = np.ascontiguousarray(ti, np.float64)
    mi = np.ascontiguousarray(mi, np.int64)
    al = np.ascontiguousarray(alpha, np.float32)
    ga = np.ascontiguousarray(gamma, np.float32)
    mu_ = np.ascontiguousarray(mu, np.float32)
    N = ti.shape[0]
    K, M, _ = al.shape
    nc = max(1, min(nchunks or nb.get_num_threads(), N))
    bounds = np.linspace(0, N, nc + 1).astype(np.int64)
    FS, FU = _par_states(ti, mi, M, ga, bounds, np.float32(thr))
    IS, IU = _combine(ti, ga, bounds, FS, FU)
    GA = _WS.get((nc, K, M))
    if GA is None:
        _WS.clear()
        GA = _WS[(nc, K, M)] = np.empty((nc, K, M, M), dtype=np.float32)
    logsum, g_mu, g_alpha, g_gamma, lam = _par_eval(ti, mi, mu_, al, ga, bounds, IS, IU, np.float32(thr), GA)
    integ = _integral(ti, mi, float(T), mu_, al, ga, g_mu, g_alpha, g_gamma)
    return logsum - integ, g_mu, g_alpha, g_gamma, lam
