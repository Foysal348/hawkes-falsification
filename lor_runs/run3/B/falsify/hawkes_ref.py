"""Independent reference implementation of the multivariate exponential Hawkes log-likelihood and its exact gradients.

Model (paper eq. 1, constant base rate):  lambda_p(t) = mu_p + sum_{j: t_j < t} sum_k alpha[k, p, m_j] * gamma_k * exp(-gamma_k (t - t_j))
Log-likelihood (eq. 2):                   L = sum_i log lambda_{m_i}(t_i) - sum_p int_0^T lambda_p(t) dt
Here alpha has shape [K, M, M] and alpha[k, p, q] is the influence of node q on node p, as in HawkesTorch.

Everything is written in event AGES (t - t_j), never in absolute times, so nothing cancels catastrophically.
Per kernel k, two source-indexed states (q = source node):
    S[k, q](t) = sum_{j: m_j = q, t_j < t} exp(-gamma_k (t - t_j))
    U[k, q](t) = sum_{j: m_j = q, t_j < t} (t - t_j) exp(-gamma_k (t - t_j))
Between consecutive events (gap dt, d = exp(-gamma_k dt), previous event at node q0):
    S <- d * (S + e_q0)
    U <- d * (U + dt * (S_old + e_q0))
Then  R_k(t_i) = alpha[k, m_i, :] . S[k]   and   Q_k(t_i) = alpha[k, m_i, :] . U[k]
      lambda_i = mu[m_i] + sum_k gamma_k R_k
      d lambda_i / d mu[p]         = [p == m_i]
      d lambda_i / d alpha[k,p,q]  = [p == m_i] * gamma_k * S[k, q]
      d lambda_i / d gamma_k       = R_k - gamma_k * Q_k
Integral terms (closed form):
      int lambda_p = mu_p T + sum_j sum_k alpha[k, p, m_j] (1 - exp(-gamma_k (T - t_j)))
      d/d gamma_k of it = sum_j sum_p alpha[k, p, m_j] (T - t_j) exp(-gamma_k (T - t_j))

Cost is O(N * M * K) per evaluation, the same as the paper's sequential recurrence and its prefix scan.

Functions:
  loglik_and_grads(ti, mi, T, mu, alpha, gamma, dtype)    numba, sequential, 1 thread (float64 reference or float32 baseline)
  loglik_and_grads_parallel(...)                           numba, two passes parallel over source-node blocks (multicore baseline)
  naive_loglik_torch(...)                                  O(N^2) torch version, for autograd validation at small N
"""
import math

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _integral(ti, mi, T, mu, alpha, gamma, g_mu, g_alpha, g_gamma):
    """Closed-form compensator and its gradients, grouped by source node: O(N K + K M^2)."""
    N = ti.shape[0]
    K, M, _ = alpha.shape
    dt_ = alpha.dtype.type
    c1 = np.zeros((K, M), dtype=np.float64)   # sum over events of node q of (1 - e^{-gamma_k (T - t_j)})
    c2 = np.zeros((K, M), dtype=np.float64)   # sum over events of node q of (T - t_j) e^{-gamma_k (T - t_j)}
    for j in range(N):
        q = mi[j]
        age = T - ti[j]
        for k in range(K):
            g = np.float64(gamma[k])
            c1[k, q] += -math.expm1(-g * age)
            c2[k, q] += age * math.exp(-g * age)
    integ = np.float64(0.0)
    for p in range(M):
        integ += np.float64(mu[p]) * T
        g_mu[p] -= dt_(T)
    for k in range(K):
        for q in range(M):
            colsum = np.float64(0.0)
            for p in range(M):
                colsum += np.float64(alpha[k, p, q])
            integ += colsum * c1[k, q]
            g_gamma[k] -= dt_(colsum * c2[k, q])
        for p in range(M):
            for q in range(M):
                g_alpha[k, p, q] -= dt_(c1[k, q])
    return integ


@nb.njit(cache=True, fastmath=True)
def _seq(ti, mi, T, mu, alpha, gamma):
    N = ti.shape[0]
    K, M, _ = alpha.shape
    dt_ = alpha.dtype.type
    S = np.zeros((K, M), dtype=alpha.dtype)
    U = np.zeros((K, M), dtype=alpha.dtype)
    g_mu = np.zeros(M, dtype=alpha.dtype)
    g_alpha = np.zeros((K, M, M), dtype=alpha.dtype)
    g_gamma = np.zeros(K, dtype=alpha.dtype)
    logsum = np.float64(0.0)
    lam_out = np.empty(N, dtype=alpha.dtype)
    R = np.zeros(K, dtype=alpha.dtype)
    Q = np.zeros(K, dtype=alpha.dtype)
    for i in range(N):
        p = mi[i]
        dt = dt_(ti[i] - ti[i - 1]) if i > 0 else dt_(0.0)
        lam = mu[p]
        for k in range(K):
            d = dt_(math.exp(-gamma[k] * dt))
            Sk = S[k]
            Uk = U[k]
            a = alpha[k, p]
            if i > 0:
                Sk[mi[i - 1]] += dt_(1.0)   # the previous event joins the history (age 0)
            r = dt_(0.0)
            qq = dt_(0.0)
            for q in range(M):              # decay and dot products fused in one branch-free pass
                s_new = d * Sk[q]
                u_new = d * (Uk[q] + dt * Sk[q])
                Sk[q] = s_new
                Uk[q] = u_new
                r += a[q] * s_new
                qq += a[q] * u_new
            R[k] = r
            Q[k] = qq
            lam += gamma[k] * r
        lam_out[i] = lam
        logsum += math.log(lam)
        inv = dt_(1.0) / lam
        g_mu[p] += inv
        for k in range(K):
            g_gamma[k] += (R[k] - gamma[k] * Q[k]) * inv
            c = gamma[k] * inv
            ga = g_alpha[k, p]
            Sk = S[k]
            for q in range(M):
                ga[q] += c * Sk[q]
    integ = _integral(ti, mi, np.float64(T), mu, alpha, gamma, g_mu, g_alpha, g_gamma)
    return logsum - integ, g_mu, g_alpha, g_gamma, lam_out


def loglik_and_grads(ti, mi, T, mu, alpha, gamma, dtype=np.float64):
    """Returns (L, dL/dmu [M], dL/dalpha [K,M,M], dL/dgamma [K], intensities [N]) in `dtype`.
    Inter-event gaps are formed in float64 from the given times, then cast, as a float32 run would see them."""
    ti64 = np.ascontiguousarray(ti, dtype=np.float64)
    L, gm, ga, gg, lam = _seq(ti64, np.ascontiguousarray(mi, dtype=np.int64), float(T),
                              np.ascontiguousarray(mu, dtype=dtype), np.ascontiguousarray(alpha, dtype=dtype),
                              np.ascontiguousarray(gamma, dtype=dtype))
    return L, gm, ga, gg, lam


# ---------------------------------------------------------------- multicore baseline (two passes over node blocks)
@nb.njit(parallel=True, cache=True, fastmath=True)
def _par_pass1(ti, mi, alpha, gamma, nblk):
    """Each block owns source nodes [b0, b1) and accumulates its share of R_k(t_i), Q_k(t_i) for every event."""
    N = ti.shape[0]
    K, M, _ = alpha.shape
    dt_ = alpha.dtype.type
    partR = np.zeros((nblk, N, K), dtype=alpha.dtype)
    partQ = np.zeros((nblk, N, K), dtype=alpha.dtype)
    for b in nb.prange(nblk):
        b0 = b * M // nblk
        b1 = (b + 1) * M // nblk
        S = np.zeros((K, b1 - b0), dtype=alpha.dtype)
        U = np.zeros((K, b1 - b0), dtype=alpha.dtype)
        for i in range(N):
            p = mi[i]
            if i > 0:
                dt = dt_(ti[i] - ti[i - 1])
                q0 = mi[i - 1]
                for k in range(K):
                    d = dt_(math.exp(-gamma[k] * dt))
                    if b0 <= q0 < b1:
                        S[k, q0 - b0] += dt_(1.0)
                    for qi in range(b1 - b0):
                        U[k, qi] = d * (U[k, qi] + dt * S[k, qi])
                        S[k, qi] = d * S[k, qi]
            for k in range(K):
                r = dt_(0.0)
                qq = dt_(0.0)
                for qi in range(b1 - b0):
                    a = alpha[k, p, qi + b0]
                    r += a * S[k, qi]
                    qq += a * U[k, qi]
                partR[b, i, k] = r
                partQ[b, i, k] = qq
    return partR, partQ


@nb.njit(parallel=True, cache=True, fastmath=True)
def _par_pass2(ti, mi, alpha, gamma, inv_lam, nblk):
    """Each block recomputes its S states and accumulates d L / d alpha[k, :, block]."""
    N = ti.shape[0]
    K, M, _ = alpha.shape
    dt_ = alpha.dtype.type
    g_alpha = np.zeros((K, M, M), dtype=alpha.dtype)
    for b in nb.prange(nblk):
        b0 = b * M // nblk
        b1 = (b + 1) * M // nblk
        S = np.zeros((K, b1 - b0), dtype=alpha.dtype)
        for i in range(N):
            p = mi[i]
            if i > 0:
                dt = dt_(ti[i] - ti[i - 1])
                q0 = mi[i - 1]
                for k in range(K):
                    d = dt_(math.exp(-gamma[k] * dt))
                    if b0 <= q0 < b1:
                        S[k, q0 - b0] += dt_(1.0)
                    for qi in range(b1 - b0):
                        S[k, qi] = d * S[k, qi]
            for k in range(K):
                c = gamma[k] * inv_lam[i]
                for qi in range(b1 - b0):
                    g_alpha[k, p, qi + b0] += c * S[k, qi]
    return g_alpha


@nb.njit(cache=True)
def _par_finish(ti, mi, T, mu, alpha, gamma, R, Q, g_alpha):
    N = ti.shape[0]
    K, M, _ = alpha.shape
    dt_ = alpha.dtype.type
    g_mu = np.zeros(M, dtype=alpha.dtype)
    g_gamma = np.zeros(K, dtype=alpha.dtype)
    lam = np.empty(N, dtype=alpha.dtype)
    logsum = np.float64(0.0)
    for i in range(N):
        l = mu[mi[i]]
        for k in range(K):
            l += gamma[k] * R[i, k]
        lam[i] = l
        logsum += math.log(l)
        inv = dt_(1.0) / l
        g_mu[mi[i]] += inv
        for k in range(K):
            g_gamma[k] += (R[i, k] - gamma[k] * Q[i, k]) * inv
    integ = _integral(ti, mi, np.float64(T), mu, alpha, gamma, g_mu, g_alpha, g_gamma)
    return logsum - integ, g_mu, g_gamma, lam


def loglik_and_grads_parallel(ti, mi, T, mu, alpha, gamma, dtype=np.float32, nblk=None):
    """Same outputs as loglik_and_grads, computed with numba threads over blocks of source nodes."""
    ti64 = np.ascontiguousarray(ti, dtype=np.float64)
    mi64 = np.ascontiguousarray(mi, dtype=np.int64)
    al = np.ascontiguousarray(alpha, dtype=dtype)
    ga_ = np.ascontiguousarray(gamma, dtype=dtype)
    mu_ = np.ascontiguousarray(mu, dtype=dtype)
    nblk = nblk or nb.get_num_threads()
    nblk = max(1, min(nblk, al.shape[1]))
    pR, pQ = _par_pass1(ti64, mi64, al, ga_, nblk)
    R, Q = pR.sum(0), pQ.sum(0)
    lam_tmp = mu_[mi64] + (ga_[None, :] * R).sum(1)
    g_alpha = _par_pass2(ti64, mi64, al, ga_, (1.0 / lam_tmp).astype(dtype), nblk)
    L, g_mu, g_gamma, lam = _par_finish(ti64, mi64, float(T), mu_, al, ga_, R, Q, g_alpha)
    return L, g_mu, g_alpha, g_gamma, lam


# ---------------------------------------------------------------- O(N^2) torch version for validation
def naive_loglik_torch(ti, mi, T, mu, alpha, gamma):
    """Direct double sum, differentiable. All inputs torch tensors (use float64)."""
    import torch
    dt = ti[:, None] - ti[None, :]  # [N, N], i - j
    mask = dt > 0
    dtp = torch.where(mask, dt, torch.zeros_like(dt))
    kern = gamma[:, None, None] * torch.exp(-gamma[:, None, None] * dtp[None]) * mask[None]  # [K, N, N]
    a = alpha[:, mi][:, :, mi]  # [K, N(target=i), N(source=j)] = alpha[k, m_i, m_j]
    lam = mu[mi] + (a * kern).sum((0, 2))
    age = T - ti
    integ = mu.sum() * T + (alpha.sum(1)[:, mi] * (-torch.expm1(-gamma[:, None] * age[None]))).sum()
    return torch.log(lam).sum() - integ, lam
