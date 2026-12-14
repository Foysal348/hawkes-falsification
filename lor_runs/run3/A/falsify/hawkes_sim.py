"""Fast exact simulation of a multivariate exponential Hawkes process (Ogata thinning with the recursive state),
written in numba so that sequences of 1e7+ events can be generated in minutes. The output is the same kind of
data as the authors' simulator: sorted times ti (float64) and nodes mi (int64) on [0, T].

alpha[k, p, q] = influence of node q on node p through kernel k (gamma_k e^{-gamma_k t} integrates to one).
"""
import math

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _simulate(mu, alpha, gamma, n_max, seed):
    np.random.seed(seed)
    K, M, _ = alpha.shape
    ti = np.empty(n_max, dtype=np.float64)
    mi = np.empty(n_max, dtype=np.int64)
    R = np.zeros((K, M))  # R[k, p] = sum_j alpha[k, p, m_j] e^{-gamma_k (t - t_j)}, just after the last accepted event
    t = 0.0
    n = 0
    mu_sum = mu.sum()
    while n < n_max:
        # upper bound: intensity only decays until the next event
        lam_bar = mu_sum
        for k in range(K):
            for p in range(M):
                lam_bar += gamma[k] * R[k, p]
        w = -math.log(np.random.random()) / lam_bar
        t_new = t + w
        for k in range(K):
            d = math.exp(-gamma[k] * w)
            for p in range(M):
                R[k, p] *= d
        t = t_new
        lam = np.empty(M)
        tot = 0.0
        for p in range(M):
            v = mu[p]
            for k in range(K):
                v += gamma[k] * R[k, p]
            lam[p] = v
            tot += v
        if np.random.random() * lam_bar <= tot:
            u = np.random.random() * tot
            acc = 0.0
            m = M - 1
            for p in range(M):
                acc += lam[p]
                if u <= acc:
                    m = p
                    break
            ti[n] = t
            mi[n] = m
            n += 1
            for k in range(K):
                for p in range(M):
                    R[k, p] += alpha[k, p, m]
    return ti, mi


def simulate(mu, alpha, gamma, n_events, seed=0):
    ti, mi = _simulate(np.asarray(mu, np.float64), np.asarray(alpha, np.float64), np.asarray(gamma, np.float64),
                       int(n_events), int(seed))
    T = float(ti[-1])
    return ti, mi, T


def appendix_d_params(M=10, K=3, seed=0):
    """Appendix D setting (M = 10, K = 3). The paper does not give the simulation parameters, so: gamma = (0.5, 1.5, 4),
    mu = 0.1, alpha ~ U(0, 0.02) (branching ratio <= K*M*0.02 = 0.6 < 1, stable)."""
    rng = np.random.default_rng(1000 + seed)
    gamma = np.array([0.5, 1.5, 4.0][:K])
    mu = np.full(M, 0.1)
    alpha = rng.uniform(0.0, 0.02, (K, M, M))
    return mu, alpha, gamma


def hub_spoke_params(M=1000, K=3):
    """Section 4.1 / Figure 2 setting as described in the paper: gamma = 1.5, one row of the interaction matrix set to
    0.1 (here: node 0 is excited by every node), hub base rate 0.1. The paper does not state the other nodes' base rate;
    0.01 is used. Timing does not depend on these values (every method does O(N*M*K) work per epoch)."""
    gamma = np.array([1.5] * K)
    mu = np.full(M, 0.01)
    mu[0] = 0.1
    alpha = np.zeros((K, M, M))
    alpha[:, 0, :] = 0.1 / K
    return mu, alpha, gamma
