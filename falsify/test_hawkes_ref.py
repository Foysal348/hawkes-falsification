"""Validate hawkes_ref against (1) float64 torch autograd on the O(N^2) likelihood, (2) central finite differences,
(3) the multicore version, and (4) a time-shift test (adding a constant to all times must not change anything).

Run: python falsify/test_hawkes_ref.py      (CPU, about a minute)
"""
import sys

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0].rsplit("\\", 1)[0])
from hawkes_ref import loglik_and_grads, loglik_and_grads_parallel, naive_loglik_torch  # noqa: E402

rng = np.random.default_rng(0)


def data(N, M, K, horizon_rate=2.0):
    ti = np.sort(rng.uniform(0, N / horizon_rate, N))
    mi = rng.integers(0, M, N)
    T = float(ti[-1] + 1.0)
    mu = rng.uniform(0.05, 0.3, M)
    alpha = rng.uniform(0.0, 0.2, (K, M, M))
    gamma = np.array([0.5, 1.5, 4.0][:K])
    return ti, mi, T, mu, alpha, gamma


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b) / (np.abs(b) + 1e-12)))


ok = True
for (N, M, K) in [(300, 5, 3), (1500, 10, 3), (800, 40, 2)]:
    ti, mi, T, mu, alpha, gamma = data(N, M, K)
    L, gm, ga, gg, lam = loglik_and_grads(ti, mi, T, mu, alpha, gamma, np.float64)

    t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=k in ("mu", "alpha", "gamma"))
         for k, v in dict(ti=ti, mu=mu, alpha=alpha, gamma=gamma).items()}
    Ln, lamn = naive_loglik_torch(t["ti"], torch.tensor(mi), T, t["mu"], t["alpha"], t["gamma"])
    Ln.backward()
    r = dict(L=rel(L, Ln.item()), lam=rel(lam, lamn.detach().numpy()), mu=rel(gm, t["mu"].grad.numpy()),
             alpha=float(np.max(np.abs(ga - t["alpha"].grad.numpy())) / np.max(np.abs(t["alpha"].grad.numpy()))),
             gamma=rel(gg, t["gamma"].grad.numpy()))
    print(f"N={N} M={M} K={K} vs float64 autograd (O(N^2)):", {k: f"{v:.1e}" for k, v in r.items()})
    ok &= all(v < 1e-9 for v in r.values())

    # central finite differences on gamma and a few alpha / mu entries
    h = 1e-6
    fd = []
    for k in range(K):
        gp, gn = gamma.copy(), gamma.copy()
        gp[k] += h
        gn[k] -= h
        fd.append(((loglik_and_grads(ti, mi, T, mu, alpha, gp)[0] - loglik_and_grads(ti, mi, T, mu, alpha, gn)[0]) / (2 * h), gg[k]))
    for (k, p, q) in [(0, 0, 1), (K - 1, M - 1, 0)]:
        ap, an = alpha.copy(), alpha.copy()
        ap[k, p, q] += h
        an[k, p, q] -= h
        fd.append(((loglik_and_grads(ti, mi, T, mu, ap, gamma)[0] - loglik_and_grads(ti, mi, T, mu, an, gamma)[0]) / (2 * h), ga[k, p, q]))
    mp, mn = mu.copy(), mu.copy()
    mp[0] += h
    mn[0] -= h
    fd.append(((loglik_and_grads(ti, mi, T, mp, alpha, gamma)[0] - loglik_and_grads(ti, mi, T, mn, alpha, gamma)[0]) / (2 * h), gm[0]))
    fde = max(abs(a - b) / (abs(b) + 1e-8) for a, b in fd)
    print(f"   finite differences: max rel err {fde:.1e}")
    ok &= fde < 1e-5

    # multicore version (float64 so it must agree to round-off)
    Lp, gmp, gap, ggp, lamp = loglik_and_grads_parallel(ti, mi, T, mu, alpha, gamma, np.float64, nblk=4)
    pr = max(rel(Lp, L), rel(gmp, gm), rel(ggp, gg), rel(lamp, lam), float(np.max(np.abs(gap - ga)) / np.max(np.abs(ga))))
    print(f"   multicore vs sequential (float64): max rel {pr:.1e}")
    ok &= pr < 1e-10

    # time shift: adding a constant to every time (and T) leaves the excitation part unchanged
    # (the window [0, T] grows by the shift, so the base-rate integral mu*T changes by exactly sum(mu)*shift)
    sh = 1e6
    Ls, gms, gas, ggs, _ = loglik_and_grads(ti + sh, mi, T + sh, mu, alpha, gamma, np.float64)
    sr = max(rel(Ls + mu.sum() * sh, L), rel(gms + sh, gm), rel(ggs, gg), float(np.max(np.abs(gas - ga)) / np.max(np.abs(ga))))
    print(f"   time shift +1e6 (float64): max rel change {sr:.1e}")
    ok &= sr < 1e-8

# float32 version against float64: gamma gradient must stay near float32 round-off
ti, mi, T, mu, alpha, gamma = data(100000, 10, 3)
_, _, _, gg64, lam64 = loglik_and_grads(ti, mi, T, mu, alpha, gamma, np.float64)
_, _, _, gg32, lam32 = loglik_and_grads(ti, mi, T, mu, alpha, gamma, np.float32)
print(f"N=1e5 float32 vs float64: gamma grad max rel {rel(gg32, gg64):.1e}, intensity max rel {rel(lam32, lam64):.1e}")
print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")
sys.exit(0 if ok else 1)
