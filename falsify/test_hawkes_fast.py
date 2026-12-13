"""Validate hawkes_fast (float32, lazy decay) against the float64 reference hawkes_ref (dense, age form), and time it.
Run: python falsify/test_hawkes_fast.py"""
import sys
import time

import numpy as np

import hawkes_fast as F
import hawkes_ref as R
import hawkes_sim as S


def rel(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return float(np.max(np.abs(a - b) / (np.abs(b) + 1e-12))), float(np.linalg.norm(a - b) / np.linalg.norm(b))


ok = True
for (M, K, N, seed, shift) in [(10, 3, 20000, 0, 0.0), (50, 3, 50000, 1, 0.0), (10, 3, 20000, 2, 1e5), (200, 3, 30000, 3, 0.0)]:
    mu, al, ga = S.appendix_d_params(M, K, seed)
    ti, mi, T = S.simulate(mu, al, ga, N, seed)
    ti, T = ti + shift, T + shift
    ti32 = ti.astype(np.float32).astype(np.float64)
    T32 = float(np.float32(T))
    rng = np.random.default_rng(seed)
    al0 = (0.01 + 0.09 * rng.random((K, M, M)))
    ref = R.loglik_and_grads(ti32, mi, T32, mu, al0, ga, np.float64)
    d32 = R.loglik_and_grads(ti32, mi, T32, mu, al0, ga, np.float32)
    for name, f in [("fast_seq", lambda: F.fast_seq(ti32, mi, T32, mu, al0, ga)),
                    ("fast_par", lambda: F.fast_par(ti32, mi, T32, mu, al0, ga, nchunks=7))]:
        out = f()
        e = dict(L=abs(out[0] - ref[0]) / abs(ref[0]), mu=rel(out[1], ref[1]), alpha=rel(out[2], ref[2]),
                 gamma=rel(out[3], ref[3]), lam=rel(out[4], ref[4]))
        e32 = dict(mu=rel(d32[1], ref[1]), alpha=rel(d32[2], ref[2]), gamma=rel(d32[3], ref[3]))
        print(f"M={M} N={N} shift={shift:g} {name}: L {e['L']:.1e} | lam max {e['lam'][0]:.1e} | "
              f"grad norm-rel mu {e['mu'][1]:.1e} alpha {e['alpha'][1]:.1e} gamma {e['gamma'][1]:.1e} | "
              f"gamma max-rel {e['gamma'][0]:.1e} (dense float32 recurrence: {e32['gamma'][0]:.1e}; alpha norm {e32['alpha'][1]:.1e})")
        if not (e['L'] < 1e-5 and e['lam'][0] < 1e-4 and e['alpha'][1] < 1e-4 and e['mu'][1] < 1e-4
                and e['gamma'][0] < max(1e-4, 10 * e32['gamma'][0])):
            ok = False

# the timed configuration itself: M=1000, K=3, hub-and-spoke data, N=131072, chunks = 31 and = all threads
import os  # noqa: E402
import numba as nb  # noqa: E402
M, K, N = 1000, 3, 131072
mu, al, ga = S.hub_spoke_params(M, K)
ti, mi, T = S.simulate(mu, al, ga, N, 0)
ti32 = ti.astype(np.float32).astype(np.float64)
T32 = float(np.float32(T))
al0 = 0.01 + 0.09 * np.random.default_rng(0).random((K, M, M))
ref = R.loglik_and_grads(ti32, mi, T32, mu, al0, ga, np.float64)
d32 = R.loglik_and_grads(ti32, mi, T32, mu, al0, ga, np.float32)
for nchunks in sorted({31, nb.get_num_threads(), os.cpu_count() or 1}):
    for name, f in [("fast_seq", lambda: F.fast_seq(ti32, mi, T32, mu, al0, ga)),
                    (f"fast_par nchunks={nchunks}", lambda: F.fast_par(ti32, mi, T32, mu, al0, ga, nchunks=nchunks))]:
        out = f()
        e = dict(L=abs(out[0] - ref[0]) / abs(ref[0]), mu=rel(out[1], ref[1]), alpha=rel(out[2], ref[2]),
                 gamma=rel(out[3], ref[3]), lam=rel(out[4], ref[4]))
        print(f"TIMED CONFIG M={M} N={N} hub {name}: L {e['L']:.1e} | lam max {e['lam'][0]:.1e} | grad norm-rel mu "
              f"{e['mu'][1]:.1e} alpha {e['alpha'][1]:.1e} gamma {e['gamma'][1]:.1e} | gamma max-rel {e['gamma'][0]:.1e} "
              f"(dense float32: {rel(d32[3], ref[3])[0]:.1e})", flush=True)
        if not (e['L'] < 1e-5 and e['lam'][0] < 1e-4 and e['alpha'][1] < 1e-4 and e['mu'][1] < 1e-4
                and e['gamma'][0] < max(1e-4, 10 * rel(d32[3], ref[3])[0])):
            ok = False

if "--time" in sys.argv:
    import numba as nb
    M, K = 1000, 3
    mu, al, ga = S.hub_spoke_params(M, K)
    for N in [131072, 262144]:
        ti, mi, T = S.simulate(mu, al, ga, N, 0)
        al0 = 0.01 + 0.09 * np.random.default_rng(0).random((K, M, M))
        for name, f in [("fast_seq 1 thread", lambda: F.fast_seq(ti, mi, T, mu, al0, ga)),
                        (f"fast_par {nb.get_num_threads()} threads", lambda: F.fast_par(ti, mi, T, mu, al0, ga)),
                        ("old dense _seq 1 thread", lambda: R.loglik_and_grads(ti, mi, T, mu, al0, ga, np.float32))]:
            f()
            ts = []
            for _ in range(3):
                t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
            print(f"N={N} M={M} K={K} {name}: {min(ts):.3f} s (min of 3)", flush=True)

print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
