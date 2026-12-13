"""Control for the accuracy metric: my own validated recurrence in float32 vs float64, far from and near the optimum.
Near the optimum the mu/alpha gradients approach zero, so the max-relative metric of Appendix D explodes even for a
correct float32 implementation; the gamma gradient does not. Run: python falsify/control_fp32.py"""
import numpy as np
import hawkes_ref as R
import hawkes_sim as S


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / (np.abs(b) + 1e-12)))


for N in [10000, 100000]:
    mu, al, ga = S.appendix_d_params(10, 3, 0)
    ti, mi, T = S.simulate(mu, al, ga, N, 0)
    ti32, T32 = ti.astype(np.float32).astype(np.float64), float(np.float32(T))
    points = {"far from optimum (accuracy-mode init)": (np.full(10, .05), 0.01 + 0.09 * np.random.default_rng(0).random((3, 10, 10)),
                                                         np.array([1., 2., 3.])),
              "near optimum (true parameters)": (mu, al, ga)}
    for lab, (m, a, g) in points.items():
        r64 = R.loglik_and_grads(ti32, mi, T32, m, a, g, np.float64)
        r32 = R.loglik_and_grads(ti32, mi, T32, m, a, g, np.float32)
        print(f"N={N} {lab}: float32 vs float64  mu={rel(r32[1], r64[1]):.1e}  alpha={rel(r32[2], r64[2]):.1e}  "
              f"gamma={rel(r32[3], r64[3]):.1e}")
