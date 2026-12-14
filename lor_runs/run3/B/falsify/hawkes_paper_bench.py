"""Hawkes (arXiv 2604.01342): tests of the PAPER-TIME code, HawkesTorch commit ae72972 (branch old/paper-version),
whose API differs from later commits (models.HawkesFullRank, config.HawkesFitConfig / HawkesRuntimeConfig).

Modes (each writes JSON into --out and prints everything it measures):
  probe     versions, signatures, alpha index convention of this commit.
  accuracy  Appendix D style: M = 10, K = 3, 5 seeds, N in --ns, 10 epochs of the library's Adam fit. At every epoch
            the library's manual gradients (prefix scan) are compared with (a) my float64 recurrence (hawkes_ref),
            (b) my float32 recurrence at the same iterate (control), (c) the library's own sequential implementation
            (intensity_implementation="sequential", N <= --seq_max), (d) the library's autograd mode
            (use_autograd_gradients=True). Metrics: per-element max-relative error (Appendix D) and vector-norm
            relative error. Two data settings:
              appd     my simulator (hawkes_sim.appendix_d_params), my initial point (as run 2), plus a +1e5 time shift;
              authors  the authors' own examples/simulate_data.py setting (hub S = 0.1, I = 0.9, K_sim = 1, gamma 1.5,
                       simulated with the library's own simulate(), until_time = 1e5) and the authors' examples/
                       fit_model.py initial point (gamma 0.1 x 3, init_scale 0.01, lr 0.1).
  timing    Figure 2 style, M = 1000, K = 3, hub-and-spoke data (as run 2). GPU: the library's fit-loop epoch
            (nll + L1 hinge penalty + backward + Adam step) with manual gradients (blelloch, hillis-steele) and with
            its autograd mode. CPU on the same host: my compiled float32 recurrence (hawkes_fast; 1 thread and all
            threads) including the same L1 penalty gradient and an Adam step in numpy; and the library's own
            sequential implementation on the CPU (the paper's CPU baseline), 1 thread and all threads, at small N.
  cpu       only the CPU arms of `timing` (for a CPU-only VM).
  memory    the library's own fit() at N in --ns (e.g. 2^24, 2^25), batch 2^19, 3 steps, M = 1000, K = 3, each N in a
            fresh subprocess, with the CUDA allocator capped at --mem_cap_gib (80 = the paper's A100 80GB).
"""
import argparse
import inspect
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hawkes_fast  # noqa: E402
import hawkes_ref  # noqa: E402
import hawkes_sim  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--mode", required=True, choices=["probe", "accuracy", "timing", "cpu", "memory", "memory_one"])
p.add_argument("--out", required=True)
p.add_argument("--ns", default="")
p.add_argument("--seeds", default="0,1,2,3,4")
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--data", default="appd,authors")
p.add_argument("--seq_max", type=int, default=10000)
p.add_argument("--batch", type=int, default=2 ** 19)
p.add_argument("--timing_epochs", type=int, default=25)
p.add_argument("--cpu_epochs", type=int, default=10)
p.add_argument("--authors_cpu_ns", default="4096,8192,16384")
p.add_argument("--lib_cpu_max", type=int, default=262144, help="largest N for the library's own CPU prefix-scan arms")
p.add_argument("--mem_cap_gib", type=float, default=79.0)  # usable memory of an A100 80GB (~79.2 GiB)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--cache", default="sim_cache")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

from hawkes import models  # noqa: E402
from hawkes.utils import config, utils  # noqa: E402

dev = torch.device(args.device)
if args.mode != "cpu":
    assert torch.cuda.is_available() and dev.type == "cuda", "GPU modes need a visible CUDA GPU; refusing to run on CPU"
try:
    NCPU = len(os.sched_getaffinity(0))  # CPUs this process may actually use (cgroup / affinity), not os.cpu_count()
except AttributeError:
    NCPU = os.cpu_count()
hawkes_ref.nb.set_num_threads(min(NCPU, hawkes_ref.nb.config.NUMBA_NUM_THREADS))
ns = [int(v) for v in args.ns.split(",") if v]
env = dict(torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(),
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, device=str(dev),
           torch_threads=torch.get_num_threads(), numba_threads=hawkes_ref.nb.get_num_threads(), cpus=os.cpu_count(),
           cpus_affinity=NCPU, numba_max_threads=hawkes_ref.nb.config.NUMBA_NUM_THREADS,
           numba=hawkes_ref.nb.__version__, numpy=np.__version__)
print("ENV", json.dumps(env), flush=True)


def save(name, obj):
    with open(os.path.join(args.out, f"{args.mode}_{name}.json"), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize()


def make_model(M, K, gamma0, mu0, alpha0_lib, rc=None, device=None):
    device = device or dev
    m = models.HawkesFullRank(M, gamma=torch.tensor(np.asarray(gamma0), dtype=torch.float32, device=device),
                              gamma_param=True, runtime_config=rc or config.HawkesRuntimeConfig()).to(device)
    with torch.no_grad():
        m.mu = torch.tensor(np.asarray(mu0), dtype=torch.float32, device=device)
        m.alpha = torch.tensor(np.asarray(alpha0_lib), dtype=torch.float32, device=device)
    return m


def copy_params(src, dst):
    with torch.no_grad():
        for (n1, p1), (n2, p2) in zip(src.named_parameters(), dst.named_parameters()):
            assert n1 == n2
            p2.copy_(p1.to(p2.device))


def seq_of(ti, mi, T, M, device=None):
    device = device or dev
    return utils.EventSequence(ti=torch.tensor(ti, dtype=torch.float32, device=device),
                               mi=torch.tensor(mi, dtype=torch.long, device=device), T=float(T), M=M)


def constrained(model):
    return (model.mu.detach().double().cpu().numpy(), model.alpha.detach().double().cpu().numpy(),
            model.gamma.detach().double().cpu().numpy())


def grads_constrained(model):
    """d(-L/N)/d theta for theta = mu, alpha (library convention), gamma, from raw-parameter grads (softplus)."""
    out = {}
    for name, prm in model.named_parameters():
        if prm.grad is not None:
            out[name] = (prm.grad.detach().double() / torch.sigmoid(prm.detach().double())).cpu().numpy()
    return out["_inv_mu"], out["_inv_alpha"], out.get("_inv_gamma")


def maxrel(x, ref):
    x, ref = np.asarray(x, np.float64), np.asarray(ref, np.float64)
    return float(np.max(np.abs(x - ref) / (np.abs(ref) + 1e-12)))


def normrel(x, ref):
    x, ref = np.asarray(x, np.float64).ravel(), np.asarray(ref, np.float64).ravel()
    return float(np.linalg.norm(x - ref) / (np.linalg.norm(ref) + 1e-300))


# ------------------------------------------------------------------------------------------------------------- probe
CONV = {}


def probe():
    import hawkes
    info = dict(env=env, hawkes_file=hawkes.__file__)
    for meth in ["__init__", "nll", "fit", "intensity_at_events", "simulate"]:
        f = getattr(models.HawkesFullRank, meth, None)
        info[f"HawkesFullRank.{meth}"] = str(inspect.signature(f)) if f else None
    info["HawkesRuntimeConfig"] = list(config.HawkesRuntimeConfig.__dataclass_fields__)
    info["HawkesFitConfig"] = list(config.HawkesFitConfig.__dataclass_fields__)
    M, K, N = 6, 3, 400
    mu, alpha, gamma = hawkes_sim.appendix_d_params(M, K, 0)
    alpha = alpha * 5
    ti, mi, T = hawkes_sim.simulate(mu, alpha, gamma, N, 0)
    model = make_model(M, K, gamma, mu, alpha)
    L_lib = -float(model.nll(seq_of(ti, mi, T, M))) * N
    L_same = hawkes_ref.loglik_and_grads(ti, mi, T, mu, alpha, gamma)[0]
    L_tr = hawkes_ref.loglik_and_grads(ti, mi, T, mu, alpha.transpose(0, 2, 1), gamma)[0]
    info["convention_check"] = dict(L_lib=L_lib, L_ref_same_index=L_same, L_ref_transposed=L_tr)
    info["alpha_convention"] = "same" if abs(L_lib - L_same) < abs(L_lib - L_tr) else "transposed"
    CONV["c"] = info["alpha_convention"]
    info["param_names"] = {k: list(v.shape) for k, v in model.named_parameters()}
    print(json.dumps(info, indent=1), flush=True)
    save("info", info)
    return info


def to_ref_fn():
    if "c" not in CONV:
        probe()
    return (lambda a: a) if CONV["c"] == "same" else (lambda a: a.transpose(0, 2, 1))


# ---------------------------------------------------------------------------------------------------------- accuracy
def authors_data(N, seed):
    """The authors' examples/simulate_data.py setting, simulated with the library's own simulate() (on the CPU)."""
    f = os.path.join(args.cache, f"authors_N{N}_s{seed}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["ti"], z["mi"], float(z["T"])
    M, S_, I_ = 10, 0.1, 0.9
    torch.manual_seed(seed)
    sim = models.HawkesFullRank(M, gamma=torch.tensor([1.5]), init_scale=0.1)
    with torch.no_grad():
        sim.mu = torch.tensor([S_] + [0.0] * (M - 1))
        a = [[0.0] * M for _ in range(M)]
        a[0] = [I_] * M
        sim.alpha = torch.tensor(a).unsqueeze(0)
    t0 = time.time()
    seq = sim.simulate(until_time=1e5, max_events=N)
    ti, mi, T = seq.ti.double().numpy(), seq.mi.numpy(), float(seq.T if seq.T is not None else seq.ti.max())
    print(f"  authors' simulate(): N={len(ti)} T={T:.4g} last event {ti[-1]:.4g} in {time.time() - t0:.0f}s", flush=True)
    os.makedirs(args.cache, exist_ok=True)
    np.savez(f, ti=ti, mi=mi, T=T)
    return ti, mi, T


def lib_grads(model, seq, batch):
    model.zero_grad()
    nll = model.nll(seq, batch_size=batch)
    nll.backward()
    g = grads_constrained(model)
    return float(nll.detach()), g


def accuracy():
    to_ref = to_ref_fn()
    K = 3
    rows = []
    for kind in args.data.split(","):
        M = 10
        for N in ns:
            for seed in [int(s) for s in args.seeds.split(",")]:
                if kind == "appd":
                    ti, mi, T = hawkes_sim.simulate(*hawkes_sim.appendix_d_params(M, K, seed), N, seed)
                    shifts = [0.0, 1e5]
                    rng = np.random.default_rng(seed)
                    gamma0, mu0, alpha0 = np.array([1.0, 2.0, 3.0]), np.full(M, 0.05), 0.01 + 0.09 * rng.random((K, M, M))
                else:
                    ti, mi, T = authors_data(N, seed)
                    shifts = [0.0]
                    gamma0, mu0, alpha0 = np.full(K, 0.1), np.full(M, 0.01), np.full((K, M, M), 0.01)
                Nn = len(ti)
                for shift in shifts:
                  model = m_seq = m_ag = seq = None
                  try:
                    tis, Ts = ti + shift, T + shift
                    model = make_model(M, K, gamma0, mu0, alpha0)
                    opt = torch.optim.Adam(model.parameters(), lr=0.1)
                    T32 = float(np.float32(Ts))  # library, reference and control all see the same float32 T
                    seq = seq_of(tis, mi, T32, M)
                    ti32 = seq.ti.double().cpu().numpy()
                    do_seq = Nn <= args.seq_max
                    m_seq = make_model(M, K, gamma0, mu0, alpha0, config.HawkesRuntimeConfig(
                        intensity_implementation="sequential")) if do_seq else None
                    m_ag = make_model(M, K, gamma0, mu0, alpha0, config.HawkesRuntimeConfig(use_autograd_gradients=True))
                    worst = {}
                    for ep in range(args.epochs):
                        nll_lib, (gm_l, ga_l, gg_l) = lib_grads(model, seq, min(args.batch, Nn))
                        mu_c, al_c, gam_c = constrained(model)
                        L, gm, ga, gg, _ = hawkes_ref.loglik_and_grads(ti32, mi, T32, mu_c, to_ref(al_c), gam_c)
                        _, cm, ca, cg, _ = hawkes_ref.loglik_and_grads(ti32, mi, T32, mu_c, to_ref(al_c), gam_c, np.float32)
                        sc = -Nn
                        r = dict(data=kind, N=Nn, seed=seed, shift=shift, epoch=ep, T=Ts,
                                 loglik=maxrel(-nll_lib * Nn, L),
                                 mu=maxrel(gm_l * sc, gm), alpha=maxrel(to_ref(ga_l * sc), ga), gamma=maxrel(gg_l * sc, gg),
                                 mu_norm=normrel(gm_l * sc, gm), alpha_norm=normrel(to_ref(ga_l * sc), ga),
                                 gamma_norm=normrel(gg_l * sc, gg),
                                 mu_ctrl=maxrel(cm, gm), alpha_ctrl=maxrel(ca, ga), gamma_ctrl=maxrel(cg, gg),
                                 mu_ctrl_norm=normrel(cm, gm), alpha_ctrl_norm=normrel(ca, ga),
                                 gamma_ctrl_norm=normrel(cg, gg),
                                 gamma_lib=(gg_l * sc).tolist(), gamma_ref=gg.tolist())
                        # run-3 rule 3, evaluated on THIS row (library and control at the same iterate)
                        r["rule_mu_norm"] = bool(r["mu_norm"] > 1e-4 and r["mu_ctrl_norm"] < 1e-4)
                        r["rule_alpha_norm"] = bool(r["alpha_norm"] > 1e-4 and r["alpha_ctrl_norm"] < 1e-4)
                        r["rule_gamma_norm"] = bool(r["gamma_norm"] > 1e-4 and r["gamma_ctrl_norm"] < 1e-4)
                        r["rule_gamma_maxrel"] = bool(r["gamma"] > 1e-4 and r["gamma_ctrl"] < 1e-4)
                        for tag, mm in [("autograd", m_ag), ("authors_seq", m_seq)]:
                            if mm is None:
                                continue
                            try:
                                copy_params(model, mm)
                                nll_o, (gm_o, ga_o, gg_o) = lib_grads(mm, seq, None)
                                r.update({f"{tag}_loglik": maxrel(-nll_o * Nn, L),
                                          f"{tag}_alpha_norm": normrel(to_ref(ga_o * sc), ga),
                                          f"{tag}_mu_norm": normrel(gm_o * sc, gm),
                                          f"{tag}_gamma": maxrel(gg_o * sc, gg),
                                          f"{tag}_gamma_vs_lib": maxrel(gg_l, gg_o)})
                            except Exception as e:  # noqa: BLE001
                                r[f"{tag}_error"] = repr(e)[:200]
                        rows.append(r)
                        for k, v in r.items():
                            if isinstance(v, float) and k not in ("T", "shift"):
                                worst[k] = max(worst.get(k, 0.0), v)
                        opt.step()  # uses the library gradients computed by lib_grads above
                    print(f"[{kind}] N={Nn} seed={seed} shift={shift:g} T={Ts:.4g}: worst over {args.epochs} epochs  " +
                          "  ".join(f"{k}={v:.2e}" for k, v in worst.items() if k != "epoch"), flush=True)
                  except Exception as e:  # noqa: BLE001  (record, keep going, never lose the SUMMARY)
                    traceback.print_exc()
                    rows.append(dict(data=kind, N=N, seed=seed, shift=shift, error=repr(e)[:600]))
                    print(f"[{kind}] N={N} seed={seed} shift={shift:g}: ERROR {e!r}", flush=True)
                  finally:
                    save("rows", rows)
                    del model, m_seq, m_ag, seq
                    torch.cuda.empty_cache() if dev.type == "cuda" else None
    summ = {}
    flags = ("rule_mu_norm", "rule_alpha_norm", "rule_gamma_norm", "rule_gamma_maxrel")
    for r in rows:
        key = f"{r['data']} N={r['N']} shift={r['shift']:g}"
        s = summ.setdefault(key, {"rows": 0, "errors": 0, **{f: 0 for f in flags}})
        if "error" in r:
            s["errors"] += 1
            continue
        s["rows"] += 1
        for f in flags:
            s[f] += int(r[f])
        for k, v in r.items():
            if isinstance(v, float) and k not in ("T", "shift"):
                s[k] = max(s.get(k, 0.0), v)
    print("SUMMARY worst over seeds x epochs (Appendix D bounds: intensity 1e-5, gradients 1e-4); rule_* = number of rows"
          " where the library error exceeds 1e-4 while my float32 control at the same iterate stays below 1e-4")
    for k, v in summ.items():
        print(f"  {k:28s} rows={v['rows']} errors={v['errors']} " + "  ".join(f"{f}={v[f]}" for f in flags) + "  " +
              "  ".join(f"{a}={b:.2e}" for a, b in v.items() if isinstance(b, float) and a != "epoch"), flush=True)
    save("summary", summ)


# ------------------------------------------------------------------------------------------------------------ timing
def hub_data(N):
    os.makedirs(args.cache, exist_ok=True)
    f = os.path.join(args.cache, f"hub_M1000_K3_N{N}_s0.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["ti"], z["mi"], float(z["T"])
    mu, alpha, gamma = hawkes_sim.hub_spoke_params(1000, 3)
    ti, mi, T = hawkes_sim.simulate(mu, alpha, gamma, N, 0)
    np.savez(f, ti=ti, mi=mi, T=T)
    return ti, mi, T


def init_point(M, K):
    rng = np.random.default_rng(0)
    return np.full(M, 0.05), 0.01 + 0.09 * rng.random((K, M, M)), np.array([0.5, 1.5, 4.0])


def time_library_epochs(seq, M, K, rc, epochs, batch, l1=0.01, hinge=0.05):
    mu0, alpha0, gamma0 = init_point(M, K)
    to_ref = to_ref_fn()
    model = make_model(M, K, gamma0, mu0, to_ref(alpha0), rc)  # to_ref is its own inverse (transpose)
    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    off = ~torch.eye(M, dtype=torch.bool, device=dev)[None]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(epochs):
        sync()
        t0 = time.perf_counter()
        opt.zero_grad()
        nll = model.nll(seq, batch_size=batch)
        a = model.alpha
        loss = nll + l1 * torch.where((a < hinge) & off, a, 0).sum()   # the fit() loop's L1 hinge penalty
        loss.backward()
        opt.step()
        sync()
        ts.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else None
    return ts, peak


class NumpyAdam:
    def __init__(self, shapes, lr=0.1):
        self.m = [np.zeros(s, np.float32) for s in shapes]
        self.v = [np.zeros(s, np.float32) for s in shapes]
        self.t, self.lr = 0, lr

    def step(self, params, grads):
        self.t += 1
        b1, b2 = 0.9, 0.999
        for x, g, m, v in zip(params, grads, self.m, self.v):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            x -= self.lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + 1e-8)


def time_cpu_fast(fn, ti, mi, T, M, K, epochs, l1=0.01, hinge=0.05):
    """One CPU epoch = NLL + all gradients (my compiled recurrence) + L1 hinge penalty gradient + Adam step."""
    mu, alpha, gamma = (x.astype(np.float32) for x in init_point(M, K))
    opt = NumpyAdam([mu.shape, alpha.shape, gamma.shape])
    off = ~np.eye(M, dtype=bool)[None]
    fn(ti[:2000], mi[:2000], ti[1999], mu, alpha, gamma)   # compile
    ts = []
    for _ in range(epochs):
        t0 = time.perf_counter()
        L, gm, ga, gg, _ = fn(ti, mi, T, mu, alpha, gamma)
        n = len(ti)
        g_mu, g_al, g_ga = -gm / n, -ga / n, -gg / n
        g_al = g_al + l1 * ((alpha < hinge) & off)
        opt.step([mu, alpha, gamma], [g_mu.astype(np.float32), g_al.astype(np.float32), g_ga.astype(np.float32)])
        np.maximum(mu, 1e-6, out=mu)
        np.maximum(alpha, 0.0, out=alpha)
        np.maximum(gamma, 1e-3, out=gamma)
        ts.append(time.perf_counter() - t0)
    return ts


def time_authors_cpu(ti, mi, T, M, K, threads, epochs=1):
    """The library's own sequential implementation (the paper's CPU baseline), on the CPU, fit-loop epoch."""
    torch.set_num_threads(threads)
    mu0, alpha0, gamma0 = init_point(M, K)
    to_ref = to_ref_fn()
    model = make_model(M, K, gamma0, mu0, to_ref(alpha0),
                       config.HawkesRuntimeConfig(intensity_implementation="sequential"), device=torch.device("cpu"))
    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    seq = seq_of(ti, mi, T, M, device=torch.device("cpu"))
    ts = []
    for _ in range(epochs):
        t0 = time.perf_counter()
        opt.zero_grad()
        model.nll(seq).backward()
        opt.step()
        ts.append(time.perf_counter() - t0)
    return ts


def cpu_arms(N, ti, mi, T, rows, tag_host):
    M, K = 1000, 3
    for name, fn in [("my_cpu_float32_1thread", lambda *a: _threads(1, hawkes_fast.fast_seq, *a)),
                     ("my_cpu_float32_allthreads", hawkes_fast.fast_par)]:
        try:
            ts = time_cpu_fast(fn, ti, mi, T, M, K, args.cpu_epochs)
            body = ts[1:]
            print(f"  {name:32s} median {statistics.median(body):.4f} s/epoch over {len(body)} (min {min(body):.4f}, "
                  f"max {max(body):.4f}) threads={hawkes_ref.nb.get_num_threads() if 'all' in name else 1}", flush=True)
            rows.append(dict(host=tag_host, N=N, M=M, K=K, arm=name, median_s=statistics.median(body), min_s=min(body),
                             max_s=max(body), all_s=ts, threads=hawkes_ref.nb.get_num_threads() if "all" in name else 1))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            rows.append(dict(host=tag_host, N=N, arm=name, error=repr(e)))


def _threads(n, fn, *a):
    old = hawkes_ref.nb.get_num_threads()
    hawkes_ref.nb.set_num_threads(n)
    try:
        return fn(*a)
    finally:
        hawkes_ref.nb.set_num_threads(old)


def authors_cpu_arms(rows, tag_host):
    M, K = 1000, 3
    for N in [int(v) for v in args.authors_cpu_ns.split(",") if v]:
        ti, mi, T = hub_data(N)
        for threads in sorted({1, NCPU}):
            try:
                ts = time_authors_cpu(ti, mi, T, M, K, threads)
                print(f"  authors_sequential_cpu N={N} threads={threads}: {ts[0]:.2f} s/epoch", flush=True)
                rows.append(dict(host=tag_host, N=N, M=M, K=K, arm=f"authors_sequential_cpu_{threads}threads",
                                 median_s=statistics.median(ts), all_s=ts, threads=threads))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                rows.append(dict(host=tag_host, N=N, arm="authors_sequential_cpu", error=repr(e)))
            save("rows", rows)
    torch.set_num_threads(NCPU)


def timing():
    rows = []
    M, K = 1000, 3
    E = args.timing_epochs
    for N in ns:
        ti, mi, T = hub_data(N)
        print(f"\n== N={N} M={M} K={K} T={T:.1f}", flush=True)
        if args.mode == "timing":
            seq = seq_of(ti, mi, T, M)
            for name, rc in [("lib_manual_gpu_blelloch", config.HawkesRuntimeConfig(prefix_scan_implementation="blelloch")),
                             ("lib_manual_gpu_hillis_steele",
                              config.HawkesRuntimeConfig(prefix_scan_implementation="hillis-steele")),
                             ("lib_autograd_gpu", config.HawkesRuntimeConfig(use_autograd_gradients=True))]:
                try:
                    ts, peak = time_library_epochs(seq, M, K, rc, E, min(args.batch, N))
                    body = ts[5:]
                    print(f"  {name:32s} median {statistics.median(body):.4f} s/epoch over {len(body)} (min "
                          f"{min(body):.4f}, max {max(body):.4f}), peak GPU {peak:.2f} GiB", flush=True)
                    rows.append(dict(host="gpu_vm", N=N, M=M, K=K, arm=name, median_s=statistics.median(body),
                                     min_s=min(body), max_s=max(body), all_s=ts, peak_gib=peak))
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    torch.cuda.empty_cache()
                    rows.append(dict(host="gpu_vm", N=N, arm=name, error=repr(e)))
                save("rows", rows)
            try:  # the library's own fit() loop, its own epoch_times (cross-check of my hand-written epoch)
                mu0, alpha0, gamma0 = init_point(M, K)
                fm = make_model(M, K, gamma0, mu0, to_ref_fn()(alpha0))
                out = fm.fit(seq, config.HawkesFitConfig(num_steps=E, batch_size=min(args.batch, N),
                                                         monitor_interval=10 ** 9, learning_rate=0.1,
                                                         l1_penalty=0.01, l1_hinge=0.05, nuc_penalty=0))
                et = list(out["epoch_times"])
                body = et[5:] if len(et) > 5 else et
                print(f"  {'lib_fit_gpu':32s} median {statistics.median(body):.4f} s/epoch over {len(body)} "
                      f"(library fit() epoch_times)", flush=True)
                rows.append(dict(host="gpu_vm", N=N, M=M, K=K, arm="lib_fit_gpu", median_s=statistics.median(body),
                                 min_s=min(body), max_s=max(body), all_s=et))
                del fm
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                rows.append(dict(host="gpu_vm", N=N, arm="lib_fit_gpu", error=repr(e)))
            save("rows", rows)
            del seq
            torch.cuda.empty_cache() if dev.type == "cuda" else None
        if args.mode == "cpu" and N <= args.lib_cpu_max:
            # the AUTHORS' OWN prefix scan on the CPU, all cores (their Appendix C runs it on 64 cores): a multicore
            # CPU baseline that does not depend on my implementation at all
            torch.set_num_threads(NCPU)
            seq = seq_of(ti, mi, T, M)
            for name, rc in [("lib_manual_cpu_blelloch", config.HawkesRuntimeConfig(prefix_scan_implementation="blelloch")),
                             ("lib_manual_cpu_hillis_steele",
                              config.HawkesRuntimeConfig(prefix_scan_implementation="hillis-steele"))]:
                try:
                    ts, _ = time_library_epochs(seq, M, K, rc, max(3, args.cpu_epochs), min(args.batch, N))
                    body = ts[1:]
                    print(f"  {name:32s} median {statistics.median(body):.4f} s/epoch over {len(body)} (min "
                          f"{min(body):.4f}, max {max(body):.4f}) torch threads={torch.get_num_threads()}", flush=True)
                    rows.append(dict(host="cpu_vm", N=N, M=M, K=K, arm=name, median_s=statistics.median(body),
                                     min_s=min(body), max_s=max(body), all_s=ts, threads=torch.get_num_threads()))
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    rows.append(dict(host="cpu_vm", N=N, arm=name, error=repr(e)))
                save("rows", rows)
            del seq
        cpu_arms(N, ti, mi, T, rows, "gpu_vm" if args.mode == "timing" else "cpu_vm")
        save("rows", rows)
    authors_cpu_arms(rows, "gpu_vm" if args.mode == "timing" else "cpu_vm")
    save("rows", rows)
    print("SUMMARY (median s/epoch)")
    for r in rows:
        if "median_s" in r:
            print(f"  {r['host']} N={r['N']} {r['arm']:36s} {r['median_s']:.4f}", flush=True)


# ------------------------------------------------------------------------------------------------------------ memory
def memory_one():
    """One N, fresh process: the library's own fit(), batch 2^19, 3 steps, allocator capped at --mem_cap_gib."""
    N = ns[0]
    M, K = 1000, 3
    total = torch.cuda.get_device_properties(0).total_memory
    cap = min(1.0, args.mem_cap_gib * 2 ** 30 / total)
    torch.cuda.set_per_process_memory_fraction(cap)
    ti, mi, T = hub_data(N)
    seq = seq_of(ti, mi, T, M)
    mu0, alpha0, gamma0 = init_point(M, K)
    to_ref = to_ref_fn()
    model = make_model(M, K, gamma0, mu0, to_ref(alpha0))
    base = torch.cuda.memory_allocated() / 2 ** 30
    r = dict(N=N, M=M, K=K, batch=args.batch, cap_fraction=cap, cap_gib=cap * total / 2 ** 30,
             allocated_before_fit_gib=base)
    fcfg = config.HawkesFitConfig(num_steps=3, batch_size=args.batch, monitor_interval=10 ** 9,
                                  learning_rate=0.1, l1_penalty=0.01, l1_hinge=0.05, nuc_penalty=0)
    torch.cuda.reset_peak_memory_stats()
    out = None
    try:
        out = model.fit(seq, fcfg)
        r.update(ok=True, oom=False)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        oom = isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
        # only an out-of-memory error counts as a scaling failure; anything else is INCONCLUSIVE (rule 4)
        r.update(ok=False, oom=oom, error_type=type(e).__name__, error=repr(e)[:600])
    r.update(peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
             peak_reserved_gib=torch.cuda.max_memory_reserved() / 2 ** 30)
    if out is not None:
        r.update(epoch_s=out.get("epoch_times"), losses=out.get("losses"),
                 lib_peak_gib=(out["peak_mem_gpu"] / 2 ** 30 if out.get("peak_mem_gpu") is not None else None))
    r["near_cap"] = bool(r["peak_reserved_gib"] > r["cap_gib"] - 2.0)
    print("MEMORY_ROW", json.dumps(r, default=float), flush=True)
    with open(os.path.join(args.out, f"memory_N{N}.json"), "w") as f:
        json.dump(r, f, indent=1, default=float)


def memory():
    for N in ns:
        cmd = [sys.executable, os.path.abspath(__file__), "--mode", "memory_one", "--out", args.out, "--ns", str(N),
               "--batch", str(args.batch), "--mem_cap_gib", str(args.mem_cap_gib), "--cache", args.cache]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=False)


dict(probe=probe, accuracy=accuracy, timing=timing, cpu=timing, memory=memory, memory_one=memory_one)[args.mode]()
print("DONE", args.mode, flush=True)
