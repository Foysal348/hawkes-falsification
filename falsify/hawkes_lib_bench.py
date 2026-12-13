"""Hawkes (arXiv 2604.01342): test the authors' HawkesTorch library, at whatever commit is installed, against my
independent float64 reference (hawkes_ref.py, validated by test_hawkes_ref.py) and against compiled CPU baselines.

Modes (each writes JSON/CSV into --out and prints everything it measures):
  probe     API facts of the installed commit: signatures, parameter names, alpha index convention (detected by
            comparing the library's log-likelihood with the reference under both conventions).
  accuracy  Appendix D protocol: M = 10, K = 3, seeds 0-4, N in --ns; 10 epochs of the library's own Adam fit (lr 0.1);
            at every epoch, before the step, compare the library's float32 intensities, log-likelihood and gradients
            (mu, alpha, gamma) with the float64 reference at the same parameters. Metric = Appendix D:
            max_j |x_j - x*_j| / (|x*_j| + 1e-12). Also the time-shift test (all times + --shift): the exact gradients
            do not change, so any growth of the error is a float32 cancellation in the library.
  timing    Figure 2 protocol: hub-and-spoke data, M = 1000, K = 3, float32; median epoch time over epochs 6-25 of
            (a) the library, manual gradients, on the GPU; (b) the library with PyTorch autograd through its prefix scan
            (autograd_safe=True), on the GPU; (c) my compiled float32 sequential recurrence (numba), 1 CPU thread;
            (d) the same, multicore over blocks of source nodes, all CPU threads. Every arm computes the full NLL and all
            gradients each epoch; (a) and (b) also take an Adam step, as the paper's fit loop does.
  memory    Scaling clause: hub-and-spoke, M = 1000, N in --ns (e.g. 2^24, 2^25), batch 2^19, 3 epochs; peak GPU memory
            and epoch time.

Usage:
  python falsify/hawkes_lib_bench.py --mode probe    --tag 7ec4349 --out results/7ec4349
  python falsify/hawkes_lib_bench.py --mode accuracy --tag 7ec4349 --out results/7ec4349 --ns 100,1000,10000,100000,1000000 --device cuda
  python falsify/hawkes_lib_bench.py --mode timing   --tag HEAD    --out results/HEAD --ns 32768,65536,131072,262144,524288
  python falsify/hawkes_lib_bench.py --mode memory   --tag HEAD    --out results/HEAD --ns 16777216,33554432
"""
import argparse
import inspect
import json
import os
import platform
import statistics
import sys
import time
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hawkes_ref  # noqa: E402
import hawkes_sim  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--mode", required=True, choices=["probe", "accuracy", "timing", "memory"])
p.add_argument("--tag", required=True, help="label of the installed library commit")
p.add_argument("--out", required=True)
p.add_argument("--ns", default="")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--seeds", default="0,1,2,3,4")
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--shift", type=float, default=1e5)
p.add_argument("--batch", type=int, default=2 ** 19)
p.add_argument("--M", type=int, default=0, help="override M (default 10 for accuracy, 1000 for timing/memory)")
p.add_argument("--timing_epochs", type=int, default=25)
p.add_argument("--scan", default="", help="prefix_scan_implementation for accuracy/memory (default: library default)")
p.add_argument("--scans", default="", help="comma list of prefix_scan_implementation values to time (default: library default)")
p.add_argument("--cache", default="sim_cache", help="folder for simulated sequences, shared across commits")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

from hawkes import models  # noqa: E402
from hawkes.utils import config, utils  # noqa: E402

dev = torch.device(args.device)
ns = [int(v) for v in args.ns.split(",") if v]
env = dict(tag=args.tag, torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(),
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, device=str(dev),
           cpu=platform.processor(), threads=torch.get_num_threads(), numba_threads=hawkes_ref.nb.get_num_threads())
print("ENV", json.dumps(env), flush=True)


def save(name, obj):
    with open(os.path.join(args.out, f"{args.mode}_{name}.json"), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def make_model(M, K, gamma0, mu0, alpha0_lib, gamma_param=True, scan=None):
    """alpha0_lib is given in the LIBRARY's index convention. scan = prefix_scan_implementation (None: default)."""
    kw = {}
    if scan:
        kw["runtime_config"] = config.RuntimeConfig(prefix_scan_implementation=scan)
    base = models.Poisson(M, mu_init=torch.tensor(mu0, dtype=torch.float32), device=str(dev))
    return models.Hawkes(gamma=torch.tensor(gamma0, dtype=torch.float32), gamma_param=gamma_param, base_process=base,
                         alpha_init=torch.tensor(alpha0_lib, dtype=torch.float32), device=str(dev), **kw)


def seq_of(ti, mi, T, M):
    return utils.EventSequence(ti=torch.tensor(ti, dtype=torch.float32, device=dev),
                               mi=torch.tensor(mi, dtype=torch.long, device=dev), T=float(T), M=M)


def constrained(model):
    """(mu [M], alpha_lib [K,M,M], gamma [K]) as float64 numpy, and the raw parameters they come from."""
    raw = dict(model.named_parameters())
    mu = model.base_process.mu(torch.zeros(1, device=dev)).reshape(-1)
    return (mu.detach().double().cpu().numpy(), model.alpha.detach().double().cpu().numpy(),
            model.gamma.detach().double().cpu().numpy(), raw)


def lib_grads_constrained(model):
    """d(L)/d(theta) for theta = mu, alpha (library convention), gamma, from the raw-parameter gradients of the library's
    NLL = -L/N, using the softplus chain rule  d theta / d z = sigmoid(z)."""
    out = {}
    for name, prm in model.named_parameters():
        if prm.grad is None:
            continue
        sig = torch.sigmoid(prm.detach().double())
        out[name] = (prm.grad.detach().double() / sig).cpu().numpy()
    return out


def pick(grads, shape, hint):
    c = [v for k, v in grads.items() if tuple(v.shape) == tuple(shape) and hint in k]
    if not c:
        c = [v for v in grads.values() if tuple(v.shape) == tuple(shape)]
    return c[0] if c else None


def maxrel(x, ref):
    x, ref = np.asarray(x, np.float64), np.asarray(ref, np.float64)
    return float(np.max(np.abs(x - ref) / (np.abs(ref) + 1e-12)))


def normrel(x, ref):
    """Vector-norm relative error ||x - ref|| / ||ref|| (insensitive to single near-zero entries)."""
    x, ref = np.asarray(x, np.float64).ravel(), np.asarray(ref, np.float64).ravel()
    return float(np.linalg.norm(x - ref) / (np.linalg.norm(ref) + 1e-300))


def sim_cached(kind, M, K, N, seed):
    os.makedirs(args.cache, exist_ok=True)
    f = os.path.join(args.cache, f"{kind}_M{M}_K{K}_N{N}_s{seed}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["ti"], z["mi"], float(z["T"]), 0.0
    mu, alpha, gamma = (hawkes_sim.hub_spoke_params(M, K) if kind == "hub" else hawkes_sim.appendix_d_params(M, K, seed))
    t0 = time.time()
    ti, mi, T = hawkes_sim.simulate(mu, alpha, gamma, N, seed)
    np.savez(f, ti=ti, mi=mi, T=T)
    return ti, mi, T, time.time() - t0


# ------------------------------------------------------------------------------------------------------------- probe
CONV = {"c": None}


def probe():
    import hawkes
    info = dict(env=env, hawkes_file=hawkes.__file__)
    info["Hawkes.__init__"] = str(inspect.signature(models.Hawkes.__init__))
    for meth in ["nll", "fit", "intensity_states", "intensity_at_events", "simulate"]:
        f = getattr(models.Hawkes, meth, None)
        info[f"Hawkes.{meth}"] = str(inspect.signature(f)) if f else None
    info["RuntimeConfig_fields"] = list(getattr(config.RuntimeConfig, "__dataclass_fields__", {}).keys())
    info["FitConfig_fields"] = list(getattr(config.FitConfig, "__dataclass_fields__", {}).keys())
    try:
        import hawkes.models.hawkes._hawkes_nll as hn
        info["_hawkes_nll_functions"] = sorted(n for n in dir(hn) if not n.startswith("__"))
    except Exception as e:  # noqa: BLE001
        info["_hawkes_nll_functions"] = repr(e)
    try:
        import hawkes.models.hawkes._hawkes_reference  # noqa: F401
        info["_hawkes_reference_importable"] = True
    except Exception as e:  # noqa: BLE001
        info["_hawkes_reference_importable"] = repr(e)
    # index convention: library L vs reference L under both conventions, float64 reference, small problem
    M, K, N = 6, 3, 400
    mu, alpha, gamma = hawkes_sim.appendix_d_params(M, K, 0)
    alpha = alpha * 5  # make cross terms matter
    ti, mi, T = hawkes_sim.simulate(mu, alpha, gamma, N, 0)
    model = make_model(M, K, gamma, mu, alpha)  # pass alpha as-is
    model.zero_grad()
    nll = model.nll(seq_of(ti, mi, T, M), batch_size=N)
    L_lib = -float(nll) * N
    L_same = hawkes_ref.loglik_and_grads(ti, mi, T, mu, alpha, gamma)[0]
    L_tr = hawkes_ref.loglik_and_grads(ti, mi, T, mu, alpha.transpose(0, 2, 1), gamma)[0]
    info["convention_check"] = dict(L_lib=L_lib, L_ref_same_index=L_same, L_ref_transposed=L_tr)
    info["alpha_convention"] = "same" if abs(L_lib - L_same) < abs(L_lib - L_tr) else "transposed"
    CONV["c"] = info["alpha_convention"]
    info["param_names"] = {k: list(v.shape) for k, v in model.named_parameters()}
    print(json.dumps(info, indent=1), flush=True)
    save("info", info)
    return info


# ---------------------------------------------------------------------------------------------------------- accuracy
def accuracy():
    conv = probe()["alpha_convention"]
    to_ref = (lambda a: a) if conv == "same" else (lambda a: a.transpose(0, 2, 1))
    M = args.M or 10
    K = 3
    rows = []
    for N in ns:
        for seed in [int(s) for s in args.seeds.split(",")]:
            ti, mi, T, sim_s = sim_cached("appd", M, K, N, seed)
            for shift in [0.0, args.shift]:
                tis, Ts = ti + shift, T + shift  # window stays [0, Ts]; times stay sorted and inside it
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                # Appendix D fits from an initial point; use the library's default style of init (alpha in [0.01, 0.1])
                gamma0 = np.array([1.0, 2.0, 3.0])
                mu0 = np.full(M, 0.05)
                alpha0_lib = 0.01 + 0.09 * rng.random((K, M, M))
                model = make_model(M, K, gamma0, mu0, alpha0_lib, scan=args.scan or None)
                opt = torch.optim.Adam(model.parameters(), lr=0.1)
                seq = seq_of(tis, mi, Ts, M)
                ti32 = seq.ti.double().cpu().numpy()
                T32 = float(np.float32(Ts))
                worst = dict(intensity=0.0, loglik=0.0, mu=0.0, alpha=0.0, gamma=0.0)
                for ep in range(args.epochs):
                    opt.zero_grad()
                    nll = model.nll(seq, batch_size=min(args.batch, N))
                    nll.backward()
                    mu_c, alpha_lib_c, gamma_c, _ = constrained(model)
                    # reference on the SAME inputs the library sees (times rounded to float32): isolates the
                    # library's arithmetic. A second reference on the exact float64 times adds the effect of storing
                    # absolute times in float32 (end to end).
                    L, gm, ga, gg, lam_ref = hawkes_ref.loglik_and_grads(ti32, mi, T32, mu_c, to_ref(alpha_lib_c), gamma_c)
                    Lx, gmx, gax, ggx, lamx = hawkes_ref.loglik_and_grads(tis, mi, Ts, mu_c, to_ref(alpha_lib_c), gamma_c)
                    gl = lib_grads_constrained(model)
                    g_mu = pick(gl, (M,), "mu")
                    g_al = pick(gl, (K, M, M), "alpha")
                    g_ga = pick(gl, (K,), "gamma")
                    scale = -N  # library minimises -L/N
                    try:
                        with torch.no_grad():
                            states = model.intensity_states(seq)
                            lam_lib = model.intensity_at_events(seq, states, False).double().cpu().numpy()
                        e_int = maxrel(lam_lib, lam_ref)
                        e_int_x = maxrel(lam_lib, lamx)
                    except Exception as ex:  # noqa: BLE001  (API differs between commits; recorded, not hidden)
                        print("  intensity API failed:", repr(ex), flush=True)
                        e_int = e_int_x = float("nan")
                    e = dict(intensity=e_int, loglik=maxrel(-float(nll.detach()) * N, L),
                             mu=maxrel(g_mu * scale, gm), alpha=maxrel(to_ref(g_al * scale), ga),
                             gamma=maxrel(g_ga * scale, gg))
                    ex = dict(intensity_e2e=e_int_x, loglik_e2e=maxrel(-float(nll.detach()) * N, Lx),
                              mu_e2e=maxrel(g_mu * scale, gmx), alpha_e2e=maxrel(to_ref(g_al * scale), gax),
                              gamma_e2e=maxrel(g_ga * scale, ggx))
                    # same metrics for MY float32 recurrence at the SAME parameter iterate (control), and the
                    # vector-norm relative error of the library's gradients
                    _, cm, ca, cg, _ = hawkes_ref.loglik_and_grads(ti32, mi, T32, mu_c, to_ref(alpha_lib_c), gamma_c, np.float32)
                    ex.update(mu_ctrl=maxrel(cm, gm), alpha_ctrl=maxrel(ca, ga), gamma_ctrl=maxrel(cg, gg),
                              mu_norm=normrel(g_mu * scale, gm), alpha_norm=normrel(to_ref(g_al * scale), ga),
                              gamma_norm=normrel(g_ga * scale, gg),
                              mu_ctrl_norm=normrel(cm, gm), alpha_ctrl_norm=normrel(ca, ga), gamma_ctrl_norm=normrel(cg, gg))
                    for k, v in e.items():
                        worst[k] = max(worst[k], v)
                    for k, v in ex.items():
                        worst[k] = max(worst.get(k, 0.0), v)
                    rows.append(dict(tag=args.tag, N=N, seed=seed, shift=shift, epoch=ep, **e, **ex,
                                     gamma_lib=(g_ga * scale).tolist(), gamma_ref=gg.tolist(), T=Ts))
                    opt.step()
                print(f"[{args.tag}] N={N} seed={seed} shift={shift:g} (T={Ts:.4g}, sim {sim_s:.0f}s): worst over "
                      f"{args.epochs} epochs  " + "  ".join(f"{k}={v:.2e}" for k, v in worst.items()), flush=True)
                save("rows", rows)
    # summary: worst over seeds and epochs, per N and shift
    summ = {}
    for r in rows:
        key = f"N={r['N']} shift={r['shift']:g}"
        s = summ.setdefault(key, {k: 0.0 for k in ["intensity", "loglik", "mu", "alpha", "gamma", "intensity_e2e",
                                                    "loglik_e2e", "mu_e2e", "alpha_e2e", "gamma_e2e"] + [k for k in r if k.endswith(("_ctrl", "_norm"))]})
        for k in s:
            s[k] = max(s[k], r[k])
    print("SUMMARY worst max-rel error over seeds x epochs (bounds: intensity 1e-5, gradients 1e-4).")
    print("  plain columns: reference on the float32-rounded times the library receives (library arithmetic only);")
    print("  *_e2e columns: reference on the exact float64 times (adds float32 storage of absolute times).")
    for k, v in summ.items():
        print(f"  {k:28s} " + "  ".join(f"{a}={b:.2e}" for a, b in v.items()))
    save("summary", summ)


# ------------------------------------------------------------------------------------------------------------ timing
def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize()


def time_library(seq, M, K, mu, alpha_lib, gamma, autograd, epochs, batch, scan=None):
    model = make_model(M, K, gamma, mu, alpha_lib, scan=scan)
    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    if autograd:
        from hawkes.utils import _torch_scan
        orig = _torch_scan.prefix_scan

        def scan_safe(*a, **kw):
            kw["autograd_safe"] = True
            return orig(*a, **kw)
        _torch_scan.prefix_scan = scan_safe

        def nll_fn():
            states = model.intensity_states(seq, full_states=False)
            lam = model.mu_at_events(seq.ti, seq.mi) + torch.sum(model.gamma * states.squeeze(1), dim=-1)
            age = seq.T - seq.ti
            # total influence emitted by each source node q, summed over targets p
            a_src = model.alpha.sum(dim=2 if CONV["c"] == "transposed" else 1)  # [K, M]
            integ = model.base_process.integral_mu(0, seq.T).sum() + (
                a_src[:, seq.mi].T * (-torch.expm1(-model.gamma * age[:, None]))).sum()
            return -(torch.log(lam).sum() - integ) / seq.N
    else:
        def nll_fn():
            return model.nll(seq, batch_size=batch)
    ts = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        for ep in range(epochs):
            sync()
            t0 = time.perf_counter()
            opt.zero_grad()
            nll = nll_fn()
            nll.backward()
            opt.step()
            sync()
            ts.append(time.perf_counter() - t0)
    finally:
        if autograd:
            _torch_scan.prefix_scan = orig
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else None
    return ts, peak, float(nll)


def time_cpu(fn, ti, mi, T, mu, alpha, gamma, epochs):
    fn(ti[:1000], mi[:1000], T, mu, alpha, gamma, np.float32)  # compile
    ts = []
    for _ in range(epochs):
        t0 = time.perf_counter()
        fn(ti, mi, T, mu, alpha, gamma, np.float32)
        ts.append(time.perf_counter() - t0)
    return ts


def timing():
    conv = probe()["alpha_convention"]
    to_lib = (lambda a: a) if conv == "same" else (lambda a: a.transpose(0, 2, 1))
    M = args.M or 1000
    K = 3
    mu, alpha, gamma = hawkes_sim.hub_spoke_params(M, K)
    # the fit starts from the paper-style init, not from the truth
    rng = np.random.default_rng(0)
    alpha0 = 0.01 + 0.09 * rng.random((K, M, M))
    mu0 = np.full(M, 0.05)
    gamma0 = np.array([0.5, 1.5, 4.0])
    rows = []
    E = args.timing_epochs
    for N in ns:
        ti, mi, T, sim_s = sim_cached("hub", M, K, N, 0)
        print(f"\n== N={N} M={M} K={K}: simulated in {sim_s:.0f}s (0 = cached), T={T:.1f}", flush=True)
        seq = seq_of(ti, mi, T, M)
        arms = {}
        for sc in ([v for v in args.scans.split(",") if v] or [None]):
            arms[f"lib_manual_gpu_{sc or 'default'}"] = (
                lambda sc=sc: time_library(seq, M, K, mu0, to_lib(alpha0), gamma0, False, E, args.batch, sc))
        arms.update({
            "lib_autograd_gpu": lambda: time_library(seq, M, K, mu0, to_lib(alpha0), gamma0, True, E, args.batch),
            "numba_seq_1thread": lambda: (time_cpu(lambda *a: _with_threads(1, hawkes_ref.loglik_and_grads, *a),
                                                   ti, mi, T, mu0, alpha0, gamma0, max(8, E // 3)), None, None),
            "numba_parallel_allthreads": lambda: (time_cpu(hawkes_ref.loglik_and_grads_parallel,
                                                           ti, mi, T, mu0, alpha0, gamma0, max(8, E // 3)), None, None),
        })
        if N <= 65536:
            arms["authors_python_loop_cpu_1thread"] = lambda: (authors_loop_time(ti, mi, T, M, K, mu0, to_lib(alpha0),
                                                                                 gamma0, 2), None, None)
        for name, fn in arms.items():
            try:
                ts, peak, loss = fn()
                body = ts[5:] if len(ts) > 6 else ts[1:]
                med = statistics.median(body)
                print(f"  {name:28s} median {med:.4f} s/epoch over {len(body)} epochs (min {min(body):.4f}, max "
                      f"{max(body):.4f})" + (f", peak GPU {peak:.2f} GiB" if peak else ""), flush=True)
                rows.append(dict(tag=args.tag, N=N, M=M, K=K, arm=name, median_s=med, min_s=min(body), max_s=max(body),
                                 n_epochs=len(body), all_s=ts, peak_gib=peak, final_nll=loss))
            except Exception as e:  # noqa: BLE001
                torch.cuda.empty_cache() if dev.type == "cuda" else None
                print(f"  {name:28s} FAILED {e!r}", flush=True)
                traceback.print_exc()
                rows.append(dict(tag=args.tag, N=N, M=M, K=K, arm=name, error=repr(e)))
            save("rows", rows)
        del seq
        torch.cuda.empty_cache() if dev.type == "cuda" else None


def authors_loop_time(ti, mi, T, M, K, mu, alpha_lib, gamma, epochs):
    """The authors' own sequential baseline (_hawkes_reference.HawkesLogSumIntensitySequential: a per-event Python
    loop over torch ops), forward + backward of the log-sum term, on the CPU with 1 torch thread, as in their
    Snakemake rule. The released module does not import (it imports a missing module name and uses an undefined
    `Any`); the only changes are an import alias to the existing module and `Any` from typing. Code is not edited."""
    import builtins
    import importlib
    import typing
    import hawkes.models.hawkes as hh
    builtins.Any = typing.Any
    sys.modules["hawkes.models.hawkes.hawkes_nll_function"] = importlib.import_module("hawkes.models.hawkes._hawkes_nll")
    ref = importlib.import_module("hawkes.models.hawkes._hawkes_reference")
    Seq = ref.HawkesLogSumIntensitySequential
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cpu = torch.device("cpu")
        sq = utils.EventSequence(ti=torch.tensor(ti, dtype=torch.float32), mi=torch.tensor(mi, dtype=torch.long),
                                 T=float(T), M=M)
        mu_t = torch.tensor(mu, dtype=torch.float32)[sq.mi].clone().requires_grad_(True)
        al = torch.tensor(alpha_lib, dtype=torch.float32, requires_grad=True)
        ga = torch.tensor(gamma, dtype=torch.float32, requires_grad=True)
        ts = []
        for _ in range(epochs):
            t0 = time.perf_counter()
            out = Seq.apply(sq, mu_t, al, ga, True, True)
            out.backward()
            ts.append(time.perf_counter() - t0)
    finally:
        torch.set_num_threads(old)
    return ts


def _with_threads(n, fn, *a):
    old = hawkes_ref.nb.get_num_threads()
    hawkes_ref.nb.set_num_threads(n)
    try:
        return fn(*a)
    finally:
        hawkes_ref.nb.set_num_threads(old)


# ------------------------------------------------------------------------------------------------------------ memory
def memory():
    conv = probe()["alpha_convention"]
    to_lib = (lambda a: a) if conv == "same" else (lambda a: a.transpose(0, 2, 1))
    M = args.M or 1000
    K = 3
    mu, alpha, gamma = hawkes_sim.hub_spoke_params(M, K)
    rng = np.random.default_rng(0)
    alpha0 = 0.01 + 0.09 * rng.random((K, M, M))
    rows = []
    for N in ns:
        ti, mi, T, sim_s = sim_cached("hub", M, K, N, 0)
        print(f"\n== N={N}: simulated in {sim_s:.0f}s (0 = cached)", flush=True)
        seq = seq_of(ti, mi, T, M)
        try:
            ts, peak, loss = time_library(seq, M, K, np.full(M, 0.05), to_lib(alpha0), np.array([0.5, 1.5, 4.0]),
                                          False, 3, args.batch, args.scan or None)
            print(f"  lib_manual_gpu batch {args.batch}: epochs {['%.2f' % t for t in ts]} s, peak {peak if peak is None else round(peak, 2)} GiB, "
                  f"nll {loss:.4f}", flush=True)
            rows.append(dict(tag=args.tag, N=N, M=M, batch=args.batch, epoch_s=ts, peak_gib=peak, nll=loss))
        except Exception as e:  # noqa: BLE001
            print(f"  FAILED {e!r}", flush=True)
            traceback.print_exc()
            rows.append(dict(tag=args.tag, N=N, M=M, batch=args.batch, error=repr(e)))
        save("rows", rows)
        del seq
        torch.cuda.empty_cache()


dict(probe=probe, accuracy=accuracy, timing=timing, memory=memory)[args.mode]()
print("DONE", args.mode, args.tag, flush=True)
