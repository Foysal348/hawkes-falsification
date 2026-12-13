# Hawkes run 2 (2026-12-13), requested files verbatim

## logs/run_all.log

````
=== start 2026-12-13T16:37:09Z
Sun Dec 13 16:37:09 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.10              KMD Version: 620.70.10     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   00000000:73:00.0 Off |                    0 |
| N/A   27C    P0             77W /  700W |       4MiB / 143771MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
Architecture:        x86_64
CPU op-mode(s):      32-bit, 64-bit
Address sizes:       46 bits physical, 48 bits virtual
Byte Order:          Little Endian
CPU(s):              16
On-line CPU(s) list: 0-15
Vendor ID:           GenuineIntel
Model name:          unknown
CPU family:          6
Model:               143
Thread(s) per core:  1
Core(s) per socket:  16
Socket(s):           1
Stepping:            unknown
BogoMIPS:            3012.55
Flags:               fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ss ht syscall nx pdpe1gb rdtscp lm pni pclmulqdq monitor ssse3 fma cx16 pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand hypervisor lahf_lm abm 3dnowprefetch fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid avx512f avx512dq rdseed adx smap clwb avx512cd sha_ni avx512bw avx512vl xsaveopt xsavec xgetbv1 xsaves avx_vnni avx512_bf16 avx512vbmi umip pku ospke waitpkg avx512_vbmi2 gfni vaes vpclmulqdq avx512_vnni avx512_bitalg tme avx512_vpopcntdq rdpid cldemote movdiri movdir64b md_clear serialize avx512_fp16 flush_l1d arch_capabilities
Hypervisor vendor:   KVM
Virtualization type: full
NUMA node(s):        1
NUMA node0 CPU(s):   0-15
               total        used        free      shared  buff/cache   available
Mem:             115           0         114           0           0         114
Swap:              0           0           0
172d69094c9f1c05f0b999ebd773036ce842842809c301fe44a2cb44d29296b6  falsify/hawkes_lib_bench.py
2f4ab4c7083fa7c52b56550886f4afff696934f55748f0be68301151f0ba2dbd  falsify/hawkes_ref.py
f117c5d08cd34cfe32a45ab6647e197c017332bbfc02dc9abf2b535b64112fad  falsify/hawkes_sim.py
5db63707b13c92533090c8af56bb4a852f88c46417028fa51f22810dd169b5fe  falsify/test_hawkes_ref.py
8215657f80848aab3fa1dc8d907e1874676dded7d1aec583f9099e0c47a2702d  falsify/run_lor.sh
Python 3.12.3
contourpy==1.4.0
cycler==0.12.1
filelock==4.2.4
fonttools==4.69.1
fsspec==2026.9.0
Jinja2==3.1.6
kiwisolver==1.5.1
llvmlite==0.50.0
MarkupSafe==3.0.3
matplotlib==3.11.2
mpmath==1.3.0
networkx==3.7
numba==0.68.1
numpy==2.5.5
nvidia-cublas-cu12==12.8.3.14
nvidia-cuda-cupti-cu12==12.8.57
nvidia-cuda-nvrtc-cu12==12.8.61
nvidia-cuda-runtime-cu12==12.8.57
nvidia-cudnn-cu12==9.7.1.26
nvidia-cufft-cu12==11.3.3.41
nvidia-cufile-cu12==1.13.0.11
nvidia-curand-cu12==10.3.9.55
nvidia-cusolver-cu12==11.7.2.55
nvidia-cusparse-cu12==12.5.7.53
nvidia-cusparselt-cu12==0.6.3
nvidia-nccl-cu12==2.26.2
nvidia-nvjitlink-cu12==12.8.61
nvidia-nvtx-cu12==12.8.55
packaging==26.4
pandas==3.1.2
pillow==13.0.0
pyparsing==3.3.3
python-dateutil==4.0.0
scipy==1.18.1
setuptools==78.1.0
sympy==1.14.0
torch==2.7.1+cu128
triton==3.3.1
typing_extensions==4.16.0
tzdata==2026.6
wheel==0.48.0
7ec434974aa56554d48a21f0a79708f60f27b365 Thu Oct 29 22:56:21 2026 -0400 readme svg equations
install 7ec4349 exit 0
7ec4349 imports ok 2.7.1+cu128 True /opt/src_7ec4349/src/hawkes/__init__.py
858dc4346c446f334166307551af530f614858a1 Mon Nov 2 05:40:43 2026 -0500 gamma grad fix
install 858dc43 exit 0
858dc43 imports ok 2.7.1+cu128 True /opt/src_858dc43/src/hawkes/__init__.py
52b7bbf1843d65ff2328bf4c803cc5834c60c8b3 Thu Nov 26 03:07:41 2026 -0500 Merge pull request #6 from ahmrr/dev/cub-scan
install 52b7bbf exit 0
52b7bbf imports ok 2.7.1+cu128 True /opt/src_52b7bbf/src/hawkes/__init__.py
=== [test_reference] 2026-12-13T16:39:56Z: /opt/base/bin/python falsify/test_hawkes_ref.py
=== [test_reference] exit 0 2026-12-13T16:40:05Z
N=300 M=5 K=3 vs float64 autograd (O(N^2)): {'L': '3.2e-16', 'lam': '3.7e-16', 'mu': '2.1e-16', 'alpha': '2.9e-16', 'gamma': '2.2e-15'}
   finite differences: max rel err 2.6e-08
   multicore vs sequential (float64): max rel 5.2e-15
   time shift +1e6 (float64): max rel change 1.5e-10
N=1500 M=10 K=3 vs float64 autograd (O(N^2)): {'L': '1.4e-16', 'lam': '4.3e-16', 'mu': '1.2e-16', 'alpha': '1.8e-16', 'gamma': '1.4e-15'}
   finite differences: max rel err 1.2e-07
   multicore vs sequential (float64): max rel 4.0e-16
   time shift +1e6 (float64): max rel change 2.7e-11
N=800 M=40 K=2 vs float64 autograd (O(N^2)): {'L': '5.6e-16', 'lam': '4.2e-16', 'mu': '1.7e-16', 'alpha': '2.5e-16', 'gamma': '5.6e-16'}
   finite differences: max rel err 2.2e-08
   multicore vs sequential (float64): max rel 4.3e-16
   time shift +1e6 (float64): max rel change 1.8e-11
N=1e5 float32 vs float64: gamma grad max rel 9.3e-06, intensity max rel 2.3e-07
ALL CHECKS PASSED
=== [probe_7ec4349] 2026-12-13T16:40:05Z: /opt/venv_7ec4349/bin/python falsify/hawkes_lib_bench.py --mode probe --tag 7ec4349 --out results/7ec4349 --cache sim_cache
=== [probe_7ec4349] exit 0 2026-12-13T16:40:09Z
  "num_steps",
  "batch_size",
  "monitor_interval",
  "learning_rate"
 ],
 "_hawkes_nll_functions": [
  "Any",
  "Callable",
  "HawkesIntegratedExcitation",
  "HawkesLogSumIntensity",
  "_compute_alpha_grad",
  "_compute_gamma_grad",
  "_torch_scan",
  "config",
  "math",
  "torch",
  "utils"
 ],
 "_hawkes_reference_importable": "ModuleNotFoundError(\"No module named 'hawkes.models.hawkes.hawkes_nll_function'\")",
 "convention_check": {
  "L_lib": -648.4253883361816,
  "L_ref_same_index": -637.5685722189485,
  "L_ref_transposed": -648.4254894085211
 },
 "alpha_convention": "transposed",
 "param_names": {
  "_gamma": [
   3
  ],
  "_alpha": [
   3,
   6,
   6
  ],
  "base_process._mu": [
   6
  ]
 }
}
DONE probe 7ec4349
=== [accuracy_7ec4349] 2026-12-13T16:40:09Z: /opt/venv_7ec4349/bin/python falsify/hawkes_lib_bench.py --mode accuracy --tag 7ec4349 --out results/7ec4349 --cache sim_cache --device cuda --ns 100,1000,10000,100000,1000000
=== [accuracy_7ec4349] exit 1 2026-12-13T16:40:22Z
[7ec4349] N=1000 seed=4 shift=100000 (T=1.007e+05, sim 0s): worst over 10 epochs  intensity=2.15e-07  loglik=1.37e-07  mu=2.94e-07  alpha=1.59e-03  gamma=1.71e-02  intensity_e2e=1.63e-02  loglik_e2e=8.13e-07  mu_e2e=4.03e-06  alpha_e2e=8.05e+00  gamma_e2e=1.95e-02
[7ec4349] N=10000 seed=0 shift=0 (T=7222, sim 0s): worst over 10 epochs  intensity=2.71e-07  loglik=1.02e-07  mu=4.84e-05  alpha=1.26e-02  gamma=2.11e-04  intensity_e2e=9.55e-04  loglik_e2e=2.67e-07  mu_e2e=3.05e-03  alpha_e2e=7.01e-02  gamma_e2e=1.80e-04
[7ec4349] N=10000 seed=0 shift=100000 (T=1.072e+05, sim 0s): worst over 10 epochs  intensity=2.38e-07  loglik=1.28e-07  mu=1.96e-07  alpha=5.72e-04  gamma=3.27e-03  intensity_e2e=1.55e-02  loglik_e2e=4.13e-06  mu_e2e=1.62e-05  alpha_e2e=1.12e+00  gamma_e2e=4.13e-03
[7ec4349] N=10000 seed=1 shift=0 (T=7240, sim 0s): worst over 10 epochs  intensity=2.41e-07  loglik=7.50e-08  mu=1.18e-05  alpha=1.44e-03  gamma=1.18e-04  intensity_e2e=9.07e-04  loglik_e2e=1.51e-07  mu_e2e=2.71e-04  alpha_e2e=1.90e-02  gamma_e2e=1.28e-04
[7ec4349] N=10000 seed=1 shift=100000 (T=1.072e+05, sim 0s): worst over 10 epochs  intensity=2.35e-07  loglik=9.08e-08  mu=2.02e-07  alpha=3.59e-02  gamma=2.89e-03  intensity_e2e=1.47e-02  loglik_e2e=4.91e-06  mu_e2e=1.74e-05  alpha_e2e=2.65e+00  gamma_e2e=2.67e-03
[7ec4349] N=10000 seed=2 shift=0 (T=7099, sim 0s): worst over 10 epochs  intensity=2.53e-07  loglik=1.31e-07  mu=1.53e-04  alpha=2.03e-03  gamma=1.52e-04  intensity_e2e=9.15e-04  loglik_e2e=2.22e-07  mu_e2e=3.97e-03  alpha_e2e=1.10e+00  gamma_e2e=1.34e-04
[7ec4349] N=10000 seed=2 shift=100000 (T=1.071e+05, sim 0s): worst over 10 epochs  intensity=2.43e-07  loglik=1.29e-07  mu=1.97e-07  alpha=1.12e-03  gamma=6.01e-03  intensity_e2e=1.56e-02  loglik_e2e=3.34e-06  mu_e2e=1.82e-05  alpha_e2e=9.72e-01  gamma_e2e=6.04e-03
[7ec4349] N=10000 seed=3 shift=0 (T=6952, sim 0s): worst over 10 epochs  intensity=2.51e-07  loglik=8.05e-08  mu=3.22e-04  alpha=3.51e-03  gamma=1.43e-04  intensity_e2e=9.84e-04  loglik_e2e=7.31e-07  mu_e2e=1.48e-02  alpha_e2e=5.22e-02  gamma_e2e=1.30e-04
[7ec4349] N=10000 seed=3 shift=100000 (T=1.07e+05, sim 0s): worst over 10 epochs  intensity=2.47e-07  loglik=7.47e-08  mu=1.97e-07  alpha=5.13e-03  gamma=3.12e-03  intensity_e2e=1.59e-02  loglik_e2e=3.77e-06  mu_e2e=8.38e-06  alpha_e2e=1.46e+00  gamma_e2e=2.82e-03
[7ec4349] N=10000 seed=4 shift=0 (T=6949, sim 0s): worst over 10 epochs  intensity=2.38e-07  loglik=9.09e-08  mu=6.52e-05  alpha=1.55e-03  gamma=1.60e-04  intensity_e2e=1.01e-03  loglik_e2e=2.90e-07  mu_e2e=8.27e-04  alpha_e2e=2.98e-02  gamma_e2e=1.58e-04
[7ec4349] N=10000 seed=4 shift=100000 (T=1.069e+05, sim 0s): worst over 10 epochs  intensity=2.53e-07  loglik=1.02e-07  mu=1.91e-07  alpha=2.77e-03  gamma=4.49e-03  intensity_e2e=1.63e-02  loglik_e2e=5.45e-06  mu_e2e=1.44e-05  alpha_e2e=4.93e-01  gamma_e2e=4.63e-03
[7ec4349] N=100000 seed=0 shift=0 (T=7.069e+04, sim 0s): worst over 10 epochs  intensity=2.77e-07  loglik=8.67e-08  mu=8.02e-06  alpha=5.09e-03  gamma=5.76e-04  intensity_e2e=1.61e-02  loglik_e2e=6.79e-07  mu_e2e=2.74e-03  alpha_e2e=2.57e-02  gamma_e2e=5.79e-04
[7ec4349] N=100000 seed=0 shift=100000 (T=1.707e+05, sim 0s): worst over 10 epochs  intensity=3.32e-07  loglik=6.42e-08  mu=3.61e-07  alpha=1.58e-02  gamma=3.51e-03  intensity_e2e=3.21e-02  loglik_e2e=5.92e-06  mu_e2e=1.12e-04  alpha_e2e=1.01e+00  gamma_e2e=3.74e-03
[7ec4349] N=100000 seed=1 shift=0 (T=7.202e+04, sim 0s): worst over 10 epochs  intensity=2.73e-07  loglik=1.03e-07  mu=3.05e-05  alpha=7.41e-03  gamma=6.98e-04  intensity_e2e=1.53e-02  loglik_e2e=1.75e-06  mu_e2e=4.36e-03  alpha_e2e=7.88e-02  gamma_e2e=5.07e-04
[7ec4349] N=100000 seed=1 shift=100000 (T=1.72e+05, sim 0s): worst over 10 epochs  intensity=2.88e-07  loglik=7.68e-08  mu=2.20e-07  alpha=4.77e-01  gamma=2.27e-03  intensity_e2e=3.29e-02  loglik_e2e=1.47e-05  mu_e2e=7.70e-05  alpha_e2e=1.53e+00  gamma_e2e=2.32e-03
[7ec4349] N=100000 seed=2 shift=0 (T=7.088e+04, sim 0s): worst over 10 epochs  intensity=2.64e-07  loglik=1.44e-07  mu=2.06e-05  alpha=3.90e+00  gamma=5.46e-04  intensity_e2e=1.59e-02  loglik_e2e=5.07e-07  mu_e2e=9.36e-03  alpha_e2e=2.41e+00  gamma_e2e=5.61e-04
[7ec4349] N=100000 seed=2 shift=100000 (T=1.709e+05, sim 0s): worst over 10 epochs  intensity=2.83e-07  loglik=1.13e-07  mu=3.10e-07  alpha=6.03e-03  gamma=2.58e-03  intensity_e2e=3.17e-02  loglik_e2e=7.38e-06  mu_e2e=6.81e-05  alpha_e2e=1.38e-01  gamma_e2e=2.40e-03
[7ec4349] N=100000 seed=3 shift=0 (T=7.072e+04, sim 0s): worst over 10 epochs  intensity=2.73e-07  loglik=1.29e-07  mu=1.81e-05  alpha=8.50e-03  gamma=3.97e-04  intensity_e2e=1.56e-02  loglik_e2e=7.28e-07  mu_e2e=4.50e-03  alpha_e2e=6.83e-02  gamma_e2e=4.63e-04
[7ec4349] N=100000 seed=3 shift=100000 (T=1.707e+05, sim 0s): worst over 10 epochs  intensity=3.01e-07  loglik=7.35e-08  mu=3.63e-07  alpha=5.96e-02  gamma=1.91e-03  intensity_e2e=3.34e-02  loglik_e2e=5.67e-06  mu_e2e=5.74e-05  alpha_e2e=2.14e+00  gamma_e2e=2.50e-03
[7ec4349] N=100000 seed=4 shift=0 (T=6.904e+04, sim 0s): worst over 10 epochs  intensity=2.78e-07  loglik=1.29e-07  mu=8.63e-06  alpha=2.89e-03  gamma=7.01e-04  intensity_e2e=1.52e-02  loglik_e2e=7.30e-07  mu_e2e=7.22e-04  alpha_e2e=2.37e-02  gamma_e2e=6.30e-04
[7ec4349] N=100000 seed=4 shift=100000 (T=1.69e+05, sim 0s): worst over 10 epochs  intensity=2.85e-07  loglik=7.84e-08  mu=2.91e-07  alpha=1.04e-02  gamma=3.10e-03  intensity_e2e=3.22e-02  loglik_e2e=3.07e-06  mu_e2e=8.55e-05  alpha_e2e=2.53e-01  gamma_e2e=3.60e-03
Traceback (most recent call last):
  File "/root/hawkes/falsify/hawkes_lib_bench.py", line 442, in <module>
    dict(probe=probe, accuracy=accuracy, timing=timing, memory=memory)[args.mode]()
  File "/root/hawkes/falsify/hawkes_lib_bench.py", line 207, in accuracy
    nll = model.nll(seq, batch_size=min(args.batch, N))
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/hawkes/hawkes_base.py", line 365, in nll
    nll_log_sum = HawkesLogSumIntensity.apply(
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/base/lib/python3.12/site-packages/torch/autograd/function.py", line 575, in apply
    return super().apply(*args, **kwargs)  # type: ignore[misc]
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/hawkes/_hawkes_nll.py", line 49, in forward
    batch_intensity = intensity_at_events_fn(
                      ^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/hawkes/hawkes_base.py", line 557, in intensity_at_events
    intensity = mu + excitation
                ~~~^~~~~~~~~~~~
RuntimeError: The size of tensor a (1000000) must match the size of tensor b (524288) at non-singleton dimension 0
=== [accuracy_1e7_7ec4349] 2026-12-13T16:40:22Z: /opt/venv_7ec4349/bin/python falsify/hawkes_lib_bench.py --mode accuracy --tag 7ec4349 --out results/7ec4349_1e7 --cache sim_cache --device cuda --ns 10000000 --seeds 0
=== [accuracy_1e7_7ec4349] exit 1 2026-12-13T16:40:29Z
 "_hawkes_reference_importable": "ModuleNotFoundError(\"No module named 'hawkes.models.hawkes.hawkes_nll_function'\")",
 "convention_check": {
  "L_lib": -648.4253883361816,
  "L_ref_same_index": -637.5685722189485,
  "L_ref_transposed": -648.4254894085211
 },
 "alpha_convention": "transposed",
 "param_names": {
  "_gamma": [
   3
  ],
  "_alpha": [
   3,
   6,
   6
  ],
  "base_process._mu": [
   6
  ]
 }
}
Traceback (most recent call last):
  File "/root/hawkes/falsify/hawkes_lib_bench.py", line 442, in <module>
    dict(probe=probe, accuracy=accuracy, timing=timing, memory=memory)[args.mode]()
  File "/root/hawkes/falsify/hawkes_lib_bench.py", line 207, in accuracy
    nll = model.nll(seq, batch_size=min(args.batch, N))
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/hawkes/hawkes_base.py", line 365, in nll
    nll_log_sum = HawkesLogSumIntensity.apply(
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/base/lib/python3.12/site-packages/torch/autograd/function.py", line 575, in apply
    return super().apply(*args, **kwargs)  # type: ignore[misc]
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/hawkes/_hawkes_nll.py", line 49, in forward
    batch_intensity = intensity_at_events_fn(
                      ^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/hawkes/hawkes_base.py", line 557, in intensity_at_events
    intensity = mu + excitation
                ~~~^~~~~~~~~~~~
RuntimeError: The size of tensor a (10000000) must match the size of tensor b (524288) at non-singleton dimension 0
=== [probe_858dc43] 2026-12-13T16:40:29Z: /opt/venv_858dc43/bin/python falsify/hawkes_lib_bench.py --mode probe --tag 858dc43 --out results/858dc43 --cache sim_cache
=== [probe_858dc43] exit 0 2026-12-13T16:40:32Z
 ],
 "FitConfig_fields": [
  "num_steps",
  "batch_size",
  "monitor_interval",
  "learning_rate"
 ],
 "_hawkes_nll_functions": [
  "Any",
  "Callable",
  "HawkesIntegratedExcitation",
  "HawkesLogSumIntensity",
  "_compute_alpha_grad",
  "_compute_elapsed_time_states",
  "_torch_scan",
  "torch",
  "utils"
 ],
 "_hawkes_reference_importable": "ModuleNotFoundError(\"No module named 'hawkes.models.hawkes.hawkes_nll_function'\")",
 "convention_check": {
  "L_lib": -648.4253883361816,
  "L_ref_same_index": -637.5685722189485,
  "L_ref_transposed": -648.4254894085211
 },
 "alpha_convention": "transposed",
 "param_names": {
  "_gamma": [
   3
  ],
  "_alpha": [
   3,
   6,
   6
  ],
  "base_process._mu": [
   6
  ]
 }
}
DONE probe 858dc43
=== [accuracy_858dc43] 2026-12-13T16:40:32Z: /opt/venv_858dc43/bin/python falsify/hawkes_lib_bench.py --mode accuracy --tag 858dc43 --out results/858dc43 --cache sim_cache --device cuda --ns 100,1000,10000,100000,1000000
=== [accuracy_858dc43] exit 0 2026-12-13T16:41:18Z
[858dc43] N=10000 seed=2 shift=0 (T=7099, sim 0s): worst over 10 epochs  intensity=2.73e-07  loglik=1.09e-07  mu=5.93e-04  alpha=4.33e-03  gamma=2.86e-07  intensity_e2e=9.15e-04  loglik_e2e=1.89e-07  mu_e2e=3.22e-03  alpha_e2e=1.10e+00  gamma_e2e=2.20e-05
[858dc43] N=10000 seed=2 shift=100000 (T=1.071e+05, sim 0s): worst over 10 epochs  intensity=2.45e-07  loglik=1.12e-07  mu=2.26e-07  alpha=8.56e-04  gamma=1.79e-07  intensity_e2e=1.56e-02  loglik_e2e=3.41e-06  mu_e2e=1.81e-05  alpha_e2e=9.69e-01  gamma_e2e=1.92e-04
[858dc43] N=10000 seed=3 shift=0 (T=6952, sim 0s): worst over 10 epochs  intensity=3.02e-07  loglik=7.64e-08  mu=2.22e-03  alpha=1.17e-02  gamma=3.17e-07  intensity_e2e=9.84e-04  loglik_e2e=7.33e-07  mu_e2e=1.67e-02  alpha_e2e=6.06e-02  gamma_e2e=5.72e-05
[858dc43] N=10000 seed=3 shift=100000 (T=1.07e+05, sim 0s): worst over 10 epochs  intensity=2.60e-07  loglik=7.47e-08  mu=2.00e-07  alpha=7.11e-03  gamma=2.99e-07  intensity_e2e=1.59e-02  loglik_e2e=3.78e-06  mu_e2e=8.44e-06  alpha_e2e=1.45e+00  gamma_e2e=5.02e-04
[858dc43] N=10000 seed=4 shift=0 (T=6949, sim 0s): worst over 10 epochs  intensity=2.45e-07  loglik=1.12e-07  mu=2.02e-04  alpha=1.38e-03  gamma=2.64e-07  intensity_e2e=1.01e-03  loglik_e2e=2.90e-07  mu_e2e=8.61e-04  alpha_e2e=2.96e-02  gamma_e2e=9.72e-06
[858dc43] N=10000 seed=4 shift=100000 (T=1.069e+05, sim 0s): worst over 10 epochs  intensity=2.68e-07  loglik=1.02e-07  mu=2.19e-07  alpha=2.78e-03  gamma=2.20e-07  intensity_e2e=1.63e-02  loglik_e2e=5.45e-06  mu_e2e=1.44e-05  alpha_e2e=4.92e-01  gamma_e2e=1.22e-03
[858dc43] N=100000 seed=0 shift=0 (T=7.069e+04, sim 0s): worst over 10 epochs  intensity=2.97e-07  loglik=1.29e-07  mu=2.03e-04  alpha=6.38e-03  gamma=2.31e-07  intensity_e2e=1.61e-02  loglik_e2e=7.02e-07  mu_e2e=2.75e-03  alpha_e2e=2.62e-02  gamma_e2e=2.48e-05
[858dc43] N=100000 seed=0 shift=100000 (T=1.707e+05, sim 0s): worst over 10 epochs  intensity=3.09e-07  loglik=1.56e-07  mu=5.55e-06  alpha=2.00e-02  gamma=2.21e-07  intensity_e2e=3.21e-02  loglik_e2e=5.86e-06  mu_e2e=1.15e-04  alpha_e2e=1.02e+00  gamma_e2e=8.65e-04
[858dc43] N=100000 seed=1 shift=0 (T=7.202e+04, sim 0s): worst over 10 epochs  intensity=2.90e-07  loglik=1.14e-07  mu=2.06e-04  alpha=8.96e-03  gamma=2.03e-07  intensity_e2e=1.53e-02  loglik_e2e=1.75e-06  mu_e2e=4.42e-03  alpha_e2e=8.18e-02  gamma_e2e=2.49e-04
[858dc43] N=100000 seed=1 shift=100000 (T=1.72e+05, sim 0s): worst over 10 epochs  intensity=2.79e-07  loglik=4.92e-08  mu=5.06e-06  alpha=3.58e-01  gamma=2.33e-07  intensity_e2e=3.29e-02  loglik_e2e=1.47e-05  mu_e2e=7.86e-05  alpha_e2e=1.45e+00  gamma_e2e=1.52e-03
[858dc43] N=100000 seed=2 shift=0 (T=7.088e+04, sim 0s): worst over 10 epochs  intensity=2.80e-07  loglik=1.37e-07  mu=3.04e-03  alpha=8.08e-01  gamma=3.32e-07  intensity_e2e=1.59e-02  loglik_e2e=4.91e-07  mu_e2e=1.24e-02  alpha_e2e=1.39e+00  gamma_e2e=4.70e-05
[858dc43] N=100000 seed=2 shift=100000 (T=1.709e+05, sim 0s): worst over 10 epochs  intensity=2.96e-07  loglik=1.23e-07  mu=4.28e-06  alpha=5.75e-03  gamma=1.67e-07  intensity_e2e=3.17e-02  loglik_e2e=7.40e-06  mu_e2e=6.76e-05  alpha_e2e=1.37e-01  gamma_e2e=7.12e-04
[858dc43] N=100000 seed=3 shift=0 (T=7.072e+04, sim 0s): worst over 10 epochs  intensity=2.89e-07  loglik=1.26e-07  mu=5.12e-04  alpha=9.90e-03  gamma=2.40e-07  intensity_e2e=1.56e-02  loglik_e2e=7.28e-07  mu_e2e=4.04e-03  alpha_e2e=6.68e-02  gamma_e2e=8.99e-05
[858dc43] N=100000 seed=3 shift=100000 (T=1.707e+05, sim 0s): worst over 10 epochs  intensity=3.03e-07  loglik=7.35e-08  mu=4.57e-06  alpha=8.32e-02  gamma=1.95e-07  intensity_e2e=3.34e-02  loglik_e2e=5.67e-06  mu_e2e=5.71e-05  alpha_e2e=2.06e+00  gamma_e2e=6.02e-04
[858dc43] N=100000 seed=4 shift=0 (T=6.904e+04, sim 0s): worst over 10 epochs  intensity=2.93e-07  loglik=1.36e-07  mu=1.65e-04  alpha=2.80e-03  gamma=2.61e-07  intensity_e2e=1.52e-02  loglik_e2e=7.86e-07  mu_e2e=6.23e-04  alpha_e2e=2.49e-02  gamma_e2e=1.12e-04
[858dc43] N=100000 seed=4 shift=100000 (T=1.69e+05, sim 0s): worst over 10 epochs  intensity=3.18e-07  loglik=7.09e-08  mu=4.03e-06  alpha=1.33e-02  gamma=2.03e-07  intensity_e2e=3.22e-02  loglik_e2e=3.07e-06  mu_e2e=8.46e-05  alpha_e2e=2.56e-01  gamma_e2e=5.02e-04
[858dc43] N=1000000 seed=0 shift=0 (T=7.081e+05, sim 0s): worst over 10 epochs  intensity=3.15e-07  loglik=5.06e-08  mu=2.08e-03  alpha=1.46e-01  gamma=3.03e-07  intensity_e2e=1.52e-01  loglik_e2e=4.84e-05  mu_e2e=1.39e-02  alpha_e2e=4.08e-01  gamma_e2e=6.81e-03
[858dc43] N=1000000 seed=0 shift=100000 (T=8.081e+05, sim 0s): worst over 10 epochs  intensity=3.28e-07  loglik=7.39e-08  mu=1.99e-03  alpha=7.28e-02  gamma=4.03e-07  intensity_e2e=1.52e-01  loglik_e2e=6.45e-05  mu_e2e=5.07e-03  alpha_e2e=1.83e-01  gamma_e2e=8.08e-03
[858dc43] N=1000000 seed=1 shift=0 (T=7.192e+05, sim 0s): worst over 10 epochs  intensity=3.12e-07  loglik=7.44e-08  mu=1.65e-01  alpha=9.19e-02  gamma=2.81e-07  intensity_e2e=1.38e-01  loglik_e2e=5.12e-05  mu_e2e=2.61e-01  alpha_e2e=1.34e+00  gamma_e2e=8.45e-03
[858dc43] N=1000000 seed=1 shift=100000 (T=8.192e+05, sim 0s): worst over 10 epochs  intensity=3.22e-07  loglik=9.66e-08  mu=1.22e-02  alpha=8.43e-02  gamma=3.45e-07  intensity_e2e=1.39e-01  loglik_e2e=6.91e-05  mu_e2e=6.44e-02  alpha_e2e=1.86e+00  gamma_e2e=9.57e-03
[858dc43] N=1000000 seed=2 shift=0 (T=7.054e+05, sim 0s): worst over 10 epochs  intensity=3.35e-07  loglik=3.38e-08  mu=4.84e-04  alpha=3.56e+00  gamma=3.73e-07  intensity_e2e=1.46e-01  loglik_e2e=5.76e-05  mu_e2e=5.82e-03  alpha_e2e=1.44e+00  gamma_e2e=1.14e-02
[858dc43] N=1000000 seed=2 shift=100000 (T=8.054e+05, sim 0s): worst over 10 epochs  intensity=3.32e-07  loglik=1.03e-07  mu=1.64e-03  alpha=4.21e-01  gamma=4.04e-07  intensity_e2e=1.46e-01  loglik_e2e=7.39e-05  mu_e2e=2.20e-02  alpha_e2e=1.99e+00  gamma_e2e=1.20e-02
[858dc43] N=1000000 seed=3 shift=0 (T=7.11e+05, sim 0s): worst over 10 epochs  intensity=3.26e-07  loglik=6.95e-08  mu=1.22e-03  alpha=3.53e-02  gamma=1.97e-07  intensity_e2e=1.44e-01  loglik_e2e=5.37e-05  mu_e2e=8.72e-03  alpha_e2e=2.22e-01  gamma_e2e=7.23e-03
[858dc43] N=1000000 seed=3 shift=100000 (T=8.11e+05, sim 0s): worst over 10 epochs  intensity=3.34e-07  loglik=5.75e-08  mu=2.84e-03  alpha=7.22e-02  gamma=4.07e-07  intensity_e2e=1.47e-01  loglik_e2e=7.07e-05  mu_e2e=4.23e-02  alpha_e2e=8.75e-01  gamma_e2e=8.42e-03
[858dc43] N=1000000 seed=4 shift=0 (T=6.875e+05, sim 0s): worst over 10 epochs  intensity=3.58e-07  loglik=8.68e-08  mu=1.33e-03  alpha=5.79e-02  gamma=2.70e-07  intensity_e2e=1.39e-01  loglik_e2e=4.79e-05  mu_e2e=3.27e-03  alpha_e2e=1.85e-01  gamma_e2e=6.92e-03
[858dc43] N=1000000 seed=4 shift=100000 (T=7.875e+05, sim 0s): worst over 10 epochs  intensity=3.30e-07  loglik=6.90e-08  mu=7.53e-04  alpha=7.55e-02  gamma=3.53e-07  intensity_e2e=1.39e-01  loglik_e2e=6.91e-05  mu_e2e=1.14e-02  alpha_e2e=3.30e-01  gamma_e2e=8.82e-03
SUMMARY worst max-rel error over seeds x epochs (bounds: intensity 1e-5, gradients 1e-4).
  plain columns: reference on the float32-rounded times the library receives (library arithmetic only);
  *_e2e columns: reference on the exact float64 times (adds float32 storage of absolute times).
  N=100 shift=0                intensity=1.94e-07  loglik=1.25e-07  mu=1.95e-04  alpha=3.10e-03  gamma=3.62e-06  intensity_e2e=8.37e-06  loglik_e2e=1.70e-07  mu_e2e=5.61e-04  alpha_e2e=1.10e-01  gamma_e2e=1.15e-04
  N=100 shift=100000           intensity=2.09e-07  loglik=1.30e-07  mu=2.61e-07  alpha=1.47e-03  gamma=2.01e-06  intensity_e2e=1.27e-02  loglik_e2e=1.18e-06  mu_e2e=1.88e-06  alpha_e2e=2.66e+01  gamma_e2e=9.13e-02
  N=1000 shift=0               intensity=2.51e-07  loglik=1.69e-07  mu=2.87e-03  alpha=2.11e-02  gamma=5.99e-07  intensity_e2e=1.26e-04  loglik_e2e=2.43e-07  mu_e2e=7.43e-03  alpha_e2e=1.93e-01  gamma_e2e=2.03e-05
  N=1000 shift=100000          intensity=2.29e-07  loglik=1.65e-07  mu=2.79e-07  alpha=5.62e-03  gamma=4.09e-07  intensity_e2e=1.63e-02  loglik_e2e=3.73e-06  mu_e2e=5.29e-06  alpha_e2e=9.83e+00  gamma_e2e=2.78e-03
  N=10000 shift=0              intensity=3.02e-07  loglik=1.44e-07  mu=2.22e-03  alpha=1.29e-02  gamma=3.17e-07  intensity_e2e=1.01e-03  loglik_e2e=7.33e-07  mu_e2e=1.67e-02  alpha_e2e=1.10e+00  gamma_e2e=5.72e-05
  N=10000 shift=100000         intensity=2.68e-07  loglik=1.12e-07  mu=2.58e-07  alpha=2.89e-02  gamma=2.99e-07  intensity_e2e=1.63e-02  loglik_e2e=5.45e-06  mu_e2e=1.81e-05  alpha_e2e=2.72e+00  gamma_e2e=1.22e-03
  N=100000 shift=0             intensity=2.97e-07  loglik=1.37e-07  mu=3.04e-03  alpha=8.08e-01  gamma=3.32e-07  intensity_e2e=1.61e-02  loglik_e2e=1.75e-06  mu_e2e=1.24e-02  alpha_e2e=1.39e+00  gamma_e2e=2.49e-04
  N=100000 shift=100000        intensity=3.18e-07  loglik=1.56e-07  mu=5.55e-06  alpha=3.58e-01  gamma=2.33e-07  intensity_e2e=3.34e-02  loglik_e2e=1.47e-05  mu_e2e=1.15e-04  alpha_e2e=2.06e+00  gamma_e2e=1.52e-03
  N=1000000 shift=0            intensity=3.58e-07  loglik=8.68e-08  mu=1.65e-01  alpha=3.56e+00  gamma=3.73e-07  intensity_e2e=1.52e-01  loglik_e2e=5.76e-05  mu_e2e=2.61e-01  alpha_e2e=1.44e+00  gamma_e2e=1.14e-02
  N=1000000 shift=100000       intensity=3.34e-07  loglik=1.03e-07  mu=1.22e-02  alpha=4.21e-01  gamma=4.07e-07  intensity_e2e=1.52e-01  loglik_e2e=7.39e-05  mu_e2e=6.44e-02  alpha_e2e=1.99e+00  gamma_e2e=1.20e-02
DONE accuracy 858dc43
=== [accuracy_1e7_858dc43] 2026-12-13T16:41:18Z: /opt/venv_858dc43/bin/python falsify/hawkes_lib_bench.py --mode accuracy --tag 858dc43 --out results/858dc43_1e7 --cache sim_cache --device cuda --ns 10000000 --seeds 0
=== [accuracy_1e7_858dc43] exit 0 2026-12-13T16:42:27Z
 "_hawkes_nll_functions": [
  "Any",
  "Callable",
  "HawkesIntegratedExcitation",
  "HawkesLogSumIntensity",
  "_compute_alpha_grad",
  "_compute_elapsed_time_states",
  "_torch_scan",
  "torch",
  "utils"
 ],
 "_hawkes_reference_importable": "ModuleNotFoundError(\"No module named 'hawkes.models.hawkes.hawkes_nll_function'\")",
 "convention_check": {
  "L_lib": -648.4253883361816,
  "L_ref_same_index": -637.5685722189485,
  "L_ref_transposed": -648.4254894085211
 },
 "alpha_convention": "transposed",
 "param_names": {
  "_gamma": [
   3
  ],
  "_alpha": [
   3,
   6,
   6
  ],
  "base_process._mu": [
   6
  ]
 }
}
[858dc43] N=10000000 seed=0 shift=0 (T=7.07e+06, sim 0s): worst over 10 epochs  intensity=3.53e-07  loglik=1.41e-07  mu=9.37e-03  alpha=1.08e+00  gamma=4.39e-07  intensity_e2e=1.77e+00  loglik_e2e=4.24e-03  mu_e2e=7.64e-01  alpha_e2e=1.70e+02  gamma_e2e=5.66e-01
[858dc43] N=10000000 seed=0 shift=100000 (T=7.17e+06, sim 0s): worst over 10 epochs  intensity=3.81e-07  loglik=1.46e-07  mu=8.69e-03  alpha=4.34e-02  gamma=6.39e-07  intensity_e2e=1.77e+00  loglik_e2e=4.36e-03  mu_e2e=1.67e+00  alpha_e2e=1.50e+01  gamma_e2e=5.71e-01
SUMMARY worst max-rel error over seeds x epochs (bounds: intensity 1e-5, gradients 1e-4).
  plain columns: reference on the float32-rounded times the library receives (library arithmetic only);
  *_e2e columns: reference on the exact float64 times (adds float32 storage of absolute times).
  N=10000000 shift=0           intensity=3.53e-07  loglik=1.41e-07  mu=9.37e-03  alpha=1.08e+00  gamma=4.39e-07  intensity_e2e=1.77e+00  loglik_e2e=4.24e-03  mu_e2e=7.64e-01  alpha_e2e=1.70e+02  gamma_e2e=5.66e-01
  N=10000000 shift=100000      intensity=3.81e-07  loglik=1.46e-07  mu=8.69e-03  alpha=4.34e-02  gamma=6.39e-07  intensity_e2e=1.77e+00  loglik_e2e=4.36e-03  mu_e2e=1.67e+00  alpha_e2e=1.50e+01  gamma_e2e=5.71e-01
DONE accuracy 858dc43
=== [probe_52b7bbf] 2026-12-13T16:42:27Z: /opt/venv_52b7bbf/bin/python falsify/hawkes_lib_bench.py --mode probe --tag 52b7bbf --out results/52b7bbf --cache sim_cache
=== [probe_52b7bbf] exit 0 2026-12-13T16:42:30Z
 ],
 "FitConfig_fields": [
  "num_steps",
  "batch_size",
  "monitor_interval",
  "learning_rate"
 ],
 "_hawkes_nll_functions": [
  "Any",
  "Callable",
  "HawkesIntegratedExcitation",
  "HawkesLogSumIntensity",
  "_compute_alpha_grad",
  "_compute_elapsed_time_states",
  "_torch_scan",
  "torch",
  "utils"
 ],
 "_hawkes_reference_importable": "ModuleNotFoundError(\"No module named 'hawkes.models.hawkes.hawkes_nll_function'\")",
 "convention_check": {
  "L_lib": -648.4253883361816,
  "L_ref_same_index": -637.5685722189485,
  "L_ref_transposed": -648.4254894085211
 },
 "alpha_convention": "transposed",
 "param_names": {
  "_gamma": [
   3
  ],
  "_alpha": [
   3,
   6,
   6
  ],
  "base_process._mu": [
   6
  ]
 }
}
DONE probe 52b7bbf
=== [accuracy_52b7bbf] 2026-12-13T16:42:30Z: /opt/venv_52b7bbf/bin/python falsify/hawkes_lib_bench.py --mode accuracy --tag 52b7bbf --out results/52b7bbf --cache sim_cache --device cuda --ns 100,1000,10000,100000,1000000
=== [accuracy_52b7bbf] exit 0 2026-12-13T16:43:14Z
[52b7bbf] N=10000 seed=2 shift=0 (T=7099, sim 0s): worst over 10 epochs  intensity=2.40e-07  loglik=8.34e-08  mu=3.41e-04  alpha=7.28e-03  gamma=2.75e-07  intensity_e2e=9.15e-04  loglik_e2e=1.62e-07  mu_e2e=3.47e-03  alpha_e2e=1.10e+00  gamma_e2e=2.22e-05
[52b7bbf] N=10000 seed=2 shift=100000 (T=1.071e+05, sim 0s): worst over 10 epochs  intensity=2.63e-07  loglik=1.22e-07  mu=2.12e-07  alpha=6.44e-04  gamma=1.55e-07  intensity_e2e=1.56e-02  loglik_e2e=3.39e-06  mu_e2e=1.82e-05  alpha_e2e=9.68e-01  gamma_e2e=1.92e-04
[52b7bbf] N=10000 seed=3 shift=0 (T=6952, sim 0s): worst over 10 epochs  intensity=2.70e-07  loglik=4.68e-08  mu=1.75e-03  alpha=9.80e-03  gamma=3.89e-07  intensity_e2e=9.84e-04  loglik_e2e=7.32e-07  mu_e2e=1.62e-02  alpha_e2e=5.86e-02  gamma_e2e=5.71e-05
[52b7bbf] N=10000 seed=3 shift=100000 (T=1.07e+05, sim 0s): worst over 10 epochs  intensity=2.55e-07  loglik=7.47e-08  mu=1.92e-07  alpha=6.27e-03  gamma=5.22e-07  intensity_e2e=1.59e-02  loglik_e2e=3.78e-06  mu_e2e=8.44e-06  alpha_e2e=1.45e+00  gamma_e2e=5.02e-04
[52b7bbf] N=10000 seed=4 shift=0 (T=6949, sim 0s): worst over 10 epochs  intensity=2.69e-07  loglik=1.12e-07  mu=1.34e-04  alpha=1.88e-03  gamma=2.70e-07  intensity_e2e=1.01e-03  loglik_e2e=2.88e-07  mu_e2e=8.98e-04  alpha_e2e=2.94e-02  gamma_e2e=9.72e-06
[52b7bbf] N=10000 seed=4 shift=100000 (T=1.069e+05, sim 0s): worst over 10 epochs  intensity=2.68e-07  loglik=1.02e-07  mu=2.18e-07  alpha=8.56e-04  gamma=2.17e-07  intensity_e2e=1.63e-02  loglik_e2e=5.45e-06  mu_e2e=1.44e-05  alpha_e2e=4.92e-01  gamma_e2e=1.22e-03
[52b7bbf] N=100000 seed=0 shift=0 (T=7.069e+04, sim 0s): worst over 10 epochs  intensity=2.97e-07  loglik=1.33e-07  mu=2.01e-04  alpha=6.30e-03  gamma=2.39e-07  intensity_e2e=1.61e-02  loglik_e2e=6.98e-07  mu_e2e=2.63e-03  alpha_e2e=2.55e-02  gamma_e2e=2.48e-05
[52b7bbf] N=100000 seed=0 shift=100000 (T=1.707e+05, sim 0s): worst over 10 epochs  intensity=3.09e-07  loglik=1.59e-07  mu=4.53e-06  alpha=2.56e-02  gamma=2.57e-07  intensity_e2e=3.21e-02  loglik_e2e=5.86e-06  mu_e2e=1.15e-04  alpha_e2e=1.03e+00  gamma_e2e=8.65e-04
[52b7bbf] N=100000 seed=1 shift=0 (T=7.202e+04, sim 0s): worst over 10 epochs  intensity=2.90e-07  loglik=9.13e-08  mu=1.10e-04  alpha=8.36e-03  gamma=2.87e-07  intensity_e2e=1.53e-02  loglik_e2e=1.75e-06  mu_e2e=4.25e-03  alpha_e2e=8.04e-02  gamma_e2e=2.49e-04
[52b7bbf] N=100000 seed=1 shift=100000 (T=1.72e+05, sim 0s): worst over 10 epochs  intensity=2.63e-07  loglik=4.89e-08  mu=6.16e-06  alpha=3.66e-01  gamma=2.23e-07  intensity_e2e=3.29e-02  loglik_e2e=1.47e-05  mu_e2e=8.09e-05  alpha_e2e=1.44e+00  gamma_e2e=1.52e-03
[52b7bbf] N=100000 seed=2 shift=0 (T=7.088e+04, sim 0s): worst over 10 epochs  intensity=2.78e-07  loglik=1.12e-07  mu=3.38e-04  alpha=5.61e+00  gamma=2.30e-07  intensity_e2e=1.59e-02  loglik_e2e=4.62e-07  mu_e2e=9.16e-03  alpha_e2e=3.28e+00  gamma_e2e=4.71e-05
[52b7bbf] N=100000 seed=2 shift=100000 (T=1.709e+05, sim 0s): worst over 10 epochs  intensity=2.75e-07  loglik=9.36e-08  mu=3.80e-06  alpha=6.57e-03  gamma=1.57e-07  intensity_e2e=3.17e-02  loglik_e2e=7.34e-06  mu_e2e=6.65e-05  alpha_e2e=1.37e-01  gamma_e2e=7.12e-04
[52b7bbf] N=100000 seed=3 shift=0 (T=7.072e+04, sim 0s): worst over 10 epochs  intensity=2.93e-07  loglik=7.78e-08  mu=1.16e-03  alpha=7.92e-03  gamma=2.23e-07  intensity_e2e=1.56e-02  loglik_e2e=7.28e-07  mu_e2e=4.30e-03  alpha_e2e=6.89e-02  gamma_e2e=8.99e-05
[52b7bbf] N=100000 seed=3 shift=100000 (T=1.707e+05, sim 0s): worst over 10 epochs  intensity=2.86e-07  loglik=7.76e-08  mu=6.34e-06  alpha=7.25e-02  gamma=1.49e-07  intensity_e2e=3.34e-02  loglik_e2e=5.67e-06  mu_e2e=6.10e-05  alpha_e2e=2.05e+00  gamma_e2e=6.02e-04
[52b7bbf] N=100000 seed=4 shift=0 (T=6.904e+04, sim 0s): worst over 10 epochs  intensity=2.70e-07  loglik=1.36e-07  mu=2.47e-04  alpha=2.38e-03  gamma=2.36e-07  intensity_e2e=1.52e-02  loglik_e2e=7.86e-07  mu_e2e=9.78e-04  alpha_e2e=2.53e-02  gamma_e2e=1.12e-04
[52b7bbf] N=100000 seed=4 shift=100000 (T=1.69e+05, sim 0s): worst over 10 epochs  intensity=2.80e-07  loglik=6.98e-08  mu=3.63e-06  alpha=1.10e-02  gamma=1.79e-07  intensity_e2e=3.22e-02  loglik_e2e=3.07e-06  mu_e2e=8.52e-05  alpha_e2e=2.54e-01  gamma_e2e=5.02e-04
[52b7bbf] N=1000000 seed=0 shift=0 (T=7.081e+05, sim 0s): worst over 10 epochs  intensity=3.43e-07  loglik=7.98e-08  mu=1.20e-03  alpha=1.54e-01  gamma=3.30e-07  intensity_e2e=1.52e-01  loglik_e2e=4.84e-05  mu_e2e=1.34e-02  alpha_e2e=4.14e-01  gamma_e2e=6.81e-03
[52b7bbf] N=1000000 seed=0 shift=100000 (T=8.081e+05, sim 0s): worst over 10 epochs  intensity=3.49e-07  loglik=1.03e-07  mu=2.05e-03  alpha=7.16e-02  gamma=4.14e-07  intensity_e2e=1.52e-01  loglik_e2e=6.45e-05  mu_e2e=5.03e-03  alpha_e2e=1.84e-01  gamma_e2e=8.08e-03
[52b7bbf] N=1000000 seed=1 shift=0 (T=7.192e+05, sim 0s): worst over 10 epochs  intensity=2.99e-07  loglik=7.42e-08  mu=1.20e-01  alpha=9.50e-02  gamma=2.90e-07  intensity_e2e=1.38e-01  loglik_e2e=5.12e-05  mu_e2e=2.20e-01  alpha_e2e=1.35e+00  gamma_e2e=8.45e-03
[52b7bbf] N=1000000 seed=1 shift=100000 (T=8.192e+05, sim 0s): worst over 10 epochs  intensity=2.97e-07  loglik=9.51e-08  mu=2.40e-03  alpha=8.49e-02  gamma=2.63e-07  intensity_e2e=1.39e-01  loglik_e2e=6.91e-05  mu_e2e=7.34e-02  alpha_e2e=1.86e+00  gamma_e2e=9.57e-03
[52b7bbf] N=1000000 seed=2 shift=0 (T=7.054e+05, sim 0s): worst over 10 epochs  intensity=3.29e-07  loglik=7.15e-08  mu=4.82e-04  alpha=3.39e+00  gamma=3.26e-07  intensity_e2e=1.46e-01  loglik_e2e=5.76e-05  mu_e2e=5.43e-03  alpha_e2e=1.49e+00  gamma_e2e=1.14e-02
[52b7bbf] N=1000000 seed=2 shift=100000 (T=8.054e+05, sim 0s): worst over 10 epochs  intensity=3.26e-07  loglik=9.49e-08  mu=9.76e-04  alpha=4.11e-01  gamma=4.04e-07  intensity_e2e=1.46e-01  loglik_e2e=7.39e-05  mu_e2e=2.27e-02  alpha_e2e=1.98e+00  gamma_e2e=1.20e-02
[52b7bbf] N=1000000 seed=3 shift=0 (T=7.11e+05, sim 0s): worst over 10 epochs  intensity=3.13e-07  loglik=7.16e-08  mu=9.33e-04  alpha=3.74e-02  gamma=3.84e-07  intensity_e2e=1.44e-01  loglik_e2e=5.37e-05  mu_e2e=9.00e-03  alpha_e2e=2.23e-01  gamma_e2e=7.23e-03
[52b7bbf] N=1000000 seed=3 shift=100000 (T=8.11e+05, sim 0s): worst over 10 epochs  intensity=3.44e-07  loglik=5.75e-08  mu=2.81e-03  alpha=7.62e-02  gamma=2.60e-07  intensity_e2e=1.47e-01  loglik_e2e=7.07e-05  mu_e2e=4.22e-02  alpha_e2e=8.71e-01  gamma_e2e=8.42e-03
[52b7bbf] N=1000000 seed=4 shift=0 (T=6.875e+05, sim 0s): worst over 10 epochs  intensity=3.36e-07  loglik=7.18e-08  mu=1.05e-03  alpha=6.11e-02  gamma=4.64e-07  intensity_e2e=1.39e-01  loglik_e2e=4.79e-05  mu_e2e=3.72e-03  alpha_e2e=1.84e-01  gamma_e2e=6.92e-03
[52b7bbf] N=1000000 seed=4 shift=100000 (T=7.875e+05, sim 0s): worst over 10 epochs  intensity=3.38e-07  loglik=6.95e-08  mu=9.93e-04  alpha=8.12e-02  gamma=4.63e-07  intensity_e2e=1.39e-01  loglik_e2e=6.91e-05  mu_e2e=1.17e-02  alpha_e2e=3.34e-01  gamma_e2e=8.82e-03
SUMMARY worst max-rel error over seeds x epochs (bounds: intensity 1e-5, gradients 1e-4).
  plain columns: reference on the float32-rounded times the library receives (library arithmetic only);
  *_e2e columns: reference on the exact float64 times (adds float32 storage of absolute times).
  N=100 shift=0                intensity=2.11e-07  loglik=1.63e-07  mu=3.07e-04  alpha=5.76e-03  gamma=2.81e-06  intensity_e2e=8.37e-06  loglik_e2e=1.85e-07  mu_e2e=5.61e-04  alpha_e2e=1.10e-01  gamma_e2e=1.11e-04
  N=100 shift=100000           intensity=2.36e-07  loglik=1.30e-07  mu=2.61e-07  alpha=8.10e-04  gamma=3.30e-06  intensity_e2e=1.27e-02  loglik_e2e=1.18e-06  mu_e2e=1.88e-06  alpha_e2e=2.66e+01  gamma_e2e=9.13e-02
  N=1000 shift=0               intensity=2.33e-07  loglik=1.71e-07  mu=2.66e-03  alpha=2.72e-02  gamma=4.49e-07  intensity_e2e=1.26e-04  loglik_e2e=2.01e-07  mu_e2e=3.44e-03  alpha_e2e=1.96e-01  gamma_e2e=2.03e-05
  N=1000 shift=100000          intensity=2.43e-07  loglik=1.65e-07  mu=2.79e-07  alpha=7.26e-03  gamma=3.87e-07  intensity_e2e=1.63e-02  loglik_e2e=3.73e-06  mu_e2e=5.29e-06  alpha_e2e=9.84e+00  gamma_e2e=2.78e-03
  N=10000 shift=0              intensity=2.70e-07  loglik=1.45e-07  mu=1.75e-03  alpha=9.80e-03  gamma=3.89e-07  intensity_e2e=1.01e-03  loglik_e2e=7.32e-07  mu_e2e=1.62e-02  alpha_e2e=1.10e+00  gamma_e2e=5.71e-05
  N=10000 shift=100000         intensity=2.71e-07  loglik=1.22e-07  mu=2.59e-07  alpha=1.85e-02  gamma=5.22e-07  intensity_e2e=1.63e-02  loglik_e2e=5.45e-06  mu_e2e=1.82e-05  alpha_e2e=2.72e+00  gamma_e2e=1.22e-03
  N=100000 shift=0             intensity=2.97e-07  loglik=1.36e-07  mu=1.16e-03  alpha=5.61e+00  gamma=2.87e-07  intensity_e2e=1.61e-02  loglik_e2e=1.75e-06  mu_e2e=9.16e-03  alpha_e2e=3.28e+00  gamma_e2e=2.49e-04
  N=100000 shift=100000        intensity=3.09e-07  loglik=1.59e-07  mu=6.34e-06  alpha=3.66e-01  gamma=2.57e-07  intensity_e2e=3.34e-02  loglik_e2e=1.47e-05  mu_e2e=1.15e-04  alpha_e2e=2.05e+00  gamma_e2e=1.52e-03
  N=1000000 shift=0            intensity=3.43e-07  loglik=7.98e-08  mu=1.20e-01  alpha=3.39e+00  gamma=4.64e-07  intensity_e2e=1.52e-01  loglik_e2e=5.76e-05  mu_e2e=2.20e-01  alpha_e2e=1.49e+00  gamma_e2e=1.14e-02
  N=1000000 shift=100000       intensity=3.49e-07  loglik=1.03e-07  mu=2.81e-03  alpha=4.11e-01  gamma=4.63e-07  intensity_e2e=1.52e-01  loglik_e2e=7.39e-05  mu_e2e=7.34e-02  alpha_e2e=1.98e+00  gamma_e2e=1.20e-02
DONE accuracy 52b7bbf
=== [accuracy_1e7_52b7bbf] 2026-12-13T16:43:14Z: /opt/venv_52b7bbf/bin/python falsify/hawkes_lib_bench.py --mode accuracy --tag 52b7bbf --out results/52b7bbf_1e7 --cache sim_cache --device cuda --ns 10000000 --seeds 0
=== [accuracy_1e7_52b7bbf] exit 0 2026-12-13T16:44:23Z
 "_hawkes_nll_functions": [
  "Any",
  "Callable",
  "HawkesIntegratedExcitation",
  "HawkesLogSumIntensity",
  "_compute_alpha_grad",
  "_compute_elapsed_time_states",
  "_torch_scan",
  "torch",
  "utils"
 ],
 "_hawkes_reference_importable": "ModuleNotFoundError(\"No module named 'hawkes.models.hawkes.hawkes_nll_function'\")",
 "convention_check": {
  "L_lib": -648.4253883361816,
  "L_ref_same_index": -637.5685722189485,
  "L_ref_transposed": -648.4254894085211
 },
 "alpha_convention": "transposed",
 "param_names": {
  "_gamma": [
   3
  ],
  "_alpha": [
   3,
   6,
   6
  ],
  "base_process._mu": [
   6
  ]
 }
}
[52b7bbf] N=10000000 seed=0 shift=0 (T=7.07e+06, sim 0s): worst over 10 epochs  intensity=3.66e-07  loglik=1.51e-07  mu=9.47e-03  alpha=1.18e+00  gamma=5.36e-07  intensity_e2e=1.77e+00  loglik_e2e=4.24e-03  mu_e2e=7.64e-01  alpha_e2e=1.76e+02  gamma_e2e=5.66e-01
[52b7bbf] N=10000000 seed=0 shift=100000 (T=7.17e+06, sim 0s): worst over 10 epochs  intensity=3.90e-07  loglik=1.02e-07  mu=6.87e-03  alpha=4.37e-02  gamma=4.21e-07  intensity_e2e=1.77e+00  loglik_e2e=4.36e-03  mu_e2e=1.66e+00  alpha_e2e=1.51e+01  gamma_e2e=5.71e-01
SUMMARY worst max-rel error over seeds x epochs (bounds: intensity 1e-5, gradients 1e-4).
  plain columns: reference on the float32-rounded times the library receives (library arithmetic only);
  *_e2e columns: reference on the exact float64 times (adds float32 storage of absolute times).
  N=10000000 shift=0           intensity=3.66e-07  loglik=1.51e-07  mu=9.47e-03  alpha=1.18e+00  gamma=5.36e-07  intensity_e2e=1.77e+00  loglik_e2e=4.24e-03  mu_e2e=7.64e-01  alpha_e2e=1.76e+02  gamma_e2e=5.66e-01
  N=10000000 shift=100000      intensity=3.90e-07  loglik=1.02e-07  mu=6.87e-03  alpha=4.37e-02  gamma=4.21e-07  intensity_e2e=1.77e+00  loglik_e2e=4.36e-03  mu_e2e=1.66e+00  alpha_e2e=1.51e+01  gamma_e2e=5.71e-01
DONE accuracy 52b7bbf
=== [accuracy_52b7bbf_cub] 2026-12-13T16:44:23Z: /opt/venv_52b7bbf/bin/python falsify/hawkes_lib_bench.py --mode accuracy --tag 52b7bbf_cub --out results/52b7bbf_cub --cache sim_cache --device cuda --ns 100,1000,10000,100000,1000000 --scan cub
=== [accuracy_52b7bbf_cub] exit 0 2026-12-13T16:45:04Z
[52b7bbf_cub] N=10000 seed=2 shift=0 (T=7099, sim 0s): worst over 10 epochs  intensity=2.41e-07  loglik=8.16e-08  mu=5.22e-04  alpha=5.60e-03  gamma=2.80e-07  intensity_e2e=9.15e-04  loglik_e2e=1.60e-07  mu_e2e=3.29e-03  alpha_e2e=1.09e+00  gamma_e2e=2.22e-05
[52b7bbf_cub] N=10000 seed=2 shift=100000 (T=1.071e+05, sim 0s): worst over 10 epochs  intensity=2.44e-07  loglik=1.22e-07  mu=2.26e-07  alpha=5.68e-04  gamma=1.99e-07  intensity_e2e=1.56e-02  loglik_e2e=3.40e-06  mu_e2e=1.82e-05  alpha_e2e=9.70e-01  gamma_e2e=1.92e-04
[52b7bbf_cub] N=10000 seed=3 shift=0 (T=6952, sim 0s): worst over 10 epochs  intensity=2.22e-07  loglik=8.19e-08  mu=1.31e-03  alpha=8.36e-03  gamma=3.31e-07  intensity_e2e=9.84e-04  loglik_e2e=7.32e-07  mu_e2e=1.58e-02  alpha_e2e=5.71e-02  gamma_e2e=5.72e-05
[52b7bbf_cub] N=10000 seed=3 shift=100000 (T=1.07e+05, sim 0s): worst over 10 epochs  intensity=2.58e-07  loglik=8.64e-08  mu=2.31e-07  alpha=4.66e-03  gamma=3.41e-07  intensity_e2e=1.59e-02  loglik_e2e=3.79e-06  mu_e2e=8.44e-06  alpha_e2e=1.45e+00  gamma_e2e=5.02e-04
[52b7bbf_cub] N=10000 seed=4 shift=0 (T=6949, sim 0s): worst over 10 epochs  intensity=2.48e-07  loglik=6.83e-08  mu=2.62e-04  alpha=2.55e-03  gamma=2.89e-07  intensity_e2e=1.01e-03  loglik_e2e=2.90e-07  mu_e2e=1.09e-03  alpha_e2e=3.08e-02  gamma_e2e=9.72e-06
[52b7bbf_cub] N=10000 seed=4 shift=100000 (T=1.069e+05, sim 0s): worst over 10 epochs  intensity=2.79e-07  loglik=1.02e-07  mu=2.19e-07  alpha=1.18e-03  gamma=1.94e-07  intensity_e2e=1.63e-02  loglik_e2e=5.45e-06  mu_e2e=1.44e-05  alpha_e2e=4.92e-01  gamma_e2e=1.22e-03
[52b7bbf_cub] N=100000 seed=0 shift=0 (T=7.069e+04, sim 0s): worst over 10 epochs  intensity=3.10e-07  loglik=1.32e-07  mu=1.25e-04  alpha=5.73e-03  gamma=2.78e-07  intensity_e2e=1.61e-02  loglik_e2e=7.00e-07  mu_e2e=2.87e-03  alpha_e2e=2.72e-02  gamma_e2e=2.49e-05
[52b7bbf_cub] N=100000 seed=0 shift=100000 (T=1.707e+05, sim 0s): worst over 10 epochs  intensity=2.72e-07  loglik=1.55e-07  mu=3.90e-06  alpha=1.88e-02  gamma=3.31e-07  intensity_e2e=3.21e-02  loglik_e2e=5.86e-06  mu_e2e=1.16e-04  alpha_e2e=1.01e+00  gamma_e2e=8.65e-04
[52b7bbf_cub] N=100000 seed=1 shift=0 (T=7.202e+04, sim 0s): worst over 10 epochs  intensity=2.74e-07  loglik=1.12e-07  mu=7.97e-04  alpha=7.13e-03  gamma=2.16e-07  intensity_e2e=1.53e-02  loglik_e2e=1.75e-06  mu_e2e=5.13e-03  alpha_e2e=8.26e-02  gamma_e2e=2.49e-04
[52b7bbf_cub] N=100000 seed=1 shift=100000 (T=1.72e+05, sim 0s): worst over 10 epochs  intensity=2.74e-07  loglik=8.49e-08  mu=4.25e-06  alpha=4.02e-01  gamma=2.29e-07  intensity_e2e=3.29e-02  loglik_e2e=1.47e-05  mu_e2e=7.60e-05  alpha_e2e=1.46e+00  gamma_e2e=1.52e-03
[52b7bbf_cub] N=100000 seed=2 shift=0 (T=7.088e+04, sim 0s): worst over 10 epochs  intensity=2.76e-07  loglik=1.21e-07  mu=1.17e-03  alpha=3.16e+00  gamma=2.82e-07  intensity_e2e=1.59e-02  loglik_e2e=4.66e-07  mu_e2e=1.06e-02  alpha_e2e=2.03e+00  gamma_e2e=4.71e-05
[52b7bbf_cub] N=100000 seed=2 shift=100000 (T=1.709e+05, sim 0s): worst over 10 epochs  intensity=2.70e-07  loglik=1.24e-07  mu=4.39e-06  alpha=6.16e-03  gamma=1.71e-07  intensity_e2e=3.17e-02  loglik_e2e=7.40e-06  mu_e2e=6.79e-05  alpha_e2e=1.38e-01  gamma_e2e=7.12e-04
[52b7bbf_cub] N=100000 seed=3 shift=0 (T=7.072e+04, sim 0s): worst over 10 epochs  intensity=2.65e-07  loglik=1.22e-07  mu=2.24e-04  alpha=9.14e-03  gamma=2.24e-07  intensity_e2e=1.56e-02  loglik_e2e=7.28e-07  mu_e2e=4.73e-03  alpha_e2e=6.76e-02  gamma_e2e=9.00e-05
[52b7bbf_cub] N=100000 seed=3 shift=100000 (T=1.707e+05, sim 0s): worst over 10 epochs  intensity=3.10e-07  loglik=7.35e-08  mu=4.12e-06  alpha=6.50e-02  gamma=2.07e-07  intensity_e2e=3.34e-02  loglik_e2e=5.67e-06  mu_e2e=6.00e-05  alpha_e2e=2.04e+00  gamma_e2e=6.02e-04
[52b7bbf_cub] N=100000 seed=4 shift=0 (T=6.904e+04, sim 0s): worst over 10 epochs  intensity=2.78e-07  loglik=1.36e-07  mu=3.37e-04  alpha=3.52e-03  gamma=2.49e-07  intensity_e2e=1.52e-02  loglik_e2e=7.86e-07  mu_e2e=1.07e-03  alpha_e2e=2.29e-02  gamma_e2e=1.12e-04
[52b7bbf_cub] N=100000 seed=4 shift=100000 (T=1.69e+05, sim 0s): worst over 10 epochs  intensity=2.72e-07  loglik=8.68e-08  mu=3.33e-06  alpha=1.28e-02  gamma=2.24e-07  intensity_e2e=3.22e-02  loglik_e2e=3.07e-06  mu_e2e=8.72e-05  alpha_e2e=2.55e-01  gamma_e2e=5.02e-04
[52b7bbf_cub] N=1000000 seed=0 shift=0 (T=7.081e+05, sim 0s): worst over 10 epochs  intensity=3.16e-07  loglik=5.97e-08  mu=3.01e-03  alpha=1.42e-01  gamma=2.46e-07  intensity_e2e=1.52e-01  loglik_e2e=4.84e-05  mu_e2e=1.28e-02  alpha_e2e=4.05e-01  gamma_e2e=6.81e-03
[52b7bbf_cub] N=1000000 seed=0 shift=100000 (T=8.081e+05, sim 0s): worst over 10 epochs  intensity=3.52e-07  loglik=7.58e-08  mu=1.83e-03  alpha=7.20e-02  gamma=4.38e-07  intensity_e2e=1.52e-01  loglik_e2e=6.45e-05  mu_e2e=5.00e-03  alpha_e2e=1.84e-01  gamma_e2e=8.08e-03
[52b7bbf_cub] N=1000000 seed=1 shift=0 (T=7.192e+05, sim 0s): worst over 10 epochs  intensity=3.52e-07  loglik=1.03e-07  mu=1.26e-01  alpha=1.05e-01  gamma=2.11e-07  intensity_e2e=1.38e-01  loglik_e2e=5.12e-05  mu_e2e=2.25e-01  alpha_e2e=1.33e+00  gamma_e2e=8.45e-03
[52b7bbf_cub] N=1000000 seed=1 shift=100000 (T=8.192e+05, sim 0s): worst over 10 epochs  intensity=2.99e-07  loglik=5.82e-08  mu=1.24e-02  alpha=8.94e-02  gamma=3.15e-07  intensity_e2e=1.39e-01  loglik_e2e=6.91e-05  mu_e2e=6.41e-02  alpha_e2e=1.86e+00  gamma_e2e=9.57e-03
[52b7bbf_cub] N=1000000 seed=2 shift=0 (T=7.054e+05, sim 0s): worst over 10 epochs  intensity=3.14e-07  loglik=3.45e-08  mu=1.10e-03  alpha=6.06e+00  gamma=2.91e-07  intensity_e2e=1.46e-01  loglik_e2e=5.76e-05  mu_e2e=5.89e-03  alpha_e2e=1.39e+00  gamma_e2e=1.14e-02
[52b7bbf_cub] N=1000000 seed=2 shift=100000 (T=8.054e+05, sim 0s): worst over 10 epochs  intensity=3.18e-07  loglik=1.00e-07  mu=3.62e-04  alpha=3.89e-01  gamma=4.85e-07  intensity_e2e=1.46e-01  loglik_e2e=7.39e-05  mu_e2e=2.35e-02  alpha_e2e=1.96e+00  gamma_e2e=1.20e-02
[52b7bbf_cub] N=1000000 seed=3 shift=0 (T=7.11e+05, sim 0s): worst over 10 epochs  intensity=3.34e-07  loglik=9.93e-08  mu=7.61e-04  alpha=3.59e-02  gamma=1.90e-07  intensity_e2e=1.44e-01  loglik_e2e=5.37e-05  mu_e2e=9.17e-03  alpha_e2e=2.22e-01  gamma_e2e=7.23e-03
[52b7bbf_cub] N=1000000 seed=3 shift=100000 (T=8.11e+05, sim 0s): worst over 10 epochs  intensity=3.42e-07  loglik=5.75e-08  mu=4.14e-03  alpha=7.61e-02  gamma=3.04e-07  intensity_e2e=1.47e-01  loglik_e2e=7.07e-05  mu_e2e=4.36e-02  alpha_e2e=8.65e-01  gamma_e2e=8.42e-03
[52b7bbf_cub] N=1000000 seed=4 shift=0 (T=6.875e+05, sim 0s): worst over 10 epochs  intensity=3.42e-07  loglik=6.97e-08  mu=1.18e-03  alpha=5.86e-02  gamma=4.75e-07  intensity_e2e=1.39e-01  loglik_e2e=4.79e-05  mu_e2e=3.54e-03  alpha_e2e=1.84e-01  gamma_e2e=6.92e-03
[52b7bbf_cub] N=1000000 seed=4 shift=100000 (T=7.875e+05, sim 0s): worst over 10 epochs  intensity=3.19e-07  loglik=6.97e-08  mu=9.79e-04  alpha=7.53e-02  gamma=3.84e-07  intensity_e2e=1.39e-01  loglik_e2e=6.91e-05  mu_e2e=1.19e-02  alpha_e2e=3.29e-01  gamma_e2e=8.82e-03
SUMMARY worst max-rel error over seeds x epochs (bounds: intensity 1e-5, gradients 1e-4).
  plain columns: reference on the float32-rounded times the library receives (library arithmetic only);
  *_e2e columns: reference on the exact float64 times (adds float32 storage of absolute times).
  N=100 shift=0                intensity=1.89e-07  loglik=1.45e-07  mu=2.91e-04  alpha=2.57e-03  gamma=2.74e-06  intensity_e2e=8.37e-06  loglik_e2e=1.87e-07  mu_e2e=5.61e-04  alpha_e2e=1.08e-01  gamma_e2e=1.14e-04
  N=100 shift=100000           intensity=2.01e-07  loglik=1.30e-07  mu=2.61e-07  alpha=1.52e-03  gamma=3.63e-06  intensity_e2e=1.27e-02  loglik_e2e=1.18e-06  mu_e2e=1.88e-06  alpha_e2e=2.66e+01  gamma_e2e=9.13e-02
  N=1000 shift=0               intensity=2.55e-07  loglik=1.70e-07  mu=2.66e-03  alpha=6.45e-03  gamma=4.41e-07  intensity_e2e=1.26e-04  loglik_e2e=1.85e-07  mu_e2e=2.90e-03  alpha_e2e=1.81e-01  gamma_e2e=2.02e-05
  N=1000 shift=100000          intensity=2.46e-07  loglik=1.65e-07  mu=2.79e-07  alpha=1.87e-03  gamma=3.23e-07  intensity_e2e=1.63e-02  loglik_e2e=3.73e-06  mu_e2e=5.29e-06  alpha_e2e=9.85e+00  gamma_e2e=2.78e-03
  N=10000 shift=0              intensity=2.48e-07  loglik=1.20e-07  mu=1.31e-03  alpha=8.36e-03  gamma=3.31e-07  intensity_e2e=1.01e-03  loglik_e2e=7.32e-07  mu_e2e=1.58e-02  alpha_e2e=1.09e+00  gamma_e2e=5.72e-05
  N=10000 shift=100000         intensity=2.79e-07  loglik=1.22e-07  mu=3.06e-07  alpha=3.15e-02  gamma=3.41e-07  intensity_e2e=1.63e-02  loglik_e2e=5.45e-06  mu_e2e=1.82e-05  alpha_e2e=2.72e+00  gamma_e2e=1.22e-03
  N=100000 shift=0             intensity=3.10e-07  loglik=1.36e-07  mu=1.17e-03  alpha=3.16e+00  gamma=2.82e-07  intensity_e2e=1.61e-02  loglik_e2e=1.75e-06  mu_e2e=1.06e-02  alpha_e2e=2.03e+00  gamma_e2e=2.49e-04
  N=100000 shift=100000        intensity=3.10e-07  loglik=1.55e-07  mu=4.39e-06  alpha=4.02e-01  gamma=3.31e-07  intensity_e2e=3.34e-02  loglik_e2e=1.47e-05  mu_e2e=1.16e-04  alpha_e2e=2.04e+00  gamma_e2e=1.52e-03
  N=1000000 shift=0            intensity=3.52e-07  loglik=1.03e-07  mu=1.26e-01  alpha=6.06e+00  gamma=4.75e-07  intensity_e2e=1.52e-01  loglik_e2e=5.76e-05  mu_e2e=2.25e-01  alpha_e2e=1.39e+00  gamma_e2e=1.14e-02
  N=1000000 shift=100000       intensity=3.52e-07  loglik=1.00e-07  mu=1.24e-02  alpha=3.89e-01  gamma=4.85e-07  intensity_e2e=1.52e-01  loglik_e2e=7.39e-05  mu_e2e=6.41e-02  alpha_e2e=1.96e+00  gamma_e2e=1.20e-02
DONE accuracy 52b7bbf_cub
=== [timing_7ec4349] 2026-12-13T16:45:04Z: /opt/venv_7ec4349/bin/python falsify/hawkes_lib_bench.py --mode timing --tag 7ec4349 --out results/7ec4349 --cache sim_cache --ns 32768,65536,131072,262144,524288
=== [timing_7ec4349] exit 0 2026-12-13T16:55:55Z
   6
  ],
  "base_process._mu": [
   6
  ]
 }
}

== N=32768 M=1000 K=3: simulated in 0s (0 = cached), T=2943.0
  lib_manual_gpu_default       median 0.0233 s/epoch over 20 epochs (min 0.0232, max 0.0237), peak GPU 2.07 GiB
  lib_autograd_gpu             median 0.0948 s/epoch over 20 epochs (min 0.0947, max 0.0950), peak GPU 3.72 GiB
  numba_seq_1thread            median 1.5863 s/epoch over 3 epochs (min 1.5853, max 1.5870)
  numba_parallel_allthreads    median 0.2059 s/epoch over 3 epochs (min 0.1850, max 0.2067)
  authors_python_loop_cpu_1thread median 10.4392 s/epoch over 1 epochs (min 10.4392, max 10.4392)

== N=65536 M=1000 K=3: simulated in 1s (0 = cached), T=5830.4
  lib_manual_gpu_default       median 0.0433 s/epoch over 20 epochs (min 0.0431, max 0.0438), peak GPU 4.05 GiB
  lib_autograd_gpu             median 0.1899 s/epoch over 20 epochs (min 0.1897, max 0.1912), peak GPU 7.38 GiB
  numba_seq_1thread            median 3.2085 s/epoch over 3 epochs (min 3.2046, max 3.2098)
  numba_parallel_allthreads    median 0.3951 s/epoch over 3 epochs (min 0.3909, max 0.3951)
  authors_python_loop_cpu_1thread median 20.0161 s/epoch over 1 epochs (min 20.0161, max 20.0161)

== N=131072 M=1000 K=3: simulated in 2s (0 = cached), T=11703.2
  lib_manual_gpu_default       median 0.0867 s/epoch over 20 epochs (min 0.0862, max 0.0876), peak GPU 8.02 GiB
  lib_autograd_gpu             median 0.3915 s/epoch over 20 epochs (min 0.3913, max 0.3919), peak GPU 14.71 GiB
  numba_seq_1thread            median 6.5038 s/epoch over 3 epochs (min 6.5028, max 6.5044)
  numba_parallel_allthreads    median 0.8026 s/epoch over 3 epochs (min 0.8021, max 0.8044)

== N=262144 M=1000 K=3: simulated in 3s (0 = cached), T=23439.8
  lib_manual_gpu_default       median 0.1877 s/epoch over 20 epochs (min 0.1843, max 0.1905), peak GPU 15.97 GiB
  lib_autograd_gpu             median 0.8922 s/epoch over 20 epochs (min 0.8892, max 0.8936), peak GPU 29.38 GiB
  numba_seq_1thread            median 12.9731 s/epoch over 3 epochs (min 12.9666, max 12.9789)
  numba_parallel_allthreads    median 1.5643 s/epoch over 3 epochs (min 1.5626, max 1.5699)

== N=524288 M=1000 K=3: simulated in 7s (0 = cached), T=46805.3
  lib_manual_gpu_default       median 0.4045 s/epoch over 20 epochs (min 0.4022, max 0.4075), peak GPU 31.86 GiB
  lib_autograd_gpu             median 2.2876 s/epoch over 20 epochs (min 2.2848, max 2.2898), peak GPU 58.70 GiB
  numba_seq_1thread            median 26.0586 s/epoch over 3 epochs (min 26.0098, max 26.1224)
  numba_parallel_allthreads    median 3.1227 s/epoch over 3 epochs (min 3.1085, max 3.1603)
DONE timing 7ec4349
=== [timing_52b7bbf] 2026-12-13T16:55:55Z: /opt/venv_52b7bbf/bin/python falsify/hawkes_lib_bench.py --mode timing --tag 52b7bbf --out results/52b7bbf --cache sim_cache --ns 32768,65536,131072,262144,524288 --scans blelloch,cub
=== [timing_52b7bbf] exit 0 2026-12-13T17:06:26Z
 }
}

== N=32768 M=1000 K=3: simulated in 0s (0 = cached), T=2943.0
  lib_manual_gpu_blelloch      median 0.0184 s/epoch over 20 epochs (min 0.0184, max 0.0186), peak GPU 1.80 GiB
  lib_manual_gpu_cub           median 0.0096 s/epoch over 20 epochs (min 0.0095, max 0.0099), peak GPU 1.62 GiB
  lib_autograd_gpu             median 0.0939 s/epoch over 20 epochs (min 0.0939, max 0.0940), peak GPU 3.72 GiB
  numba_seq_1thread            median 1.5723 s/epoch over 3 epochs (min 1.5701, max 1.5734)
  numba_parallel_allthreads    median 0.1957 s/epoch over 3 epochs (min 0.1896, max 0.1980)
  authors_python_loop_cpu_1thread median 9.5331 s/epoch over 1 epochs (min 9.5331, max 9.5331)

== N=65536 M=1000 K=3: simulated in 0s (0 = cached), T=5830.4
  lib_manual_gpu_blelloch      median 0.0342 s/epoch over 20 epochs (min 0.0340, max 0.0345), peak GPU 3.54 GiB
  lib_manual_gpu_cub           median 0.0182 s/epoch over 20 epochs (min 0.0180, max 0.0184), peak GPU 3.18 GiB
  lib_autograd_gpu             median 0.1892 s/epoch over 20 epochs (min 0.1890, max 0.1893), peak GPU 7.38 GiB
  numba_seq_1thread            median 3.1980 s/epoch over 3 epochs (min 3.1969, max 3.1988)
  numba_parallel_allthreads    median 0.3484 s/epoch over 3 epochs (min 0.3479, max 0.3498)
  authors_python_loop_cpu_1thread median 19.3454 s/epoch over 1 epochs (min 19.3454, max 19.3454)

== N=131072 M=1000 K=3: simulated in 0s (0 = cached), T=11703.2
  lib_manual_gpu_blelloch      median 0.0700 s/epoch over 20 epochs (min 0.0694, max 0.0707), peak GPU 7.03 GiB
  lib_manual_gpu_cub           median 0.0373 s/epoch over 20 epochs (min 0.0371, max 0.0376), peak GPU 6.30 GiB
  lib_autograd_gpu             median 0.3894 s/epoch over 20 epochs (min 0.3889, max 0.3898), peak GPU 14.71 GiB
  numba_seq_1thread            median 6.4791 s/epoch over 3 epochs (min 6.4786, max 6.4931)
  numba_parallel_allthreads    median 0.7043 s/epoch over 3 epochs (min 0.7032, max 0.7052)

== N=262144 M=1000 K=3: simulated in 0s (0 = cached), T=23439.8
  lib_manual_gpu_blelloch      median 0.1582 s/epoch over 20 epochs (min 0.1543, max 0.1612), peak GPU 14.00 GiB
  lib_manual_gpu_cub           median 0.0854 s/epoch over 20 epochs (min 0.0850, max 0.0861), peak GPU 12.54 GiB
  lib_autograd_gpu             median 0.8896 s/epoch over 20 epochs (min 0.8868, max 0.8910), peak GPU 29.38 GiB
  numba_seq_1thread            median 12.9337 s/epoch over 3 epochs (min 12.9330, max 12.9374)
  numba_parallel_allthreads    median 1.3837 s/epoch over 3 epochs (min 1.3831, max 1.3844)

== N=524288 M=1000 K=3: simulated in 0s (0 = cached), T=46805.3
  lib_manual_gpu_blelloch      median 0.3576 s/epoch over 20 epochs (min 0.3533, max 0.3614), peak GPU 27.93 GiB
  lib_manual_gpu_cub           median 0.1714 s/epoch over 20 epochs (min 0.1704, max 0.1723), peak GPU 25.02 GiB
  lib_autograd_gpu             median 2.2834 s/epoch over 20 epochs (min 2.2818, max 2.2848), peak GPU 58.70 GiB
  numba_seq_1thread            median 26.1713 s/epoch over 3 epochs (min 26.0373, max 26.1973)
  numba_parallel_allthreads    median 3.0772 s/epoch over 3 epochs (min 3.0747, max 3.1120)
DONE timing 52b7bbf
=== [memory_7ec4349] 2026-12-13T17:06:26Z: /opt/venv_7ec4349/bin/python falsify/hawkes_lib_bench.py --mode memory --tag 7ec4349 --out results/7ec4349 --cache sim_cache --ns 16777216,33554432
=== [memory_7ec4349] exit 0 2026-12-13T17:17:17Z
  File "/root/hawkes/falsify/hawkes_lib_bench.py", line 299, in time_library
    nll = nll_fn()
          ^^^^^^^^
  File "/root/hawkes/falsify/hawkes_lib_bench.py", line 290, in nll_fn
    return model.nll(seq, batch_size=batch)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/hawkes/hawkes_base.py", line 361, in nll
    mu_at_events = self.mu_at_events(seq.ti, seq.mi)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/hawkes/hawkes_base.py", line 115, in mu_at_events
    mu = self.base_process.mu(t)  # Shape [N, M]
         ^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/poisson/poisson.py", line 106, in mu
    return base_intensity * active_mask.float()
           ~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~~~~~
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 62.50 GiB. GPU 0 has a total capacity of 139.81 GiB of which 60.87 GiB is free. Process 1 has 78.93 GiB memory in use. Of the allocated memory 78.32 GiB is allocated by PyTorch, and 6.54 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)

== N=33554432: simulated in 427s (0 = cached)
  FAILED OutOfMemoryError('CUDA out of memory. Tried to allocate 125.00 GiB. GPU 0 has a total capacity of 139.81 GiB of which 107.55 GiB is free. Process 1 has 32.26 GiB memory in use. Of the allocated memory 31.64 GiB is allocated by PyTorch, and 22.54 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)')
Traceback (most recent call last):
  File "/root/hawkes/falsify/hawkes_lib_bench.py", line 428, in memory
    ts, peak, loss = time_library(seq, M, K, np.full(M, 0.05), to_lib(alpha0), np.array([0.5, 1.5, 4.0]),
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/root/hawkes/falsify/hawkes_lib_bench.py", line 299, in time_library
    nll = nll_fn()
          ^^^^^^^^
  File "/root/hawkes/falsify/hawkes_lib_bench.py", line 290, in nll_fn
    return model.nll(seq, batch_size=batch)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/hawkes/hawkes_base.py", line 361, in nll
    mu_at_events = self.mu_at_events(seq.ti, seq.mi)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/hawkes/hawkes_base.py", line 115, in mu_at_events
    mu = self.base_process.mu(t)  # Shape [N, M]
         ^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/src_7ec4349/src/hawkes/models/poisson/poisson.py", line 106, in mu
    return base_intensity * active_mask.float()
                            ^^^^^^^^^^^^^^^^^^^
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 125.00 GiB. GPU 0 has a total capacity of 139.81 GiB of which 107.55 GiB is free. Process 1 has 32.26 GiB memory in use. Of the allocated memory 31.64 GiB is allocated by PyTorch, and 22.54 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)
DONE memory 7ec4349
=== [memory_52b7bbf_cub] 2026-12-13T17:17:17Z: /opt/venv_52b7bbf/bin/python falsify/hawkes_lib_bench.py --mode memory --tag 52b7bbf_cub --out results/52b7bbf_cub --cache sim_cache --ns 16777216,33554432 --scan cub
=== [memory_52b7bbf_cub] exit 0 2026-12-13T17:18:11Z
 ],
 "_hawkes_nll_functions": [
  "Any",
  "Callable",
  "HawkesIntegratedExcitation",
  "HawkesLogSumIntensity",
  "_compute_alpha_grad",
  "_compute_elapsed_time_states",
  "_torch_scan",
  "torch",
  "utils"
 ],
 "_hawkes_reference_importable": "ModuleNotFoundError(\"No module named 'hawkes.models.hawkes.hawkes_nll_function'\")",
 "convention_check": {
  "L_lib": -648.4253883361816,
  "L_ref_same_index": -637.5685722189485,
  "L_ref_transposed": -648.4254894085211
 },
 "alpha_convention": "transposed",
 "param_names": {
  "_gamma": [
   3
  ],
  "_alpha": [
   3,
   6,
   6
  ],
  "base_process._mu": [
   6
  ]
 }
}

== N=16777216: simulated in 0s (0 = cached)
  lib_manual_gpu batch 524288: epochs ['5.45', '5.38', '5.38'] s, peak 25.53 GiB, nll 139.1526

== N=33554432: simulated in 0s (0 = cached)
  lib_manual_gpu batch 524288: epochs ['10.77', '10.76', '10.75'] s, peak 26.05 GiB, nll 139.1483
DONE memory 52b7bbf_cub
Sun Dec 13 17:18:11 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.10              KMD Version: 620.70.10     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   00000000:73:00.0 Off |                    0 |
| N/A   44C    P0            241W /  700W |       4MiB / 143771MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
=== end 2026-12-13T17:18:11Z

````

## results/52b7bbf/accuracy_summary.json

````
{
 "N=100 shift=0": {
  "intensity": 2.1132981959957897e-07,
  "loglik": 1.6326862014193925e-07,
  "mu": 0.0003070693848738232,
  "alpha": 0.005756315975406536,
  "gamma": 2.80510990638747e-06,
  "intensity_e2e": 8.370143044358483e-06,
  "loglik_e2e": 1.8530068697188227e-07,
  "mu_e2e": 0.0005608437652931514,
  "alpha_e2e": 0.10965141914425858,
  "gamma_e2e": 0.00011087107370094475
 },
 "N=100 shift=100000": {
  "intensity": 2.3644590398237377e-07,
  "loglik": 1.299297092846526e-07,
  "mu": 2.607314750134036e-07,
  "alpha": 0.0008097522562474828,
  "gamma": 3.3033641175208835e-06,
  "intensity_e2e": 0.012656814629001195,
  "loglik_e2e": 1.1835373939396835e-06,
  "mu_e2e": 1.8782640116353754e-06,
  "alpha_e2e": 26.606662495947752,
  "gamma_e2e": 0.09125299251593869
 },
 "N=1000 shift=0": {
  "intensity": 2.33412045070207e-07,
  "loglik": 1.708615394473145e-07,
  "mu": 0.0026598568031276906,
  "alpha": 0.027232054084816593,
  "gamma": 4.490925523433342e-07,
  "intensity_e2e": 0.0001258356806226244,
  "loglik_e2e": 2.0149156658485936e-07,
  "mu_e2e": 0.003441493244104693,
  "alpha_e2e": 0.19619000500806696,
  "gamma_e2e": 2.027282896929893e-05
 },
 "N=1000 shift=100000": {
  "intensity": 2.434362540306037e-07,
  "loglik": 1.6537202538441573e-07,
  "mu": 2.7891379573077503e-07,
  "alpha": 0.007255278537858555,
  "gamma": 3.866799578535018e-07,
  "intensity_e2e": 0.016288219484921963,
  "loglik_e2e": 3.728626896854825e-06,
  "mu_e2e": 5.293570951427434e-06,
  "alpha_e2e": 9.84059767759868,
  "gamma_e2e": 0.0027802386158268526
 },
 "N=10000 shift=0": {
  "intensity": 2.7049452861563424e-07,
  "loglik": 1.452404280957004e-07,
  "mu": 0.0017545393682699667,
  "alpha": 0.009799717786837674,
  "gamma": 3.888760967654379e-07,
  "intensity_e2e": 0.001010841578674892,
  "loglik_e2e": 7.317998779102016e-07,
  "mu_e2e": 0.016240678528618734,
  "alpha_e2e": 1.0984709159660373,
  "gamma_e2e": 5.713303803301265e-05
 },
 "N=10000 shift=100000": {
  "intensity": 2.7067755624763613e-07,
  "loglik": 1.2224019594895786e-07,
  "mu": 2.58861971015991e-07,
  "alpha": 0.0185447301559603,
  "gamma": 5.217120960179638e-07,
  "intensity_e2e": 0.016288219484921963,
  "loglik_e2e": 5.4531004886728605e-06,
  "mu_e2e": 1.8191307575877117e-05,
  "alpha_e2e": 2.7232452223883157,
  "gamma_e2e": 0.0012161859913662216
 },
 "N=100000 shift=0": {
  "intensity": 2.9682731291704687e-07,
  "loglik": 1.3646795474236084e-07,
  "mu": 0.0011603864996329245,
  "alpha": 5.60795896361938,
  "gamma": 2.8671671070433483e-07,
  "intensity_e2e": 0.016123722447145005,
  "loglik_e2e": 1.746887398187579e-06,
  "mu_e2e": 0.009164335145335068,
  "alpha_e2e": 3.2823778965661394,
  "gamma_e2e": 0.0002494214546323157
 },
 "N=100000 shift=100000": {
  "intensity": 3.0859948795672757e-07,
  "loglik": 1.5868970202554014e-07,
  "mu": 6.335614336977439e-06,
  "alpha": 0.36561272898589553,
  "gamma": 2.5734978566219413e-07,
  "intensity_e2e": 0.03336985095757123,
  "loglik_e2e": 1.4693925749864147e-05,
  "mu_e2e": 0.00011504134294794322,
  "alpha_e2e": 2.046517397714465,
  "gamma_e2e": 0.00152355124510688
 },
 "N=1000000 shift=0": {
  "intensity": 3.4250195356480474e-07,
  "loglik": 7.975734933946653e-08,
  "mu": 0.11950792061871152,
  "alpha": 3.3945044663911235,
  "gamma": 4.638441288521663e-07,
  "intensity_e2e": 0.15164464507739464,
  "loglik_e2e": 5.761475477842717e-05,
  "mu_e2e": 0.21992316158379382,
  "alpha_e2e": 1.4900261743936154,
  "gamma_e2e": 0.011408574960417172
 },
 "N=1000000 shift=100000": {
  "intensity": 3.4938825967387206e-07,
  "loglik": 1.0292201316552734e-07,
  "mu": 0.0028122730508037394,
  "alpha": 0.41119698233248364,
  "gamma": 4.627830511062494e-07,
  "intensity_e2e": 0.15164464507739464,
  "loglik_e2e": 7.389812889678192e-05,
  "mu_e2e": 0.07335632387297457,
  "alpha_e2e": 1.9778465072615314,
  "gamma_e2e": 0.011980662538823064
 }
}
````

## results/52b7bbf_1e7/accuracy_summary.json

````
{
 "N=10000000 shift=0": {
  "intensity": 3.661769439596223e-07,
  "loglik": 1.5104528154770688e-07,
  "mu": 0.009468260852309814,
  "alpha": 1.183530095429424,
  "gamma": 5.363350278683724e-07,
  "intensity_e2e": 1.7676744228492627,
  "loglik_e2e": 0.0042387540975173405,
  "mu_e2e": 0.763779843902285,
  "alpha_e2e": 176.37312911752701,
  "gamma_e2e": 0.5660039380208062
 },
 "N=10000000 shift=100000": {
  "intensity": 3.904657484555706e-07,
  "loglik": 1.0172438988833376e-07,
  "mu": 0.006865297820360933,
  "alpha": 0.04368905403071974,
  "gamma": 4.20712667075218e-07,
  "intensity_e2e": 1.7676744228492627,
  "loglik_e2e": 0.004357139215124258,
  "mu_e2e": 1.6596102059379962,
  "alpha_e2e": 15.057239071321634,
  "gamma_e2e": 0.5708123713032147
 }
}
````

## results/52b7bbf_cub/accuracy_summary.json

````
{
 "N=100 shift=0": {
  "intensity": 1.8924798752911928e-07,
  "loglik": 1.4480798080495252e-07,
  "mu": 0.0002911477406169302,
  "alpha": 0.002567854199341737,
  "gamma": 2.741017814022077e-06,
  "intensity_e2e": 8.370143044358483e-06,
  "loglik_e2e": 1.8719321479563487e-07,
  "mu_e2e": 0.0005608437652931514,
  "alpha_e2e": 0.10817449049820368,
  "gamma_e2e": 0.00011387316365860267
 },
 "N=100 shift=100000": {
  "intensity": 2.0147998952610753e-07,
  "loglik": 1.299273532256532e-07,
  "mu": 2.607314750134036e-07,
  "alpha": 0.0015240141073171564,
  "gamma": 3.6326876200711435e-06,
  "intensity_e2e": 0.012656717911380455,
  "loglik_e2e": 1.1835562136930884e-06,
  "mu_e2e": 1.8782932087871844e-06,
  "alpha_e2e": 26.60298545297679,
  "gamma_e2e": 0.0912576822075577
 },
 "N=1000 shift=0": {
  "intensity": 2.5531696987926467e-07,
  "loglik": 1.7019305315130457e-07,
  "mu": 0.0026598568031276906,
  "alpha": 0.006447944556232127,
  "gamma": 4.4052931954212963e-07,
  "intensity_e2e": 0.0001258356806226244,
  "loglik_e2e": 1.8500839798017863e-07,
  "mu_e2e": 0.0029045543934854887,
  "alpha_e2e": 0.18097899157890113,
  "gamma_e2e": 2.0163890938248636e-05
 },
 "N=1000 shift=100000": {
  "intensity": 2.462614182213645e-07,
  "loglik": 1.6532107976268008e-07,
  "mu": 2.7891923101845333e-07,
  "alpha": 0.0018730045274446712,
  "gamma": 3.2305994969504623e-07,
  "intensity_e2e": 0.016288219484921963,
  "loglik_e2e": 3.7286379074747558e-06,
  "mu_e2e": 5.2936142314304665e-06,
  "alpha_e2e": 9.847411070150786,
  "gamma_e2e": 0.002780255836551727
 },
 "N=10000 shift=0": {
  "intensity": 2.4812753558106766e-07,
  "loglik": 1.1981168036227588e-07,
  "mu": 0.001314366734915688,
  "alpha": 0.00836256686178143,
  "gamma": 3.314051204193386e-07,
  "intensity_e2e": 0.001010841578674892,
  "loglik_e2e": 7.324209996406659e-07,
  "mu_e2e": 0.015807136657779434,
  "alpha_e2e": 1.0935034731612263,
  "gamma_e2e": 5.7160317888208034e-05
 },
 "N=10000 shift=100000": {
  "intensity": 2.791284309908972e-07,
  "loglik": 1.224648091265935e-07,
  "mu": 3.0562204200773167e-07,
  "alpha": 0.031475223602339494,
  "gamma": 3.414567400786789e-07,
  "intensity_e2e": 0.016288219484921963,
  "loglik_e2e": 5.452836073026189e-06,
  "mu_e2e": 1.8186202080581894e-05,
  "alpha_e2e": 2.723221419010151,
  "gamma_e2e": 0.0012159716856112734
 },
 "N=100000 shift=0": {
  "intensity": 3.096956387454365e-07,
  "loglik": 1.3646795474236084e-07,
  "mu": 0.0011711317382007455,
  "alpha": 3.159349404774557,
  "gamma": 2.817666477420856e-07,
  "intensity_e2e": 0.016123722447145005,
  "loglik_e2e": 1.746887398187579e-06,
  "mu_e2e": 0.010560616918895382,
  "alpha_e2e": 2.0274878077588,
  "gamma_e2e": 0.0002494428109741779
 },
 "N=100000 shift=100000": {
  "intensity": 3.1018154379327746e-07,
  "loglik": 1.5461193621699916e-07,
  "mu": 4.385053653787575e-06,
  "alpha": 0.40219162065269626,
  "gamma": 3.308495533795357e-07,
  "intensity_e2e": 0.03336985095757123,
  "loglik_e2e": 1.4693925749864147e-05,
  "mu_e2e": 0.00011562320884128087,
  "alpha_e2e": 2.037560303540573,
  "gamma_e2e": 0.0015235579667468562
 },
 "N=1000000 shift=0": {
  "intensity": 3.520750745946665e-07,
  "loglik": 1.0341896928042021e-07,
  "mu": 0.1255605941293049,
  "alpha": 6.062820587928487,
  "gamma": 4.749307756522555e-07,
  "intensity_e2e": 0.15164472600833742,
  "loglik_e2e": 5.761475477842717e-05,
  "mu_e2e": 0.224677674335588,
  "alpha_e2e": 1.386698214420469,
  "gamma_e2e": 0.01140838918888248
 },
 "N=1000000 shift=100000": {
  "intensity": 3.5199827098363517e-07,
  "loglik": 1.0008429929385198e-07,
  "mu": 0.012415570176458692,
  "alpha": 0.3887239603564056,
  "gamma": 4.847239997657171e-07,
  "intensity_e2e": 0.15164472600833742,
  "loglik_e2e": 7.389812889678192e-05,
  "mu_e2e": 0.06413742382746733,
  "alpha_e2e": 1.9579552465321448,
  "gamma_e2e": 0.011980599713405532
 }
}
````

## results/858dc43/accuracy_summary.json

````
{
 "N=100 shift=0": {
  "intensity": 1.9411263935477157e-07,
  "loglik": 1.2478900745490912e-07,
  "mu": 0.00019470624932081324,
  "alpha": 0.0031048358137557167,
  "gamma": 3.61834427257372e-06,
  "intensity_e2e": 8.370143044358483e-06,
  "loglik_e2e": 1.704351669204604e-07,
  "mu_e2e": 0.0005608437652931514,
  "alpha_e2e": 0.10965141914425858,
  "gamma_e2e": 0.00011492952940972873
 },
 "N=100 shift=100000": {
  "intensity": 2.0914851782101425e-07,
  "loglik": 1.2992905593447694e-07,
  "mu": 2.6072816726821134e-07,
  "alpha": 0.0014695358816728188,
  "gamma": 2.011128065694329e-06,
  "intensity_e2e": 0.012656814629001195,
  "loglik_e2e": 1.1835312956532196e-06,
  "mu_e2e": 1.8782537956887734e-06,
  "alpha_e2e": 26.600256366167073,
  "gamma_e2e": 0.0912560771581816
 },
 "N=1000 shift=0": {
  "intensity": 2.509255910195015e-07,
  "loglik": 1.6945676805101847e-07,
  "mu": 0.0028706800351806145,
  "alpha": 0.021091183317963242,
  "gamma": 5.985232625467593e-07,
  "intensity_e2e": 0.0001258356806226244,
  "loglik_e2e": 2.4327659780670315e-07,
  "mu_e2e": 0.007425879141305453,
  "alpha_e2e": 0.19306096505774253,
  "gamma_e2e": 2.0254268197831073e-05
 },
 "N=1000 shift=100000": {
  "intensity": 2.2907454255793614e-07,
  "loglik": 1.653600606649328e-07,
  "mu": 2.789097610581484e-07,
  "alpha": 0.005623830189099204,
  "gamma": 4.08965664788928e-07,
  "intensity_e2e": 0.016288219484921963,
  "loglik_e2e": 3.728707116690355e-06,
  "mu_e2e": 5.293624414067825e-06,
  "alpha_e2e": 9.831805667204822,
  "gamma_e2e": 0.0027802479872328437
 },
 "N=10000 shift=0": {
  "intensity": 3.016737270741748e-07,
  "loglik": 1.436222080994517e-07,
  "mu": 0.0022173855713119948,
  "alpha": 0.012922648717933766,
  "gamma": 3.174825562690222e-07,
  "intensity_e2e": 0.001010841578674892,
  "loglik_e2e": 7.332301015947446e-07,
  "mu_e2e": 0.01669624188606484,
  "alpha_e2e": 1.1004379213261661,
  "gamma_e2e": 5.721483833609575e-05
 },
 "N=10000 shift=100000": {
  "intensity": 2.681327537096702e-07,
  "loglik": 1.1191507328486304e-07,
  "mu": 2.5785361489468806e-07,
  "alpha": 0.028908803203363018,
  "gamma": 2.986008538247467e-07,
  "intensity_e2e": 0.016288219484921963,
  "loglik_e2e": 5.453635472041442e-06,
  "mu_e2e": 1.811996417157816e-05,
  "alpha_e2e": 2.721442666422091,
  "gamma_e2e": 0.0012162273360425701
 },
 "N=100000 shift=0": {
  "intensity": 2.9682731291704687e-07,
  "loglik": 1.3687760155001875e-07,
  "mu": 0.0030388530882389,
  "alpha": 0.8075582621169838,
  "gamma": 3.317524532941949e-07,
  "intensity_e2e": 0.016123722447145005,
  "loglik_e2e": 1.746887398187579e-06,
  "mu_e2e": 0.012446916577698251,
  "alpha_e2e": 1.3946912767030373,
  "gamma_e2e": 0.00024937031066785863
 },
 "N=100000 shift=100000": {
  "intensity": 3.182242848446712e-07,
  "loglik": 1.562169174967788e-07,
  "mu": 5.5536939023778e-06,
  "alpha": 0.3580468044427968,
  "gamma": 2.3268098738183483e-07,
  "intensity_e2e": 0.03336985095757123,
  "loglik_e2e": 1.4693925749864147e-05,
  "mu_e2e": 0.00011452176433223705,
  "alpha_e2e": 2.0571676676902912,
  "gamma_e2e": 0.0015235391881384674
 },
 "N=1000000 shift=0": {
  "intensity": 3.5791334676381373e-07,
  "loglik": 8.675121863171904e-08,
  "mu": 0.16528359411986474,
  "alpha": 3.5551630804054435,
  "gamma": 3.732564266610961e-07,
  "intensity_e2e": 0.15164464507739464,
  "loglik_e2e": 5.761475477842717e-05,
  "mu_e2e": 0.26081592810236276,
  "alpha_e2e": 1.4436996638987052,
  "gamma_e2e": 0.011408495711634195
 },
 "N=1000000 shift=100000": {
  "intensity": 3.335749826651395e-07,
  "loglik": 1.033000316189045e-07,
  "mu": 0.012153201717925041,
  "alpha": 0.42064697971639425,
  "gamma": 4.069759441070074e-07,
  "intensity_e2e": 0.15164464507739464,
  "loglik_e2e": 7.389812889678192e-05,
  "mu_e2e": 0.06435058204123582,
  "alpha_e2e": 1.9931986659631165,
  "gamma_e2e": 0.011980544167457802
 }
}
````

## results/858dc43_1e7/accuracy_summary.json

````
{
 "N=10000000 shift=0": {
  "intensity": 3.5255002380051013e-07,
  "loglik": 1.4064778384942228e-07,
  "mu": 0.009368860618893434,
  "alpha": 1.0806056594154199,
  "gamma": 4.393215485504642e-07,
  "intensity_e2e": 1.7676744228492627,
  "loglik_e2e": 0.0042387540975173405,
  "mu_e2e": 0.7637831768082671,
  "alpha_e2e": 169.52003163608933,
  "gamma_e2e": 0.5660064596026524
 },
 "N=10000000 shift=100000": {
  "intensity": 3.806513105612842e-07,
  "loglik": 1.462364177866146e-07,
  "mu": 0.008694932214495561,
  "alpha": 0.04340838873932155,
  "gamma": 6.386682473150473e-07,
  "intensity_e2e": 1.7676744228492627,
  "loglik_e2e": 0.004357139215124258,
  "mu_e2e": 1.6679053520780733,
  "alpha_e2e": 15.018202636876246,
  "gamma_e2e": 0.5708133076837418
 }
}
````

## results/52b7bbf/timing_rows.json

````
[
 {
  "tag": "52b7bbf",
  "N": 32768,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_blelloch",
  "median_s": 0.018438536999951793,
  "min_s": 0.018373730000121213,
  "max_s": 0.018623535999950036,
  "n_epochs": 20,
  "all_s": [
   0.055981512000016664,
   0.018565448000117613,
   0.018915931000037745,
   0.018519144000038068,
   0.018407408000030046,
   0.018394123999996737,
   0.01842948999978944,
   0.018480349000128626,
   0.01843831299993326,
   0.018495446999850174,
   0.018623535999950036,
   0.01843666300010227,
   0.018422677999978987,
   0.01848211500009711,
   0.018434736000017438,
   0.018547441999999137,
   0.01838482399989516,
   0.018438760999970327,
   0.018441403999986505,
   0.018409889000167823,
   0.018436079999901267,
   0.018508693000057974,
   0.01846520899994175,
   0.018522800000027928,
   0.018373730000121213
  ],
  "peak_gib": 1.8025593757629395,
  "final_nll": 25.431163787841797
 },
 {
  "tag": "52b7bbf",
  "N": 32768,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_cub",
  "median_s": 0.009587208499965527,
  "min_s": 0.009525811999992584,
  "max_s": 0.00991100200008077,
  "n_epochs": 20,
  "all_s": [
   0.012322976999939783,
   0.009673110999983692,
   0.009668944999930318,
   0.009630775000005087,
   0.009657792000098198,
   0.009654064999949696,
   0.009624239999993733,
   0.00961404899999252,
   0.009634491000042544,
   0.009603415999890785,
   0.009585239999978512,
   0.009589176999952542,
   0.009573622000061732,
   0.009584896999967896,
   0.009548832000064067,
   0.009664962000215382,
   0.009580045999882714,
   0.009569778000013685,
   0.00957456700007242,
   0.009554944000001342,
   0.009626355000136755,
   0.00991100200008077,
   0.009597263999921779,
   0.009529509999993024,
   0.009525811999992584
  ],
  "peak_gib": 1.6200227737426758,
  "final_nll": 25.431163787841797
 },
 {
  "tag": "52b7bbf",
  "N": 32768,
  "M": 1000,
  "K": 3,
  "arm": "lib_autograd_gpu",
  "median_s": 0.09392126499994902,
  "min_s": 0.09387625699991986,
  "max_s": 0.09402975200009678,
  "n_epochs": 20,
  "all_s": [
   0.15364442700001746,
   0.09398672099996475,
   0.0939410080000016,
   0.09390061899989632,
   0.09390542599999208,
   0.0939193819999673,
   0.09395382200000313,
   0.09397806499987382,
   0.09390421100010826,
   0.09390734099997644,
   0.09394858699988617,
   0.09397706099980496,
   0.09389991000011833,
   0.09393119300011676,
   0.09387625699991986,
   0.09392314799993073,
   0.09391094900001917,
   0.09397771099997954,
   0.09394851199999721,
   0.09401199400008409,
   0.09402975200009678,
   0.09391659600009916,
   0.09387841200009461,
   0.09391849099984029,
   0.09388203399998929
  ],
  "peak_gib": 3.717923164367676,
  "final_nll": 25.431163787841797
 },
 {
  "tag": "52b7bbf",
  "N": 32768,
  "M": 1000,
  "K": 3,
  "arm": "numba_seq_1thread",
  "median_s": 1.572263798999984,
  "min_s": 1.5701053329999013,
  "max_s": 1.5734071279998716,
  "n_epochs": 3,
  "all_s": [
   1.5748990219999541,
   1.5756972799999858,
   1.5726228309999897,
   1.5770447760000934,
   1.574054477000118,
   1.572263798999984,
   1.5734071279998716,
   1.5701053329999013
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "52b7bbf",
  "N": 32768,
  "M": 1000,
  "K": 3,
  "arm": "numba_parallel_allthreads",
  "median_s": 0.19566364199999953,
  "min_s": 0.1896490819999599,
  "max_s": 0.19799089599996478,
  "n_epochs": 3,
  "all_s": [
   0.2002501829999801,
   0.19124451899983796,
   0.19645538700001453,
   0.19420022300005257,
   0.19394751899994844,
   0.1896490819999599,
   0.19566364199999953,
   0.19799089599996478
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "52b7bbf",
  "N": 32768,
  "M": 1000,
  "K": 3,
  "arm": "authors_python_loop_cpu_1thread",
  "median_s": 9.533119672999874,
  "min_s": 9.533119672999874,
  "max_s": 9.533119672999874,
  "n_epochs": 1,
  "all_s": [
   9.499464578000016,
   9.533119672999874
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "52b7bbf",
  "N": 65536,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_blelloch",
  "median_s": 0.034208713499879195,
  "min_s": 0.03396269299992127,
  "max_s": 0.03453249600011077,
  "n_epochs": 20,
  "all_s": [
   0.045808798999814826,
   0.03428796699995473,
   0.03442770200013001,
   0.03429876699988199,
   0.03440780100004304,
   0.03401970999993864,
   0.03416203000006135,
   0.0342002049999337,
   0.03430361799996717,
   0.034527397000147175,
   0.03421722199982469,
   0.03453249600011077,
   0.03426472599994668,
   0.034047172000100545,
   0.03396269299992127,
   0.03407224100010353,
   0.0344901309999841,
   0.03431874400007473,
   0.03414439100015443,
   0.03435936099981518,
   0.03412754399982987,
   0.03441169699999591,
   0.03442590100007692,
   0.034138430999973934,
   0.03409198600002128
  ],
  "peak_gib": 3.5415730476379395,
  "final_nll": 25.446243286132812
 },
 {
  "tag": "52b7bbf",
  "N": 65536,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_cub",
  "median_s": 0.018152111999938825,
  "min_s": 0.018034166000006735,
  "max_s": 0.01837397899998905,
  "n_epochs": 20,
  "all_s": [
   0.018469737999794233,
   0.018328110999846103,
   0.01831285100001878,
   0.01833409500000016,
   0.01830270699997527,
   0.01837397899998905,
   0.018321446999834734,
   0.018261491999965074,
   0.018262431000039214,
   0.01825330299993766,
   0.018235535000030723,
   0.018222846000071513,
   0.018153864999931102,
   0.018148183999983303,
   0.018175633000055313,
   0.01818671399996674,
   0.01812175500003832,
   0.018150358999946548,
   0.018121306000011828,
   0.018112331999873277,
   0.01810374700016837,
   0.018110048999915307,
   0.018113991000063834,
   0.01805748800006768,
   0.018034166000006735
  ],
  "peak_gib": 3.1786069869995117,
  "final_nll": 25.446243286132812
 },
 {
  "tag": "52b7bbf",
  "N": 65536,
  "M": 1000,
  "K": 3,
  "arm": "lib_autograd_gpu",
  "median_s": 0.18917432499995357,
  "min_s": 0.18902118200003315,
  "max_s": 0.18930503299998236,
  "n_epochs": 20,
  "all_s": [
   0.1891602690000127,
   0.18909273099984603,
   0.18904071500014652,
   0.1891606189999493,
   0.18917194699997708,
   0.18909793500006344,
   0.18915641899980074,
   0.1891607049999493,
   0.18919244199992136,
   0.18921031700006097,
   0.18921680599987667,
   0.1892452439999488,
   0.1892863779999061,
   0.18906851299993832,
   0.1890576250000322,
   0.18902118200003315,
   0.1890463520001049,
   0.18902621200004432,
   0.18918794499995784,
   0.18922602700013158,
   0.18924700399998073,
   0.18906766300005984,
   0.18930503299998236,
   0.1890507969999362,
   0.18924838599991745
  ],
  "peak_gib": 7.381192207336426,
  "final_nll": 25.446243286132812
 },
 {
  "tag": "52b7bbf",
  "N": 65536,
  "M": 1000,
  "K": 3,
  "arm": "numba_seq_1thread",
  "median_s": 3.198044557000003,
  "min_s": 3.1969341469998653,
  "max_s": 3.19883036300007,
  "n_epochs": 3,
  "all_s": [
   3.1914157080000223,
   3.197139679999964,
   3.190587544999971,
   3.1912625269999353,
   3.1911979269998483,
   3.19883036300007,
   3.1969341469998653,
   3.198044557000003
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "52b7bbf",
  "N": 65536,
  "M": 1000,
  "K": 3,
  "arm": "numba_parallel_allthreads",
  "median_s": 0.3483825280000019,
  "min_s": 0.34791045199995096,
  "max_s": 0.34975203099998,
  "n_epochs": 3,
  "all_s": [
   0.3541979449998962,
   0.35013922699999966,
   0.35043477299996084,
   0.34999835700000403,
   0.3496760240000185,
   0.34975203099998,
   0.3483825280000019,
   0.34791045199995096
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "52b7bbf",
  "N": 65536,
  "M": 1000,
  "K": 3,
  "arm": "authors_python_loop_cpu_1thread",
  "median_s": 19.345421576000035,
  "min_s": 19.345421576000035,
  "max_s": 19.345421576000035,
  "n_epochs": 1,
  "all_s": [
   19.35440329500011,
   19.345421576000035
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "52b7bbf",
  "N": 131072,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_blelloch",
  "median_s": 0.0700143345000015,
  "min_s": 0.06942689299989979,
  "max_s": 0.07068012200011253,
  "n_epochs": 20,
  "all_s": [
   0.0716488919999847,
   0.07033570999988115,
   0.06959277900000416,
   0.0705415790000643,
   0.06992758699993828,
   0.07008548800013159,
   0.06971145700003945,
   0.06954982799993559,
   0.07032420600012301,
   0.07010061200003292,
   0.06961613100020259,
   0.07023017799997433,
   0.07051125400016645,
   0.0694813200000226,
   0.07037126499994883,
   0.07053192700004729,
   0.07009577899998476,
   0.06980236999993394,
   0.06985794199999873,
   0.0699576839999736,
   0.06942689299989979,
   0.0698529270000563,
   0.06976749899990864,
   0.0700709850000294,
   0.07068012200011253
  ],
  "peak_gib": 7.026015758514404,
  "final_nll": 25.4637393951416
 },
 {
  "tag": "52b7bbf",
  "N": 131072,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_cub",
  "median_s": 0.03726778949999243,
  "min_s": 0.03710103700018408,
  "max_s": 0.0376413600001797,
  "n_epochs": 20,
  "all_s": [
   0.037685323000005155,
   0.03764553700011675,
   0.03759447400011595,
   0.037615538000181914,
   0.03764551599988408,
   0.0376413600001797,
   0.03761158899988004,
   0.03757267400010278,
   0.03745351699990351,
   0.03747774799990111,
   0.03740261799998734,
   0.03745153299996673,
   0.03726708700014569,
   0.03730883499997617,
   0.03726849199983917,
   0.03730177400007051,
   0.03726133200007098,
   0.037231117000146696,
   0.03720134800005326,
   0.037187769999945886,
   0.03722605300004034,
   0.0371669710000333,
   0.03723690299989357,
   0.03710204999993039,
   0.03710103700018408
  ],
  "peak_gib": 6.300115585327148,
  "final_nll": 25.4637393951416
 },
 {
  "tag": "52b7bbf",
  "N": 131072,
  "M": 1000,
  "K": 3,
  "arm": "lib_autograd_gpu",
  "median_s": 0.38937456050007313,
  "min_s": 0.3888861980001366,
  "max_s": 0.38975869899991267,
  "n_epochs": 20,
  "all_s": [
   0.40763130100003764,
   0.38948877799998627,
   0.3891804790000606,
   0.38935489400000733,
   0.38921461600011753,
   0.38899418699998023,
   0.3894511259998126,
   0.3893982279998909,
   0.3891187900001114,
   0.38936266800010344,
   0.3892893949998779,
   0.38948621400004413,
   0.3891373190001559,
   0.3894927720000396,
   0.38916232899987335,
   0.3894491180001296,
   0.3888861980001366,
   0.3892958169999474,
   0.3893864530000428,
   0.38958835000016734,
   0.38923860299996704,
   0.389419640999904,
   0.38898601999994753,
   0.38975869899991267,
   0.3895912089999456
  ],
  "peak_gib": 14.712035179138184,
  "final_nll": 25.4637393951416
 },
 {
  "tag": "52b7bbf",
  "N": 131072,
  "M": 1000,
  "K": 3,
  "arm": "numba_seq_1thread",
  "median_s": 6.479099374000043,
  "min_s": 6.478562673999932,
  "max_s": 6.493093552999881,
  "n_epochs": 3,
  "all_s": [
   6.473499908999884,
   6.475520168000003,
   6.4889036649999525,
   6.477064463000033,
   6.489265687999932,
   6.479099374000043,
   6.493093552999881,
   6.478562673999932
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "52b7bbf",
  "N": 131072,
  "M": 1000,
  "K": 3,
  "arm": "numba_parallel_allthreads",
  "median_s": 0.704275546999952,
  "min_s": 0.7032320569999229,
  "max_s": 0.7052406039999823,
  "n_epochs": 3,
  "all_s": [
   0.6977571409997836,
   0.6996083209999142,
   0.7067016849998708,
   0.7068734209999548,
   0.7061568410001655,
   0.7052406039999823,
   0.7032320569999229,
   0.704275546999952
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "52b7bbf",
  "N": 262144,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_blelloch",
  "median_s": 0.1582353570000805,
  "min_s": 0.1543228549999185,
  "max_s": 0.16120743700003004,
  "n_epochs": 20,
  "all_s": [
   0.16520762999994076,
   0.15524718100004975,
   0.15936251399989487,
   0.15965117800010376,
   0.1613514870000472,
   0.1543228549999185,
   0.1573104560000047,
   0.15780683399998452,
   0.15961970400007885,
   0.1594152509999276,
   0.16021657300007064,
   0.16120743700003004,
   0.1599011910000172,
   0.16071912100005648,
   0.15662746599991806,
   0.1573354829999971,
   0.15812672900005964,
   0.16012297500014938,
   0.15697983699988072,
   0.1572011990001556,
   0.15834398500010138,
   0.15929922500004068,
   0.15900900199994794,
   0.15778800299995055,
   0.15499382100006187
  ],
  "peak_gib": 13.995009899139404,
  "final_nll": 25.47957992553711
 },
 {
  "tag": "52b7bbf",
  "N": 262144,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_cub",
  "median_s": 0.08537962200000493,
  "min_s": 0.08504383000013149,
  "max_s": 0.08605992100001458,
  "n_epochs": 20,
  "all_s": [
   0.08603442700018604,
   0.08596073800003978,
   0.08603501199991115,
   0.08601691199987727,
   0.08600913700001911,
   0.08583916399993541,
   0.08579726200014193,
   0.0857658459999584,
   0.0858980610000799,
   0.08605992100001458,
   0.08558937199995853,
   0.0856544359999134,
   0.08537892399999691,
   0.08539721700003611,
   0.08530950899989875,
   0.08530442200003563,
   0.08519546699994862,
   0.08519700499982719,
   0.08523048000006384,
   0.08510931700016044,
   0.0854359499999191,
   0.08538032000001294,
   0.08511759699990762,
   0.08512036600018291,
   0.08504383000013149
  ],
  "peak_gib": 12.541288375854492,
  "final_nll": 25.47957992553711
 },
 {
  "tag": "52b7bbf",
  "N": 262144,
  "M": 1000,
  "K": 3,
  "arm": "lib_autograd_gpu",
  "median_s": 0.8895942789999935,
  "min_s": 0.8867882589997862,
  "max_s": 0.8909884340000644,
  "n_epochs": 20,
  "all_s": [
   0.8906140779999987,
   0.890016586999991,
   0.8867005480001353,
   0.8892060480000055,
   0.8894773899999109,
   0.8890103549999822,
   0.88984107400006,
   0.8891769000001659,
   0.8908123070000329,
   0.8871220340001855,
   0.8904421770000681,
   0.8893474839999271,
   0.8904458120000527,
   0.8892808230000355,
   0.889152268000089,
   0.8876393749999352,
   0.8909884340000644,
   0.8902229410000473,
   0.8867882589997862,
   0.890370460999975,
   0.890464429000076,
   0.8886679600000207,
   0.8875633930001641,
   0.8904535570000007,
   0.890343170000051
  ],
  "peak_gib": 29.379149913787842,
  "final_nll": 25.47957992553711
 },
 {
  "tag": "52b7bbf",
  "N": 262144,
  "M": 1000,
  "K": 3,
  "arm": "numba_seq_1thread",
  "median_s": 12.933714934999898,
  "min_s": 12.933020170999953,
  "max_s": 12.937439349999977,
  "n_epochs": 3,
  "all_s": [
   12.931163446000028,
   12.940660369999932,
   12.938304600000038,
   12.930369321999933,
   12.932649471999866,
   12.933714934999898,
   12.937439349999977,
   12.933020170999953
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "52b7bbf",
  "N": 262144,
  "M": 1000,
  "K": 3,
  "arm": "numba_parallel_allthreads",
  "median_s": 1.3837165290001394,
  "min_s": 1.3830738520000523,
  "max_s": 1.3843764339999325,
  "n_epochs": 3,
  "all_s": [
   1.3879465859999982,
   1.3857438420000108,
   1.385258328999953,
   1.386366382999995,
   1.387335715000063,
   1.3830738520000523,
   1.3843764339999325,
   1.3837165290001394
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "52b7bbf",
  "N": 524288,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_blelloch",
  "median_s": 0.3575562935000107,
  "min_s": 0.3533332459999201,
  "max_s": 0.3613538179999978,
  "n_epochs": 20,
  "all_s": [
   0.36522409199983485,
   0.35779904499986515,
   0.35703525899998567,
   0.35544254499995986,
   0.35701295700005176,
   0.3573730579998937,
   0.356684322999854,
   0.35748971600014556,
   0.3600051319999693,
   0.3553270369998245,
   0.354359612999815,
   0.3585122389999924,
   0.3582335589999275,
   0.35745098500001404,
   0.35917153099990173,
   0.3613538179999978,
   0.3554204619999837,
   0.35551739900006396,
   0.3576228709998759,
   0.3610488980000355,
   0.3533332459999201,
   0.35946241700003156,
   0.35525478799991106,
   0.36096795200001,
   0.35910226100008913
  ],
  "peak_gib": 27.92963457107544,
  "final_nll": 25.479900360107422
 },
 {
  "tag": "52b7bbf",
  "N": 524288,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_cub",
  "median_s": 0.17138659149998148,
  "min_s": 0.17035894700006793,
  "max_s": 0.17227937899997414,
  "n_epochs": 20,
  "all_s": [
   0.17302935800012165,
   0.1730541209999501,
   0.17262241800017364,
   0.17278487399994447,
   0.17258071299988842,
   0.17213930200000505,
   0.17227937899997414,
   0.1721135149998645,
   0.17215842399991743,
   0.17204362600000422,
   0.17171243100005995,
   0.17173608300004162,
   0.17116099400004714,
   0.1715127349998511,
   0.17169682799999464,
   0.1713725079998767,
   0.17124130100000912,
   0.17140067500008627,
   0.17087334100006046,
   0.1712832680000247,
   0.17075605600007293,
   0.17085820800002693,
   0.17093924499999957,
   0.17105174600010287,
   0.17035894700006793
  ],
  "peak_gib": 25.022223472595215,
  "final_nll": 25.479900360107422
 },
 {
  "tag": "52b7bbf",
  "N": 524288,
  "M": 1000,
  "K": 3,
  "arm": "lib_autograd_gpu",
  "median_s": 2.283398817499915,
  "min_s": 2.2817915440000434,
  "max_s": 2.2848048700000163,
  "n_epochs": 20,
  "all_s": [
   2.2823434040001302,
   2.2820899660000578,
   2.284629854000059,
   2.2826501090000875,
   2.283500313000104,
   2.2830740770000375,
   2.2817915440000434,
   2.2822231239999837,
   2.284245847999955,
   2.2831510309999885,
   2.2846753989999797,
   2.2825169249999817,
   2.283533377999902,
   2.284629974000154,
   2.283264256999928,
   2.284359511000048,
   2.2829616100000294,
   2.2847289660001024,
   2.283674155999961,
   2.2839985390000948,
   2.2824693709999337,
   2.2822990859999663,
   2.282010592000006,
   2.2848048700000163,
   2.283747349000123
  ],
  "peak_gib": 58.70215702056885,
  "final_nll": 25.479904174804688
 },
 {
  "tag": "52b7bbf",
  "N": 524288,
  "M": 1000,
  "K": 3,
  "arm": "numba_seq_1thread",
  "median_s": 26.171253694999905,
  "min_s": 26.03729950800016,
  "max_s": 26.19727014399996,
  "n_epochs": 3,
  "all_s": [
   25.970157197999924,
   25.97539181900015,
   25.97515842000007,
   26.061234613000124,
   26.15270237499999,
   26.03729950800016,
   26.171253694999905,
   26.19727014399996
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "52b7bbf",
  "N": 524288,
  "M": 1000,
  "K": 3,
  "arm": "numba_parallel_allthreads",
  "median_s": 3.0771530359997996,
  "min_s": 3.0746991390001313,
  "max_s": 3.1119745040000453,
  "n_epochs": 3,
  "all_s": [
   3.085269434999873,
   2.836480663000202,
   2.9560235769999963,
   3.3368371340000067,
   3.2314439799999946,
   3.0771530359997996,
   3.0746991390001313,
   3.1119745040000453
  ],
  "peak_gib": null,
  "final_nll": null
 }
]
````

## results/7ec4349/timing_rows.json

````
[
 {
  "tag": "7ec4349",
  "N": 32768,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_default",
  "median_s": 0.02330844649992514,
  "min_s": 0.023199928999929398,
  "max_s": 0.023667795999926966,
  "n_epochs": 20,
  "all_s": [
   0.15637861499999417,
   0.023614136999981383,
   0.023148434999939127,
   0.023152419999973972,
   0.026344827000002624,
   0.023667795999926966,
   0.02329838099990411,
   0.02323330599995188,
   0.023262593000026754,
   0.02360103400008029,
   0.02339946699999018,
   0.02332790900004511,
   0.023339520000035918,
   0.023471496000070147,
   0.023363162999999076,
   0.023199928999929398,
   0.023459151999986716,
   0.023283428000013373,
   0.02333008600010089,
   0.023277296000060232,
   0.023318511999946168,
   0.023284412000066368,
   0.02323414900001808,
   0.02328034899994691,
   0.023281220000058056
  ],
  "peak_gib": 2.0690293312072754,
  "final_nll": 25.431161880493164
 },
 {
  "tag": "7ec4349",
  "N": 32768,
  "M": 1000,
  "K": 3,
  "arm": "lib_autograd_gpu",
  "median_s": 0.09482660600002646,
  "min_s": 0.09474633999991511,
  "max_s": 0.09498258299993267,
  "n_epochs": 20,
  "all_s": [
   0.13809944899992388,
   0.09486701399998765,
   0.09485065800004122,
   0.09482079500003238,
   0.09486760100003266,
   0.09488265600009527,
   0.09479731499993704,
   0.09480520499994327,
   0.09476458400001775,
   0.09484436799994,
   0.09498258299993267,
   0.09487796999997045,
   0.09484146700003748,
   0.09479925100004039,
   0.09487114799992469,
   0.09480727100003605,
   0.09483237699998881,
   0.09487715700004173,
   0.09482083500006411,
   0.0948121970000102,
   0.09476670200001536,
   0.09474633999991511,
   0.09488347100000283,
   0.09476787899995998,
   0.09484992399995917
  ],
  "peak_gib": 3.717562675476074,
  "final_nll": 25.431163787841797
 },
 {
  "tag": "7ec4349",
  "N": 32768,
  "M": 1000,
  "K": 3,
  "arm": "numba_seq_1thread",
  "median_s": 1.5863066989999197,
  "min_s": 1.585252166000032,
  "max_s": 1.5870168400000466,
  "n_epochs": 3,
  "all_s": [
   1.5956683649999377,
   1.5905449040000121,
   1.5929955279999604,
   1.5905031689999305,
   1.5879374590000452,
   1.585252166000032,
   1.5863066989999197,
   1.5870168400000466
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "7ec4349",
  "N": 32768,
  "M": 1000,
  "K": 3,
  "arm": "numba_parallel_allthreads",
  "median_s": 0.20588513600000624,
  "min_s": 0.18503742300003978,
  "max_s": 0.20671503699998084,
  "n_epochs": 3,
  "all_s": [
   0.19137299999999868,
   0.18512886500002423,
   0.18593659500004378,
   0.1849845080000705,
   0.2067148249999491,
   0.20588513600000624,
   0.20671503699998084,
   0.18503742300003978
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "7ec4349",
  "N": 32768,
  "M": 1000,
  "K": 3,
  "arm": "authors_python_loop_cpu_1thread",
  "median_s": 10.43922421000002,
  "min_s": 10.43922421000002,
  "max_s": 10.43922421000002,
  "n_epochs": 1,
  "all_s": [
   10.936823317999938,
   10.43922421000002
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "7ec4349",
  "N": 65536,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_default",
  "median_s": 0.04333646650002265,
  "min_s": 0.043098798999949395,
  "max_s": 0.04380750600000738,
  "n_epochs": 20,
  "all_s": [
   0.04894592999994529,
   0.04317887000001974,
   0.04333690199996454,
   0.04317077899997912,
   0.04330590899996878,
   0.043184337999946365,
   0.043373946000087926,
   0.04340587699994103,
   0.04321682800002691,
   0.043292423999901075,
   0.04366138300008515,
   0.043432338000002346,
   0.043333489000019654,
   0.04314885500002674,
   0.04335671800004093,
   0.04312218999996276,
   0.04333944400002565,
   0.04346918400005961,
   0.04380750600000738,
   0.043098798999949395,
   0.043428181999956905,
   0.04325874199992086,
   0.043290319999982785,
   0.04313787599994612,
   0.04342932899999141
  ],
  "peak_gib": 4.05190896987915,
  "final_nll": 25.446243286132812
 },
 {
  "tag": "7ec4349",
  "N": 65536,
  "M": 1000,
  "K": 3,
  "arm": "lib_autograd_gpu",
  "median_s": 0.18991303300003892,
  "min_s": 0.1897350759999199,
  "max_s": 0.1912218480000547,
  "n_epochs": 20,
  "all_s": [
   0.19096335799997632,
   0.1911626170000318,
   0.18977099999995062,
   0.18978222999999161,
   0.1898426230000041,
   0.18991253900003358,
   0.18991352700004427,
   0.18980719099999988,
   0.1900474579999809,
   0.18991219700001238,
   0.1897350759999199,
   0.18987488599998414,
   0.18983189599998695,
   0.18974307399992085,
   0.18979104400000324,
   0.18982004899999083,
   0.1912218480000547,
   0.19050524099998256,
   0.19045609400006924,
   0.1909757939999963,
   0.19049379400007638,
   0.18994387999998708,
   0.18975547700006246,
   0.1900708029999123,
   0.19005187200002638
  ],
  "peak_gib": 7.3828020095825195,
  "final_nll": 25.446243286132812
 },
 {
  "tag": "7ec4349",
  "N": 65536,
  "M": 1000,
  "K": 3,
  "arm": "numba_seq_1thread",
  "median_s": 3.208499981999921,
  "min_s": 3.204604140000015,
  "max_s": 3.209843309000007,
  "n_epochs": 3,
  "all_s": [
   3.2331497930000523,
   3.232174033999968,
   3.213765176000038,
   3.2077503609999667,
   3.2081465800000615,
   3.209843309000007,
   3.208499981999921,
   3.204604140000015
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "7ec4349",
  "N": 65536,
  "M": 1000,
  "K": 3,
  "arm": "numba_parallel_allthreads",
  "median_s": 0.3950799610000786,
  "min_s": 0.39089912399992954,
  "max_s": 0.39509339800008547,
  "n_epochs": 3,
  "all_s": [
   0.3916626870000073,
   0.3911674809999113,
   0.39109069199992064,
   0.3924677160000556,
   0.3960313469999619,
   0.3950799610000786,
   0.39089912399992954,
   0.39509339800008547
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "7ec4349",
  "N": 65536,
  "M": 1000,
  "K": 3,
  "arm": "authors_python_loop_cpu_1thread",
  "median_s": 20.016137889999982,
  "min_s": 20.016137889999982,
  "max_s": 20.016137889999982,
  "n_epochs": 1,
  "all_s": [
   20.250307316999965,
   20.016137889999982
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "7ec4349",
  "N": 131072,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_default",
  "median_s": 0.08673311649994275,
  "min_s": 0.08620725700006915,
  "max_s": 0.08756044500000826,
  "n_epochs": 20,
  "all_s": [
   0.08826855299992076,
   0.08535906800000248,
   0.08646210899996731,
   0.08636874000001171,
   0.08698854700003267,
   0.08728068000004896,
   0.08661471400000664,
   0.08706153200000699,
   0.08674093399997673,
   0.08676078200005577,
   0.08692868000002818,
   0.08651910300000054,
   0.08620725700006915,
   0.08670252400008849,
   0.08627912600002219,
   0.08724086400002307,
   0.08756044500000826,
   0.08639451700003065,
   0.08672529899990877,
   0.08662809199995536,
   0.08698315100002674,
   0.08702455100001316,
   0.08670850699991206,
   0.08646055300005173,
   0.08686112600003071
  ],
  "peak_gib": 8.0247483253479,
  "final_nll": 25.46373748779297
 },
 {
  "tag": "7ec4349",
  "N": 131072,
  "M": 1000,
  "K": 3,
  "arm": "lib_autograd_gpu",
  "median_s": 0.3915261140000439,
  "min_s": 0.3912808860000041,
  "max_s": 0.3919273929999463,
  "n_epochs": 20,
  "all_s": [
   0.3911177279999265,
   0.39158400799999526,
   0.391312886000037,
   0.3916878220001081,
   0.3916216389999363,
   0.3914547819999825,
   0.3912808860000041,
   0.39137445799997295,
   0.39142886700005874,
   0.3917549579999786,
   0.3916792489999352,
   0.3915541490000578,
   0.39183469800002513,
   0.39141727399999127,
   0.39165732600008596,
   0.3918313859999216,
   0.391465634000042,
   0.391634071999988,
   0.39149807900003,
   0.39186718300004486,
   0.39133726000000024,
   0.3913996659999839,
   0.3919273929999463,
   0.39189322300001095,
   0.39130044300009104
  ],
  "peak_gib": 14.71097707748413,
  "final_nll": 25.4637393951416
 },
 {
  "tag": "7ec4349",
  "N": 131072,
  "M": 1000,
  "K": 3,
  "arm": "numba_seq_1thread",
  "median_s": 6.5038034770000195,
  "min_s": 6.502770521999992,
  "max_s": 6.504370348000066,
  "n_epochs": 3,
  "all_s": [
   6.506770929000027,
   6.506416386000069,
   6.503984747000004,
   6.502811202999965,
   6.503145900999925,
   6.502770521999992,
   6.5038034770000195,
   6.504370348000066
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "7ec4349",
  "N": 131072,
  "M": 1000,
  "K": 3,
  "arm": "numba_parallel_allthreads",
  "median_s": 0.8026254400000425,
  "min_s": 0.8021406839999372,
  "max_s": 0.8043727189999572,
  "n_epochs": 3,
  "all_s": [
   0.7972985879999896,
   0.7931862379999757,
   0.8048986310000146,
   0.8028511260000641,
   0.8000826840000173,
   0.8043727189999572,
   0.8021406839999372,
   0.8026254400000425
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "7ec4349",
  "N": 262144,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_default",
  "median_s": 0.18774801900002558,
  "min_s": 0.184273515999962,
  "max_s": 0.19050304699999288,
  "n_epochs": 20,
  "all_s": [
   0.19145511600004284,
   0.1893926239999928,
   0.18838813700006085,
   0.18560872600005496,
   0.1904437499999858,
   0.18750521200001913,
   0.19040344400002596,
   0.18751405399996202,
   0.1876098870000078,
   0.184273515999962,
   0.1894082899999603,
   0.18799795000006725,
   0.18698337099999662,
   0.18669268600001487,
   0.1883135340000308,
   0.18788615100004336,
   0.18564682999999604,
   0.1892233449999594,
   0.1885762289999775,
   0.18510961799995584,
   0.18983869900000627,
   0.18841221399998176,
   0.19050304699999288,
   0.18522474100007003,
   0.1857831959999885
  ],
  "peak_gib": 15.9706711769104,
  "final_nll": 25.479578018188477
 },
 {
  "tag": "7ec4349",
  "N": 262144,
  "M": 1000,
  "K": 3,
  "arm": "lib_autograd_gpu",
  "median_s": 0.8922498549999887,
  "min_s": 0.8891997009999386,
  "max_s": 0.8936108079999485,
  "n_epochs": 20,
  "all_s": [
   0.8928463600000214,
   0.8932346950000465,
   0.8928928939999423,
   0.8922107570000435,
   0.8921693150000465,
   0.8897897040000089,
   0.8935900689999698,
   0.8922684430000345,
   0.8891997009999386,
   0.8922312669999428,
   0.8916633789999651,
   0.8931591159999925,
   0.8931593099999873,
   0.8920775620000541,
   0.8932102059999352,
   0.8922057669999504,
   0.8929687060000333,
   0.8936108079999485,
   0.8926993670000911,
   0.8899379399999816,
   0.8920742450000034,
   0.8931143060000295,
   0.8915430889999243,
   0.8921974069999123,
   0.8931841659999691
  ],
  "peak_gib": 29.378157138824463,
  "final_nll": 25.47957992553711
 },
 {
  "tag": "7ec4349",
  "N": 262144,
  "M": 1000,
  "K": 3,
  "arm": "numba_seq_1thread",
  "median_s": 12.973149174000014,
  "min_s": 12.96664789600004,
  "max_s": 12.978890152999952,
  "n_epochs": 3,
  "all_s": [
   13.146083410000074,
   12.995661236000046,
   12.979550304999975,
   12.986422208000022,
   12.997480992000078,
   12.973149174000014,
   12.96664789600004,
   12.978890152999952
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "7ec4349",
  "N": 262144,
  "M": 1000,
  "K": 3,
  "arm": "numba_parallel_allthreads",
  "median_s": 1.5643423000000212,
  "min_s": 1.5626308040000367,
  "max_s": 1.569944196999927,
  "n_epochs": 3,
  "all_s": [
   1.5724551280000014,
   1.5737606469999719,
   1.5626711410000098,
   1.5660752679999632,
   1.5717912850000175,
   1.5626308040000367,
   1.5643423000000212,
   1.569944196999927
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "7ec4349",
  "N": 524288,
  "M": 1000,
  "K": 3,
  "arm": "lib_manual_gpu_default",
  "median_s": 0.4045024929999954,
  "min_s": 0.402247903999978,
  "max_s": 0.4074926409999762,
  "n_epochs": 20,
  "all_s": [
   0.40380799499996556,
   0.4069698889999245,
   0.403174177999972,
   0.406653346999974,
   0.4047011789999715,
   0.4045004339999423,
   0.4040001719999964,
   0.4043257520000907,
   0.40450455200004853,
   0.4057781970000178,
   0.4057429370000136,
   0.4033719700000802,
   0.4047469979999505,
   0.40242952300002344,
   0.40561312399995586,
   0.40300250399991455,
   0.40713652500005537,
   0.4063952909999671,
   0.4026525499999707,
   0.4025053029999981,
   0.4067136119999759,
   0.402247903999978,
   0.4066225530000338,
   0.4074926409999762,
   0.40271119800002
  ],
  "peak_gib": 31.8586106300354,
  "final_nll": 25.47989845275879
 },
 {
  "tag": "7ec4349",
  "N": 524288,
  "M": 1000,
  "K": 3,
  "arm": "lib_autograd_gpu",
  "median_s": 2.287583416000018,
  "min_s": 2.2848394059999464,
  "max_s": 2.2897883519999596,
  "n_epochs": 20,
  "all_s": [
   2.2874156149999862,
   2.2900874979999344,
   2.287508242999934,
   2.286643928999979,
   2.2852855970000974,
   2.2877595469999505,
   2.287897433000012,
   2.2866805649999833,
   2.2883211869999514,
   2.287117530000046,
   2.287546235000036,
   2.2877829719999454,
   2.287420605999955,
   2.2897883519999596,
   2.287682109000002,
   2.288062857,
   2.2857358050000585,
   2.287396506999926,
   2.287620597,
   2.286391844999912,
   2.2879323500000055,
   2.2875431990000834,
   2.286469276000048,
   2.2848394059999464,
   2.288957081000035
  ],
  "peak_gib": 58.703067779541016,
  "final_nll": 25.479904174804688
 },
 {
  "tag": "7ec4349",
  "N": 524288,
  "M": 1000,
  "K": 3,
  "arm": "numba_seq_1thread",
  "median_s": 26.058555227999932,
  "min_s": 26.009817944999895,
  "max_s": 26.122397842000055,
  "n_epochs": 3,
  "all_s": [
   25.992881624000006,
   25.97147100999996,
   25.988953996000077,
   26.014745070000004,
   26.105004321000024,
   26.122397842000055,
   26.058555227999932,
   26.009817944999895
  ],
  "peak_gib": null,
  "final_nll": null
 },
 {
  "tag": "7ec4349",
  "N": 524288,
  "M": 1000,
  "K": 3,
  "arm": "numba_parallel_allthreads",
  "median_s": 3.122717760000114,
  "min_s": 3.1084822289999465,
  "max_s": 3.1602702400000453,
  "n_epochs": 3,
  "all_s": [
   3.175975564000055,
   3.187311763000025,
   3.1766066569998657,
   3.139044996999928,
   3.165247059999956,
   3.1602702400000453,
   3.122717760000114,
   3.1084822289999465
  ],
  "peak_gib": null,
  "final_nll": null
 }
]
````

## results/52b7bbf_cub/memory_rows.json

````
[
 {
  "tag": "52b7bbf_cub",
  "N": 16777216,
  "M": 1000,
  "batch": 524288,
  "epoch_s": [
   5.451056960999722,
   5.381304125999577,
   5.383575454000038
  ],
  "peak_gib": 25.534345149993896,
  "nll": 139.15261840820312
 },
 {
  "tag": "52b7bbf_cub",
  "N": 33554432,
  "M": 1000,
  "batch": 524288,
  "epoch_s": [
   10.765258205999999,
   10.759698473999833,
   10.754830155000036
  ],
  "peak_gib": 26.04942750930786,
  "nll": 139.14830017089844
 }
]
````

## results/7ec4349/memory_rows.json

````
[
 {
  "tag": "7ec4349",
  "N": 16777216,
  "M": 1000,
  "batch": 524288,
  "error": "OutOfMemoryError('CUDA out of memory. Tried to allocate 62.50 GiB. GPU 0 has a total capacity of 139.81 GiB of which 60.87 GiB is free. Process 1 has 78.93 GiB memory in use. Of the allocated memory 78.32 GiB is allocated by PyTorch, and 6.54 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)')"
 },
 {
  "tag": "7ec4349",
  "N": 33554432,
  "M": 1000,
  "batch": 524288,
  "error": "OutOfMemoryError('CUDA out of memory. Tried to allocate 125.00 GiB. GPU 0 has a total capacity of 139.81 GiB of which 107.55 GiB is free. Process 1 has 32.26 GiB memory in use. Of the allocated memory 31.64 GiB is allocated by PyTorch, and 22.54 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)')"
 }
]
````

## results/52b7bbf/probe_info.json

````
{
 "env": {
  "tag": "52b7bbf",
  "torch": "2.7.1+cu128",
  "cuda": "12.8",
  "python": "3.12.3",
  "gpu": "NVIDIA H200",
  "device": "cuda",
  "cpu": "x86_64",
  "threads": 16,
  "numba_threads": 16
 },
 "hawkes_file": "/opt/src_52b7bbf/src/hawkes/__init__.py",
 "Hawkes.__init__": "(self, gamma: torch.Tensor, gamma_param: bool, base_process: hawkes.models.poisson.poisson_base.PoissonBase, alpha_init: torch.Tensor | float | None = None, penalization: hawkes.models.hawkes.hawkes_base.HawkesPenalty = HawkesPenalty(alpha=None, gamma=None, penalize_alpha_diag=True), transformation=Transformation(forward=<built-in function softplus>, inverse=<function _softplus_inv at 0x2af2358c80e0>), runtime_config=RuntimeConfig(deterministic_sim=False, profile_mem_iters=0, profile_mem_entries=100000, check_grad_epsilon=False, detect_anomalies=False, use_autograd_gradients=False, intensity_implementation='parallel', prefix_scan_implementation='blelloch'), device: str | None = None)",
 "Hawkes.nll": "(self, seq: hawkes.utils.utils.EventSequence, batch_size: int | None = None)",
 "Hawkes.fit": "(self, seq: hawkes.utils.utils.EventSequence, fit_config=FitConfig(num_steps=1000, batch_size=None, monitor_interval=100, learning_rate=0.01)) -> list[float]",
 "Hawkes.intensity_states": "(self, seq: hawkes.utils.utils.EventSequence, bounds: tuple[int, int] | None = None, prev_state: torch.Tensor | None = None, next_state: bool = False, full_states: bool = True)",
 "Hawkes.intensity_at_events": "(self, seq: hawkes.utils.utils.EventSequence, states: torch.Tensor, full_intensity: bool = True)",
 "Hawkes.simulate": "(self, max_events: int = 1000)",
 "RuntimeConfig_fields": [
  "deterministic_sim",
  "profile_mem_iters",
  "profile_mem_entries",
  "check_grad_epsilon",
  "detect_anomalies",
  "use_autograd_gradients",
  "intensity_implementation",
  "prefix_scan_implementation"
 ],
 "FitConfig_fields": [
  "num_steps",
  "batch_size",
  "monitor_interval",
  "learning_rate"
 ],
 "_hawkes_nll_functions": [
  "Any",
  "Callable",
  "HawkesIntegratedExcitation",
  "HawkesLogSumIntensity",
  "_compute_alpha_grad",
  "_compute_elapsed_time_states",
  "_torch_scan",
  "torch",
  "utils"
 ],
 "_hawkes_reference_importable": "ModuleNotFoundError(\"No module named 'hawkes.models.hawkes.hawkes_nll_function'\")",
 "convention_check": {
  "L_lib": -648.4253883361816,
  "L_ref_same_index": -637.5685722189485,
  "L_ref_transposed": -648.4254894085211
 },
 "alpha_convention": "transposed",
 "param_names": {
  "_gamma": [
   3
  ],
  "_alpha": [
   3,
   6,
   6
  ],
  "base_process._mu": [
   6
  ]
 }
}
````

## results/7ec4349/probe_info.json

````
{
 "env": {
  "tag": "7ec4349",
  "torch": "2.7.1+cu128",
  "cuda": "12.8",
  "python": "3.12.3",
  "gpu": "NVIDIA H200",
  "device": "cuda",
  "cpu": "x86_64",
  "threads": 16,
  "numba_threads": 16
 },
 "hawkes_file": "/opt/src_7ec4349/src/hawkes/__init__.py",
 "Hawkes.__init__": "(self, gamma: torch.Tensor, gamma_param: bool, base_process: hawkes.models.poisson.poisson_base.PoissonBase, alpha_init: torch.Tensor | float | None = None, penalization: hawkes.models.hawkes.hawkes_base.HawkesPenalty = HawkesPenalty(alpha=None, gamma=None, penalize_alpha_diag=True), transformation=Transformation(forward=<built-in function softplus>, inverse=<function _softplus_inv at 0x2b32ca5c8040>), runtime_config=RuntimeConfig(deterministic_sim=False, profile_mem_iters=0, profile_mem_entries=100000, check_grad_epsilon=False, detect_anomalies=False, use_autograd_gradients=False, intensity_implementation='parallel', prefix_scan_implementation='blelloch'), device: str | None = None)",
 "Hawkes.nll": "(self, seq: hawkes.utils.utils.EventSequence, batch_size: int | None = None)",
 "Hawkes.fit": "(self, seq: hawkes.utils.utils.EventSequence, fit_config=FitConfig(num_steps=1000, batch_size=None, monitor_interval=100, learning_rate=0.01)) -> list[float]",
 "Hawkes.intensity_states": "(self, seq: hawkes.utils.utils.EventSequence, bounds: tuple[int, int] | None = None, prev_state: torch.Tensor | None = None, next_state: bool = False, full_states: bool = True)",
 "Hawkes.intensity_at_events": "(self, seq: hawkes.utils.utils.EventSequence, states: torch.Tensor, full_intensity: bool = True)",
 "Hawkes.simulate": "(self, max_events: int = 1000)",
 "RuntimeConfig_fields": [
  "deterministic_sim",
  "profile_mem_iters",
  "profile_mem_entries",
  "check_grad_epsilon",
  "detect_anomalies",
  "use_autograd_gradients",
  "intensity_implementation",
  "prefix_scan_implementation"
 ],
 "FitConfig_fields": [
  "num_steps",
  "batch_size",
  "monitor_interval",
  "learning_rate"
 ],
 "_hawkes_nll_functions": [
  "Any",
  "Callable",
  "HawkesIntegratedExcitation",
  "HawkesLogSumIntensity",
  "_compute_alpha_grad",
  "_compute_gamma_grad",
  "_torch_scan",
  "config",
  "math",
  "torch",
  "utils"
 ],
 "_hawkes_reference_importable": "ModuleNotFoundError(\"No module named 'hawkes.models.hawkes.hawkes_nll_function'\")",
 "convention_check": {
  "L_lib": -648.4253883361816,
  "L_ref_same_index": -637.5685722189485,
  "L_ref_transposed": -648.4254894085211
 },
 "alpha_convention": "transposed",
 "param_names": {
  "_gamma": [
   3
  ],
  "_alpha": [
   3,
   6,
   6
  ],
  "base_process._mu": [
   6
  ]
 }
}
````

## results/858dc43/probe_info.json

````
{
 "env": {
  "tag": "858dc43",
  "torch": "2.7.1+cu128",
  "cuda": "12.8",
  "python": "3.12.3",
  "gpu": "NVIDIA H200",
  "device": "cuda",
  "cpu": "x86_64",
  "threads": 16,
  "numba_threads": 16
 },
 "hawkes_file": "/opt/src_858dc43/src/hawkes/__init__.py",
 "Hawkes.__init__": "(self, gamma: torch.Tensor, gamma_param: bool, base_process: hawkes.models.poisson.poisson_base.PoissonBase, alpha_init: torch.Tensor | float | None = None, penalization: hawkes.models.hawkes.hawkes_base.HawkesPenalty = HawkesPenalty(alpha=None, gamma=None, penalize_alpha_diag=True), transformation=Transformation(forward=<built-in function softplus>, inverse=<function _softplus_inv at 0x2b9a0edc80e0>), runtime_config=RuntimeConfig(deterministic_sim=False, profile_mem_iters=0, profile_mem_entries=100000, check_grad_epsilon=False, detect_anomalies=False, use_autograd_gradients=False, intensity_implementation='parallel', prefix_scan_implementation='blelloch'), device: str | None = None)",
 "Hawkes.nll": "(self, seq: hawkes.utils.utils.EventSequence, batch_size: int | None = None)",
 "Hawkes.fit": "(self, seq: hawkes.utils.utils.EventSequence, fit_config=FitConfig(num_steps=1000, batch_size=None, monitor_interval=100, learning_rate=0.01)) -> list[float]",
 "Hawkes.intensity_states": "(self, seq: hawkes.utils.utils.EventSequence, bounds: tuple[int, int] | None = None, prev_state: torch.Tensor | None = None, next_state: bool = False, full_states: bool = True)",
 "Hawkes.intensity_at_events": "(self, seq: hawkes.utils.utils.EventSequence, states: torch.Tensor, full_intensity: bool = True)",
 "Hawkes.simulate": "(self, max_events: int = 1000)",
 "RuntimeConfig_fields": [
  "deterministic_sim",
  "profile_mem_iters",
  "profile_mem_entries",
  "check_grad_epsilon",
  "detect_anomalies",
  "use_autograd_gradients",
  "intensity_implementation",
  "prefix_scan_implementation"
 ],
 "FitConfig_fields": [
  "num_steps",
  "batch_size",
  "monitor_interval",
  "learning_rate"
 ],
 "_hawkes_nll_functions": [
  "Any",
  "Callable",
  "HawkesIntegratedExcitation",
  "HawkesLogSumIntensity",
  "_compute_alpha_grad",
  "_compute_elapsed_time_states",
  "_torch_scan",
  "torch",
  "utils"
 ],
 "_hawkes_reference_importable": "ModuleNotFoundError(\"No module named 'hawkes.models.hawkes.hawkes_nll_function'\")",
 "convention_check": {
  "L_lib": -648.4253883361816,
  "L_ref_same_index": -637.5685722189485,
  "L_ref_transposed": -648.4254894085211
 },
 "alpha_convention": "transposed",
 "param_names": {
  "_gamma": [
   3
  ],
  "_alpha": [
   3,
   6,
   6
  ],
  "base_process._mu": [
   6
  ]
 }
}
````
