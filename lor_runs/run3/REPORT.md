# Hawkes run 3 report (verbatim excerpts)

## test_fast VM A (last 25)
```
M=10 N=20000 shift=0 fast_seq: L 1.1e-09 | lam max 1.9e-07 | grad norm-rel mu 8.2e-07 alpha 5.0e-07 gamma 6.7e-07 | gamma max-rel 4.3e-06 (dense float32 recurrence: 4.2e-06; alpha norm 5.1e-07)
M=10 N=20000 shift=0 fast_par: L 1.1e-09 | lam max 1.9e-07 | grad norm-rel mu 1.1e-07 alpha 8.6e-08 gamma 6.4e-07 | gamma max-rel 6.5e-07 (dense float32 recurrence: 4.2e-06; alpha norm 5.1e-07)
M=50 N=50000 shift=0 fast_seq: L 3.0e-09 | lam max 2.9e-07 | grad norm-rel mu 1.6e-07 alpha 1.1e-07 gamma 1.2e-06 | gamma max-rel 1.3e-06 (dense float32 recurrence: 1.1e-05; alpha norm 8.2e-07)
M=50 N=50000 shift=0 fast_par: L 5.0e-09 | lam max 2.8e-07 | grad norm-rel mu 7.9e-08 alpha 4.4e-08 gamma 9.0e-09 | gamma max-rel 1.1e-07 (dense float32 recurrence: 1.1e-05; alpha norm 8.2e-07)
M=10 N=20000 shift=100000 fast_seq: L 9.4e-09 | lam max 1.9e-07 | grad norm-rel mu 5.1e-08 alpha 5.5e-07 gamma 7.3e-07 | gamma max-rel 1.5e-06 (dense float32 recurrence: 9.5e-07; alpha norm 5.5e-07)
M=10 N=20000 shift=100000 fast_par: L 9.4e-09 | lam max 1.9e-07 | grad norm-rel mu 2.7e-08 alpha 9.4e-08 gamma 2.5e-07 | gamma max-rel 2.7e-07 (dense float32 recurrence: 9.5e-07; alpha norm 5.5e-07)
M=200 N=30000 shift=0 fast_seq: L 4.4e-10 | lam max 2.9e-07 | grad norm-rel mu 2.9e-07 alpha 6.0e-08 gamma 1.5e-06 | gamma max-rel 2.0e-06 (dense float32 recurrence: 1.6e-05; alpha norm 9.8e-06)
M=200 N=30000 shift=0 fast_par: L 2.8e-09 | lam max 2.9e-07 | grad norm-rel mu 1.5e-07 alpha 4.5e-08 gamma 2.0e-07 | gamma max-rel 2.2e-07 (dense float32 recurrence: 1.6e-05; alpha norm 9.8e-06)
TIMED CONFIG M=1000 N=131072 hub fast_seq: L 2.2e-10 | lam max 2.2e-07 | grad norm-rel mu 2.5e-08 alpha 5.1e-08 gamma 6.0e-07 | gamma max-rel 1.0e-06 (dense float32: 8.5e-07)
TIMED CONFIG M=1000 N=131072 hub fast_par nchunks=16: L 2.2e-10 | lam max 2.3e-07 | grad norm-rel mu 2.5e-08 alpha 2.1e-08 gamma 7.9e-07 | gamma max-rel 1.1e-06 (dense float32: 8.5e-07)
TIMED CONFIG M=1000 N=131072 hub fast_seq: L 2.2e-10 | lam max 2.2e-07 | grad norm-rel mu 2.5e-08 alpha 5.1e-08 gamma 6.0e-07 | gamma max-rel 1.0e-06 (dense float32: 8.5e-07)
TIMED CONFIG M=1000 N=131072 hub fast_par nchunks=31: L 2.2e-10 | lam max 2.2e-07 | grad norm-rel mu 2.5e-08 alpha 2.1e-08 gamma 5.3e-07 | gamma max-rel 5.9e-07 (dense float32: 8.5e-07)
N=131072 M=1000 K=3 fast_seq 1 thread: 0.145 s (min of 3)
N=131072 M=1000 K=3 fast_par 16 threads: 0.042 s (min of 3)
N=131072 M=1000 K=3 old dense _seq 1 thread: 7.848 s (min of 3)
N=262144 M=1000 K=3 fast_seq 1 thread: 0.272 s (min of 3)
N=262144 M=1000 K=3 fast_par 16 threads: 0.052 s (min of 3)
N=262144 M=1000 K=3 old dense _seq 1 thread: 15.393 s (min of 3)
ALL CHECKS PASSED
```
## test_fast VM B (last 25)
```
M=10 N=20000 shift=0 fast_seq: L 1.1e-09 | lam max 1.9e-07 | grad norm-rel mu 8.2e-07 alpha 5.0e-07 gamma 6.7e-07 | gamma max-rel 4.3e-06 (dense float32 recurrence: 4.3e-06; alpha norm 5.1e-07)
M=10 N=20000 shift=0 fast_par: L 1.1e-09 | lam max 1.9e-07 | grad norm-rel mu 1.1e-07 alpha 8.6e-08 gamma 6.4e-07 | gamma max-rel 6.5e-07 (dense float32 recurrence: 4.3e-06; alpha norm 5.1e-07)
M=50 N=50000 shift=0 fast_seq: L 3.0e-09 | lam max 2.0e-07 | grad norm-rel mu 1.6e-07 alpha 1.1e-07 gamma 1.2e-06 | gamma max-rel 1.3e-06 (dense float32 recurrence: 1.1e-05; alpha norm 8.2e-07)
M=50 N=50000 shift=0 fast_par: L 5.9e-09 | lam max 2.3e-07 | grad norm-rel mu 7.3e-08 alpha 4.4e-08 gamma 2.8e-08 | gamma max-rel 1.1e-07 (dense float32 recurrence: 1.1e-05; alpha norm 8.2e-07)
M=10 N=20000 shift=100000 fast_seq: L 9.4e-09 | lam max 1.9e-07 | grad norm-rel mu 5.1e-08 alpha 5.5e-07 gamma 7.3e-07 | gamma max-rel 1.5e-06 (dense float32 recurrence: 1.2e-06; alpha norm 5.6e-07)
M=10 N=20000 shift=100000 fast_par: L 9.4e-09 | lam max 1.9e-07 | grad norm-rel mu 2.7e-08 alpha 9.4e-08 gamma 2.5e-07 | gamma max-rel 2.7e-07 (dense float32 recurrence: 1.2e-06; alpha norm 5.6e-07)
M=200 N=30000 shift=0 fast_seq: L 2.8e-10 | lam max 2.7e-07 | grad norm-rel mu 2.9e-07 alpha 6.0e-08 gamma 1.5e-06 | gamma max-rel 2.0e-06 (dense float32 recurrence: 1.6e-05; alpha norm 9.8e-06)
M=200 N=30000 shift=0 fast_par: L 2.9e-09 | lam max 2.9e-07 | grad norm-rel mu 1.5e-07 alpha 4.5e-08 gamma 2.0e-07 | gamma max-rel 2.2e-07 (dense float32 recurrence: 1.6e-05; alpha norm 9.8e-06)
TIMED CONFIG M=1000 N=131072 hub fast_seq: L 2.1e-10 | lam max 2.1e-07 | grad norm-rel mu 2.5e-08 alpha 5.1e-08 gamma 7.9e-07 | gamma max-rel 1.3e-06 (dense float32: 8.5e-07)
TIMED CONFIG M=1000 N=131072 hub fast_par nchunks=31: L 2.1e-10 | lam max 2.3e-07 | grad norm-rel mu 2.5e-08 alpha 2.1e-08 gamma 6.2e-07 | gamma max-rel 7.5e-07 (dense float32: 8.5e-07)
N=131072 M=1000 K=3 fast_seq 1 thread: 0.124 s (min of 3)
N=131072 M=1000 K=3 fast_par 31 threads: 0.103 s (min of 3)
N=131072 M=1000 K=3 old dense _seq 1 thread: 0.142 s (min of 3)
N=262144 M=1000 K=3 fast_seq 1 thread: 0.217 s (min of 3)
N=262144 M=1000 K=3 fast_par 31 threads: 0.145 s (min of 3)
N=262144 M=1000 K=3 old dense _seq 1 thread: 0.293 s (min of 3)
ALL CHECKS PASSED
```
## probe.log alpha_convention / convention_check
```
 "convention_check": {
  "L_lib": -648.4253883361816,
  "L_ref_same_index": -637.5685722189485,
  "L_ref_transposed": -648.4254894085211
 },
 "alpha_convention": "transposed",
 "param_names": {
  "_inv_gamma": [
   3
  ],
  "_inv_mu": [
```
## SUMMARY A/logs/acc_appd.log
```
SUMMARY worst over seeds x epochs (Appendix D bounds: intensity 1e-5, gradients 1e-4); rule_* = number of rows where the library error exceeds 1e-4 while my float32 control at the same iterate stays below 1e-4
  appd N=100 shift=0           rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=2  loglik=1.29e-07  mu=1.93e-04  alpha=1.70e-03  gamma=2.13e-04  mu_norm=6.12e-07  alpha_norm=1.94e-07  gamma_norm=5.45e-06  mu_ctrl=9.63e-05  alpha_ctrl=3.52e-03  gamma_ctrl=6.63e-06  mu_ctrl_norm=4.54e-07  alpha_ctrl_norm=1.29e-07  gamma_ctrl_norm=2.89e-07  autograd_loglik=1.29e-07  autograd_alpha_norm=1.97e-07  autograd_mu_norm=6.59e-07  autograd_gamma=4.93e-05  autograd_gamma_vs_lib=2.15e-04  authors_seq_loglik=4.66e-02  authors_seq_alpha_norm=1.33e-07  authors_seq_mu_norm=6.92e-07  authors_seq_gamma=1.35e-04  authors_seq_gamma_vs_lib=2.06e-04
  appd N=100 shift=100000      rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=50  rule_gamma_maxrel=50  loglik=1.85e-07  mu=2.53e-07  alpha=5.77e-03  gamma=9.34e-01  mu_norm=1.59e-07  alpha_norm=2.11e-07  gamma_norm=1.46e-02  mu_ctrl=3.88e-08  alpha_ctrl=1.86e-02  gamma_ctrl=4.97e-06  mu_ctrl_norm=2.99e-08  alpha_ctrl_norm=1.54e-07  gamma_ctrl_norm=4.23e-07  autograd_loglik=1.85e-07  autograd_alpha_norm=2.12e-07  autograd_mu_norm=1.59e-07  autograd_gamma=2.71e-05  autograd_gamma_vs_lib=9.34e-01  authors_seq_loglik=7.60e-04  authors_seq_alpha_norm=1.45e-07  authors_seq_mu_norm=1.59e-07  authors_seq_gamma=7.93e-01  authors_seq_gamma_vs_lib=2.30e+00
  appd N=1000 shift=0          rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=1.33e-07  mu=2.42e-03  alpha=1.53e-02  gamma=7.87e-05  mu_norm=1.99e-06  alpha_norm=7.51e-07  gamma_norm=1.62e-05  mu_ctrl=1.89e-03  alpha_ctrl=1.14e-02  gamma_ctrl=1.20e-06  mu_ctrl_norm=2.35e-06  alpha_ctrl_norm=6.39e-07  gamma_ctrl_norm=9.66e-07  autograd_loglik=1.33e-07  autograd_alpha_norm=6.95e-07  autograd_mu_norm=1.10e-06  autograd_gamma=1.84e-06  autograd_gamma_vs_lib=7.73e-05  authors_seq_loglik=1.27e-03  authors_seq_alpha_norm=2.35e-07  authors_seq_mu_norm=1.91e-06  authors_seq_gamma=1.34e-04  authors_seq_gamma_vs_lib=8.13e-05
  appd N=1000 shift=100000     rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=50  rule_gamma_maxrel=50  loglik=1.83e-07  mu=2.79e-07  alpha=1.56e-03  gamma=1.49e-02  mu_norm=1.99e-07  alpha_norm=8.02e-07  gamma_norm=3.47e-03  mu_ctrl=4.01e-08  alpha_ctrl=6.01e-03  gamma_ctrl=1.02e-06  mu_ctrl_norm=2.95e-08  alpha_ctrl_norm=7.02e-07  gamma_ctrl_norm=8.57e-07  autograd_loglik=1.83e-07  autograd_alpha_norm=7.49e-07  autograd_mu_norm=1.99e-07  autograd_gamma=3.13e-06  autograd_gamma_vs_lib=1.49e-02  authors_seq_loglik=2.19e-04  authors_seq_alpha_norm=2.48e-07  authors_seq_mu_norm=1.99e-07  authors_seq_gamma=1.76e-02  authors_seq_gamma_vs_lib=1.56e-02
  appd N=10000 shift=0         rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=11  loglik=1.30e-07  mu=3.19e-04  alpha=9.55e-03  gamma=4.93e-04  mu_norm=2.23e-06  alpha_norm=3.68e-06  gamma_norm=5.48e-05  mu_ctrl=2.94e-03  alpha_ctrl=7.90e-03  gamma_ctrl=3.97e-06  mu_ctrl_norm=8.43e-06  alpha_ctrl_norm=3.70e-06  gamma_ctrl_norm=3.70e-06  autograd_loglik=1.30e-07  autograd_alpha_norm=3.97e-06  autograd_mu_norm=1.12e-06  autograd_gamma=2.33e-06  autograd_gamma_vs_lib=4.90e-04  authors_seq_loglik=9.71e-04  authors_seq_alpha_norm=5.64e-07  authors_seq_mu_norm=2.23e-06  authors_seq_gamma=4.21e-04  authors_seq_gamma_vs_lib=1.45e-04
  appd N=10000 shift=100000    rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=50  rule_gamma_maxrel=50  loglik=1.54e-07  mu=2.19e-07  alpha=1.64e-01  gamma=5.08e-03  mu_norm=1.39e-07  alpha_norm=3.81e-06  gamma_norm=1.06e-03  mu_ctrl=1.72e-07  alpha_ctrl=2.20e-01  gamma_ctrl=5.29e-06  mu_ctrl_norm=8.53e-08  alpha_ctrl_norm=3.77e-06  gamma_ctrl_norm=4.95e-06  autograd_loglik=1.54e-07  autograd_alpha_norm=3.81e-06  autograd_mu_norm=1.27e-07  autograd_gamma=1.89e-06  autograd_gamma_vs_lib=5.08e-03  authors_seq_loglik=3.95e-04  authors_seq_alpha_norm=5.51e-07  authors_seq_mu_norm=1.39e-07  authors_seq_gamma=4.88e-03  authors_seq_gamma_vs_lib=3.99e-03
  appd N=100000 shift=0        rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=7  rule_gamma_maxrel=44  loglik=1.35e-07  mu=1.78e-04  alpha=3.60e+00  gamma=8.12e-04  mu_norm=3.00e-06  alpha_norm=3.28e-05  gamma_norm=1.64e-04  mu_ctrl=2.33e-03  alpha_ctrl=3.54e+00  gamma_ctrl=1.26e-05  mu_ctrl_norm=3.11e-05  alpha_ctrl_norm=3.28e-05  gamma_ctrl_norm=1.02e-05  autograd_loglik=1.35e-07  autograd_alpha_norm=3.37e-05  autograd_mu_norm=1.33e-06  autograd_gamma=1.99e-06  autograd_gamma_vs_lib=8.10e-04
  appd N=100000 shift=100000   rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=49  rule_gamma_maxrel=50  loglik=1.42e-07  mu=7.01e-07  alpha=3.95e-01  gamma=3.67e-03  mu_norm=3.27e-07  alpha_norm=3.31e-05  gamma_norm=6.82e-04  mu_ctrl=7.35e-06  alpha_ctrl=3.96e-01  gamma_ctrl=1.44e-05  mu_ctrl_norm=2.74e-06  alpha_ctrl_norm=3.31e-05  gamma_ctrl_norm=1.07e-05  autograd_loglik=1.42e-07  autograd_alpha_norm=3.17e-05  autograd_mu_norm=1.68e-07  autograd_gamma=1.71e-06  autograd_gamma_vs_lib=3.67e-03
  appd N=1000000 shift=0       rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=50  rule_gamma_maxrel=50  loglik=1.19e-07  mu=3.66e-04  alpha=3.99e+00  gamma=8.45e-03  mu_norm=3.78e-06  alpha_norm=1.95e-04  gamma_norm=2.39e-03  mu_ctrl=2.42e-02  alpha_ctrl=9.99e+00  gamma_ctrl=9.00e-05  mu_ctrl_norm=1.05e-04  alpha_ctrl_norm=4.32e-04  gamma_ctrl_norm=3.98e-05  autograd_loglik=1.27e-07  autograd_alpha_norm=4.28e-04  autograd_mu_norm=1.48e-06  autograd_gamma=1.95e-06  autograd_gamma_vs_lib=8.45e-03
  appd N=1000000 shift=100000  rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=50  rule_gamma_maxrel=50  loglik=1.21e-07  mu=1.39e-04  alpha=3.79e-01  gamma=1.41e-02  mu_norm=3.87e-06  alpha_norm=1.99e-04  gamma_norm=3.10e-03  mu_ctrl=1.00e-02  alpha_ctrl=8.58e-01  gamma_ctrl=7.83e-05  mu_ctrl_norm=1.22e-04  alpha_ctrl_norm=4.36e-04  gamma_ctrl_norm=3.09e-05  autograd_loglik=1.14e-07  autograd_alpha_norm=4.32e-04  autograd_mu_norm=1.30e-06  autograd_gamma=1.94e-06  autograd_gamma_vs_lib=1.41e-02
DONE accuracy
```
## SUMMARY A/logs/acc_authors.log
```
SUMMARY worst over seeds x epochs (Appendix D bounds: intensity 1e-5, gradients 1e-4); rule_* = number of rows where the library error exceeds 1e-4 while my float32 control at the same iterate stays below 1e-4
  authors N=100 shift=0        rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=2.20e-07  mu=1.82e-07  alpha=3.06e-04  gamma=4.92e-07  mu_norm=1.41e-07  alpha_norm=2.31e-07  gamma_norm=4.92e-07  mu_ctrl=3.93e-08  alpha_ctrl=4.17e-04  gamma_ctrl=3.65e-07  mu_ctrl_norm=3.14e-08  alpha_ctrl_norm=2.29e-07  gamma_ctrl_norm=3.65e-07  autograd_loglik=2.20e-07  autograd_alpha_norm=2.20e-07  autograd_mu_norm=1.41e-07  autograd_gamma=3.87e-07  autograd_gamma_vs_lib=4.77e-07  authors_seq_loglik=2.67e-04  authors_seq_alpha_norm=2.85e-07  authors_seq_mu_norm=1.41e-07  authors_seq_gamma=2.58e-06  authors_seq_gamma_vs_lib=2.97e-06
  authors N=1000 shift=0       rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=1.68e-07  mu=2.79e-07  alpha=1.09e-04  gamma=1.98e-06  mu_norm=2.10e-07  alpha_norm=5.51e-07  gamma_norm=1.98e-06  mu_ctrl=3.99e-08  alpha_ctrl=1.21e-05  gamma_ctrl=1.23e-06  mu_ctrl_norm=2.85e-08  alpha_ctrl_norm=5.90e-07  gamma_ctrl_norm=1.23e-06  autograd_loglik=1.68e-07  autograd_alpha_norm=6.49e-07  autograd_mu_norm=2.10e-07  autograd_gamma=2.16e-06  autograd_gamma_vs_lib=9.63e-07  authors_seq_loglik=1.15e-04  authors_seq_alpha_norm=5.46e-07  authors_seq_mu_norm=2.10e-07  authors_seq_gamma=8.40e-06  authors_seq_gamma_vs_lib=9.34e-06
  authors N=10000 shift=0      rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=9.55e-06  mu=2.02e-07  alpha=6.28e-06  gamma=4.91e-06  mu_norm=1.11e-07  alpha_norm=1.81e-06  gamma_norm=4.91e-06  mu_ctrl=1.06e-07  alpha_ctrl=7.10e-06  gamma_ctrl=3.38e-06  mu_ctrl_norm=5.31e-08  alpha_ctrl_norm=1.79e-06  gamma_ctrl_norm=3.38e-06  autograd_loglik=9.55e-06  autograd_alpha_norm=1.84e-06  autograd_mu_norm=1.11e-07  autograd_gamma=3.98e-06  autograd_gamma_vs_lib=3.81e-06  authors_seq_loglik=7.98e-05  authors_seq_alpha_norm=6.72e-07  authors_seq_mu_norm=1.11e-07  authors_seq_gamma=5.46e-05  authors_seq_gamma_vs_lib=5.14e-05
  authors N=100000 shift=0     rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=8.00e-04  mu=7.61e-07  alpha=2.36e-05  gamma=1.28e-05  mu_norm=4.34e-07  alpha_norm=5.38e-06  gamma_norm=1.28e-05  mu_ctrl=3.09e-06  alpha_ctrl=2.41e-05  gamma_ctrl=1.06e-05  mu_ctrl_norm=8.35e-07  alpha_ctrl_norm=5.33e-06  gamma_ctrl_norm=1.06e-05  autograd_loglik=8.00e-04  autograd_alpha_norm=5.71e-06  autograd_mu_norm=4.53e-07  autograd_gamma=1.03e-05  autograd_gamma_vs_lib=1.19e-05
DONE accuracy
```
## SUMMARY A/logs/timing_gpu_vm.log
```
SUMMARY (median s/epoch)
  gpu_vm N=32768 lib_manual_gpu_blelloch              0.0486
  gpu_vm N=32768 lib_manual_gpu_hillis_steele         0.0899
  gpu_vm N=32768 lib_autograd_gpu                     0.2678
  gpu_vm N=32768 lib_fit_gpu                          0.0489
  gpu_vm N=32768 my_cpu_float32_1thread               0.0714
  gpu_vm N=32768 my_cpu_float32_allthreads            0.0713
  gpu_vm N=65536 lib_manual_gpu_blelloch              0.1065
  gpu_vm N=65536 lib_manual_gpu_hillis_steele         0.1847
  gpu_vm N=65536 lib_autograd_gpu                     0.6558
  gpu_vm N=65536 lib_fit_gpu                          0.1071
  gpu_vm N=65536 my_cpu_float32_1thread               0.1104
  gpu_vm N=65536 my_cpu_float32_allthreads            0.0751
  gpu_vm N=131072 lib_manual_gpu_blelloch              0.2383
  gpu_vm N=131072 lib_manual_gpu_hillis_steele         0.3843
  gpu_vm N=131072 lib_autograd_gpu                     1.4921
  gpu_vm N=131072 lib_fit_gpu                          0.2383
  gpu_vm N=131072 my_cpu_float32_1thread               0.1755
  gpu_vm N=131072 my_cpu_float32_allthreads            0.0848
  gpu_vm N=262144 lib_manual_gpu_blelloch              0.5067
  gpu_vm N=262144 lib_manual_gpu_hillis_steele         0.8061
  gpu_vm N=262144 lib_autograd_gpu                     3.2755
  gpu_vm N=262144 lib_fit_gpu                          0.5073
  gpu_vm N=262144 my_cpu_float32_1thread               0.7130
  gpu_vm N=262144 my_cpu_float32_allthreads            0.1058
  gpu_vm N=524288 lib_manual_gpu_blelloch              1.0603
  gpu_vm N=524288 lib_manual_gpu_hillis_steele         1.6877
  gpu_vm N=524288 lib_autograd_gpu                     7.2033
  gpu_vm N=524288 lib_fit_gpu                          1.0609
  gpu_vm N=524288 my_cpu_float32_1thread               0.5967
  gpu_vm N=524288 my_cpu_float32_allthreads            0.1476
  gpu_vm N=4096 authors_sequential_cpu_1threads      1.1577
  gpu_vm N=4096 authors_sequential_cpu_16threads     1.1350
  gpu_vm N=8192 authors_sequential_cpu_1threads      2.2885
  gpu_vm N=8192 authors_sequential_cpu_16threads     2.2716
  gpu_vm N=16384 authors_sequential_cpu_1threads      4.5936
  gpu_vm N=16384 authors_sequential_cpu_16threads     4.6033
DONE timing
```
## SUMMARY B/logs/timing_cpu_vm.log
```
SUMMARY (median s/epoch)
  cpu_vm N=32768 lib_manual_cpu_blelloch              2.2397
  cpu_vm N=32768 lib_manual_cpu_hillis_steele         6.2824
  cpu_vm N=32768 my_cpu_float32_1thread               0.0493
  cpu_vm N=32768 my_cpu_float32_allthreads            0.0905
  cpu_vm N=65536 lib_manual_cpu_blelloch              4.4503
  cpu_vm N=65536 lib_manual_cpu_hillis_steele         12.6395
  cpu_vm N=65536 my_cpu_float32_1thread               0.0752
  cpu_vm N=65536 my_cpu_float32_allthreads            0.1010
  cpu_vm N=131072 lib_manual_cpu_blelloch              8.5509
  cpu_vm N=131072 lib_manual_cpu_hillis_steele         24.9205
  cpu_vm N=131072 my_cpu_float32_1thread               0.1301
  cpu_vm N=131072 my_cpu_float32_allthreads            0.1228
  cpu_vm N=262144 lib_manual_cpu_blelloch              16.3608
  cpu_vm N=262144 lib_manual_cpu_hillis_steele         51.3259
  cpu_vm N=262144 my_cpu_float32_1thread               0.2304
  cpu_vm N=262144 my_cpu_float32_allthreads            0.1667
  cpu_vm N=524288 my_cpu_float32_1thread               0.4549
  cpu_vm N=524288 my_cpu_float32_allthreads            0.2555
  cpu_vm N=4096 authors_sequential_cpu_1threads      1.5962
  cpu_vm N=4096 authors_sequential_cpu_31threads     1.5471
  cpu_vm N=8192 authors_sequential_cpu_1threads      2.9686
  cpu_vm N=8192 authors_sequential_cpu_31threads     3.0517
  cpu_vm N=16384 authors_sequential_cpu_1threads      5.9978
  cpu_vm N=16384 authors_sequential_cpu_31threads     6.2782
DONE cpu
```
## MEMORY_ROW memory.log
```
MEMORY_ROW {"N": 16777216, "M": 1000, "K": 3, "batch": 524288, "cap_fraction": 0.9965046701917658, "cap_gib": 79.0, "allocated_before_fit_gib": 0.19922304153442383, "ok": true, "oom": false, "peak_allocated_gib": 45.57007122039795, "peak_reserved_gib": 56.318359375, "epoch_s": [33.554537640000035, 33.406095709000056, 33.41280224299999], "losses": [568.2315673828125, 596.27978515625, 631.794921875], "lib_peak_gib": 45.57007122039795, "near_cap": false}
MEMORY_ROW {"N": 33554432, "M": 1000, "K": 3, "batch": 524288, "cap_fraction": 0.9965046701917658, "cap_gib": 79.0, "allocated_before_fit_gib": 0.38672304153442383, "ok": true, "oom": false, "peak_allocated_gib": 46.06923007965088, "peak_reserved_gib": 56.884765625, "epoch_s": [66.95347709899988, 66.76172554599998, 66.75320627100018], "losses": [568.2268676757812, 596.2752685546875, 631.7910766601562], "lib_peak_gib": 46.06923007965088, "near_cap": false}
MEMORY_ROW {"N": 67108864, "M": 1000, "K": 3, "batch": 524288, "cap_fraction": 0.9965046701917658, "cap_gib": 79.0, "allocated_before_fit_gib": 0.7611804008483887, "ok": true, "oom": false, "peak_allocated_gib": 47.06735801696777, "peak_reserved_gib": 58.005859375, "epoch_s": [133.5918388780001, 133.36076408100053, 133.34015776199976], "losses": [568.2056884765625, 596.253662109375, 631.7680053710938], "lib_peak_gib": 47.06735801696777, "near_cap": false}
```
## [ ... ERROR lines in acc logs
```
(none)
```
## affinity / cgroup
```
== A/results/affinity_modal.txt
affinity CPUs 16
== A/results/cgroup_cpu_max_modal.txt
cat: /sys/fs/cgroup/cpu.max: No such file or directory
== B/results/affinity_vm.txt
affinity CPUs 31
== B/results/cgroup_cpu_max_vm.txt
cat: /sys/fs/cgroup/cpu.max: No such file or directory
```
## supp_threads_grep.txt (first 60)
```
(file is empty: supp.zip was an HTML page, not a zip)
```
## supp_files.txt (first 40)
```
./supp.zip
```
## Error/error/Traceback lines, all logs (first 40)
```
A/logs/acc_appd.log:SUMMARY worst over seeds x epochs (Appendix D bounds: intensity 1e-5, gradients 1e-4); rule_* = number of rows where the library error exceeds 1e-4 while my float32 control at the same iterate stays below 1e-4
A/logs/acc_appd.log:  appd N=100 shift=0           rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=2  loglik=1.29e-07  mu=1.93e-04  alpha=1.70e-03  gamma=2.13e-04  mu_norm=6.12e-07  alpha_norm=1.94e-07  gamma_norm=5.45e-06  mu_ctrl=9.63e-05  alpha_ctrl=3.52e-03  gamma_ctrl=6.63e-06  mu_ctrl_norm=4.54e-07  alpha_ctrl_norm=1.29e-07  gamma_ctrl_norm=2.89e-07  autograd_loglik=1.29e-07  autograd_alpha_norm=1.97e-07  autograd_mu_norm=6.59e-07  autograd_gamma=4.93e-05  autograd_gamma_vs_lib=2.15e-04  authors_seq_loglik=4.66e-02  authors_seq_alpha_norm=1.33e-07  authors_seq_mu_norm=6.92e-07  authors_seq_gamma=1.35e-04  authors_seq_gamma_vs_lib=2.06e-04
A/logs/acc_appd.log:  appd N=100 shift=100000      rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=50  rule_gamma_maxrel=50  loglik=1.85e-07  mu=2.53e-07  alpha=5.77e-03  gamma=9.34e-01  mu_norm=1.59e-07  alpha_norm=2.11e-07  gamma_norm=1.46e-02  mu_ctrl=3.88e-08  alpha_ctrl=1.86e-02  gamma_ctrl=4.97e-06  mu_ctrl_norm=2.99e-08  alpha_ctrl_norm=1.54e-07  gamma_ctrl_norm=4.23e-07  autograd_loglik=1.85e-07  autograd_alpha_norm=2.12e-07  autograd_mu_norm=1.59e-07  autograd_gamma=2.71e-05  autograd_gamma_vs_lib=9.34e-01  authors_seq_loglik=7.60e-04  authors_seq_alpha_norm=1.45e-07  authors_seq_mu_norm=1.59e-07  authors_seq_gamma=7.93e-01  authors_seq_gamma_vs_lib=2.30e+00
A/logs/acc_appd.log:  appd N=1000 shift=0          rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=1.33e-07  mu=2.42e-03  alpha=1.53e-02  gamma=7.87e-05  mu_norm=1.99e-06  alpha_norm=7.51e-07  gamma_norm=1.62e-05  mu_ctrl=1.89e-03  alpha_ctrl=1.14e-02  gamma_ctrl=1.20e-06  mu_ctrl_norm=2.35e-06  alpha_ctrl_norm=6.39e-07  gamma_ctrl_norm=9.66e-07  autograd_loglik=1.33e-07  autograd_alpha_norm=6.95e-07  autograd_mu_norm=1.10e-06  autograd_gamma=1.84e-06  autograd_gamma_vs_lib=7.73e-05  authors_seq_loglik=1.27e-03  authors_seq_alpha_norm=2.35e-07  authors_seq_mu_norm=1.91e-06  authors_seq_gamma=1.34e-04  authors_seq_gamma_vs_lib=8.13e-05
A/logs/acc_appd.log:  appd N=1000 shift=100000     rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=50  rule_gamma_maxrel=50  loglik=1.83e-07  mu=2.79e-07  alpha=1.56e-03  gamma=1.49e-02  mu_norm=1.99e-07  alpha_norm=8.02e-07  gamma_norm=3.47e-03  mu_ctrl=4.01e-08  alpha_ctrl=6.01e-03  gamma_ctrl=1.02e-06  mu_ctrl_norm=2.95e-08  alpha_ctrl_norm=7.02e-07  gamma_ctrl_norm=8.57e-07  autograd_loglik=1.83e-07  autograd_alpha_norm=7.49e-07  autograd_mu_norm=1.99e-07  autograd_gamma=3.13e-06  autograd_gamma_vs_lib=1.49e-02  authors_seq_loglik=2.19e-04  authors_seq_alpha_norm=2.48e-07  authors_seq_mu_norm=1.99e-07  authors_seq_gamma=1.76e-02  authors_seq_gamma_vs_lib=1.56e-02
A/logs/acc_appd.log:  appd N=10000 shift=0         rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=11  loglik=1.30e-07  mu=3.19e-04  alpha=9.55e-03  gamma=4.93e-04  mu_norm=2.23e-06  alpha_norm=3.68e-06  gamma_norm=5.48e-05  mu_ctrl=2.94e-03  alpha_ctrl=7.90e-03  gamma_ctrl=3.97e-06  mu_ctrl_norm=8.43e-06  alpha_ctrl_norm=3.70e-06  gamma_ctrl_norm=3.70e-06  autograd_loglik=1.30e-07  autograd_alpha_norm=3.97e-06  autograd_mu_norm=1.12e-06  autograd_gamma=2.33e-06  autograd_gamma_vs_lib=4.90e-04  authors_seq_loglik=9.71e-04  authors_seq_alpha_norm=5.64e-07  authors_seq_mu_norm=2.23e-06  authors_seq_gamma=4.21e-04  authors_seq_gamma_vs_lib=1.45e-04
A/logs/acc_appd.log:  appd N=10000 shift=100000    rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=50  rule_gamma_maxrel=50  loglik=1.54e-07  mu=2.19e-07  alpha=1.64e-01  gamma=5.08e-03  mu_norm=1.39e-07  alpha_norm=3.81e-06  gamma_norm=1.06e-03  mu_ctrl=1.72e-07  alpha_ctrl=2.20e-01  gamma_ctrl=5.29e-06  mu_ctrl_norm=8.53e-08  alpha_ctrl_norm=3.77e-06  gamma_ctrl_norm=4.95e-06  autograd_loglik=1.54e-07  autograd_alpha_norm=3.81e-06  autograd_mu_norm=1.27e-07  autograd_gamma=1.89e-06  autograd_gamma_vs_lib=5.08e-03  authors_seq_loglik=3.95e-04  authors_seq_alpha_norm=5.51e-07  authors_seq_mu_norm=1.39e-07  authors_seq_gamma=4.88e-03  authors_seq_gamma_vs_lib=3.99e-03
A/logs/acc_appd.log:  appd N=100000 shift=0        rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=7  rule_gamma_maxrel=44  loglik=1.35e-07  mu=1.78e-04  alpha=3.60e+00  gamma=8.12e-04  mu_norm=3.00e-06  alpha_norm=3.28e-05  gamma_norm=1.64e-04  mu_ctrl=2.33e-03  alpha_ctrl=3.54e+00  gamma_ctrl=1.26e-05  mu_ctrl_norm=3.11e-05  alpha_ctrl_norm=3.28e-05  gamma_ctrl_norm=1.02e-05  autograd_loglik=1.35e-07  autograd_alpha_norm=3.37e-05  autograd_mu_norm=1.33e-06  autograd_gamma=1.99e-06  autograd_gamma_vs_lib=8.10e-04
A/logs/acc_appd.log:  appd N=100000 shift=100000   rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=49  rule_gamma_maxrel=50  loglik=1.42e-07  mu=7.01e-07  alpha=3.95e-01  gamma=3.67e-03  mu_norm=3.27e-07  alpha_norm=3.31e-05  gamma_norm=6.82e-04  mu_ctrl=7.35e-06  alpha_ctrl=3.96e-01  gamma_ctrl=1.44e-05  mu_ctrl_norm=2.74e-06  alpha_ctrl_norm=3.31e-05  gamma_ctrl_norm=1.07e-05  autograd_loglik=1.42e-07  autograd_alpha_norm=3.17e-05  autograd_mu_norm=1.68e-07  autograd_gamma=1.71e-06  autograd_gamma_vs_lib=3.67e-03
A/logs/acc_appd.log:  appd N=1000000 shift=0       rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=50  rule_gamma_maxrel=50  loglik=1.19e-07  mu=3.66e-04  alpha=3.99e+00  gamma=8.45e-03  mu_norm=3.78e-06  alpha_norm=1.95e-04  gamma_norm=2.39e-03  mu_ctrl=2.42e-02  alpha_ctrl=9.99e+00  gamma_ctrl=9.00e-05  mu_ctrl_norm=1.05e-04  alpha_ctrl_norm=4.32e-04  gamma_ctrl_norm=3.98e-05  autograd_loglik=1.27e-07  autograd_alpha_norm=4.28e-04  autograd_mu_norm=1.48e-06  autograd_gamma=1.95e-06  autograd_gamma_vs_lib=8.45e-03
A/logs/acc_appd.log:  appd N=1000000 shift=100000  rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=50  rule_gamma_maxrel=50  loglik=1.21e-07  mu=1.39e-04  alpha=3.79e-01  gamma=1.41e-02  mu_norm=3.87e-06  alpha_norm=1.99e-04  gamma_norm=3.10e-03  mu_ctrl=1.00e-02  alpha_ctrl=8.58e-01  gamma_ctrl=7.83e-05  mu_ctrl_norm=1.22e-04  alpha_ctrl_norm=4.36e-04  gamma_ctrl_norm=3.09e-05  autograd_loglik=1.14e-07  autograd_alpha_norm=4.32e-04  autograd_mu_norm=1.30e-06  autograd_gamma=1.94e-06  autograd_gamma_vs_lib=1.41e-02
A/logs/acc_authors.log:SUMMARY worst over seeds x epochs (Appendix D bounds: intensity 1e-5, gradients 1e-4); rule_* = number of rows where the library error exceeds 1e-4 while my float32 control at the same iterate stays below 1e-4
A/logs/acc_authors.log:  authors N=100 shift=0        rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=2.20e-07  mu=1.82e-07  alpha=3.06e-04  gamma=4.92e-07  mu_norm=1.41e-07  alpha_norm=2.31e-07  gamma_norm=4.92e-07  mu_ctrl=3.93e-08  alpha_ctrl=4.17e-04  gamma_ctrl=3.65e-07  mu_ctrl_norm=3.14e-08  alpha_ctrl_norm=2.29e-07  gamma_ctrl_norm=3.65e-07  autograd_loglik=2.20e-07  autograd_alpha_norm=2.20e-07  autograd_mu_norm=1.41e-07  autograd_gamma=3.87e-07  autograd_gamma_vs_lib=4.77e-07  authors_seq_loglik=2.67e-04  authors_seq_alpha_norm=2.85e-07  authors_seq_mu_norm=1.41e-07  authors_seq_gamma=2.58e-06  authors_seq_gamma_vs_lib=2.97e-06
A/logs/acc_authors.log:  authors N=1000 shift=0       rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=1.68e-07  mu=2.79e-07  alpha=1.09e-04  gamma=1.98e-06  mu_norm=2.10e-07  alpha_norm=5.51e-07  gamma_norm=1.98e-06  mu_ctrl=3.99e-08  alpha_ctrl=1.21e-05  gamma_ctrl=1.23e-06  mu_ctrl_norm=2.85e-08  alpha_ctrl_norm=5.90e-07  gamma_ctrl_norm=1.23e-06  autograd_loglik=1.68e-07  autograd_alpha_norm=6.49e-07  autograd_mu_norm=2.10e-07  autograd_gamma=2.16e-06  autograd_gamma_vs_lib=9.63e-07  authors_seq_loglik=1.15e-04  authors_seq_alpha_norm=5.46e-07  authors_seq_mu_norm=2.10e-07  authors_seq_gamma=8.40e-06  authors_seq_gamma_vs_lib=9.34e-06
A/logs/acc_authors.log:  authors N=10000 shift=0      rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=9.55e-06  mu=2.02e-07  alpha=6.28e-06  gamma=4.91e-06  mu_norm=1.11e-07  alpha_norm=1.81e-06  gamma_norm=4.91e-06  mu_ctrl=1.06e-07  alpha_ctrl=7.10e-06  gamma_ctrl=3.38e-06  mu_ctrl_norm=5.31e-08  alpha_ctrl_norm=1.79e-06  gamma_ctrl_norm=3.38e-06  autograd_loglik=9.55e-06  autograd_alpha_norm=1.84e-06  autograd_mu_norm=1.11e-07  autograd_gamma=3.98e-06  autograd_gamma_vs_lib=3.81e-06  authors_seq_loglik=7.98e-05  authors_seq_alpha_norm=6.72e-07  authors_seq_mu_norm=1.11e-07  authors_seq_gamma=5.46e-05  authors_seq_gamma_vs_lib=5.14e-05
A/logs/acc_authors.log:  authors N=100000 shift=0     rows=50 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=8.00e-04  mu=7.61e-07  alpha=2.36e-05  gamma=1.28e-05  mu_norm=4.34e-07  alpha_norm=5.38e-06  gamma_norm=1.28e-05  mu_ctrl=3.09e-06  alpha_ctrl=2.41e-05  gamma_ctrl=1.06e-05  mu_ctrl_norm=8.35e-07  alpha_ctrl_norm=5.33e-06  gamma_ctrl_norm=1.06e-05  autograd_loglik=8.00e-04  autograd_alpha_norm=5.71e-06  autograd_mu_norm=4.53e-07  autograd_gamma=1.03e-05  autograd_gamma_vs_lib=1.19e-05
A/logs/smoke_acc.log:SUMMARY worst over seeds x epochs (Appendix D bounds: intensity 1e-5, gradients 1e-4); rule_* = number of rows where the library error exceeds 1e-4 while my float32 control at the same iterate stays below 1e-4
A/logs/smoke_acc.log:  appd N=100 shift=0           rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=1.41e-08  mu=1.16e-04  alpha=1.12e-05  gamma=1.42e-05  mu_norm=1.75e-07  alpha_norm=1.17e-07  gamma_norm=3.29e-06  mu_ctrl=9.33e-06  alpha_ctrl=1.64e-05  gamma_ctrl=1.68e-07  mu_ctrl_norm=1.09e-07  alpha_ctrl_norm=6.95e-08  gamma_ctrl_norm=1.13e-07  autograd_loglik=1.41e-08  autograd_alpha_norm=1.10e-07  autograd_mu_norm=1.73e-07  autograd_gamma=7.25e-07  autograd_gamma_vs_lib=1.42e-05  authors_seq_loglik=1.43e-02  authors_seq_alpha_norm=1.05e-07  authors_seq_mu_norm=2.09e-07  authors_seq_gamma=3.58e-06  authors_seq_gamma_vs_lib=1.29e-05
A/logs/smoke_acc.log:  appd N=100 shift=100000      rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=2  rule_gamma_maxrel=2  loglik=7.60e-08  mu=1.08e-07  alpha=7.92e-06  gamma=5.36e-02  mu_norm=7.57e-08  alpha_norm=1.18e-07  gamma_norm=9.01e-03  mu_ctrl=3.81e-08  alpha_ctrl=1.72e-05  gamma_ctrl=1.96e-07  mu_ctrl_norm=2.39e-08  alpha_ctrl_norm=7.13e-08  gamma_ctrl_norm=1.30e-07  autograd_loglik=7.60e-08  autograd_alpha_norm=1.22e-07  autograd_mu_norm=7.57e-08  autograd_gamma=6.33e-07  autograd_gamma_vs_lib=5.36e-02  authors_seq_loglik=1.06e-04  authors_seq_alpha_norm=1.01e-07  authors_seq_mu_norm=7.57e-08  authors_seq_gamma=5.03e-02  authors_seq_gamma_vs_lib=2.11e-02
A/logs/smoke_acc.log:  appd N=1000 shift=0          rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=1.00e-07  mu=2.42e-03  alpha=2.63e-05  gamma=2.41e-05  mu_norm=6.39e-07  alpha_norm=1.81e-07  gamma_norm=7.72e-06  mu_ctrl=1.89e-03  alpha_ctrl=2.50e-05  gamma_ctrl=6.78e-07  mu_ctrl_norm=5.60e-07  alpha_ctrl_norm=1.42e-07  gamma_ctrl_norm=3.70e-07  autograd_loglik=1.00e-07  autograd_alpha_norm=1.84e-07  autograd_mu_norm=3.03e-07  autograd_gamma=1.14e-06  autograd_gamma_vs_lib=2.44e-05  authors_seq_loglik=2.27e-04  authors_seq_alpha_norm=1.72e-07  authors_seq_mu_norm=6.39e-07  authors_seq_gamma=1.66e-05  authors_seq_gamma_vs_lib=2.67e-05
A/logs/smoke_acc.log:  appd N=1000 shift=100000     rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=2  rule_gamma_maxrel=2  loglik=7.32e-08  mu=1.22e-07  alpha=1.37e-05  gamma=1.11e-02  mu_norm=9.21e-08  alpha_norm=1.73e-07  gamma_norm=2.48e-03  mu_ctrl=3.70e-08  alpha_ctrl=1.07e-05  gamma_ctrl=7.25e-07  mu_ctrl_norm=2.59e-08  alpha_ctrl_norm=1.29e-07  gamma_ctrl_norm=6.73e-07  autograd_loglik=7.32e-08  autograd_alpha_norm=1.77e-07  autograd_mu_norm=9.21e-08  autograd_gamma=8.04e-07  autograd_gamma_vs_lib=1.11e-02  authors_seq_loglik=1.47e-05  authors_seq_alpha_norm=1.70e-07  authors_seq_mu_norm=9.21e-08  authors_seq_gamma=5.81e-03  authors_seq_gamma_vs_lib=6.21e-03
A/logs/smoke_acc.log:  authors N=100 shift=0        rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=8.68e-08  mu=1.74e-07  alpha=4.11e-06  gamma=2.12e-07  mu_norm=1.36e-07  alpha_norm=1.79e-07  gamma_norm=2.12e-07  mu_ctrl=3.72e-08  alpha_ctrl=1.02e-05  gamma_ctrl=1.55e-07  mu_ctrl_norm=2.34e-08  alpha_ctrl_norm=1.41e-07  gamma_ctrl_norm=1.55e-07  autograd_loglik=8.68e-08  autograd_alpha_norm=1.85e-07  autograd_mu_norm=1.36e-07  autograd_gamma=2.06e-07  autograd_gamma_vs_lib=4.18e-07  authors_seq_loglik=4.51e-06  authors_seq_alpha_norm=2.16e-07  authors_seq_mu_norm=1.36e-07  authors_seq_gamma=3.51e-07  authors_seq_gamma_vs_lib=3.59e-07
A/logs/smoke_acc.log:  authors N=1000 shift=0       rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=3.10e-08  mu=2.26e-07  alpha=8.55e-07  gamma=4.21e-07  mu_norm=2.10e-07  alpha_norm=2.96e-07  gamma_norm=4.21e-07  mu_ctrl=3.99e-08  alpha_ctrl=8.00e-07  gamma_ctrl=1.23e-06  mu_ctrl_norm=2.58e-08  alpha_ctrl_norm=2.22e-07  gamma_ctrl_norm=1.23e-06  autograd_loglik=3.10e-08  autograd_alpha_norm=3.35e-07  autograd_mu_norm=2.10e-07  autograd_gamma=3.46e-07  autograd_gamma_vs_lib=7.67e-07  authors_seq_loglik=2.06e-07  authors_seq_alpha_norm=3.13e-07  authors_seq_mu_norm=2.10e-07  authors_seq_gamma=4.54e-06  authors_seq_gamma_vs_lib=4.12e-06
```
## A/logs/smoke_acc.log (last 10)
```
  authors' simulate(): N=1000 T=1e+05 last event 292.9 in 0s
[authors] N=1000 seed=0 shift=0 T=1e+05: worst over 2 epochs  loglik=3.10e-08  mu=2.26e-07  alpha=8.55e-07  gamma=4.21e-07  mu_norm=2.10e-07  alpha_norm=2.96e-07  gamma_norm=4.21e-07  mu_ctrl=3.99e-08  alpha_ctrl=8.00e-07  gamma_ctrl=1.23e-06  mu_ctrl_norm=2.58e-08  alpha_ctrl_norm=2.22e-07  gamma_ctrl_norm=1.23e-06  autograd_loglik=3.10e-08  autograd_alpha_norm=3.35e-07  autograd_mu_norm=2.10e-07  autograd_gamma=3.46e-07  autograd_gamma_vs_lib=7.67e-07  authors_seq_loglik=2.06e-07  authors_seq_alpha_norm=3.13e-07  authors_seq_mu_norm=2.10e-07  authors_seq_gamma=4.54e-06  authors_seq_gamma_vs_lib=4.12e-06
SUMMARY worst over seeds x epochs (Appendix D bounds: intensity 1e-5, gradients 1e-4); rule_* = number of rows where the library error exceeds 1e-4 while my float32 control at the same iterate stays below 1e-4
  appd N=100 shift=0           rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=1.41e-08  mu=1.16e-04  alpha=1.12e-05  gamma=1.42e-05  mu_norm=1.75e-07  alpha_norm=1.17e-07  gamma_norm=3.29e-06  mu_ctrl=9.33e-06  alpha_ctrl=1.64e-05  gamma_ctrl=1.68e-07  mu_ctrl_norm=1.09e-07  alpha_ctrl_norm=6.95e-08  gamma_ctrl_norm=1.13e-07  autograd_loglik=1.41e-08  autograd_alpha_norm=1.10e-07  autograd_mu_norm=1.73e-07  autograd_gamma=7.25e-07  autograd_gamma_vs_lib=1.42e-05  authors_seq_loglik=1.43e-02  authors_seq_alpha_norm=1.05e-07  authors_seq_mu_norm=2.09e-07  authors_seq_gamma=3.58e-06  authors_seq_gamma_vs_lib=1.29e-05
  appd N=100 shift=100000      rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=2  rule_gamma_maxrel=2  loglik=7.60e-08  mu=1.08e-07  alpha=7.92e-06  gamma=5.36e-02  mu_norm=7.57e-08  alpha_norm=1.18e-07  gamma_norm=9.01e-03  mu_ctrl=3.81e-08  alpha_ctrl=1.72e-05  gamma_ctrl=1.96e-07  mu_ctrl_norm=2.39e-08  alpha_ctrl_norm=7.13e-08  gamma_ctrl_norm=1.30e-07  autograd_loglik=7.60e-08  autograd_alpha_norm=1.22e-07  autograd_mu_norm=7.57e-08  autograd_gamma=6.33e-07  autograd_gamma_vs_lib=5.36e-02  authors_seq_loglik=1.06e-04  authors_seq_alpha_norm=1.01e-07  authors_seq_mu_norm=7.57e-08  authors_seq_gamma=5.03e-02  authors_seq_gamma_vs_lib=2.11e-02
  appd N=1000 shift=0          rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=1.00e-07  mu=2.42e-03  alpha=2.63e-05  gamma=2.41e-05  mu_norm=6.39e-07  alpha_norm=1.81e-07  gamma_norm=7.72e-06  mu_ctrl=1.89e-03  alpha_ctrl=2.50e-05  gamma_ctrl=6.78e-07  mu_ctrl_norm=5.60e-07  alpha_ctrl_norm=1.42e-07  gamma_ctrl_norm=3.70e-07  autograd_loglik=1.00e-07  autograd_alpha_norm=1.84e-07  autograd_mu_norm=3.03e-07  autograd_gamma=1.14e-06  autograd_gamma_vs_lib=2.44e-05  authors_seq_loglik=2.27e-04  authors_seq_alpha_norm=1.72e-07  authors_seq_mu_norm=6.39e-07  authors_seq_gamma=1.66e-05  authors_seq_gamma_vs_lib=2.67e-05
  appd N=1000 shift=100000     rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=2  rule_gamma_maxrel=2  loglik=7.32e-08  mu=1.22e-07  alpha=1.37e-05  gamma=1.11e-02  mu_norm=9.21e-08  alpha_norm=1.73e-07  gamma_norm=2.48e-03  mu_ctrl=3.70e-08  alpha_ctrl=1.07e-05  gamma_ctrl=7.25e-07  mu_ctrl_norm=2.59e-08  alpha_ctrl_norm=1.29e-07  gamma_ctrl_norm=6.73e-07  autograd_loglik=7.32e-08  autograd_alpha_norm=1.77e-07  autograd_mu_norm=9.21e-08  autograd_gamma=8.04e-07  autograd_gamma_vs_lib=1.11e-02  authors_seq_loglik=1.47e-05  authors_seq_alpha_norm=1.70e-07  authors_seq_mu_norm=9.21e-08  authors_seq_gamma=5.81e-03  authors_seq_gamma_vs_lib=6.21e-03
  authors N=100 shift=0        rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=8.68e-08  mu=1.74e-07  alpha=4.11e-06  gamma=2.12e-07  mu_norm=1.36e-07  alpha_norm=1.79e-07  gamma_norm=2.12e-07  mu_ctrl=3.72e-08  alpha_ctrl=1.02e-05  gamma_ctrl=1.55e-07  mu_ctrl_norm=2.34e-08  alpha_ctrl_norm=1.41e-07  gamma_ctrl_norm=1.55e-07  autograd_loglik=8.68e-08  autograd_alpha_norm=1.85e-07  autograd_mu_norm=1.36e-07  autograd_gamma=2.06e-07  autograd_gamma_vs_lib=4.18e-07  authors_seq_loglik=4.51e-06  authors_seq_alpha_norm=2.16e-07  authors_seq_mu_norm=1.36e-07  authors_seq_gamma=3.51e-07  authors_seq_gamma_vs_lib=3.59e-07
  authors N=1000 shift=0       rows=2 errors=0 rule_mu_norm=0  rule_alpha_norm=0  rule_gamma_norm=0  rule_gamma_maxrel=0  loglik=3.10e-08  mu=2.26e-07  alpha=8.55e-07  gamma=4.21e-07  mu_norm=2.10e-07  alpha_norm=2.96e-07  gamma_norm=4.21e-07  mu_ctrl=3.99e-08  alpha_ctrl=8.00e-07  gamma_ctrl=1.23e-06  mu_ctrl_norm=2.58e-08  alpha_ctrl_norm=2.22e-07  gamma_ctrl_norm=1.23e-06  autograd_loglik=3.10e-08  autograd_alpha_norm=3.35e-07  autograd_mu_norm=2.10e-07  autograd_gamma=3.46e-07  autograd_gamma_vs_lib=7.67e-07  authors_seq_loglik=2.06e-07  authors_seq_alpha_norm=3.13e-07  authors_seq_mu_norm=2.10e-07  authors_seq_gamma=4.54e-06  authors_seq_gamma_vs_lib=4.12e-06
DONE accuracy
```
## A/logs/smoke_mem.log (last 10)
```
   3,
   6,
   6
  ]
 }
}
Resetting CUDA peak memory stats, device was "cuda:0"
MEMORY_ROW {"N": 4000000, "M": 1000, "K": 3, "batch": 16384, "cap_fraction": 0.050455932667937506, "cap_gib": 3.9999999999999996, "allocated_before_fit_gib": 0.05715036392211914, "ok": true, "oom": false, "peak_allocated_gib": 1.6216201782226562, "peak_reserved_gib": 1.84765625, "epoch_s": [5.955226420000031, 5.7881130220000045, 5.786994632999949], "losses": [568.2354736328125, 596.283447265625, 631.7982788085938], "lib_peak_gib": 1.6216201782226562, "near_cap": false}
DONE memory_one
DONE memory
```
## A/logs/smoke_probe.log (last 10)
```
   6
  ],
  "_inv_alpha": [
   3,
   6,
   6
  ]
 }
}
DONE probe
```
## A/logs/smoke_tim.log (last 10)
```
SUMMARY (median s/epoch)
  gpu_vm N=16384 lib_manual_gpu_blelloch              0.0292
  gpu_vm N=16384 lib_manual_gpu_hillis_steele         0.0446
  gpu_vm N=16384 lib_autograd_gpu                     0.1178
  gpu_vm N=16384 lib_fit_gpu                          0.0258
  gpu_vm N=16384 my_cpu_float32_1thread               0.0527
  gpu_vm N=16384 my_cpu_float32_allthreads            0.0623
  gpu_vm N=512 authors_sequential_cpu_1threads      0.1682
  gpu_vm N=512 authors_sequential_cpu_16threads     0.1416
DONE timing
```
## B/logs/smoke_cpu.log (last 10)
```
  authors_sequential_cpu N=512 threads=1: 0.21 s/epoch
  authors_sequential_cpu N=512 threads=31: 0.20 s/epoch
SUMMARY (median s/epoch)
  cpu_vm N=16384 lib_manual_cpu_blelloch              1.4320
  cpu_vm N=16384 lib_manual_cpu_hillis_steele         3.3409
  cpu_vm N=16384 my_cpu_float32_1thread               0.0376
  cpu_vm N=16384 my_cpu_float32_allthreads            0.0835
  cpu_vm N=512 authors_sequential_cpu_1threads      0.2129
  cpu_vm N=512 authors_sequential_cpu_31threads     0.2030
DONE cpu
```
## B/logs/smoke_cpu_attempt2_novenv.log (last 10)
```
timeout: failed to run command 'python': No such file or directory
```
## harness fixes
no harness fixes
## VM B memory monitor (last 10)
```
22:03:08
Mem:           32768        3570       29197           0         138       29197
22:03:28
Mem:           32768       14446       18321           0         138       18321
22:03:48
Mem:           32768        1002       31765           0         138       31765
22:04:08
Mem:           32768        1035       31732           0         138       31732
22:04:09
Mem:           32768        1035       31732           0         138       31732
```
## versions
```
numba==0.61.2
numpy==2.2.6
scipy==1.15.3
torch==2.7.1+cu128
numba==0.61.2
numpy==2.2.6
scipy==1.15.3
torch==2.7.1+cpu
A/results/lscpu_modal.txt:Model name:          unknown
B/results/lscpu_vm.txt:Model name:          unknown
16
31
```

## Delivery
- VM A tarball h3_modal.tgz sha256 9dd2ad4a73066e4d98a53fa28f0092d935c2e60af1672cd6b7bf8e646afda55f (artifact ca8c7ad2-9d3f-458f-85b6-f7f8031334a8)
- VM B tarball h3_vm.tgz sha256 f17502e4bde35c6f87f206e788292f971f7fef2eb3d8de0855dbd97be95c19fb (artifact 7783ab15-4976-415b-b4d8-270018e75010)
- Both VMs VM_STATE_DELETED (A 2026-12-13T21:40:25Z, B 22:08:24Z UTC). Est. cost: A 1.70 h x $4.4675 = ~$7.6, B 2.17 h x $0.9922 = ~$2.15, total ~$9.7.
