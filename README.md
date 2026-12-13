# Falsification: Hawkes processes on GPU (arXiv 2604.01342)

**Verdict: FALSIFIED** for the commit the claim card pins (7ec4349), on all three clauses of the card's criterion.
Evidence strength:
- **strong** for scaling (out of memory at N = 2^24) and for gradient accuracy (γ-gradient error up to 7e-4 against a 1e-4 bound, disappearing after the authors' later fix);
- **moderate** for speed (8.3x and 9.3x against a 10x bar, on a 16-core CPU baseline).

Later commits fix most of it: HEAD with the CUB scan passes all three clauses. That is reported below too, but the card is about the released (pinned) version.

## Results (1x H200, 16 vCPU; run 2, `lor_runs/run2/`)

**1. Speed** (hub-and-spoke, M = 1000, K = 3; median s/epoch over epochs 6–25; `results/*/timing_rows.json`)

| N | library GPU, manual grads (7ec4349) | my multicore CPU (16 threads) | **speed-up** | my 1-thread CPU | HEAD + CUB GPU | HEAD + CUB speed-up |
|---|---|---|---|---|---|---|
| 131072 | 0.0867 | 0.8026 | **9.3x** | 6.50 (75x) | 0.0373 | 18.9x |
| 262144 | 0.1877 | 1.5643 | **8.3x** | 12.97 (69x) | 0.0854 | 16.2x |

- Below 10x at both N, which is the pre-registered rule. The paper's ~100x is close to what the GPU gets against a **single** CPU thread (69–75x).
- The authors' own CPU baseline, a per-event Python loop, takes 20.0 s/epoch at N = 65536, i.e. 462x slower than the GPU and 51x slower than my multicore recurrence.
- Manual vs autograd scan at N = 524288: 5.7x at 7ec4349 (paper: ~7x), 13.3x at HEAD + CUB.
- The paper's CPU had 64 cores; this VM had 16. More cores would make the CPU baseline faster and the speed-up smaller still.

**2. Scaling** (`results/7ec4349/memory_rows.json`, `logs/memory_7ec4349.log`)
- At 7ec4349, `nll(seq, batch_size=2^19)`, the call the library's own `fit()` makes, runs out of memory at N = 2^24 and at N = 2^25.
  - It tried to allocate 62.5 GiB and 125 GiB on a 140 GiB H200.
  - Cause: before any batching, `mu_at_events` materializes the full N × M base-intensity matrix (`poisson.py` `mu()`: `expand(N, -1) * active_mask`).
- With batch < N, the same commit also crashes at N = 10^6 (`RuntimeError: size of tensor a (1000000) must match ... (524288)` in `intensity_at_events`).
- HEAD + CUB fits N = 2^25 ≈ 3.4×10^7 at 26.0 GiB peak, 10.8 s/epoch.

**3. Accuracy** (Appendix D protocol; plain columns = library vs my float64 recurrence on the same float32 times; `results/*/accuracy_rows.json`)

| N | 7ec4349 (pinned), epoch 0, 5 seeds | 7ec4349, worst over 10 epochs × 5 seeds | 858dc43 (γ fix), worst | HEAD, worst | HEAD + CUB, worst | a correct float32 recurrence (control, epoch-0 point) |
|---|---|---|---|---|---|---|
| 10^2 | 2.0e-6 – 5.0e-6 | **1.7e-4** | 3.6e-6 | 2.8e-6 | 2.7e-6 | — |
| 10^4 | 3.1e-5 – 6.5e-5 | **2.1e-4** | 3.2e-7 | 3.9e-7 | 3.3e-7 | 1.6e-6 |
| 10^5 | **1.1e-4 – 2.7e-4** | **7.0e-4** | 3.3e-7 | 2.9e-7 | 2.8e-7 | 3.6e-6 |
| 10^6 | crashes (see 2.) | crashes | 3.7e-7 | 4.6e-7 | 4.7e-7 | — |

- At 7ec4349 the γ-gradient exceeds the 1e-4 bound at every N tested, and already at epoch 0 (far from the optimum) at N = 10^5. Its error grows with N. This is the absolute-time form of the γ-gradient that the authors replaced in 858dc43 ("gamma grad fix").
- Intensities (≤ 3.6e-7) and the log-likelihood (≤ 1.5e-7) are within bounds at every commit.

**Deviation from my pre-registered accuracy rule, stated openly.**
- Read literally, my rule ("any gradient error above 1e-4") also triggers on the μ- and α-gradients at every commit, including the fixed ones.
- I do not count those. Near the optimum those gradients approach zero, and the max-relative metric explodes even for a correct float32 implementation.
- `falsify/control_fp32.py` shows this with my validated recurrence (`lor_runs/run2/control_fp32_output.txt`):
  - at N = 10^5, μ 1.4e-3 and α 1.4e-1 near the optimum, against 1.2e-5 and 1.0e-5 far from it;
  - γ stays ≤ 1e-5 in both cases.
- The accuracy verdict therefore rests on γ alone, which fails at epoch 0 and passes after the fix.

## Caveats
- **CPU size.** The CPU arm had 16 vCPUs, not the paper's 64. This makes the speed clause harder to falsify, not easier.
- **Simulation parameters.** The paper does not give the simulation parameters. I used γ = 1.5, one hub row of 0.1, and base rates 0.1/0.01 (see `hawkes_sim.py`). Timing does not depend on them (O(N·M·K) work per epoch).
- **Scaling run.** The scaling test uses M = 1000, the Figure 2 setting.
- **Missing pinned-commit summary.** The 7ec4349 accuracy summary file was not written because of the N = 10^6 crash. Its per-row data for N ≤ 10^5 is in `results/7ec4349/accuracy_rows.json`.

I tested three claims of the paper with the authors' library HawkesTorch:

1. about 100x speed-up of the GPU prefix scan over a sequential CPU recurrence (and about 7x over autograd);
2. fitting sequences of N ≈ 3.4e7 events within 80 GiB;
3. intensities and gradients equal to the exact values up to float32 round-off.

The library is tested at the commit pinned by the claim card (7ec4349), at the gamma-gradient fix (858dc43) and at
HEAD (52b7bbf, with and without its CUB scan). The comparison point is my own float64 reference
(`falsify/hawkes_ref.py`), validated by `falsify/test_hawkes_ref.py` against float64 autograd and finite differences.

## Layout

```
falsify/hawkes_ref.py        float64 reference + compiled float32 CPU baselines (1 thread and multicore)
falsify/hawkes_sim.py        fast exact Hawkes simulation (Ogata thinning, numba)
falsify/hawkes_lib_bench.py  probe / accuracy / timing / memory modes against the installed library commit
falsify/test_hawkes_ref.py   validation of the reference
falsify/run_lor.sh           the full GPU-VM run
falsify/control_fp32.py      control for the accuracy metric (float32 vs float64 of my recurrence)
results/, logs/              run 2 output (verbatim, from hawkes_results.tgz)
lor_runs/                    the cloud agent's reports and tarballs; run 1 failed (my venv bug, see NOTE.md)
docs/LOR_PROMPT_H1.txt       the exact prompt given to the Lor VM agent
```


## Decision rule (written and committed before I saw any result of the H200 run)

Claim card criterion: *"the prefix-scan method is less than about 10x faster per epoch than a well-implemented
sequential recurrence on a multicore CPU at N ≈ 10^5 to 3×10^5. A refutation also holds if the method fails to fit
N ≳ 10^7 events with bounded memory, or if its intensities or gradients differ from the sequential recurrence by more
than float32 round-off (... below 10^-5 for intensities and below 10^-4 for gradients)."*

How I apply it, fixed in advance. The verdict is for the commit the card pins (7ec4349). The other commits (858dc43,
the gamma-gradient fix, and HEAD 52b7bbf with and without CUB) are reported next to it, but they do not decide it.

1. **Speed.** I take the median epoch time over epochs 6–25 (`hawkes_lib_bench.py --mode timing`).
   - Speed-up = `numba_parallel_allthreads` divided by the fastest `lib_manual_gpu_*` arm, both measured on the same VM.
   - **FALSIFIED (speed)** if the speed-up is below 10 at both N = 131072 and N = 262144.
   - The CPU has fewer cores than the paper's 64. That makes my CPU baseline slower than the paper's, so it favors the GPU method.
2. **Scaling.** **FALSIFIED (scaling)** if the library (manual gradients, batch 2^19) errors out, runs out of memory, or peaks above 80 GiB at N = 2^25 ≈ 3.4×10^7 (`--mode memory`).
3. **Accuracy.** I take the worst error over 5 seeds × 10 epochs and over N = 10^2…10^6, with no time shift.
   - The comparison uses the "plain" columns: the library against my float64 recurrence, both fed the same float32-rounded times. This isolates the library's own arithmetic.
   - **FALSIFIED (accuracy)** if the intensity error exceeds 1e-5, or any gradient error (mu, alpha, gamma) exceeds 1e-4.
   - The end-to-end columns, the N = 10^7 run and the time-shift test are reported as extra evidence, not as the deciding test.
4. If none of the three triggers, the verdict is NOT FALSIFIED. If a step fails for a reason that is not the library's fault, that clause is INCONCLUSIVE.
