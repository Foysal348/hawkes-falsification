# Falsification: Hawkes processes on GPU (arXiv 2604.01342)

Work in progress. I am testing three claims of the paper with the authors' library HawkesTorch:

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
docs/LOR_PROMPT_H1.txt       the exact prompt given to the Lor VM agent
```

Results, verdict and their strength will be added after the H200 run finishes.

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
