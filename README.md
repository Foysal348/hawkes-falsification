# Falsification: Hawkes processes on GPU (arXiv 2604.01342)

**Verdict: the claim card's falsification criterion is met for the commit the card pins (7ec4349), on all three clauses.**
This is a verdict on the card and on that release, not on every later version of the code. In detail:
- **Scaling: strong.** At N = 2^25 ≈ 3.4×10^7 (the card's size) the pinned library makes a single 125 GiB allocation, above the 80 GiB bound by itself.
- **γ-gradient accuracy: strong for the pinned release.** Error up to 7.0e-4 against the card's 1e-4 bound. It disappears after the authors' fix (858dc43, 2 Nov 2026). That fix predates the paper's v3 (7 Nov 2026), which is the version that has Appendix D, so the v3 accuracy figures were plausibly produced with fixed code.
- **Speed: weak to moderate, and only against the card's wording.** The card's criterion asks for ≥10x over "a well-implemented sequential recurrence on a multicore CPU"; I measure 9.3x and 8.3x against a 16-core compiled recurrence, 7–17% below the bar. The paper itself compares against a sequential recurrence that does not parallelise across its 64 cores; against my single-thread recurrence the GPU is 69–75x faster, so the paper's "orders of magnitude" against its own baseline is not contradicted.

Later commits fix the scaling and γ problems: HEAD with the CUB scan passes the scaling clause and the γ check, and is 16–19x faster than my 16-core CPU.

## Results (1x H200, 16 vCPU; run 2, `lor_runs/run2/`)

**1. Speed** (hub-and-spoke, M = 1000, K = 3; median s/epoch over epochs 6–25; `results/*/timing_rows.json`)

| N | library GPU, manual grads (7ec4349) | my multicore CPU (16 threads) | **speed-up** | my 1-thread CPU | HEAD + CUB GPU | HEAD + CUB speed-up |
|---|---|---|---|---|---|---|
| 131072 | 0.0867 | 0.8026 | **9.3x** | 6.50 (75x) | 0.0373 | 18.9x |
| 262144 | 0.1877 | 1.5643 | **8.3x** | 12.97 (69x) | 0.0854 | 16.2x |

- Below 10x at both N, which is my decision rule. The card's "about 100x" (read off the paper's Figure 2) is close to what the GPU gets against a **single** CPU thread (69–75x).
- The authors' own CPU baseline, a per-event Python loop, takes 20.0 s/epoch at N = 65536, i.e. 462x slower than the GPU and 51x slower than my multicore recurrence.
- Manual vs autograd scan at N = 524288: 5.7x at 7ec4349 (card, from Figure 2: about 7x), 13.3x at HEAD + CUB. The autograd arm is my construction: the library's `nll` with its scan wrapped so PyTorch autograd runs through it (`hawkes_lib_bench.py` `time_library`), not a library mode.
- Hardware. The paper used an A100 80GB and a 64-core Xeon Platinum 8580. I used an H200 and 16 vCPUs of a 4th-generation Xeon (Sapphire Rapids, CPU family 6 model 143; the VM hides the model name, `results/lscpu.txt`). The faster GPU favours the library; the smaller CPU favours the library too. Both push the speed-up up, so a 9.3x on this hardware is not expected to rise on the paper's hardware.
- Repeats. GPU arms: median of epochs 6–25. CPU arms: 3 timed epochs (spread 0.8021–0.8044 s at N = 131072, `logs/timing_7ec4349.log`). One VM; the 9.3x is 7% below the bar, larger than the measured spread but not by a wide margin.

**2. Scaling** (`results/7ec4349/memory_rows.json`, `logs/memory_7ec4349.log`)
- At 7ec4349, `nll(seq, batch_size=2^19)` runs out of memory at N = 2^24 and at N = 2^25. This is the call the library's `fit()` makes on every step (`hawkes_base.py` line 269 at 7ec4349: `self.nll(seq, batch_size=fit_config.batch_size)`; `FitConfig.batch_size` is documented as "Size of each batch during fitting").
  - It tried to allocate 62.5 GiB (N = 2^24) and 125 GiB (N = 2^25) in one request on a 140 GiB H200. The 125 GiB request alone exceeds the card's 80 GiB, so the N = 2^25 failure does not depend on what else was in memory. (At N = 2^24 the same process already held 78.9 GiB; I do not use 2^24 for the verdict.)
  - Cause: before any batching, `mu_at_events` materializes the full N × M base-intensity matrix (`poisson.py` `mu()`: `expand(N, -1) * active_mask`).
- With batch < N (the documented batching option), the same commit also crashes at N = 10^6 (`RuntimeError: size of tensor a (1000000) must match ... (524288)` in `intensity_at_events`).
- HEAD + CUB fits N = 2^25 ≈ 3.4×10^7 at 26.0 GiB peak, 10.8 s/epoch.

**3. Accuracy** (Appendix D protocol; plain columns = library vs my float64 recurrence on the same float32 times; `results/*/accuracy_rows.json`)

| N | 7ec4349 (pinned), epoch 0, 5 seeds | 7ec4349, worst over 10 epochs × 5 seeds | 858dc43 (γ fix), worst | HEAD, worst | HEAD + CUB, worst | a correct float32 recurrence (control, epoch-0 point) |
|---|---|---|---|---|---|---|
| 10^2 | 2.0e-6 – 5.0e-6 | **1.7e-4** | 3.6e-6 | 2.8e-6 | 2.7e-6 | — |
| 10^3 | 1.1e-5 – 4.4e-5 | 8.3e-5 | 6.0e-7 | 4.5e-7 | 4.4e-7 | — |
| 10^4 | 3.1e-5 – 6.5e-5 | **2.1e-4** | 3.2e-7 | 3.9e-7 | 3.3e-7 | 1.6e-6 |
| 10^5 | **1.1e-4 – 2.7e-4** | **7.0e-4** | 3.3e-7 | 2.9e-7 | 2.8e-7 | 3.6e-6 |
| 10^6 | crashes (see 2.) | crashes | 3.7e-7 | 4.6e-7 | 4.7e-7 | — |

- At 7ec4349 the γ-gradient exceeds the 1e-4 bound at 3 of the 4 N tested (not at N = 10^3), worst 7.0e-4 at N = 10^5, and already at epoch 0 (far from the optimum) at N = 10^5. This is the absolute-time form of the γ-gradient that the authors replaced in 858dc43 ("gamma grad fix").
- Intensities (≤ 3.6e-7) and the log-likelihood (≤ 1.5e-7) are within bounds at every commit.
- Time-shift test (all times + 1e5, extra evidence only): at 7ec4349 the γ error reaches 9.5e-1 (N = 100), 1.7e-2, 6.0e-3 and 3.5e-3 (N = 10^3 … 10^5); `results/7ec4349/accuracy_rows.json`, rows with shift ≠ 0.
- Which code the paper used. The paper names no commit, only the repository. Commit dates: 7ec4349 30 Oct 2026, 858dc43 ("gamma grad fix") 2 Nov 2026, 52b7bbf 26 Nov 2026. arXiv versions: v1 1 Apr, v2 5 May, v3 7 Nov 2026. The pinned commit comes from the claim card. The v3 accuracy appendix may have used the fixed code.

**Deviation from my written accuracy rule, stated openly.**
- Read literally, my rule ("any gradient error above 1e-4") also triggers on the μ- and α-gradients at every commit, including the fixed ones.
- I do not count those. Near the optimum those gradients approach zero, and the max-relative metric explodes even for a correct float32 implementation.
- `falsify/control_fp32.py` shows this with my validated recurrence (`lor_runs/run2/control_fp32_output.txt`):
  - at N = 10^5, μ 1.4e-3 and α 1.4e-1 near the optimum, against 1.2e-5 and 1.0e-5 far from it;
  - γ stays ≤ 1e-5 in both cases.
- The accuracy verdict therefore rests on γ alone, which fails at epoch 0 and passes after the fix.

## Caveats
- **CPU size.** The CPU arm had 16 vCPUs, not the paper's 64. This makes the speed clause harder to falsify, not easier.
- **Versions.** Python, torch, CUDA and numba versions are in `results/pip_freeze_base.txt` and `results/nvidia_smi_start.txt`; the installed package reports version 0.1.0 at every commit, so commits are identified by hash (`logs/install_*.log`).
- **Simulation parameters.** The paper does not give the simulation parameters. I used γ = 1.5, one hub row of 0.1, and base rates 0.1/0.01 (see `hawkes_sim.py`). Timing does not depend on them (O(N·M·K) work per epoch); accuracy can, which is why I also report the time-shift and control columns.
- **Scaling run.** The scaling test uses M = 1000, the Figure 2 setting.
- **Missing pinned-commit summary.** The 7ec4349 accuracy summary file was not written because of the N = 10^6 crash. Its per-row data for N ≤ 10^5 is in `results/7ec4349/accuracy_rows.json`.

I tested the three clauses of the claim card (its numbers are read off the paper's Figure 2 and Appendix D) with the authors' library HawkesTorch:

1. about 100x speed-up of the GPU prefix scan over the sequential recurrence on a 64-core CPU (and about 7x over autograd);
2. fitting sequences of N ≈ 3.4e7 events within 80 GiB;
3. intensities and gradients equal to the sequential recurrence up to float32 round-off (Appendix D: below 1e-5 for intensities, 1e-4 for gradients).

The library is tested at the commit pinned by the claim card (7ec4349), at the gamma-gradient fix (858dc43) and at
HEAD (52b7bbf, with and without its CUB scan). The comparison point is my own float64 reference
(`falsify/hawkes_ref.py`), validated by `falsify/test_hawkes_ref.py` against float64 autograd and finite differences.

## Layout

```
falsify/hawkes_ref.py        float64 reference + compiled float32 CPU baselines (1 thread and multicore)
falsify/hawkes_sim.py        fast exact Hawkes simulation (Ogata thinning, numba)
falsify/hawkes_lib_bench.py  probe / accuracy / timing / memory modes against the installed library commit
                             (run 2 used sha256 172d6909…; the current file only adds the _norm and _ctrl accuracy columns)
falsify/test_hawkes_ref.py   validation of the reference
falsify/run_lor.sh           the full GPU-VM run
falsify/control_fp32.py      control for the accuracy metric (float32 vs float64 of my recurrence)
results/, logs/              run 2 output (verbatim, from hawkes_results.tgz)
lor_runs/                    the cloud agent's reports and tarballs; run 1 failed (my venv bug, see NOTE.md)
docs/LOR_PROMPT_H1.txt       the exact prompt given to the Lor VM agent
```


## Decision rule

Timing, stated exactly. Run 2 started on the Lor VM at 16:37:09Z (`logs/run_all.log` line 1). I committed this rule at 17:10:45Z and pushed it at 17:11:09Z, while run 2 was still running. I had not seen any output: I received the results when the run ended (17:18:11Z) and the report was handed to me. But a timestamp after the run started cannot prove that, so treat this as a rule written during the run, not as a verifiable pre-registration. The code was frozen before the run: `results/sha256_scripts.txt` (hashes written on the VM) matches the scripts in commit bf7a6c2.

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
