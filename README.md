# Falsification: Hawkes processes on GPU (arXiv 2604.01342)

**Run 3 verdict, for the paper-time code (ae72972, A100 80GB as in the paper).** Each clause is judged by the rules I committed before the run (section "Run 3" below):
- **Speed: FALSIFIED, strong.** On the GPU, the library is *slower* than my multicore CPU recurrence: 0.28x at N = 131072 and 0.21x at N = 262144. The rule requires at least 10x.
- **Scaling: NOT falsified.** `fit()` runs at N = 2^25 and at N = 2^26 with a 47.07 GiB peak; the paper reports 47.31 GiB. The out-of-memory error I found at 7ec4349 is therefore a later regression.
- **Accuracy: FALSIFIED on my data, moderate.** On my data at shift 0, the γ-gradient exceeds 1e-4 where my float32 control stays below it:
  - at N = 10^5, 44 of 50 rows (max-rel);
  - at N = 10^6, 50 of 50 rows, also in norm (2.4e-3 against the control's 4.0e-5).
  
  On the authors' own simulator setting it passes at every N (0 rows).

**Correction (2026-12-14).** Earlier versions of this README said the claim card pins commit 7ec4349. It does not: the card names no commit. 7ec4349 was the repository HEAD when I screened the paper (30 Oct 2026). The paper-time code is, by the authors' own branch name, `old/paper-version`, commit **ae72972** (8 Dec 2025, before arXiv v1). Run 3 (below, decision rules fixed before it starts) tests ae72972 directly; until its results are in, the verdict below applies to 7ec4349 only.

**Run 2 verdict (commit 7ec4349): the claim card's falsification criterion is met on all three clauses.** This is a verdict on that commit, not on the paper-time code or on later commits. In detail:
- **Scaling: strong.** At N = 2^25 ≈ 3.4×10^7 (the card's size) 7ec4349 makes a single 125 GiB allocation, above the 80 GiB bound by itself.
- **γ-gradient accuracy: strong for 7ec4349.** Error up to 7.0e-4 against the card's 1e-4 bound. It disappears after the authors' fix (858dc43, 2 Nov 2026). That fix predates the paper's v3 (7 Nov 2026), which is the version that has Appendix D, so the v3 accuracy figures were plausibly produced with fixed code.
- **Speed: weak to moderate, and only against the card's wording.** The card's criterion asks for ≥10x over "a well-implemented sequential recurrence on a multicore CPU"; I measure 9.3x and 8.3x against a 16-core compiled recurrence, 7–17% below the bar. The paper itself compares against a sequential recurrence that does not parallelise across its 64 cores; against my single-thread recurrence the GPU is 69–75x faster, so the paper's "orders of magnitude" against its own baseline is not contradicted.

Later commits fix the scaling and γ problems: HEAD with the CUB scan passes the scaling clause and the γ check, and is 16–19x faster than my 16-core CPU.

## Public record on accuracy (OpenReview forum 6yoruSsZzc and arXiv versions)

- In the rebuttal of 28 Jul 2026 (paper-time code), the authors' own table gives the γ-gradient max relative error of the prefix scan against their sequential recurrence as 1.53e-3 at N = 500 and 1.23e-3 at N = 10^4 (M = 10, K = 3). That is above the 1e-4 gradient bound that arXiv v3 (7 Nov 2026, Section 4.4 and Appendix D) later states.
- The authors also wrote there that they give no formal floating-point error bound and would restrict the claim to empirical agreement.
- v3 rewrites the γ gradient in elapsed time (t − t_j), giving as the reason that it avoids subtracting large terms that depend on absolute time. The repository commit with this rewrite is 858dc43 (2 Nov 2026, "gamma grad fix"). ae72972 still uses the absolute-time form.
- So the γ-gradient error I measure at ae72972 under a time shift is the error source the authors themselves later fixed, and their own rebuttal numbers show it was above 1e-4 at the time.
- The speed claim in the authors' 1 Aug 2026 comment is "about a 100× speedup on our hardware". arXiv v3 describes the CPU baseline as given 64 cores but running with no parallelization.

## Run 3: the paper-time code ae72972, decision rules fixed and pushed before the run

Run 3 (`falsify/hawkes_paper_bench.py`, CPU baseline `falsify/hawkes_fast.py` validated by `falsify/test_hawkes_fast.py`) tests HawkesTorch at **ae72972** (`old/paper-version`, the code the paper was written with). GPU: an A100 80GB (the paper's GPU) if available, otherwise an H200 with the CUDA allocator capped at 79 GiB (the usable memory of an A100 80GB). CPU timings on the GPU VM's host and on a separate 31-vCPU CPU VM.

Why a new CPU baseline: my run-2 recurrence decays two dense state vectors at every event and lets them sink into float32 denormals, which are very slow on x86. `hawkes_fast.py` applies the decay lazily (O(M) work per event only for the two dot products and one axpy), flushes values below 1e-30, and parallelises over contiguous time chunks with exact chunk states. It matches my float64 reference to float32 round-off (`test_hawkes_fast.py`) and is about 20x faster than the run-2 code on one thread.

Rules (per clause, for ae72972):
1. **Speed.** Baseline: my compiled multicore float32 recurrence (`fast_par`, all threads), epoch = NLL + all gradients + the fit loop's L1 hinge gradient + an Adam step; library epoch = the fit loop body (nll + L1 penalty + backward + Adam step) with manual gradients, fastest of blelloch / hillis-steele. My hand-written library epoch is cross-checked against the library's own `fit()` loop, timed from its own `epoch_times` (arm `lib_fit_gpu`); the faster of the two library numbers is used. My CPU arm runs Adam on the constrained parameters (clamped positive), the library runs Adam on softplus-raw parameters: the work per epoch is the same, the iterates are not, and only the time per epoch is compared. CPU threads = the CPUs the process may actually use (affinity/cgroup), logged with the numba threading layer. Statistic: median s/epoch (GPU epochs 6–25; CPU epochs 2–10). **FALSIFIED (speed)** if library-GPU is less than 10x faster than the multicore CPU at both N = 131072 and N = 262144, with the CPU measured on the best host available in the run (GPU-VM host or 31-vCPU VM). The multicore CPU time is the faster of my `fast_par` and the authors' own prefix scan run on the CPU with all cores (`lib_manual_cpu_blelloch` / `lib_manual_cpu_hillis_steele`, N ≤ 262144; the paper's Appendix C runs this on 64 cores and says it beats the sequential recurrence). So the verdict does not rest on my CPU code alone. Also reported: 1-thread CPU, the library's autograd mode, and the library's own sequential implementation on the CPU (the paper's baseline).
2. **Scaling.** The library's own `fit()` at N = 2^24, 2^25 and 2^26 (M = 1000, K = 3, batch 2^19, 3 steps; the paper's scaling figure goes to 2^26 with batch 2^19 and reports a 47.31 GiB peak), each in a fresh process, allocator capped at 79 GiB. **FALSIFIED (scaling)** if it fails at N = 2^25 with an out-of-memory error. Any other exception is INCONCLUSIVE under rule 4 (it may be my harness). Peak allocated and peak reserved memory are both recorded, and a run within 2 GiB of the cap is flagged. N = 2^26 is reported against the paper's own 47.31 GiB figure but does not change the verdict on its own. If 2^25 succeeds, the scaling clause is **not** falsified for the paper code, and the 7ec4349 out-of-memory is a later regression; I will state that.
3. **Accuracy.** M = 10, K = 3, 5 seeds × 10 epochs, N = 10^2…10^6 on my data and 10^2…10^5 on the authors' own simulator setting with the authors' initial point. **FALSIFIED (accuracy)** if, at shift 0, some gradient (μ, α or γ) of the library exceeds 1e-4 in the vector-norm relative error, or the γ-gradient exceeds 1e-4 in the per-element max-relative error, in a case where my float32 recurrence at the same iterate stays below 1e-4 in that metric. This is evaluated per row (same data, seed, epoch and iterate) and printed as `rule_*` counts in the SUMMARY; the library, my float64 reference and my float32 control all receive the same float32 T. One failing case is recorded as an error row and does not stop the run. The library's sequential implementation and its autograd mode are reported against the same float64 reference.
4. If a step fails for a reason that is not the library's fault, that clause is INCONCLUSIVE. The overall verdict for ae72972 is stated per clause, with its strength.

## Run 3 results (ae72972; VM A: A100-SXM4-80GB + 16 vCPU, VM B: 31 vCPU; `lor_runs/run3/`)

The harness files are identical to the committed ones (sha256 checked on both VMs), with no harness fixes. `test_hawkes_fast.py` passed on both VMs.

**1. Speed** (median s/epoch, hub-and-spoke M = 1000, K = 3)

| N | library GPU (blelloch; own `fit()` 0.2383 / 0.5073) | best multicore CPU (VM A, 16 threads) | **speed-up** | VM B 31 threads | authors' prefix scan on CPU (VM B, blelloch) |
|---|---|---|---|---|---|
| 131072 | 0.2383 | 0.0848 | **0.28x** | 0.1228 | 8.55 |
| 262144 | 0.5067 | 0.1058 | **0.21x** | 0.1667 | 16.36 |

- At the paper-time code, the library on an A100 is 3.5–4.8x *slower* than a well-implemented multicore CPU recurrence. My single-thread recurrence also beats it: 0.13 s and 0.23 s on VM B.
- The ten CPU epochs are tightly spread: 0.076–0.089 s and 0.101–0.112 s on VM A.
- The authors' own sequential CPU baseline takes 4.6 s/epoch at N = 16384. In the smoke run, the GPU took 0.029 s/epoch at that N, so the GPU is about 160x faster than the paper's baseline, consistent with the authors' "about 100x".
- The paper's speed-up is therefore real against its own non-parallel baseline. It does not survive a good CPU implementation.
- Side note: my single-thread arm on VM A at N = 262144 is bimodal (0.31–0.81 s, probably a noisy neighbour on the host). It does not enter the rule.

**2. Scaling** (`fit()`, batch 2^19, allocator capped at 79 GiB)

| N | ok | peak allocated | peak reserved | s/epoch |
|---|---|---|---|---|
| 2^24 | yes | 45.57 GiB | 56.32 GiB | 33.4 |
| 2^25 | yes | 46.07 GiB | 56.88 GiB | 66.8 |
| 2^26 | yes | 47.07 GiB | 58.01 GiB | 133.4 |

The 2^26 peak matches the paper's 47.31 GiB. The scaling clause holds for the paper code.

**3. Accuracy** (shift 0; `rule_*` = rows where the library exceeds 1e-4 while my float32 control at the same iterate stays below 1e-4; 50 rows = 5 seeds × 10 epochs)

| setting, N | γ max-rel rows | γ norm rows | worst γ max-rel (library / control) | worst γ norm (library / control) |
|---|---|---|---|---|
| my data 10^2 | 2 | 0 | 2.1e-4 / 6.6e-6 | 5.5e-6 / 2.9e-7 |
| my data 10^3 | 0 | 0 | 7.9e-5 / 1.2e-6 | 1.6e-5 / 9.7e-7 |
| my data 10^4 | 11 | 0 | 4.9e-4 / 4.0e-6 | 5.5e-5 / 3.7e-6 |
| my data 10^5 | 44 | 7 | 8.1e-4 / 1.3e-5 | 1.6e-4 / 1.0e-5 |
| my data 10^6 | 50 | 50 | 8.5e-3 / 9.0e-5 | 2.4e-3 / 4.0e-5 |
| authors' setting 10^2–10^5 | 0 | 0 | ≤ 1.3e-5 | ≤ 1.3e-5 |

- μ and α never trigger the rule, in any row.
- With all times shifted by 1e5 (extra evidence only), γ fails in essentially every row at every N. This is the absolute-time form the authors replaced in 858dc43.
- The log-likelihood error is ≤ 1.9e-7 on my data. On the authors' setting it is 8.0e-4 at N = 10^5, identical in the library and in autograd. In float32 at that N, this reflects the size of the likelihood, not the scan.
- Strength is moderate rather than strong: the failure needs my data, or large N, and the authors' own setting passes. Their rebuttal numbers (1.2–1.5e-3 at N = 500 and 10^4) show the same error class.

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

| N | 7ec4349, epoch 0, 5 seeds | 7ec4349, worst over 10 epochs × 5 seeds | 858dc43 (γ fix), worst | HEAD, worst | HEAD + CUB, worst | a correct float32 recurrence (control, epoch-0 point) |
|---|---|---|---|---|---|---|
| 10^2 | 2.0e-6 – 5.0e-6 | **1.7e-4** | 3.6e-6 | 2.8e-6 | 2.7e-6 | — |
| 10^3 | 1.1e-5 – 4.4e-5 | 8.3e-5 | 6.0e-7 | 4.5e-7 | 4.4e-7 | — |
| 10^4 | 3.1e-5 – 6.5e-5 | **2.1e-4** | 3.2e-7 | 3.9e-7 | 3.3e-7 | 1.6e-6 |
| 10^5 | **1.1e-4 – 2.7e-4** | **7.0e-4** | 3.3e-7 | 2.9e-7 | 2.8e-7 | 3.6e-6 |
| 10^6 | crashes (see 2.) | crashes | 3.7e-7 | 4.6e-7 | 4.7e-7 | — |

- At 7ec4349 the γ-gradient exceeds the 1e-4 bound at 3 of the 4 N tested (not at N = 10^3), worst 7.0e-4 at N = 10^5, and already at epoch 0 (far from the optimum) at N = 10^5. This is the absolute-time form of the γ-gradient that the authors replaced in 858dc43 ("gamma grad fix").
- Intensities (≤ 3.6e-7) and the log-likelihood (≤ 1.5e-7) are within bounds at every commit.
- Time-shift test (all times + 1e5, extra evidence only): at 7ec4349 the γ error reaches 9.5e-1 (N = 100), 1.7e-2, 6.0e-3 and 3.5e-3 (N = 10^3 … 10^5); `results/7ec4349/accuracy_rows.json`, rows with shift ≠ 0.
- Which code the paper used. The paper names no commit, only the repository. Commit dates: 7ec4349 30 Oct 2026, 858dc43 ("gamma grad fix") 2 Nov 2026, 52b7bbf 26 Nov 2026. arXiv versions: v1 1 Apr, v2 5 May, v3 7 Nov 2026. The claim card pins no commit; 7ec4349 was the HEAD when I screened the paper. The paper-time code is ae72972 (run 3). The v3 accuracy appendix may have used the fixed code.

**Deviation from my written accuracy rule, stated openly, and the check that settles it.**
- Read literally, my rule ("any gradient error above 1e-4", per-element max-relative) also triggers on the μ- and α-gradients at every commit, including the fixed ones (e.g. α up to 3–6 at N = 10^5–10^6).
- I do not count those, and a follow-up run shows why (Kaggle, Tesla T4, torch 2.11/CUDA 13, same scripts; `kaggle_runs/accuracy_metric/`). At every epoch it also evaluates **my own float32 recurrence at the same parameter iterate** the library is at (`*_ctrl`), and the **vector-norm relative error** ‖g − g*‖/‖g*‖ (`*_norm`):

| N = 10^5, shift 0, worst over 5 seeds × 10 epochs | α max-rel | α control max-rel | α norm-rel | α control norm-rel | γ max-rel | γ norm-rel |
|---|---|---|---|---|---|---|
| 7ec4349 | 3.4 | 3.6 | 3.3e-5 | 3.3e-5 | **9.5e-4** | **1.6e-4** |
| 858dc43 | 5.1 | 5.6 | 3.3e-5 | 3.3e-5 | 2.6e-7 | 2.5e-7 |
| 52b7bbf | 18.6 | 20.5 | 3.3e-5 | 3.3e-5 | 3.3e-7 | 3.2e-7 |

  - A correct float32 recurrence shows the same α/μ max-relative excursions as the library, at the same iterates. They come from individual gradient entries that pass through zero during the fit, not from the library. In norm, the library's α/μ gradients are within 4e-5 at every commit and N.
  - γ is different: at 7ec4349 its error is ~70x above my float32 recurrence at the same iterate (9.5e-4 vs 1.3e-5) and exceeds 1e-4 in both metrics; at 858dc43 and HEAD it matches the control.
- So the accuracy verdict rests on γ. The T4 rerun reproduces it on different hardware and software (7ec4349 γ worst: 8.5e-5, 9.3e-5, 1.5e-4, 9.5e-4 at N = 10^2…10^5, vs 1.7e-4, 8.3e-5, 2.1e-4, 7.0e-4 on the H200).

## Caveats
- **CPU size.** The CPU arm had 16 vCPUs, not the paper's 64. This makes the speed clause harder to falsify, not easier.
- **Versions.** Python, torch, CUDA and numba versions are in `results/pip_freeze_base.txt` and `results/nvidia_smi_start.txt`; the installed package reports version 0.1.0 at every commit, so commits are identified by hash (`logs/install_*.log`).
- **Simulation parameters.** The paper does not give the simulation parameters. I used γ = 1.5, one hub row of 0.1, and base rates 0.1/0.01 (see `hawkes_sim.py`). Timing does not depend on them (O(N·M·K) work per epoch); accuracy can, which is why I also report the time-shift and control columns.
- **Scaling run.** The scaling test uses M = 1000, the Figure 2 setting.
- **Missing 7ec4349 summary.** The 7ec4349 accuracy summary file was not written because of the N = 10^6 crash. Its per-row data for N ≤ 10^5 is in `results/7ec4349/accuracy_rows.json`.

I tested the three clauses of the claim card (its numbers are read off the paper's Figure 2 and Appendix D) with the authors' library HawkesTorch:

1. about 100x speed-up of the GPU prefix scan over the sequential recurrence on a 64-core CPU (and about 7x over autograd);
2. fitting sequences of N ≈ 3.4e7 events within 80 GiB;
3. intensities and gradients equal to the sequential recurrence up to float32 round-off (Appendix D: below 1e-5 for intensities, 1e-4 for gradients).

The library is tested at 7ec4349 (repository HEAD at screening time; the card pins no commit), at the gamma-gradient fix (858dc43) and at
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
kaggle_runs/accuracy_metric/ accuracy rerun on a T4 with the _ctrl and _norm columns (kernel log + per-commit logs/JSON)
```


## Decision rule

Timing, stated exactly. Run 2 started on the Lor VM at 16:37:09Z (`logs/run_all.log` line 1). I committed this rule at 17:10:45Z and pushed it at 17:11:09Z, while run 2 was still running. I had not seen any output: I received the results when the run ended (17:18:11Z) and the report was handed to me. But a timestamp after the run started cannot prove that, so treat this as a rule written during the run, not as a verifiable pre-registration. The code was frozen before the run: `results/sha256_scripts.txt` (hashes written on the VM) matches the scripts in commit bf7a6c2.

Claim card criterion: *"the prefix-scan method is less than about 10x faster per epoch than a well-implemented
sequential recurrence on a multicore CPU at N ≈ 10^5 to 3×10^5. A refutation also holds if the method fails to fit
N ≳ 10^7 events with bounded memory, or if its intensities or gradients differ from the sequential recurrence by more
than float32 round-off (... below 10^-5 for intensities and below 10^-4 for gradients)."*

How I apply it, fixed in advance. The verdict is for 7ec4349 (I then believed the card pinned it; it does not). The other commits (858dc43,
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

## Agent trace

Raw Claude Code session (personal data removed): [Foysal348/neurips26-falsification-trace](https://huggingface.co/datasets/Foysal348/neurips26-falsification-trace). The GPU/CPU runs were executed on Lor Compute VMs from the prompts in `docs/` (Lor's outputs are in this repository).
