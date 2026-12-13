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
