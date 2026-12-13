# Web research task: arXiv 2604.01342 (Hawkes process, HawkesTorch)

Goal: find every public fact about this paper and its code that bears on three claims:
(1) speed-up of the parallel (prefix-scan) gradient over a CPU baseline,
(2) scaling to very long sequences (2^24-2^25 events) on one GPU,
(3) gradient accuracy (Appendix D bounds: intensity 1e-5, gradients 1e-4).

Search the whole web. Do not run any code. Do not log in anywhere.

## What to find
1. OpenReview page for this paper (forum id 6yoruSsZzc): every review, rebuttal and comment. Quote exactly
   (with author/role and date) anything about: CPU baseline thread count, hardware used for timing,
   sequential vs parallel baseline, numerical accuracy, memory/OOM, long sequences, float32 vs float64.
   Note whether the supplementary material is downloadable and what files it lists (do not run them).
2. arXiv versions v1, v2, v3: list every number in the speed-up, scaling and accuracy tables/figures
   per version, and every change between versions (abstract, claims, hardware, baseline description).
3. GitHub repo of HawkesTorch (and forks): issues, PRs, discussions, commit messages mentioning
   time shift / offset, gamma gradient, numerical error, OOM, memory, batch_size, threads, benchmark.
   Branch list and dates (especially old/paper-version, commit ae72972).
4. Any third-party reproduction, blog, talk, slide deck, video, poster, or citation that reports
   numbers for this method or criticises it.
5. Authors' other papers / theses with the same algorithm and their reported numbers.
6. Workshop or venue versions (NeurIPS 2026 decision, camera-ready differences).

## Output
Write to: d:\Hugging Face\NeurIPS 2026 Best Falsification Research\antigravity_reports\hawkes\
- report.md : findings grouped by the six items above; each fact with exact source URL and a short
  quote (max ~2 sentences); mark clearly "not found" for items with nothing.
- sources.txt : every URL visited, one per line, with one-line note.
Do not copy code from anywhere into the report. Facts only, no speculation.
