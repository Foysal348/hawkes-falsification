"""Builds docs/LOR_PROMPT_H3.txt (run 3: the paper-time code ae72972) with the exact scripts and their sha256."""
import hashlib
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["hawkes_ref.py", "hawkes_sim.py", "hawkes_fast.py", "test_hawkes_fast.py", "hawkes_paper_bench.py"]
code = {f: open(os.path.join(ROOT, "falsify", f), encoding="utf-8").read() for f in FILES}
sha = {f: hashlib.sha256(c.encode()).hexdigest() for f, c in code.items()}
sums = "\n".join(f"   {sha[f]}  falsify/{f}" for f in FILES)

P = f"""Run 3 for the Hawkes job (arXiv 2604.01342): test the PAPER-TIME code (HawkesTorch commit ae72972, branch old/paper-version). Two VMs, run in parallel. Please do exactly this.

VM A (GPU): ONE GPU VM with 1x A100 80GB if Lor offers it; if not, 1x H200. As many vCPUs as that VM allows. Nonpreemptible, internet on, expiry 8 hours (safety net only, no cost cap).
VM B (CPU): ONE CPU-only VM with 31 vCPU and 32 GiB RAM, internet on, nonpreemptible, expiry 4 hours.
On each VM put all of its steps in ONE run so it finishes and can be deleted without me. Report `nproc`, `lscpu | grep -i "model name"` and (VM A) `nvidia-smi` for each.

STEP 1 (both VMs) - setup:
```
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3.12-venv
python3 -m venv /opt/h3 && source /opt/h3/bin/activate
pip install -q --upgrade pip
# VM A:
pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
# VM B:
pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
# both:
pip install -q numba==0.61.2 numpy==2.2.6 scipy==1.15.3
git clone -q https://github.com/ahmrr/HawkesTorch ~/HawkesTorch
cd ~/HawkesTorch && git checkout -q ae72972b6c5ddae0062fc4759f2f656ff1e418bd && git log -1 --format='%H %ad %s'
mkdir -p ~/h3/falsify ~/h3/results ~/h3/logs && cd ~/h3
export PYTHONPATH=$HOME/HawkesTorch/src      # the authors' own way to run this commit (examples/run.sh)
pip freeze > results/pip_freeze_$(hostname).txt
lscpu > results/lscpu_$(hostname).txt; nproc > results/nproc_$(hostname).txt; cat /sys/fs/cgroup/cpu.max > results/cgroup_cpu_max_$(hostname).txt 2>&1
python -c "import os;print('affinity CPUs', len(os.sched_getaffinity(0)))" | tee results/affinity_$(hostname).txt
numba -s > results/numba_sysinfo_$(hostname).txt 2>&1
nvidia-smi -q > results/nvidia_smi_q_$(hostname).txt 2>&1 || true   # VM A only; harmless on VM B
```
Prefix EVERY python command in steps 2-5 with `timeout 3h` (as written below). After EACH command in steps 3-5, refresh the artifact: `tar czf h3_$(hostname)_partial.tgz results logs falsify` and save it as a Lor artifact (overwrite the previous one), so a later hang or expiry never loses finished results.
Save the five files below into ~/h3/falsify/ EXACTLY as given (do not edit them), then `sha256sum falsify/*.py`. Expected:
{sums}
If any differs, stop and tell me.

STEP 2 (both VMs) - validation of my CPU baseline (must print ALL CHECKS PASSED). If it fails on VM B, show the output and stop VM B. If it fails on VM A, show the output, still run steps 3 and 4 (they test the library), and flag that my CPU numbers on VM A are not valid:
```
timeout 3h python falsify/test_hawkes_fast.py --time > logs/test_fast_$(hostname).log 2>&1; tail -25 logs/test_fast_$(hostname).log
```

STEP 2b (VM A only) - smoke test of the GPU modes at small sizes (these script versions have not run on a GPU yet):
```
P="timeout 30m python falsify/hawkes_paper_bench.py"
$P --mode probe    --out results/smoke_probe > logs/smoke_probe.log 2>&1
$P --mode accuracy --out results/smoke_acc --ns 100,1000 --seeds 0 --epochs 2 --data appd,authors > logs/smoke_acc.log 2>&1
$P --mode timing   --out results/smoke_tim --ns 16384 --timing_epochs 7 --cpu_epochs 3 --authors_cpu_ns 512 > logs/smoke_tim.log 2>&1
$P --mode memory   --out results/smoke_mem --ns 65536,4000000 --batch 16384 --mem_cap_gib 4 > logs/smoke_mem.log 2>&1
```
Expected: every log ends with "DONE <mode>"; smoke_mem has two MEMORY_ROW lines, the first with "ok": true, the second (4M events in a 4 GiB cap) with "ok": false and "oom": true.
If a smoke step crashes because of a bug in MY scripts (a Python exception inside falsify/*.py: wrong name, wrong key, wrong argument, a shape or type error), you may fix it, under these limits:
- make the smallest change that removes the crash;
- never change a threshold, metric, data setting, epoch count, size, timing method or rule;
- never touch the HawkesTorch code.
Then save `diff -u` of every changed file against the original to results/harness_fixes.diff, print the new sha256sum, re-run the smoke step until it passes, and report the diff verbatim. If the crash is inside HawkesTorch, do not fix anything: keep the log and continue.

STEP 3 (VM A only), from ~/h3 with the venv active and PYTHONPATH set, each to its log:
```
P="timeout 3h python falsify/hawkes_paper_bench.py"
$P --mode probe    --out results/probe                                             > logs/probe.log 2>&1
$P --mode accuracy --out results/acc_appd    --data appd    --ns 100,1000,10000,100000,1000000 > logs/acc_appd.log 2>&1
$P --mode accuracy --out results/acc_authors --data authors --ns 100,1000,10000,100000         > logs/acc_authors.log 2>&1
$P --mode timing   --out results/timing      --ns 32768,65536,131072,262144,524288              > logs/timing_gpu_vm.log 2>&1
$P --mode memory   --out results/memory      --ns 16777216,33554432,67108864 --mem_cap_gib 79            > logs/memory.log 2>&1
```
If one command fails, keep its log and continue with the next.

STEP 4 (VM A only) - the authors' OpenReview supplementary (read only, do not run anything from it):
```
cd ~/h3 && mkdir -p supp && cd supp
curl -sL -o supp.zip "https://openreview.net/attachment?id=6yoruSsZzc&name=supplementary_material" && file supp.zip && unzip -q -o supp.zip
find . -type f | head -100 > ../results/supp_files.txt
grep -rn -i -E "thread|num_threads|set_num_threads|cpus|cores|OMP_NUM" --include=*.smk --include=*.py --include=*.sh --include=*.yaml --include=*.yml --include=Snakefile . > ../results/supp_threads_grep.txt 2>&1
cd ~/h3
```
If the download fails or needs a login, say so and go on.

STEP 5 (VM B only), from ~/h3. First a small smoke run (same harness-fix rules as STEP 2b; it must end with "DONE cpu"), then the real run:
```
timeout 30m python falsify/hawkes_paper_bench.py --mode cpu --out results/smoke_cpu --ns 16384 --cpu_epochs 3 --authors_cpu_ns 512 > logs/smoke_cpu.log 2>&1; tail -12 logs/smoke_cpu.log
timeout 3h python falsify/hawkes_paper_bench.py --mode cpu --out results/timing_cpu_vm --ns 32768,65536,131072,262144,524288 > logs/timing_cpu_vm.log 2>&1
```

STEP 6 - deliver:
- On each VM: `tar czf h3_$(hostname).tgz results logs falsify $(ls supp/supp.zip 2>/dev/null)` and print its `sha256sum`, save both tarballs as Lor artifacts and give me the links and sha256s.
- Paste in full: both test_fast logs (last 25 lines); logs/probe.log lines from "alpha_convention" and "convention_check"; the SUMMARY block (from the line starting "SUMMARY" to the end) of acc_appd.log, acc_authors.log, timing_gpu_vm.log and timing_cpu_vm.log; every "MEMORY_ROW" line of memory.log; every line starting "[" that contains "ERROR" in the acc logs; if a log has no SUMMARY, its last 80 lines instead; results/affinity_*.txt and results/cgroup_cpu_max_*.txt; results/supp_threads_grep.txt (first 60 lines) and the first 40 lines of results/supp_files.txt; every line containing "Error", "error" or "Traceback" in any log (first 40).
- The smoke logs' last 10 lines each, and results/harness_fixes.diff in full if it exists (or say "no harness fixes").
- The GPU model actually used (A100 80GB or H200), `nproc` and CPU model of both VMs, torch/numba versions.
- Then delete both VMs, show `lor vm get` proving each is gone, and the estimated credit used.

Do not interpret the numbers; report verbatim and flag anything unusual. Do not edit the scripts.
"""
body = "".join(f"\n=== FILE falsify/{f}\n```python\n{code[f]}```\n" for f in FILES)
open(os.path.join(ROOT, "docs", "LOR_PROMPT_H3.txt"), "w", encoding="utf-8", newline="\n").write(P + body)
print("\n".join(f"{sha[f]}  {f}" for f in FILES))
