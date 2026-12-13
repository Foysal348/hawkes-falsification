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
python3 -m venv /opt/h3 && source /opt/h3/bin/activate
pip install -q --upgrade pip
# VM A:
pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
# VM B:
pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
# both:
pip install -q numba numpy scipy
git clone -q https://github.com/ahmrr/HawkesTorch ~/HawkesTorch
cd ~/HawkesTorch && git checkout -q ae72972b6c5ddae0062fc4759f2f656ff1e418bd && git log -1 --format='%H %ad %s'
mkdir -p ~/h3/falsify ~/h3/results ~/h3/logs && cd ~/h3
export PYTHONPATH=$HOME/HawkesTorch/src      # the authors' own way to run this commit (examples/run.sh)
pip freeze > results/pip_freeze_$(hostname).txt
```
Save the five files below into ~/h3/falsify/ EXACTLY as given (do not edit them), then `sha256sum falsify/*.py`. Expected:
{sums}
If any differs, stop and tell me.

STEP 2 (both VMs) - validation of my CPU baseline (must print ALL CHECKS PASSED; if not, show the output and stop that VM):
```
python falsify/test_hawkes_fast.py --time > logs/test_fast_$(hostname).log 2>&1; tail -25 logs/test_fast_$(hostname).log
```

STEP 3 (VM A only), from ~/h3 with the venv active and PYTHONPATH set, each to its log:
```
P="python falsify/hawkes_paper_bench.py"
$P --mode probe    --out results/probe                                             > logs/probe.log 2>&1
$P --mode accuracy --out results/acc_appd    --data appd    --ns 100,1000,10000,100000,1000000 > logs/acc_appd.log 2>&1
$P --mode accuracy --out results/acc_authors --data authors --ns 100,1000,10000,100000         > logs/acc_authors.log 2>&1
$P --mode timing   --out results/timing      --ns 32768,65536,131072,262144,524288              > logs/timing_gpu_vm.log 2>&1
$P --mode memory   --out results/memory      --ns 16777216,33554432 --mem_cap_gib 80            > logs/memory.log 2>&1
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

STEP 5 (VM B only), from ~/h3:
```
python falsify/hawkes_paper_bench.py --mode cpu --out results/timing_cpu_vm --ns 32768,65536,131072,262144,524288 > logs/timing_cpu_vm.log 2>&1
```

STEP 6 - deliver:
- On each VM: `tar czf h3_$(hostname).tgz results logs falsify supp/*.txt 2>/dev/null || tar czf h3_$(hostname).tgz results logs falsify`, save both tarballs as Lor artifacts and give me the links.
- Paste in full: both test_fast logs (last 25 lines); logs/probe.log lines from "alpha_convention" and "convention_check"; the SUMMARY block (from the line starting "SUMMARY" to the end) of acc_appd.log, acc_authors.log, timing_gpu_vm.log and timing_cpu_vm.log; every "MEMORY_ROW" line of memory.log; results/supp_threads_grep.txt (first 60 lines) and the first 40 lines of results/supp_files.txt; every line containing "Error", "error" or "Traceback" in any log (first 40).
- The GPU model actually used (A100 80GB or H200), `nproc` and CPU model of both VMs, torch/numba versions.
- Then delete both VMs, show `lor vm get` proving each is gone, and the estimated credit used.

Do not interpret the numbers; report verbatim and flag anything unusual. Do not edit the scripts.
"""
body = "".join(f"\n=== FILE falsify/{f}\n```python\n{code[f]}```\n" for f in FILES)
open(os.path.join(ROOT, "docs", "LOR_PROMPT_H3.txt"), "w", encoding="utf-8", newline="\n").write(P + body)
print("\n".join(f"{sha[f]}  {f}" for f in FILES))
