#!/usr/bin/env bash
# Hawkes (arXiv 2604.01342) falsification run on one GPU VM. Run from the folder that contains falsify/.
# Installs the authors' HawkesTorch at three commits in three venvs that share one torch install, validates my
# reference, then runs accuracy, timing and memory. Every step logs to logs/ and writes to results/<tag>/.
# A failing step is recorded and the script moves on (set +e); nothing is retried silently.
set -u
set +e
ROOT=$(pwd)
mkdir -p logs results sim_cache
exec > >(tee -a logs/run_all.log) 2>&1
echo "=== start $(date -u +%FT%TZ)"
nvidia-smi | tee results/nvidia_smi_start.txt
lscpu | tee results/lscpu.txt
free -g | tee results/free.txt
sha256sum falsify/*.py falsify/run_lor.sh | tee results/sha256_scripts.txt

PY=${PY:-python3}
$PY --version
# one base venv with torch (paper-era stack) + numba; per-commit venvs see it via --system-site-packages
$PY -m venv /opt/base && . /opt/base/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -q numba numpy scipy matplotlib pandas setuptools wheel
pip freeze | tee results/pip_freeze_base.txt
deactivate

declare -A SHA=( [7ec4349]=7ec434974aa56554d48a21f0a79708f60f27b365 \
                 [858dc43]=858dc4346c446f334166307551af530f614858a1 \
                 [52b7bbf]=52b7bbf1843d65ff2328bf4c803cc5834c60c8b3 )
for tag in 7ec4349 858dc43 52b7bbf; do
  git clone -q https://github.com/ahmrr/HawkesTorch.git /opt/src_$tag && (cd /opt/src_$tag && git checkout -q ${SHA[$tag]} && git log -1 --format='%H %ad %s')
  /opt/base/bin/python -m venv /opt/venv_$tag
  # a venv made from a venv does not see the base venv's packages; point it at them with a .pth file
  /opt/base/bin/python -c "import sysconfig as s; p = s.get_paths(); print(p['purelib']); print(p['platlib'])" \
    > "$(/opt/venv_$tag/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/base_venv.pth"
  if [ "$tag" = "52b7bbf" ]; then
    # HEAD has the optional CUB scan extension; build it (needs nvcc). If the build fails, install without it.
    (cd /opt/src_$tag && HAWKES_BUILD_CUB=1 /opt/venv_$tag/bin/pip install --no-deps --no-build-isolation -e . ) \
      > logs/install_$tag.log 2>&1 || { echo "CUB build FAILED for $tag (see logs/install_$tag.log); installing without CUB";
      (cd /opt/src_$tag && /opt/venv_$tag/bin/pip install --no-deps --no-build-isolation -e . ) >> logs/install_$tag.log 2>&1; }
  else
    (cd /opt/src_$tag && /opt/venv_$tag/bin/pip install --no-deps --no-build-isolation -e . ) > logs/install_$tag.log 2>&1
  fi
  echo "install $tag exit $?"
  # fail fast: every bench step needs these imports
  /opt/venv_$tag/bin/python -c "import numpy, numba, torch, hawkes; print('$tag imports ok', torch.__version__, torch.cuda.is_available(), hawkes.__file__)" \
    || { echo "FATAL: imports fail in venv_$tag, stopping"; tar czf hawkes_results.tgz results logs; exit 1; }
done

step () {  # step <name> <command...>
  local name=$1; shift
  echo "=== [$name] $(date -u +%FT%TZ): $*"
  "$@" > logs/$name.log 2>&1
  local rc=$?
  echo "=== [$name] exit $rc $(date -u +%FT%TZ)"
  tail -n 40 logs/$name.log
}

# 1. my reference, validated on this machine
step test_reference /opt/base/bin/python falsify/test_hawkes_ref.py

B=falsify/hawkes_lib_bench.py
for tag in 7ec4349 858dc43 52b7bbf; do
  P=/opt/venv_$tag/bin/python
  step probe_$tag            $P $B --mode probe    --tag $tag --out results/$tag --cache sim_cache
  # 2. accuracy, Appendix D protocol (M=10, K=3, 5 seeds x 10 epochs), GPU, plus the time-shift test
  step accuracy_$tag         $P $B --mode accuracy --tag $tag --out results/$tag --cache sim_cache --device cuda \
                                   --ns 100,1000,10000,100000,1000000
  step accuracy_1e7_$tag     $P $B --mode accuracy --tag ${tag} --out results/${tag}_1e7 --cache sim_cache --device cuda \
                                   --ns 10000000 --seeds 0
done
# accuracy of HEAD with its CUB backend too (if the extension built)
step accuracy_52b7bbf_cub /opt/venv_52b7bbf/bin/python $B --mode accuracy --tag 52b7bbf_cub --out results/52b7bbf_cub \
     --cache sim_cache --device cuda --ns 100,1000,10000,100000,1000000 --scan cub

# 3. timing, Figure 2 protocol (hub-and-spoke, M=1000, K=3), same VM for GPU and CPU arms
NS_T=32768,65536,131072,262144,524288
step timing_7ec4349 /opt/venv_7ec4349/bin/python $B --mode timing --tag 7ec4349 --out results/7ec4349 --cache sim_cache \
     --ns $NS_T
step timing_52b7bbf /opt/venv_52b7bbf/bin/python $B --mode timing --tag 52b7bbf --out results/52b7bbf --cache sim_cache \
     --ns $NS_T --scans blelloch,cub
# 4. memory / scaling clause (N = 2^24, 2^25 ~ 3.4e7), batch 2^19
step memory_7ec4349 /opt/venv_7ec4349/bin/python $B --mode memory --tag 7ec4349 --out results/7ec4349 --cache sim_cache \
     --ns 16777216,33554432
step memory_52b7bbf_cub /opt/venv_52b7bbf/bin/python $B --mode memory --tag 52b7bbf_cub --out results/52b7bbf_cub \
     --cache sim_cache --ns 16777216,33554432 --scan cub

nvidia-smi | tee results/nvidia_smi_end.txt
echo "=== end $(date -u +%FT%TZ)"
tar czf hawkes_results.tgz results logs
ls -la hawkes_results.tgz
