# Run 1 (2026-12-13, 1x H200, VM deleted 16:22:51Z, ~18 min, ~$2.03): failed

Only `test_reference` ran (ALL CHECKS PASSED). Every benchmark step failed with `ModuleNotFoundError: No module named 'numpy'`,
and the CUB build failed with `No module named 'torch'`. My bug: per-commit venvs were created from the base venv's
python with `--system-site-packages`, which exposes the system site-packages, not the base venv's. Fixed in run 2 by a
`.pth` file pointing each per-commit venv at the base venv, plus an import check that stops the script early.
