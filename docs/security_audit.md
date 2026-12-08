# Release privacy and dependency security

This repository is an audited snapshot with fresh Git history. Historical
commits, private CI evidence and review records are retained in the private
development repository. The export includes synthetic data generation code,
aggregate research results and screenshots of the synthetic dashboard.
Original business records, saved datasets and third-party weights are excluded.
Secret scanning is pattern-based and cannot establish the absence of every secret.

## Dashboard runtime

The `linux/amd64` Python 3.13.18 deployment resolved 41 third-party runtime
packages plus the local CRI package. See [requirements.txt](../requirements.txt)
for exact versions. Both uv 0.13.13 and pip installed the configuration.
`pip check` and `uv pip check` passed. A clean `pip-audit 2.10.1` PyPI scan
of the 41 pinned third-party packages returned zero known advisories on
8 December 2026. This snapshot covers Python packages. OS image packages,
build-time dependency supply chains, and Streamlit Community Cloud's
managed infrastructure have their own security lifecycles.

The dashboard environment contained no Torch, TabM, TabICL, TabPFN, CatBoost,
LightGBM, XGBoost, SHAP or Optuna. The deployment references committed
aggregates and locally fitted scikit-learn models.

## Optional research runtime

The `benchmark` and `foundation` extras retain archival Torch 2.9.1 for
exact reproduction. Earlier audit IDs `PYSEC-2025-194` and
`PYSEC-2025-195` list fixes in 2.13.0 and 2.10.0 respectively.
`PYSEC-2026-2286` and `PYSEC-2026-1856` refer to the same
CVE-2026-24747, fixed in 2.10.0. `PYSEC-2026-139` lists no fixed version
and enumerates historical affected versions. The maintainer separately
identifies 2.15.0 as patched for GHSA-v32g-mr63-3j83. A clean scanner
result for a newer version does not settle records without an upstream
fix statement.
[PyTorch advisory for CVE-2026-24747](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p) ·
[OSV record for PYSEC-2026-139](https://osv.dev/vulnerability/PYSEC-2026-139) ·
[PyTorch 2.15.0 advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83)

A separate Linux candidate used the official Torch `2.15.0+cpu` wheel with
TabM 0.0.3, TabICL 2.2.1, TabPFN 10.3.0 and the frozen numerical stack.
The first resolution identified advisories in `filelock 4.2.4` and
`setuptools 78.1.0`. Upgrading to `filelock 4.3.3` and
`setuptools 84.2.1` cleared those findings. `pip check`, offline imports
and a small TabM forward pass passed. The final PyPI scan returned zero
findings across 61 packages, querying Torch under base version `2.15.0`
because the advisory service does not recognise the local `+cpu` suffix.
That check does not certify the CPU wheel or establish numerical equivalence.
[Official PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/)

The candidate establishes a feasible patched starting point. Weight loading,
full experiment compatibility and exact reproduction with this stack
remain unverified. No model weights were downloaded or licences accepted.
Use isolated, disposable CPU environments for archival reproduction,
with no credentials or sensitive mounts, and restrict network access after
acquiring approved pinned dependencies. Load only verified checksummed weights
from approved sources. Keep archival packages outside the public app and
refresh the advisory scan before use.
