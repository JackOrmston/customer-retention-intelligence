# Forma release verification

This audited snapshot preserves the frozen research and the dashboard-only
Python 3.13 runtime. Historical review and CI evidence remain in the private
development repository.

## Linux deployment verification

The test used a clean Debian 13 x86-64 container with Python 3.13.18, a
two-CPU limit, a 2 GiB memory cap, and one numerical thread per backend.
The host was Apple Silicon. This is a representative Linux runtime check.
Native hosted latency, concurrent load, session limits and Community Cloud
behaviour remain to be measured after deployment approval.

- Installed the exact deployment requirements using uv and pip, and verified
  dependency consistency, imports and the Streamlit HTTP health endpoint.
- Opened all six workspaces in Chrome, verified rendered Plotly output and no
  page exceptions, and checked the screenshots. The browser requested only
  the local origin.
- Verified customer search, unmatched search and reset, a different selected
  profile, and a downloaded CSV with expected header and records. Exercised
  historical risk, individual risk drivers, changing capacity to zero,
  observed and individual survival curves, and frozen results. Streamlit
  AppTest also exercised empty plan filters and the matched foundation cohort.
  Analytics tests checked missing observations in the synthetic ledger.
- Ruff passed and all 27 tests passed in 23.06 s, including the all-page
  Streamlit AppTest. The existing pandas/NumPy deprecation warning came
  from the landmark censoring test.
- Validated 72 internal Markdown links and fragments, the current PNG and
  SVG assets, and all checked-in research JSON.

| Operation | Elapsed |
| --- | ---: |
| First Executive Overview, including data preparation | 4.16 s |
| First Customer Intelligence view | 0.55 s |
| First Churn & Retention view, including fitted reference and scores | 4.07 s |
| First Survival & Retention view, including hazard fitting | 1.41 s |
| First Model Performance & Research view | 0.30 s |
| First Data Quality & Methodology view | 0.22 s |
| Warm historical-risk switch | 0.43 s |
| Warm outreach adjustment to zero | 0.19 s |

Measurements are wall-clock times from one scripted browser pass to rendered
content, excluding dependency installation. Peak dashboard process RSS on
that pass was about 467 MiB. A first pass peaked at about 487 MiB. No container
OOM events were observed. The single-session footprint supports proceeding
to a shared-host pilot after approval. A repeat at a 690 MB memory cap and
one CPU passed the same browser checks with about 457 MiB peak dashboard
RSS and zero OOM events. The first
Executive page loaded in 4.63 s and the first Churn page in 4.25 s under
that cap. This is a local resource check using the approximate minimum
memory published by Streamlit. Caches are process-local and rebuild
after restart.
[Streamlit Community Cloud resource limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#app-resources-and-limits)

## Snapshot verification

[Public Python CI](https://github.com/JackOrmston/customer-retention-intelligence/actions/workflows/ci.yml)
checks the release snapshot on Linux. See the [privacy and dependency security
audit](security_audit.md) and [deployment guide](deployment.md).
