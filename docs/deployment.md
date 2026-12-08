# Deploy Forma

The deployment target is Streamlit Community Cloud running Python 3.13.
Run from a repository checkout so the app can resolve its checked-in research
JSON and experiment registry. The root `requirements.txt` pins the dashboard
runtime and uses an editable install of the local `cri` package. Community Cloud
prioritises this file over `pyproject.toml` and tries uv before falling back
to pip. The checkout supplies all application assets and frozen research
summaries. The app generates its demo ledger, model fits and scores locally.
[Streamlit dependency file rules](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)

## Reproduce locally

From the checkout root in a Python 3.13 shell:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m streamlit run app.py --server.address 127.0.0.1 --browser.serverAddress localhost
```

The pin for Linux file watching is platform-specific. The hosted installation
uses the seven direct runtime dependencies declared in `pyproject.toml` and
pinned transitives in `requirements.txt`. Keep the optional research extras
out of the deployment. The app requires no secrets, external model files,
database, paid service or OS package installation. The shared theme and
telemetry setting live in `.streamlit/config.toml`. The numerical thread
settings above apply to local verification. Community Cloud measurements
will depend on its runtime configuration and concurrent usage.

## Deploy to Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and
   select **Create app**.
2. Enter repository `JackOrmston/customer-retention-intelligence`, branch
   `main` and entry point `app.py`. Choose an available app subdomain.
3. In **Advanced settings**, select **Python 3.13**, leave **Secrets** blank,
   save the settings and deploy.
4. Review build logs and open all six workspaces in a public session. Search
   and select a customer, download a CSV, change outreach capacity, check risk
   explanations and survival charts, and switch benchmark cohorts. Check cold
   startup and warm interactions. Use `/_stcore/health` for the HTTP check.

[Community Cloud deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) ·
[Community Cloud resource guidance](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#app-resources-and-limits)
