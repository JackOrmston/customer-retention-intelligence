# Advanced model dependencies and licences

Assessment dated 8 December 2026. Package pins are in [pyproject.toml](../pyproject.toml).
Both research extras are separate from the dashboard install.

| Model | Code | Weights and access |
| --- | --- | --- |
| TabICL v2 | `tabicl==2.2.1`, BSD-3-Clause. Python >=3.10, PyTorch >=2.2, scikit-learn >=1.3 per distribution metadata. [Official repository](https://github.com/soda-inria/tabicl) | BSD-3-Clause. The 105 MiB classifier checkpoint downloaded anonymously from an ungated repository. BSD notice and disclaimer apply to redistribution. [Official checkpoint](https://huggingface.co/jingang/TabICL) |
| TabPFN v2 | `tabpfn==10.3.0`, Apache-2.0. Python >=3.10, PyTorch >=2.5 and scikit-learn >=1.2 per distribution metadata. [Official repository](https://github.com/PriorLabs/TabPFN) | Prior Labs 1.1 licence based on Apache-2.0 with additional attribution on redistribution. Section 10 exempts private internal benchmarking. The 28 MiB checkpoint downloaded anonymously. Review attribution and notice obligations before sharing a product that bundles the code or weights. [v2 checkpoint licence](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt) |
| TabPFN 3.5 / 3.5-Fast | Supported by the same Apache-2.0 Python package. [Official documentation](https://github.com/PriorLabs/TabPFN) | The current weights use the TabPFN-3.5 Non-Commercial License v1.0. Hugging Face metadata showed an ungated repository, but the licence treats downloading or using model artifacts as assent, restricts professional status and imposes non-commercial restrictions. No model files were downloaded or executed for these versions. Prior Labs documents browser sign-in or token authentication for the gated/default package access flow. [3.5 checkpoint licence](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE) |
| TabM | `tabm==0.0.3`, Apache-2.0. Python >=3.9 and PyTorch >=1.12,<3 per package metadata. [Official repository and licence](https://github.com/yandex-research/tabm/blob/main/LICENSE) | Trained from scratch on the synthetic development population. The package supplied the architecture. |

The local run verified Python 3.13.5, PyTorch 2.9.1 and scikit-learn 1.7.2
on Apple Silicon macOS 26.5.2. Benchmarks used CPU with one numerical thread.
PyTorch reported both CUDA and MPS unavailable in this execution environment.
CUDA is an official option for capacity experiments on supported hardware.
Larger contexts or ensembles with GPU memory benchmarks would require a
separate measured run. This study contains no GPU time or GPU memory results.
The current official TabPFN CPU policy allows up to 1,000 context rows for v2
and 5,000 for 3.5-family variants. The v2 package emitted a latency warning at
768 rows. Neither CLI nor report distributes weights or credentials.

The [reproduction commands](advanced_ml_research.md) pin foundation checkpoint
revisions. The benchmark checks their SHA-256 digests before loading them.

## Publication scope and notices

CRI has no project licence. Forma’s wordmark uses system fonts. Its banner is
a project SVG, and the screenshots show the synthetic dashboard. Installed
dependencies retain their upstream licences.

| Component | Upstream terms or acknowledgement |
| --- | --- |
| Streamlit and PyArrow | Apache-2.0. Preserve upstream licence and applicable NOTICE files if redistributing. [Streamlit](https://github.com/streamlit/streamlit/blob/develop/LICENSE) · [Apache Arrow](https://github.com/apache/arrow/blob/main/LICENSE.txt) |
| Plotly | MIT. Preserve the upstream copyright and licence if redistributing. [Plotly](https://github.com/plotly/plotly.py/blob/main/LICENSE.txt) |
| NumPy, pandas, SciPy and scikit-learn | BSD-style upstream licences. Retain each distribution's licence, including notices for bundled numerical libraries. [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) · [pandas](https://github.com/pandas-dev/pandas/blob/main/LICENSE) · [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) · [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| Research implementations and weights | The table above records separate code and weight terms. Preserve the experiment citations and acknowledge the upstream models in any discussion of the results. The release ships aggregate results and contains no TabICL or TabPFN weights. |

No dependency source bundle, wheels, fonts or checkpoints are included in this
source release. Keep the package-supplied licence and notice files intact
during installation. A future binary distribution or vendored dependency
bundle would need its own notice review against the actual files shipped.

## Resolved Linux wheel inventory

These are the licence declarations for the 41 third-party distributions
in the Python 3.13 [dashboard pins](../requirements.txt). The wheel licence
files govern bundled components.

| Wheel licence declaration | Distributions |
| --- | --- |
| Apache-2.0 | PyArrow, pydeck, python-multipart, Requests, Streamlit, tzdata, watchdog |
| BSD family | Altair, Click, cloudpickle, idna, itsdangerous, Jinja2, joblib, MarkupSafe, pandas, protobuf, python-dateutil, scikit-learn, SciPy, Starlette, threadpoolctl, Uvicorn, websockets |
| MIT | AnyIO, attrs, charset-normalizer, h11, jsonschema, jsonschema-specifications, Narwhals, Plotly, pytz, referencing, rpds-py, urllib3 |
| MPL-2.0 | certifi |
| MIT-CMU | Pillow |
| PSF-2.0 | typing-extensions |
| Apache-2.0 or BSD-2-Clause | packaging |
| BSD-3-Clause plus bundled permissive terms | NumPy |

For the optional research package code, XGBoost, CatBoost, Hugging Face Hub
and rtdl-num-embeddings use Apache-2.0. LightGBM, Optuna and SHAP use MIT.
PyTorch and skrub declare BSD-3-Clause. Matplotlib uses its own PSF-derived
licence. PyTorch wheel components and foundation checkpoints have their own
notices or model terms. This inventory covers the declared research packages
reviewed for the source release. A distributed environment would also need
a review of its resolved transitive dependencies and their bundled files.
