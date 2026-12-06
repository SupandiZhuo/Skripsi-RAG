# Context-Aware Vulnerability Assessment — NVD + RAG

S1 thesis prototype for contextual triage of **existing Acunetix Vulnerabilities
CSV reports**. The application retrieves organizational asset evidence from
ChromaDB and gives each review item a next action. A supported NVD baseline
also enables model-assisted CR/IR/AR assessment and deterministic CVSS scoring.

This is a single-user research prototype. Demo and Orion assets are synthetic
and stay in the Git-ignored local input folder alongside any approved test data.

## Assessment workflow

```text
Acunetix Vulnerabilities CSV
  → validate findings and confirm the business service for each scan target
  → group mapped detections automatically
  → retrieve organizational documents once per review item
  → check applicability and calculate Environmental CVSS for supported CVEs
    or review the scanner detections against asset evidence
  → review next actions, confirm evidence, and save decisions by group
  → export review items and detections as separate CSVs, with evidence as JSON
```

Groups use the mapped asset, scan target, Acunetix module, and finding name.
If detections need different fixes, open **More actions** in the review item
to split the group. CWE is a category. Each distinct CVE retains its own
Technical Severity, CVSS scores, applicability, and Organizational Priority.

Findings without a usable NVD baseline can receive scanner-based review with
asset evidence. Unknown applicability can lead to an investigation priority and
a provisional Environmental CVSS score. Results identify synthetic profiles and
show whether retrieval found relevant documents or document evidence was
unavailable.

## Quick start

Runtime: **Python 3.12.14**, with pinned dependencies in `uv.lock` and CPU PyTorch.
Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from
the repository root on Windows:

```powershell
uvx --from uv==0.13.8 uv sync --locked
.\.venv\Scripts\python.exe -m streamlit run app.py
```

In **Asset Inventory**, use **Import assets** to preview and upload the asset CSV.
Add documents for those assets with the optional **Upload evidence** action.
A fresh deployment starts with an empty inventory. Orion, demo inventories,
and organizational evidence are local inputs in `data/private/`. See the
[setup guide](docs/SETUP.md) for manual imports.
When Gemini is selected, enter the API key in Settings and grant cloud consent
to enable NVD enrichment for mapped CVEs. If consent or the key is missing,
those findings go to scanner-based review and the batch continues. Select
**ollama** for local model assessments. Scanner-based review uses local
retrieval and rules, with optional model assistance through Ollama.
Open [http://localhost:8501](http://localhost:8501).

To start with Docker:

```powershell
docker compose up -d --build app
```

Docker uses persistent volumes for ChromaDB, history, NVD snapshots and model
files. It does not copy private inputs or existing native state into the image.

## Repository layout

```text
app.py                    Streamlit entry point
src/skripsi_rag/          Application UI and assessment/asset/RAG/VA modules
scripts/                  Command-line entry points
evaluation/               UI-independent research runners and metrics
tests/                    Offline regression tests and public-fixture references
data/private/             Manual import data and local archive (ignored by Git)
docs/                     Setup, usage, methodology and research boundaries
requirements/             Generated runtime/dev dependency exports
Dockerfile, compose.yaml  Container configuration
pyproject.toml, uv.lock   Python package configuration and dependency lock
```

The `skripsi_rag` package contains `ui.py`, `pipeline.py`, `nvd_client.py`,
`llm_assessment.py`, `rag_retrieval.py`, `cvss_engine.py`, the active
`organizational_priority.py` rubric, asset/schema/ingestion helpers, VA import,
grouping and batch helpers, and history persistence. `legacy_priority_rubric.py`
contains the older policy used for baseline comparisons.

## Documentation

- [Setup and Docker](docs/SETUP.md)
- [VA CSV usage and evidence boundaries](docs/USAGE.md)
- [Development, dependency updates and GitHub preparation](docs/DEVELOPMENT.md)
- [Data layout and private inputs](data/README.md)
- [Research scope](docs/RESEARCH_SCOPE.md), [methodology](docs/METHODOLOGY.md),
  [limitations](docs/LIMITATIONS.md), [progress report](docs/PROGRESS_REPORT.md)
- [Asset Schema v2](docs/ASSET_SCHEMA_V2.md), [priority rubric](docs/PRIORITY_RUBRIC.md)
  and [annotation instrument](docs/ANNOTATION_INSTRUMENT.md)

## Tests and research status

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Five public NVD snapshot fixtures are bundled under `tests/fixtures/nvd/` with
provenance in `source_metadata.json` (re-fetched 2026-11-25; NVD record updates
changed the recorded hashes, so hashes were refreshed against the new responses).
Mocked tests and live engineering checks
are not expert validation. The E0–E3 experiment infrastructure still requires
independent expert labels, relevance annotations, frozen splits and reviewed
priority weights before making scientific improvement claims.
