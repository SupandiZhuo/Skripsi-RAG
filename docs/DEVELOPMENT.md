# Development and GitHub preparation

The project uses a standard `src/skripsi_rag/` package. Keep UI in `ui.py`, core
assessment/retrieval/scoring modules independent of Streamlit, operational CLI
entry points in `scripts/`, and research batch/evaluation tooling in `evaluation/`.
Run `uv sync` after cloning or changing package/dependency configuration; do not
rely on root-level Python-module imports or manual `PYTHONPATH` changes.

## Environment provenance

2026-12-01: fresh `.venv` rebuilt on Windows with uv 0.13.9 via `uv sync --locked`
(Python 3.12.14 from `.python-version`; 149 packages resolved). Full offline suite:
402 passed, 11 subtests. ChromaDB collections unchanged. Earlier validation runs
before this date used an environment built the same way on 2026-11-18.

## Checks

```powershell
uvx --from uv==0.13.8 uv sync --locked
.\.venv\Scripts\python.exe -m pytest -q
git diff --check
git status --short
```

Public NVD snapshot fixtures are bundled under `tests/fixtures/nvd/`, attributed
in `source_metadata.json`. They were re-fetched on 2026-11-25 because NVD record
updates changed the originally recorded hashes; the refreshed hashes were
verified against the new raw responses. Other tests use offline
fakes/temporary directories; they are not an empirical accuracy evaluation.

## Dependencies

Edit `pyproject.toml`; then refresh the lock and generated dependency-only exports:

```powershell
uvx --from uv==0.13.8 uv lock
uvx --from uv==0.13.8 uv export --locked --no-dev --no-emit-project --emit-index-url -o requirements/runtime.txt
uvx --from uv==0.13.8 uv export --locked --group dev --no-emit-project --emit-index-url -o requirements/dev.txt
uvx --from uv==0.13.8 uv sync --locked
```

`uv sync` also installs this package. If using pip instead, install the exported
dependencies and then install the project with `pip install --no-deps -e .`.
Docker installs the package without editable mode after copying its sources.

## Before pushing

Review the staged file list and diff. Private VA reports, the Orion source
package, provider credentials/config, `.env`, model/database files, assessment
history, local exports, build metadata and caches are excluded by `.gitignore`.
Demo inventories and Orion inputs live under `data/private/`. Schema tests create
their own temporary fixtures.
The repository does not grant permission to redistribute company source data.

```powershell
git add -A
git diff --cached --stat
git diff --cached --name-only
git diff --cached --check
```

Commit and push only after reviewing those changes and selecting your own remote
and branch. Reorganization does not itself commit, push, or rewrite Git history.
