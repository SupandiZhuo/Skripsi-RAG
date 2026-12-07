# Setup and runtime

Run commands from the repository root. Python is fixed at **3.12.14**.
Application dependencies are locked in `uv.lock`; Windows/Linux use CPU PyTorch.
The Streamlit entry point remains `app.py`, while application code lives in the
installed `skripsi_rag` package under `src/`.

## Windows environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). This command
uses a pinned uv version even if an older uv is on PATH, downloads the required
Python when necessary, creates `.venv`, and installs the project in editable mode:

```powershell
uvx --from uv==0.13.8 uv sync --locked
```

Start Streamlit:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe` on Linux. No
PowerShell activation script is required. The first embedding-model download
requires internet access for Gemini. Choose Gemini or an OpenAI-compatible
custom endpoint and enter its API settings in **Settings**. Grant consent in
the analysis form to use the selected provider for approved data.

## Docker

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) with
Linux containers and Compose, or use Docker Engine/Compose on Linux with daemon
access.

```powershell
docker compose up -d --build app
```

Open [http://localhost:8501](http://localhost:8501). Fresh volumes start with
an empty inventory. Compose retains ChromaDB, review history, NVD snapshots,
and embedding caches across restarts. The image contains application code and
configuration. Orion, demo CSVs, and local runtime data stay outside the build
context. The app runs as a non-root user and binds to localhost.

```powershell
docker compose logs -f app
docker compose down
```

`down` preserves named volumes. Set `APP_PORT=8502` in `.env` if another app uses
8501. `GEMINI_MODEL` optionally changes the model default. API keys are entered in
the UI and are not part of the image or Compose configuration. Rebuild after
code changes with `docker compose up -d --build app`.

## Manual asset import

1. Open **Asset Inventory → Import assets**, choose one or more CSVs, review the combined preview,
   and click **Import assets** to write the rows.
2. For a local demo, choose `data/private/manual-import/demo/01_demo_asset_inventory.csv`.
   For Orion baseline testing, choose `data/private/manual-import/orion/03_orion_baseline_inventory.csv`.
   These paths exist only in checkouts where the files were supplied.
3. For document RAG, use **Upload evidence** after importing the matching asset
   CSVs. Select CSV or attributed JSONL evidence files together. See the
   [local data layout](../data/README.md) for the paired evidence files.

For an independent local Docker inventory test, put new volume names for
`chroma-data` and `app-data` in the ignored `compose.override.yaml` and recreate
the app. To use the original project volumes again, run
`docker compose -f compose.yaml up -d --no-deps app`.

## Custom sources

```powershell
.\.venv\Scripts\python.exe scripts/ingest_assets.py --v2 --asset-csv ./data/private/assets.csv
.\.venv\Scripts\python.exe scripts/ingest_assets.py --context-jsonl ./data/private/context.jsonl --validate-only
.\.venv\Scripts\python.exe scripts/ingest_assets.py --context-jsonl ./data/private/context.jsonl
```

`--persist-directory PATH` isolates an experiment database. Use the matching
directory in the experiment runner; the default UI uses `./chroma_db`.
