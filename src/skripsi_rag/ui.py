from dataclasses import asdict
from html import escape
import json
import hashlib
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
import pandas as pd
import streamlit as st
from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from skripsi_rag.rag_retrieval import (
    CONTEXT_COLLECTION_NAME,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_TOP_K,
    get_asset_by_id,
    document_coverage,
    list_all_assets,
    update_asset_metadata,
)
from skripsi_rag.llm_assessment import (
    CUSTOM_PROVIDER, DEFAULT_MODEL, DEFAULT_PROVIDER, custom_chat_endpoint, scanner_output_quality_issue,
)
from skripsi_rag.va_import import parse_acunetix_csv, findings_preview, results_csv
from skripsi_rag.va_batch import batch_rows, case_history_record, group_rows, occurrence_rows, run_va_batch
from skripsi_rag.service_scope import load_services, save_service, validate_members
from skripsi_rag.review_store import (
    evidence_reference, load_report_reviews, load_scan_result, load_scanner_history,
    review_key, save_report_review, save_scan_run,
)
from skripsi_rag.review_workspace import (
    evidence_partition, filter_groups, queue_status, rag_outcome, review_next_action, scanner_summary,
)
from skripsi_rag.processing_progress import format_duration, remaining_text
from skripsi_rag.asset_inventory import (
    SOFTWARE_INVENTORY_FIELD,
    inventory_is_verified,
    is_valid_cpe,
    load_software_inventory,
    save_software_inventory,
)
from skripsi_rag.assessment_history import (
    HistoryReadError,
    delete_record,
    load_history,
    save_assessment,
)
from skripsi_rag.asset_schema_v2 import ALLOWED_VALUES
from skripsi_rag.asset_csv import apply_asset_files, asset_csv_template, preview_asset_files, suggest_asset_id
from skripsi_rag.context_csv import evidence_csv_template, import_evidence_records, preview_evidence_files
from skripsi_rag.ingest_assets import (
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME_V2,
    EMBEDDING_MODEL_NAME,
)

st.set_page_config(
    page_title="Asset Intelligence & Vulnerability Assessment",
    page_icon=":material/security:",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGE_OPTIONS = [
    "Vulnerability Analysis",
    "Asset Inventory",
    "Analysis History",
]

# Native light/dark colors are controlled by .streamlit/config.toml.
# Keep this CSS layout-only; never override native Streamlit widget colors.
APP_LAYOUT_STYLES = """
<style>
/* A compact local research tool: small navigation, generous content width. */
[data-testid="stSidebar"] { min-width: 0; }
[data-testid="stSidebar"][data-collapsed="false"] { width: 240px !important; max-width: 240px; }
[data-testid="stSidebar"][data-collapsed="true"] {
    width: 0 !important; min-width: 0 !important; max-width: 0 !important;
    flex-basis: 0 !important; border: 0; overflow: hidden;
}
/* Keep the title close to the top; the native sidebar header still holds its collapse control. */
[data-testid="stSidebarUserContent"] { padding: 0 0 .5rem; }
[data-testid="stSidebarHeader"] { height: 2.25rem; min-height: 2.25rem; }
[data-testid="stLogoSpacer"] { height: 1.25rem; }
[data-testid="stSidebar"] h1 { font-size: 1.3rem; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .3rem; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    display: flex; width: 100%; min-height: 42px; box-sizing: border-box;
    align-items: center; padding: .5rem .75rem; border-radius: 7px; margin: 0;
    color: inherit;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background-color: color-mix(in srgb, #2563eb 17%, transparent);
    color: inherit;
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display:none; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p {
    color: inherit;
}
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {
    min-height: calc(100dvh - 3rem);
}
[data-testid="stSidebar"] [data-testid="stLayoutWrapper"]:has(> .st-key-sidebar_settings) {
    margin-top: auto;
}
.st-key-sidebar_settings { padding-top: 1.5rem; }
.st-key-sidebar_settings [data-testid="stExpander"] details {
    background: transparent; border: 0; box-shadow: none;
}
.st-key-sidebar_settings summary { min-height: 42px; padding: .5rem .75rem; }
.st-key-nav_page,
.st-key-nav_page [data-testid="stRadio"],
.st-key-nav_page [role="radiogroup"],
.st-key-nav_page [role="radiogroup"] > div {
    width: 100%; align-self: stretch;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div { width: 100%; min-width: 0; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child { display:none; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] {
    display: flex; width: 100%; min-width: 0; align-items: center; gap: .65rem;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p {
    margin: 0; line-height: 1.3; white-space: nowrap;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"]::before {
    font-family: 'Material Symbols Rounded'; font-size: 20px;
    line-height: 1; width: 20px; flex-shrink: 0; text-align: center;
}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(1) [data-testid="stMarkdownContainer"]::before { content: 'search'; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(2) [data-testid="stMarkdownContainer"]::before { content: 'database'; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(3) [data-testid="stMarkdownContainer"]::before { content: 'history'; }
/* Streamlit 1.66+ calculates top clearance from theme.paddingTop,
   including the native three-dot toolbar. Do not set a competing CSS padding-top. */
[data-testid="stMainBlockContainer"] {
    width: 100%; max-width: none; margin-inline: 0;
    padding-left: clamp(1.25rem, 2.5vw, 3rem);
    padding-right: clamp(1.25rem, 2.5vw, 3rem);
}
[data-testid="stForm"] { padding: 1.2rem; }
/* Custom result blocks use transparent, inherited colors in both themes. */
.result-card {
    border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
    border-radius: 8px; padding: 18px; min-height: 160px;
    background: transparent; color: inherit;
}
.result-card > strong { font-size: 1.45rem; }
.result-card.priority { background: color-mix(in srgb, #d73a49 7%, transparent); }
.result-card.priority-p2 { background: color-mix(in srgb, #e87916 7%, transparent); }
.result-card.priority-p3 { background: color-mix(in srgb, #d4a72c 8%, transparent); }
.result-card.priority-p4 { background: color-mix(in srgb, #2563eb 7%, transparent); }
.result-card.priority strong { font-size: 1.65rem; }
.result-card .card-label { font-size: .85rem; margin-bottom: 7px; }
.result-card .score { font-size: 2rem; line-height: 1.25; font-weight: 700; }
.result-card .card-note { font-size: .78rem; opacity: .76; margin-top: 8px; }
.requirement-card { min-height: 92px; }
.requirement-card strong {
    display: inline-block; margin-top: 9px; border-radius: 5px;
    padding: 3px 10px; font-size: .95rem;
}
.requirement-high strong, .severity-critical, .severity-high { background: #fee2e2; color: #991b1b; }
.requirement-medium strong, .severity-medium { background: #fef3c7; color: #92400e; }
.requirement-low strong, .severity-low { background: #dcfce7; color: #166534; }
.severity-badge {
    display: inline-block; border-radius: 4px; padding: 2px 8px;
    font-size: .8rem; background: color-mix(in srgb, currentColor 9%, transparent);
}
.summary-card {
    border: 1px solid color-mix(in srgb, #2563eb 26%, transparent);
    border-radius: 8px; padding: 18px;
    background: color-mix(in srgb, #2563eb 7%, transparent);
    color: inherit; margin: 10px 0;
}
.summary-card p { color: inherit; white-space: pre-wrap; font-size: .93rem; line-height: 1.7; margin-bottom: 0; }
.review-copy { white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.55; margin: .1rem 0 .45rem; }
.db-status { font-size: .85rem; padding: .7rem 0; }
.db-ready { color: #16a34a; }
.db-error { color: #ef4444; }
@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"] {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    /* Keep touch-friendly native sidebar controls on small screens. */
    [data-testid="stSidebarHeader"] { height: 3rem; min-height: 3rem; }
}
</style>
"""

@st.cache_resource
def load_vector_db():
    """Memuat ChromaDB koleksi Asset Schema v2 hanya sekali."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return Chroma(
        collection_name=COLLECTION_NAME_V2,
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        create_collection_if_not_exists=False,
    )


@st.cache_resource
def load_context_db():
    """Document evidence lives separately from stable asset inventory records."""
    return Chroma(
        collection_name=CONTEXT_COLLECTION_NAME,
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=load_vector_db().embeddings,
        create_collection_if_not_exists=False,
    )


@st.cache_data(ttl="5m")
def load_all_assets_metadata() -> list[dict]:
    """Load every asset metadata record from ChromaDB (small dataset)."""
    return list_all_assets(vector_store)


def _init_session_state():
    st.session_state.setdefault("analysis_asset_id", "")
    st.session_state.setdefault("analysis_asset_preselect", "")
    st.session_state.setdefault("inventory_selected_asset_id", "")
    st.session_state.setdefault("analysis_result", None)
    st.session_state.setdefault("analysis_record", None)


_init_session_state()


# Query parameters avoid changing a widget's state after Streamlit has rendered it.
_nav_target = st.query_params.get("nav")
if _nav_target:
    if _nav_target in PAGE_OPTIONS:
        st.session_state.nav_page = _nav_target
    del st.query_params["nav"]
if st.session_state.get("nav_page") not in PAGE_OPTIONS:
    st.session_state.nav_page = "Vulnerability Analysis"

vector_store = None
inventory_missing = False
db_status = None
if st.session_state.nav_page != "Analysis History":
    try:
        with st.spinner("Loading asset database and Hugging Face embeddings (first run may download model files)...", show_time=False):
            vector_store = load_vector_db()
        inventory_count = len(vector_store.get(include=["metadatas"]).get("ids") or [])
        db_status = "Ready" if inventory_count else "Empty inventory"
    except NotFoundError:
        inventory_missing = True
        db_status = "Empty inventory"
    except Exception as exc:
        vector_store = None
        db_status = f"Error: {exc}"


def _asset_label(asset: dict) -> str:
    asset_id = asset.get("asset_id", "?")
    name = asset.get("asset_name", asset_id)
    return f"{asset_id} — {name}"


def _navigate_to(page: str):
    st.query_params.nav = page
    st.rerun()


with st.sidebar:
    st.title(":material/security: Asset Intel")

    page = st.radio(
        "Navigation",
        PAGE_OPTIONS,
        key="nav_page",
        label_visibility="collapsed",
    )
    with st.container(key="sidebar_settings"):
        with st.expander(":material/settings: Settings", expanded=False):
            provider_label = st.selectbox("AI provider", ("Gemini", "Custom"), key="ai_provider")
            if provider_label == "Custom":
                provider = CUSTOM_PROVIDER
                base_url = st.text_input("API URL", placeholder="https://provider.example/v1", key="custom_api_url")
                api_key = st.text_input("API key", type="password", key="custom_api_key")
                model_name = st.text_input("Model name", key="custom_model")
                st.caption("Use an OpenAI-compatible Chat Completions API.")
            else:
                provider = DEFAULT_PROVIDER
                base_url = ""
                api_key = st.text_input("Gemini API Key", type="password", key="gemini_api_key")
                model_name = st.text_input("Gemini model", value=DEFAULT_MODEL, key="gemini_model")
            confidence_threshold = st.slider(
                "Retrieval relevance threshold", min_value=0.0, max_value=1.0,
                value=DEFAULT_CONFIDENCE_THRESHOLD, step=0.05,
                help="Only relevant documents for the selected asset may enter model context.",
            )
        if db_status is not None:
            status_class = "db-ready" if db_status == "Ready" else "db-error"
            st.html(f'<div class="db-status {status_class}">● ChromaDB {escape(db_status)}</div>')

st.html(APP_LAYOUT_STYLES)


def _render_software_inventory(asset: dict, selected_id: str):
    st.markdown("**Installed software records**")
    st.caption("Add software products installed on this asset. Each record may include a valid CPE 2.3 URI for applicability matching.")
    try:
        software = load_software_inventory(asset, strict=True)
        if any(not isinstance(record.get("name"), str) or not record["name"].strip() for record in software):
            raise ValueError("Software inventory contains a record without a software name.")
    except ValueError as exc:
        st.error(f"Software inventory could not be loaded: {exc}")
        st.caption("Repair the inventory source before editing software records. Metadata edits preserve the stored inventory.")
        return
    df_data = [
        {"name": r.get("name", ""), "version": r.get("version", ""), "cpe": r.get("cpe", "")}
        for r in software
    ] if software else [{"name": "", "version": "", "cpe": ""}]

    edited = st.data_editor(
        df_data,
        num_rows="dynamic",
        column_config={
            "name": st.column_config.TextColumn("Software name", required=True),
            "version": st.column_config.TextColumn("Version"),
            "cpe": st.column_config.TextColumn("CPE 2.3 URI", help="e.g. cpe:2.3:a:apache:log4j:2.14.1:*:*:*:*:*:*:*"),
        },
        hide_index=True,
        key=f"sw_editor_{selected_id}",
    )
    verified_inventory = st.checkbox(
        "I verified this is the complete installed-product inventory for this asset.",
        value=inventory_is_verified(asset), key=f"sw_verified_{selected_id}",
        help="Without explicit completeness verification, an absent product remains Unknown rather than Not Applicable.",
    )

    if st.button("Save software inventory", icon=":material/save:", key=f"sw_save_{selected_id}"):
        cleaned = []
        errors = []
        for idx, row in enumerate(edited):
            name = str(row.get("name") or "").strip()
            cpe = str(row.get("cpe") or "").strip()
            if not name:
                continue
            if cpe and cpe != "unknown" and not is_valid_cpe(cpe):
                errors.append(f"Row {idx + 1}: invalid CPE '{cpe}'")
            if verified_inventory and not is_valid_cpe(cpe):
                errors.append(f"Row {idx + 1}: complete verified inventory requires a valid CPE for each software record.")
            original = next((item for item in software if item.get("name") == name
                and item.get("version", "") == str(row.get("version") or "").strip()
                and item.get("cpe", "") == cpe), {})
            cleaned.append({
                **original,
                "name": name,
                "version": str(row.get("version") or "").strip(),
                "cpe": cpe,
            })
        if errors:
            for err in errors:
                st.error(err)
        elif not vector_store:
            st.error("ChromaDB is not ready; cannot save changes.")
        else:
            updates = {SOFTWARE_INVENTORY_FIELD: save_software_inventory(cleaned),
                       "inventory_verified": "true" if verified_inventory else "false"}
            if update_asset_metadata(vector_store, selected_id, updates):
                load_all_assets_metadata.clear()
                st.success("Software inventory saved.")
                st.rerun()
            else:
                st.error("Failed to update software inventory in ChromaDB.")



def _render_asset_detail(assets: list[dict]):
    selected_id = st.session_state.inventory_selected_asset_id
    asset = next((item for item in assets if item.get("asset_id") == selected_id), None)
    if asset is None:
        return

    st.subheader(asset.get("asset_name") or selected_id)
    st.caption(f"Asset ID: {selected_id}")
    _render_evidence_coverage([selected_id])
    if asset.get("is_synthetic") in (True, "true"):
        st.warning("This asset contains demo data. Verify its classifications before acting on recommendations.")
    if st.button("Analyze selected asset", icon=":material/biotech:", key="inventory_analyze_action"):
        st.session_state.analysis_asset_id = selected_id
        st.session_state.analysis_asset_preselect = selected_id
        _reset_analysis_after_import()
        _navigate_to("Vulnerability Analysis")

    def asset_select(field, label, key, *, extra_unknown=True):
        options = list(ALLOWED_VALUES[field])
        if extra_unknown and "unknown" not in options:
            options.insert(0, "unknown")
        default = str(asset.get(field) or options[0])
        if default not in options:
            options.insert(0, default)
        return st.selectbox(label, options, index=options.index(default), key=f"am_{key}_{selected_id}",
                            format_func=lambda value: "Unknown" if value == "unknown" else value)

    with st.expander("Edit asset"):
        with st.form(f"asset_meta_form_{selected_id}"):
            updates = {
                "asset_name": st.text_input("Asset name", value=asset.get("asset_name", ""), key=f"am_name_{selected_id}").strip(),
                "scan_target": st.text_input("Scan target", value=asset.get("scan_target", ""), key=f"am_scan_target_{selected_id}",
                                            help="Enter the exact target recorded by Acunetix.").strip(),
                "environment": asset_select("environment", "Environment", "env"),
                "business_criticality": asset_select("business_criticality", "Business criticality", "crit"),
                "data_sensitivity": asset_select("data_sensitivity", "Data sensitivity", "sens"),
                "internet_exposed": asset_select("internet_exposed", "Internet exposed", "exp"),
            }
            with st.expander("More fields"):
                for field, label, key in (
                    ("description", "Description", "desc"),
                    ("ip_address", "IP address", "ip"),
                    ("owner", "Owner", "owner"),
                    ("owner_contact", "Owner contact", "owner_contact"),
                    ("business_function", "Business function", "business_function"),
                    ("vendor", "Vendor", "vendor"),
                    ("data_classification", "Data classification", "dc"),
                    ("software_name", "Software name", "sw_name"),
                    ("software_version", "Software version", "sw_ver"),
                    ("cpe", "Primary CPE", "cpe"),
                ):
                    box = st.text_area if field == "description" else st.text_input
                    updates[field] = box(label, value=asset.get(field, ""), key=f"am_{key}_{selected_id}")
                for field, label, key in (
                    ("asset_type", "Asset type", "type"),
                    ("network_zone", "Network zone", "zone"),
                    ("confidentiality_requirement", "CR", "cr"),
                    ("integrity_requirement", "IR", "ir"),
                    ("availability_requirement", "AR", "ar"),
                ):
                    updates[field] = asset_select(field, label, key, extra_unknown=key not in {"cr", "ir", "ar"})
            submitted = st.form_submit_button("Save changes", type="primary")

        if submitted:
            cpe = updates["cpe"]
            if cpe != asset.get("cpe", ""):
                updates["inventory_verified"] = "false"
            if not updates["asset_name"]:
                st.error("Asset name is required.")
            elif cpe not in ("", "unknown") and not is_valid_cpe(cpe):
                st.error("Primary CPE must be a valid CPE 2.3 URI.")
            elif not vector_store or not update_asset_metadata(vector_store, selected_id, updates):
                st.error("Asset could not be updated in ChromaDB.")
            else:
                load_all_assets_metadata.clear()
                _reset_analysis_after_import()
                st.session_state.inventory_import_notice = "Asset updated."
                st.rerun()

    with st.expander("Software inventory"):
        _render_software_inventory(asset, selected_id)


def _reset_analysis_after_import():
    st.session_state.va_batch = None
    st.session_state.analysis_saved = False
    st.session_state.analysis_result = None
    st.session_state.analysis_record = None


def _render_asset_import(assets):
    st.download_button("Download asset CSV template", asset_csv_template(),
                       file_name="asset_inventory_template.csv", mime="text/csv")
    uploads = st.file_uploader("Asset CSV files", type=["csv"], accept_multiple_files=True, key="asset_csv_upload")
    if not uploads:
        return

    files = [(upload.name, upload.getvalue()) for upload in uploads]
    preview, file_errors = preview_asset_files(files, assets)
    rows = [
        {"Source file": item["source_file"], "Row": item["row_number"],
         "Asset ID": item["asset_id"], "Asset name": item["asset_name"],
         "Action": item["action"].capitalize(), "Details": " ".join(item["errors"])}
        for item in preview
    ]
    rows.extend({"Source file": name, "Row": None, "Asset ID": "", "Asset name": "",
                 "Action": "Invalid file", "Details": error} for name, error in file_errors)
    st.dataframe(pd.DataFrame(rows).astype({"Row": "Int64"}), hide_index=True, width="stretch")
    changes = sum(item["action"] in {"add", "update"} for item in preview)
    has_errors = bool(file_errors) or any(item["action"] == "invalid" for item in preview)
    if has_errors:
        st.caption("Invalid files and rows will be skipped.")
    if vector_store is None and not inventory_missing:
        st.warning("The asset inventory is unavailable.")
    if not st.button("Import assets", key="confirm_asset_import", type="primary",
                     disabled=not changes or (vector_store is None and not inventory_missing)):
        return

    try:
        store = vector_store
        if store is None:
            store = Chroma(
                collection_name=COLLECTION_NAME_V2,
                persist_directory=CHROMA_PERSIST_DIR,
                embedding_function=HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME),
                create_collection_if_not_exists=True,
            )
        applied, _ = apply_asset_files(files, store, expected_preview=(preview, file_errors))
    except ValueError as exc:
        load_all_assets_metadata.clear()
        st.error(str(exc))
        return
    except Exception as exc:
        load_all_assets_metadata.clear()
        st.error(f"Asset import failed ({type(exc).__name__}). Refresh inventory before retrying.")
        return
    if vector_store is None:
        load_vector_db.clear()
    load_all_assets_metadata.clear()
    _reset_analysis_after_import()
    st.session_state.pop("inventory_asset_select", None)
    st.session_state.inventory_selected_asset_id = ""
    added = sum(item["action"] == "add" for item in applied)
    updated = sum(item["action"] == "update" for item in applied)
    st.session_state.inventory_import_notice = f"Added {added} assets and updated {updated}."
    if not has_errors:
        st.session_state.inventory_upload_mode = ""
    st.rerun()


def _render_evidence_coverage(asset_ids):
    """Show indexed document coverage without running similarity search or an LLM."""
    asset_ids = sorted(set(asset_ids) - {""})
    if not asset_ids:
        return
    try:
        store = load_context_db()
    except NotFoundError:
        st.info("No organizational document collection yet. Use Asset Inventory → Upload evidence.")
        return
    except Exception:
        st.warning("Cannot open the document collection. Check the ChromaDB directory and embedding configuration.")
        return
    rows = []
    for asset_id in asset_ids:
        coverage = document_coverage(store, asset_id)
        rows.append({"Asset ID": asset_id, "Indexed documents": coverage["documents"],
                     "Indexed chunks": coverage["chunks"], "Status": coverage["status"].replace("_", " ")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Indexed coverage is not relevance or decision support. Each finding still requires accepted evidence.")
    if any(row["Status"] == "asset has no documents" for row in rows):
        st.warning("Upload organizational evidence with the exact mapped asset ID to avoid missing-document fallback.")


def _render_evidence_import(assets):
    st.download_button("Download evidence CSV template", evidence_csv_template(),
                       file_name="asset_evidence_template.csv", mime="text/csv")
    if not assets or vector_store is None:
        st.info("Import assets before uploading their evidence.")
        return
    st.caption("Import assets first and use exact asset IDs. "
               "Use one format per source to avoid duplicate evidence. Keep synthetic test evidence separate.")
    uploads = st.file_uploader("Evidence CSV or JSONL files", type=["csv", "jsonl"],
                               accept_multiple_files=True, key="evidence_csv_upload")
    if not uploads:
        return
    files = [(upload.name, upload.getvalue()) for upload in uploads]
    preview = preview_evidence_files(files, {asset["asset_id"] for asset in assets})
    rows = preview.rows + [
        {"Source file": name, "Row": None, "Asset ID": "", "Title": "",
         "Source reference": "", "Status": "Invalid file", "Detail": error}
        for name, error in preview.file_errors
    ]
    st.dataframe(pd.DataFrame(rows).astype({"Row": "Int64"}), hide_index=True, width="stretch")
    has_errors = bool(preview.file_errors) or len(preview.rows) != len(preview.records)
    if has_errors:
        st.caption("Invalid files and rows will be skipped.")
    if not st.button("Import evidence", key="confirm_evidence_import", type="primary",
                     disabled=not preview.records):
        return

    indexing_status = st.empty()
    index_start = time.monotonic()
    try:
        current_ids = {asset["asset_id"] for asset in list_all_assets(vector_store) if asset.get("asset_id")}
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(import_evidence_records, preview.records, current_ids,
                                     persist_directory=CHROMA_PERSIST_DIR, embeddings=vector_store.embeddings)
            while not future.done():
                indexing_status.info(f"Indexing {len(preview.records)} documents · {format_duration(time.monotonic() - index_start)} elapsed · ETA unavailable while embedding")
                time.sleep(0.5)
            future.result()
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Evidence import failed ({type(exc).__name__}). Review the files before retrying.")
        return
    finally:
        indexing_status.empty()
    load_context_db.clear()
    _reset_analysis_after_import()
    st.session_state.inventory_import_notice = f"Imported {len(preview.records)} evidence documents in {format_duration(time.monotonic() - index_start)}."
    if not has_errors:
        st.session_state.inventory_upload_mode = ""
    st.rerun()


def _render_asset_inventory():
    st.header(":material/database: Asset Inventory")
    with st.container(horizontal=True):
        if st.button("Import assets", icon=":material/upload_file:", type="primary", key="import_assets"):
            current = st.session_state.get("inventory_upload_mode")
            st.session_state.inventory_upload_mode = "" if current == "assets" else "assets"
        if st.button("Upload evidence", key="upload_evidence"):
            current = st.session_state.get("inventory_upload_mode")
            st.session_state.inventory_upload_mode = "" if current == "evidence" else "evidence"
    if notice := st.session_state.pop("inventory_import_notice", None):
        st.success(notice)
    assets = [asset for asset in load_all_assets_metadata() if asset.get("asset_id")]
    import_mode = st.session_state.get("inventory_upload_mode")
    if import_mode == "assets":
        _render_asset_import(assets)
    elif import_mode == "evidence":
        _render_evidence_import(assets)
    if not assets:
        st.info("Import an asset CSV to start the inventory.")
        return

    search = st.text_input("Search assets", placeholder="Name, ID, IP, or scan target", key="inv_search").strip().casefold()
    filtered = [
        asset for asset in assets
        if not search or any(search in str(asset.get(field, "")).casefold()
                             for field in ("asset_name", "asset_id", "ip_address", "scan_target"))
    ]
    if not filtered:
        st.session_state.inventory_selected_asset_id = ""
        st.info("No assets match your search.")
        return
    st.dataframe(pd.DataFrame([
        {"Asset ID": asset["asset_id"], "Asset name": asset.get("asset_name", ""),
         "Environment": asset.get("environment", "unknown"),
         "Business Criticality": asset.get("business_criticality", "unknown"),
         "Scan target": asset.get("scan_target", "")}
        for asset in filtered
    ]), hide_index=True, width="stretch")

    asset_by_id = {asset["asset_id"]: asset for asset in filtered}
    current_selection = st.session_state.get("inventory_asset_select", "")
    if current_selection not in asset_by_id:
        current_selection = st.session_state.get("inventory_selected_asset_id", "")
    if current_selection not in asset_by_id:
        current_selection = ""
    st.session_state.inventory_asset_select = current_selection
    selected_id = st.selectbox(
        "Asset details", options=[""] + list(asset_by_id), key="inventory_asset_select",
        format_func=lambda aid: "Select an asset" if not aid else _asset_label(asset_by_id[aid]),
    )
    st.session_state.inventory_selected_asset_id = selected_id
    if selected_id:
        _render_asset_detail(filtered)


def _new_analysis():
    st.session_state.analysis_result = None
    st.session_state.analysis_record = None
    st.session_state.analysis_saved = False
    st.session_state.cloud_consent = False
    st.session_state.va_batch = None
    st.session_state.va_report = None
    st.session_state.va_report_digest = None
    st.session_state.va_upload_generation = st.session_state.get("va_upload_generation", 0) + 1
    st.session_state.analysis_asset_select = ""
    st.session_state.pop("va_preselected_asset", None)


def _render_analysis_result():
    """Render the selected CVE summary from the session state."""
    result = st.session_state.analysis_result
    asset = result["asset_metadata"]
    st.caption(f"{_asset_label(asset)}  |  {result['cve_id']}")
    priority, base, environmental = st.columns([1.4, 1, 1])
    labels = {"P1": "Urgent", "P2": "High", "P3": "Medium", "P4": "Low"}
    remediation_priority = result.get("priority")
    investigation = result.get("investigation_priority")
    if remediation_priority:
        priority_text = f"{remediation_priority} — {labels.get(remediation_priority, '')}"
        priority_note = "Organizational remediation priority"
    elif investigation:
        priority_text = f"{investigation} — Investigate"
        priority_note = "Investigation priority only · applicability not confirmed"
    else:
        priority_text = "Not Applicable" if result.get("applicability") == "Not Applicable" else "Undetermined"
        priority_note = "No organizational remediation priority assigned"
    priority_class = {"P1": " priority", "P2": " priority priority-p2", "P3": " priority priority-p3", "P4": " priority priority-p4"}.get(remediation_priority, "")
    priority.html(
        '<div class="result-card' + priority_class + '">'
        '<div class="card-label">Organizational Priority</div>'
        f'<strong>{escape(priority_text)}</strong><div class="card-note">{escape(priority_note)}</div></div>'
    )
    for column, label, value, severity, source in (
        (base, "Base CVSS", result.get("base_score"), result.get("base_severity", "—"), result.get("base_source", "NVD")),
        (environmental, "Environmental CVSS", result.get("context_score"), result.get("environmental_severity", "—"), "Deterministic · CR / IR / AR"),
    ):
        score_text = f"{value:.1f}" if value is not None else "—"
        severity_class = {"Critical": "severity-critical", "High": "severity-high", "Medium": "severity-medium", "Low": "severity-low"}.get(severity, "")
        column.html(f'<div class="result-card"><div class="card-label">{escape(label)}</div>'
                    f'<div class="score">{escape(score_text)}</div><span class="severity-badge {severity_class}">{escape(str(severity))}</span>'
                    f'<div class="card-note">Technical severity · {escape(str(source))}</div></div>')
    with st.container(border=True):
        status = result.get("applicability", "Unknown")
        with st.container(horizontal=True):
            st.markdown("**Applicability**")
            st.badge(status, color="green" if status == "Confirmed" else "gray")
        if status == "Unknown":
            st.caption("Unknown — not confirmed. Investigation priority is not remediation priority.")
        st.write(result.get("applicability_explanation", ""))
        if status == "Not Applicable":
            st.caption("CVSS describes technical vulnerability severity; it does not imply this asset is affected.")
    model_output = result.get("model_output", {})
    if model_output:
        st.markdown("**Environmental Requirements**")
        for column, label, field in zip(st.columns(3), ("Confidentiality (CR)", "Integrity (IR)", "Availability (AR)"),
                                        ("confidentiality_requirement", "integrity_requirement", "availability_requirement")):
            code = model_output.get(field, "X")
            value = {"H": "High", "M": "Medium", "L": "Low", "X": "Not Defined"}.get(code, "Not Defined")
            requirement_class = {"H": "requirement-high", "M": "requirement-medium", "L": "requirement-low"}.get(code, "")
            column.html(f'<div class="result-card requirement-card {requirement_class}"><div class="card-label">{escape(label)}</div>'
                        f'<strong>{escape(value)}</strong></div>')
        st.html('<div class="summary-card"><strong>AI Assessment Summary</strong>'
                f'<p>{escape(str(model_output.get("justification", "No model summary available.")))}</p></div>')
    else:
        st.info("No validated model assessment is available for this case; CR/IR/AR have not been assigned.")
    record = st.session_state.analysis_record
    if st.session_state.get("analysis_saved"):
        st.success("Assessment saved to history.")
    elif record and st.button("Save to history", icon=":material/save:", key="save_analysis"):
        try:
            save_assessment(record)
            if not any(item.id == record.id for item in load_history()):
                st.error("History save could not be verified.")
            else:
                st.session_state.analysis_saved = True
                st.rerun()
        except Exception as exc:
            st.error(f"History save failed: {exc}")



_DOCUMENT_STATUS_LABELS = {
    "available": "Document evidence available",
    "collection_missing": "Document collection missing",
    "asset_has_no_documents": "No documents for this asset",
    "no_relevant_documents": "No relevant documents",
    "retrieval_failed": "Document retrieval failed",
    "unavailable": "Document store unavailable",
    "not_checked": "Not checked",
}


def _render_group_detections(detections):
    locations = {}
    for detection in detections:
        locations.setdefault(detection["Location"], []).append(detection)
    st.markdown("**Affected locations**")
    st.dataframe(pd.DataFrame([
        {"Location": location or "Location missing", "Detections": len(occurrences),
         "Parameters": ", ".join(dict.fromkeys(row["Parameter"] for row in occurrences if row["Parameter"]))}
        for location, occurrences in locations.items()
    ]), hide_index=True, width="stretch")


def _render_group_scanner_notes(findings):
    notes = {}
    for label, field in (("Description", "description"), ("Impact", "impact"), ("Recommendation", "recommendation")):
        variants = {}
        for finding in findings:
            value = finding[field].strip()
            if value:
                variants.setdefault(value, []).append(finding["row_number"])
        if variants:
            notes[label] = variants
    if not notes:
        return
    import html, re
    for label, variants in notes.items():
        st.markdown(f"**Scanner {label.lower()}**")
        for value, rows in variants.items():
            if len(variants) > 1:
                listed = ", ".join(map(str, rows[:5]))
                extra = f" and {len(rows) - 5} more" if len(rows) > 5 else ""
                st.caption(f"Report rows {listed}{extra}")
            _plain_review_text(html.unescape(re.sub(r"<[^>]+>", " ", value)))


def _scanner_model_rejected(review):
    return (review.get("model_review_status") == "rejected" or
            bool(scanner_output_quality_issue(review.get("model_output") or {})))


def _plain_review_text(value):
    # Untrusted model/document/scanner text is plain, escaped and wraps naturally.
    st.html('<div class="review-copy">' + escape(str(value or "")) + '</div>')


def _render_evidence_card(excerpt, partition):
    metadata = excerpt.get("metadata") or {}
    eid = excerpt["evidence_id"]
    relevance = excerpt.get("relevance_score")
    role = {
        "exposure": "Exposure",
        "potential_consequence": "Potential consequence",
        "finding_specific": "Finding-specific context",
    }.get(partition["roles"].get(eid))
    if eid in partition["analyst"]:
        label = "Verified by the analyst for this scope"
    elif eid in partition["priority"]:
        label = "Cited for verification priority"
    elif eid in partition["applied_cve"]:
        label = "Supports Environmental CVSS · " + ", ".join(sorted(partition["applied_cve"][eid]))
    elif eid in partition["decision"]:
        label = "Cited for review decision"
    elif eid in partition["cve"]:
        label = "Cited in CVE assessment · " + ", ".join(sorted(partition["cve"][eid]))
    elif eid in partition["cited"]:
        label = "Cited by AI (advisory)"
    else:
        label = "Retrieved only — not cited"
    if role:
        label = f"{role} · {label}"
    with st.container(border=True):
        st.html('<div class="review-copy"><strong>' + escape(str(metadata.get("title") or metadata.get("source") or "Organizational excerpt")) + '</strong></div>')
        st.caption(label + (f" · Relevance {relevance:.2f}" if isinstance(relevance, (int, float)) else ""))
        _plain_review_text(excerpt.get("content"))
        st.caption(" · ".join(str(x) for x in (metadata.get("asset_id"), metadata.get("source_reference"), metadata.get("last_updated")) if x))
        if str(metadata.get("is_synthetic", "")).lower() == "true":
            st.caption("Synthetic evidence")


def _render_group_rag(partition, review, document_status, priority, assessments):
    st.markdown("#### Organizational evidence (RAG)")
    st.markdown("**" + rag_outcome(partition, priority, review) + "**")
    model_status = review.get("model_review_status")
    model_label = {"custom": "Custom provider", "gemini": "Gemini"}.get(review.get("requested_provider"), "Gemini")
    if _scanner_model_rejected(review):
        st.caption(f"The {model_label} assessment did not pass validation. Review the available evidence manually.")
    elif model_status == "failed":
        st.caption(f"{model_label} assessment failed. Review the available evidence manually.")
    elif model_status == "blocked":
        messages = {
            "cloud_consent_required": f"{model_label} assessment requires your consent.",
            "api_key_required": f"Enter an API key for {model_label} in Settings to run AI assessment.",
        }
        message = messages.get(review.get("model_skip_reason"))
        if message:
            st.caption(message)
    elif model_status == "accepted" and not partition["analyst"]:
        reason = (review.get("model_output") or {}).get("reason")
        if reason:
            st.markdown(f"**{model_label} assessment**")
            _plain_review_text(reason)
    if not partition["all"]:
        st.caption(document_status + ". Check the business service mapping and uploaded evidence.")
        return
    if partition["applied_cve"]:
        metrics_by_cve = {item for metrics in partition["applied_cve"].values() for item in metrics}
        for cve, case in assessments.items():
            if not any(item.startswith(cve + " ") for item in metrics_by_cve):
                continue
            assessment = case["assessment"]
            rule = (assessment.get("priority_result") or {}).get("rule_contributions") or []
            if any(item.get("evidence_source") == "contextual.cvss_environmental_score" for item in rule):
                st.caption(f"{cve} · The priority rule used this Environmental CVSS score. A change to its priority band was not measured.")
    for excerpt in partition['featured']:
        _render_evidence_card(excerpt, partition)
    if partition['other']:
        st.caption(f"More retrieved excerpts in Finding details ({len(partition['other'])}).")


def _render_analyst_review(group, report):
    if (group.get("patch_priority") or {}).get("kind") == "Informational":
        return
    saved = group.get("analyst_review") or {}
    group_id = group["group_id"]
    excerpts = {item["evidence_id"]: item for item in (group.get("retrieval") or {}).get("accepted", [])}
    saved_evidence = {item["evidence_id"] for item in saved.get("evidence", [])}
    scanner_only = not group.get("cve_ids")
    options = ["Review pending", "Needs more evidence", "False positive"]
    if scanner_only:
        options.append("Confirmed")
        if excerpts or saved.get("context_confirmed"):
            options.append("Confirmed with verified evidence")
    current = saved.get("outcome", options[0])
    if current == "Confirmed" and saved.get("context_confirmed"):
        current = options[-1]
    with st.expander("Record group review"):
        st.caption("Save one decision and note for the whole group. Your decision appears in Analysis History.")
        if saved.get("saved_at"):
            st.caption("Saved for this report and group")
        with st.form(f"va_analyst_review_{group_id}"):
            choice = st.selectbox("Group decision", options, index=options.index(current) if current in options else 0)
            note = st.text_area("Review note", value=saved.get("note", ""), max_chars=1000,
                                placeholder="Which affected locations, access rules or consequences did you verify?")
            selected, impact = [], None
            if scanner_only and excerpts:
                selected = st.multiselect("Passages you verified against all affected locations", list(excerpts),
                    default=[eid for eid in excerpts if eid in saved_evidence],
                    format_func=lambda eid: " · ".join(filter(None, (
                        (excerpts[eid].get("metadata") or {}).get("title") or eid,
                        (excerpts[eid].get("metadata") or {}).get("asset_id"),
                    ))),
                    help="If the same evidence does not apply to every affected location, choose Needs more evidence and identify the remaining locations in your note.")
                impact = st.selectbox("Verified organizational impact", ["material", "limited"],
                                      index=["material", "limited"].index(saved["impact"]) if saved.get("impact") else None,
                                      placeholder="Select the verified impact", format_func=str.capitalize)
            if st.form_submit_button("Save group decision", type="primary"):
                context_confirmed = choice == "Confirmed with verified evidence"
                if choice != options[0] and not note.strip():
                    st.error("Add a review note to support your decision.")
                elif context_confirmed and (not selected or not impact):
                    st.error("Select the passages you verified and record their impact before saving.")
                else:
                    record = {"outcome": "Confirmed" if context_confirmed else choice,
                              "context_confirmed": context_confirmed, "note": note.strip(),
                              "impact": impact if context_confirmed else None,
                              "evidence": [evidence_reference(excerpts[eid]) for eid in selected] if context_confirmed else []}
                    record.update(filename=report.get("filename"), finding=group["name"])
                    try:
                        group["analyst_review"] = save_report_review(report["report_id"], review_key(group), record)
                    except (OSError, sqlite3.Error):
                        st.error("The decision could not be saved. Your review remains open.")
                    else:
                        st.rerun()


def _render_va_batch_results(batch):
    if not batch.get("groups"):
        st.info("Run analysis to build the review queue for this report.")
        return
    from skripsi_rag.patch_priority import annotate_patch_priorities, priority_label
    annotate_patch_priorities(batch)
    groups = {g['group_id']: g for g in batch['groups']}
    rows = batch_rows(batch)
    summary = sorted(group_rows(batch), key=lambda r: (r.get("Patch rank") is None, r.get("Patch rank") or 0))
    detections = occurrence_rows(batch)
    findings = {f['finding_id']: f for f in batch['report']['findings']}
    indices_by_group = {gid: [] for gid in groups}
    for index, case in enumerate(batch['cases']):
        if case.get('group_id') in indices_by_group:
            indices_by_group[case['group_id']].append(index)

    st.subheader("Finding review queue")
    st.caption(f"{len(groups)} groups from {len(detections)} Acunetix detections · "
               f"{sum(bool(g.get('patch_priority', {}).get('rag_priority_change')) for g in groups.values())} group priorities raised by document evidence")
    st.caption("Provisional priority helps order verification. Remediation priority orders fixes for confirmed findings.")
    filter_col, search_col = st.columns([1, 2])
    priority_filter = filter_col.selectbox("Priority filter", ("All findings", "P1", "P2", "P3", "P4", "Unranked"), key="va_priority_filter")
    search = search_col.text_input("Search findings", placeholder="Finding, CWE, CVE or service", key="va_review_search")
    visible = filter_groups(groups.values(), search)
    if priority_filter != "All findings":
        visible = [g for g in visible if (g.get("patch_priority") or {}).get("tier") == (None if priority_filter == "Unranked" else priority_filter)]
    if not visible:
        st.info("No matching review groups. Change the filter or search to continue.")
        with st.expander("Export review data", expanded=False):
            _render_review_exports(batch, summary, detections)
        return
    group_evidence = {}
    queue = []
    for item in visible:
        gid = item['group_id']
        cases = [batch['cases'][i] for i in indices_by_group[gid]]
        review = next((c['scanner_review'] for c in cases if c.get('scanner_review')), {})
        assessments = {c['cve_id']: c for c in cases if c.get('cve_id') and c.get('assessment')}
        p = item.get('patch_priority') or {}
        partition = evidence_partition(item.get('retrieval'), review, assessments,
                                       rejected=_scanner_model_rejected(review), priority=p)
        group_evidence[gid] = (review, assessments, partition)
        scope = (item.get('service_scope') or {}).get('name') or item.get('asset_id') or item.get('target')
        queue.append({
            'Priority': priority_label(p), 'Finding': item['name'],
            'Scope': f"{scope or 'Unmapped'} · {item['detection_count']} detections",
            'Next action': review_next_action(item), 'RAG contribution': rag_outcome(partition, p, review),
        })
    with st.expander("Ranked findings", expanded=True):
        st.dataframe(pd.DataFrame(queue), hide_index=True, width="stretch", height=min(320, 38 + 35 * len(queue)),
                     column_config={'Finding': st.column_config.TextColumn(width='medium')})

    options = [g['group_id'] for g in visible]
    if st.session_state.get('va_group_select') not in options:
        st.session_state['va_group_select'] = options[0]
    group_id = st.selectbox("Select a finding to review", options, key="va_group_select",
                            format_func=lambda gid: f"{priority_label(groups[gid].get('patch_priority') or {})} · {groups[gid]['name']} ({groups[gid]['detection_count']})")
    position = options.index(group_id)
    prev, pos, nxt = st.columns([1, 2, 1])
    def jump(gid):
        st.session_state['va_group_select'] = gid
    prev.button("← Previous", disabled=position == 0, on_click=jump, args=(options[max(position-1,0)],), key="va_review_prev")
    pos.caption(f"Finding {position+1} of {len(options)} · {len(groups)} total groups")
    nxt.button("Next →", disabled=position == len(options)-1, on_click=jump, args=(options[min(position+1,len(options)-1)],), key="va_review_next")
    group = groups[group_id]
    group_detections = [d for d in detections if d['Group ID'] == group_id]
    group_findings = [findings[fid] for fid in group['finding_ids']]
    case_indices = indices_by_group[group_id]
    review, assessments, partition = group_evidence[group_id]
    triage = group.get('triage') or {}
    service = group.get('service_scope') or {}
    st.divider()
    st.subheader(group['name'])
    st.caption(f"{service.get('name') or group.get('asset_id') or 'Unmapped'} · {group['detection_count']} detection(s) · {group['location_count']} location(s)" + (" · " + ', '.join(group['cwe_ids']) if group.get('cwe_ids') else ""))
    if service:
        st.caption("Organizational documents describe the mapped service. Check which component and locations the finding affects.")
    if group.get("cve_ids"):
        st.caption("Reported CVE: " + ", ".join(group["cve_ids"]))
    if group.get('is_synthetic'):
        st.warning("Demo / synthetic asset data")
    locations = list(dict.fromkeys(d.get("Location") for d in group_detections if d.get("Location")))
    if locations:
        st.caption("Affected location" + ("s" if len(locations) > 1 else "") + ":")
        _plain_review_text(locations[0] + (f" (+{len(locations)-1} more in Finding details)" if len(locations) > 1 else ""))
    p = group.get('patch_priority') or {}
    analyst = group.get('analyst_review') or {}
    with st.container(border=True):
        st.caption("NEXT ACTION")
        st.markdown("### " + escape(review_next_action(group)))
        verification = triage.get('verification')
        if analyst.get('outcome') not in (None, 'Review pending'):
            st.caption(f"Reviewer decision · {analyst['outcome']}")
            _plain_review_text(analyst.get('note'))
            if p.get('kind') == 'Remediation' and p.get('fix'):
                _plain_review_text(p['fix'].removeprefix('If confirmed, ').capitalize())
        elif group.get('cve_ids') and p.get('kind') == 'Needs input':
            _plain_review_text(p.get('reason') or group.get('action_reason'))
        else:
            _plain_review_text(verification or group.get('action_reason'))
        st.markdown("#### Acunetix report → current verdict")
        original, verdict = st.columns(2)
        with original:
            st.markdown("**Acunetix reported**")
            _plain_review_text(scanner_summary(group_findings))
            st.caption("CVE reported · " + ", ".join(group['cve_ids']) if group.get('cve_ids') else "No CVE reported")
        with verdict:
            st.markdown("**" + escape(priority_label(p)) + "**")
            if p.get('kind') == 'Provisional':
                st.caption(f"{queue_status(group)} · Verify before fixing")
            elif p.get('kind') == 'Investigation':
                st.caption("Verify affected software and version")
            elif p.get('kind') == 'Remediation':
                st.caption("Organizational remediation priority")
        if p.get('baseline'):
            if p.get('tier'):
                st.caption(f"App priority comparison · Scanner-only {p['baseline']} → current {p['tier']}")
            else:
                st.caption(f"App scanner-only baseline · {p['baseline']}")
        _plain_review_text(p.get('reason'))
        if p.get('mixed_outcomes'):
            st.caption("Showing the highest-ranked outcome. Some detections need a different action or priority.")
        if p.get("kind") == "Provisional":
            st.markdown("**Fix if confirmed**")
            _plain_review_text(p.get('fix', '').removeprefix('If confirmed, '))
        if triage.get('scanner_caveat'):
            st.markdown("**Scanner limitation**")
            _plain_review_text(triage['scanner_caveat'])
    document_status = _DOCUMENT_STATUS_LABELS.get(group.get('evidence_status'), 'Document retrieval status unavailable')
    verification_gap = (review.get("model_output") or {}).get("verification_needed") if review.get("model_review_status") == "accepted" and not _scanner_model_rejected(review) else None
    if not analyst.get("context_confirmed") and p.get("kind") in {"Provisional", "Investigation", "Needs input"}:
        gap = analyst.get("note") if analyst.get("outcome") == "Needs more evidence" else (verification_gap or verification)
        if gap:
            st.markdown("**Still to verify**")
            _plain_review_text(gap)
    _render_group_rag(partition, review, document_status, p, assessments)
    _render_analyst_review(group, batch["report"])
    if assessments:
        _render_group_cve_summary(batch, assessments)
    else:
        st.session_state.analysis_result = None
        st.session_state.analysis_record = None
        st.session_state.analysis_saved = False
    with st.expander("Finding details"):
        _render_group_detections(group_detections)
        _render_group_scanner_notes(group_findings)
        if partition['other']:
            st.markdown("**Additional RAG excerpts**")
            for excerpt in partition['other']:
                _render_evidence_card(excerpt, partition)
        missing = triage.get('missing_profile_fields') or []
        if service or missing:
            st.markdown("**Asset context**")
            if service:
                _plain_review_text(", ".join(service['asset_ids']))
            if missing:
                st.caption("Inventory fields to verify")
                _plain_review_text(", ".join(missing))
        cve_rows = [rows[i] for i in case_indices if batch['cases'][i].get('cve_id')]
        if cve_rows:
            st.markdown("**Reported CVEs**")
            st.caption("Only CVSS v3.1 enters the assessment. Other NVD scores are shown for reference.")
            fields = ["CVE", "NVD Status", "NVD Base CVSS", "Applicability", "Environmental CVSS", "Priority", "Next Action"]
            for row in cve_rows:
                score = row["NVD Base CVSS"]
                reference = row["NVD Reference CVSS"]
                if score is not None:
                    row["NVD Base CVSS"] = f"{score:.1f} · v3.1"
                elif reference is not None:
                    row["NVD Base CVSS"] = f"{reference:.1f} · v{row['NVD Reference CVSS Version']}"
            cve_table = pd.DataFrame(cve_rows)[fields].drop_duplicates()
            cve_table["Applicability"] = cve_table["Applicability"].fillna("Not assessed")
            st.dataframe(cve_table, hide_index=True, width="stretch")
        selected_cve = st.session_state.get('analysis_result')
        if selected_cve:
            st.markdown("**CVSS vectors and priority rationale**")
            st.code(f"NVD base: {selected_cve['vector_string'] or '—'}\nEnvironmental: {selected_cve['modified_vector'] or '—'}", language="text")
            _plain_review_text(selected_cve.get('priority_explanation'))
            remediation = selected_cve["model_output"].get("remediation")
            if remediation:
                st.markdown("**Remediation**")
                _plain_review_text(remediation)
    with st.expander("Export review data"):
        _render_review_exports(batch, summary, detections)


def _render_review_exports(batch, summary, detections):
    st.download_button("Export group summaries (CSV)", results_csv(summary), file_name="va_review_groups.csv", mime="text/csv")
    st.download_button("Export detections (CSV)", results_csv(detections), file_name="va_detections.csv", mime="text/csv")
    st.download_button("Export evidence (JSON)", json.dumps(batch, ensure_ascii=False, indent=2), file_name="va_triage_evidence.json", mime="application/json")


def _restore_batch_reviews(batch):
    try:
        reviews = load_report_reviews(batch["report"]["report_id"])
    except (OSError, ValueError, sqlite3.Error):
        st.warning("Saved decisions could not be restored for this report.")
        return
    for group in batch["groups"]:
        review = reviews.get(review_key(group))
        if review:
            group["analyst_review"] = review


def _render_group_cve_summary(batch, assessments):
    from skripsi_rag.patch_priority import case_priority, rank_key
    cve_options = sorted(assessments, key=lambda cve: rank_key(case_priority(assessments[cve], {}, {})))
    if len(cve_options) > 1:
        if st.session_state.get("va_cve_select") not in assessments:
            st.session_state.pop("va_cve_select", None)
        cve = st.selectbox("CVE assessment", cve_options, key="va_cve_select")
    else:
        cve = next(iter(assessments), None)
    case = assessments.get(cve)
    a = case["assessment"] if case else None
    if not a or a.get("base_score") is None:
        st.session_state.analysis_result = None
        st.session_state.analysis_record = None
        st.session_state.analysis_saved = False
        if a:
            st.info("No NVD base score is available. See Finding details for the reported CVE.")
        return
    asset = a["inputs"]["asset_metadata"]
    record = case_history_record(batch, case, asset)
    st.session_state.analysis_record = record
    st.session_state.analysis_saved = any(item.id == record.id for item in load_history())
    st.session_state.analysis_result = {
        "cve_id": case["cve_id"], "asset_metadata": asset,
        "base_score": a["base_score"], "context_score": a.get("computed_environmental_score"),
        "base_severity": a.get("technical_severity"), "environmental_severity": a.get("environmental_severity"),
        "priority": a.get("deterministic_priority"), "investigation_priority": a.get("investigation_priority"),
        "applicability": record.applicability or "Unknown", "applicability_explanation": record.applicability_explanation,
        "applicability_evidence": record.applicability_evidence, "model_output": a.get("model_output") or {},
        "priority_explanation": record.priority_explanation, "priority_status": record.priority_status,
        "priority_result": a.get("priority_result") or {}, "llm_priority": a.get("llm_priority"),
        "vector_string": record.vector_string, "modified_vector": record.modified_vector,
        "evidence": record.evidence, "nvd_description": a["inputs"]["description"], "base_source": "NVD",
    }
    if a.get("contextual_score_status") == "provisional_unknown_applicability":
        st.warning("Environmental score is provisional: software applicability is Unknown. Investigation priority is not remediation priority.")
    if a.get("status") == "failed":
        st.error("Contextual assessment failed. Only available baseline and evidence are shown.")
    if a.get("warnings"):
        st.warning("Assessment limitations: " + ", ".join(a["warnings"]))
    _render_analysis_result()



def _render_vulnerability_analysis():
    st.header(":material/biotech: Vulnerability Analysis")
    st.caption("Review recommendations and cited organizational evidence. Scan inputs and advanced details remain available below." if st.session_state.get("va_batch") else "Upload a scanner report, select its saved business service context, and review related detections together.")
    assets = load_all_assets_metadata()
    asset_by_id = {a["asset_id"]: a for a in assets}
    preselect = st.session_state.get("analysis_asset_preselect", "")
    if preselect:
        st.session_state.analysis_asset_select = preselect if preselect in asset_by_id else ""
        st.session_state.va_preselected_asset = st.session_state.analysis_asset_select
        st.session_state.analysis_asset_preselect = ""
        st.session_state.va_batch = None
    st.button("New Analysis", key="new_analysis", on_click=_new_analysis)
    results_area = st.container()
    setup_area = st.expander("Scan input and analysis settings — edit or re-run", expanded=False) if st.session_state.get("va_batch") else st.container()
    with setup_area:
        uploaded = st.file_uploader("Acunetix Vulnerabilities CSV", type=["csv"],
                                    key=f"va_upload_{st.session_state.get('va_upload_generation', 0)}",
                                    help="Use the Vulnerabilities export. Locations exports do not contain vulnerability findings.")
        if uploaded is None:
            st.info("Upload the CSV exported from Acunetix to begin. Asset context remains in the existing inventory and organizational documents.")
            return
        content = uploaded.getvalue()
        digest = hashlib.sha256(content).hexdigest()
        if st.session_state.get("va_report_digest") != digest:
            preselected_asset = st.session_state.pop("va_preselected_asset", "")
            st.session_state.pop("analysis_asset_select", None)
            if preselected_asset:
                st.session_state.analysis_asset_select = preselected_asset
            st.session_state.va_report_digest = digest
            st.session_state.va_batch = None
            st.session_state.va_report = None
            st.session_state.cloud_consent = False
            st.session_state.analysis_result = None
            st.session_state.analysis_record = None
            try:
                st.session_state.va_report = parse_acunetix_csv(content, uploaded.name)
            except ValueError as exc:
                st.session_state.va_import_error = str(exc)
            else:
                st.session_state.va_import_error = None
        else:
            st.session_state.pop("va_preselected_asset", None)
        report = st.session_state.get("va_report")
        if not report:
            st.error(st.session_state.get("va_import_error") or "CSV could not be read.")
            return
        st.caption(f"{len(report['findings'])} detections imported.")
        with st.expander(f"Original detections ({len(report['findings'])})"):
            st.dataframe(pd.DataFrame(findings_preview(report)), hide_index=True, width="stretch")
        if report["warnings"]:
            with st.expander(f"Import diagnostics ({len(report['warnings'])})"):
                for warning in report["warnings"]:
                    st.warning(warning)
        st.subheader("Business service context")
        targets = list(dict.fromkeys(f["target"] for f in report["findings"]))
        mapping, service_scopes, technical_asset_targets = {}, {}, []
        finding_assets = {}  # Legacy batch API only; no finding-by-finding UI.
        try:
            services = load_services()
        except (OSError, ValueError):
            st.error("Saved business services could not be read. Restore data/business_services.json before editing or analyzing.")
            return
        for index, target in enumerate(targets):
            key = hashlib.sha256(target.encode()).hexdigest()[:20]
            saved = services.get(target)
            members = []
            if saved:
                try:
                    members = validate_members(saved["asset_ids"], asset_by_id)
                except ValueError as exc:
                    st.warning(str(exc))
            st.text(target or "(Scan target missing)")
            if members:
                st.markdown("**Business service:** " + escape(saved["name"]))
                st.caption(f"{len(members)} approved assets · automatic finding-aware evidence selection")
                st.text(" · ".join(members))
            with st.expander("Edit service context" if members else "Configure service context (once)", expanded=not bool(members)):
                st.caption("Select the assets that actually belong to this scanned service. This is a one-time setup, not an assignment per vulnerability. Do not include unrelated or hypothetical assets.")
                with st.form("service_config_" + key):
                    name = st.text_input("Business service name", value=saved["name"] if saved else "", key="service_name_" + key)
                    suggested = suggest_asset_id(target, assets)
                    default = [aid for aid in (saved["asset_ids"] if saved else [suggested]) if aid in asset_by_id]
                    selected = st.multiselect("Associated inventory assets", list(asset_by_id), default=default,
                        format_func=lambda aid: _asset_label(asset_by_id[aid]), key="service_members_" + key)
                    confirmed = st.checkbox("I confirm these assets belong to this scan target and their context may be used together.", key="service_confirm_" + key)
                    save = st.form_submit_button("Save service context", type="primary")
                if save:
                    if not confirmed:
                        st.warning("Confirm service membership before saving.")
                    else:
                        try:
                            save_service(target, name, selected, asset_by_id)
                        except (ValueError, OSError) as exc:
                            st.error(str(exc))
                        else:
                            st.session_state.va_batch = None
                            st.rerun()
            if not members:
                mapping[target] = ""
                continue
            service_scopes[target] = {"name": saved["name"], "asset_ids": members}
            # This anchor only supports legacy grouping and audit IDs; it is not
            # attributed as the affected asset for scanner-only service assessments.
            mapping[target] = members[0]
            if any(f["target"] == target and f["cve_ids"] for f in report["findings"]):
                technical = st.selectbox("Verified software asset for CVE assessments (optional)", [""] + members,
                    format_func=lambda aid: _asset_label(asset_by_id[aid]) if aid else "Not confirmed — defer CVE assessment",
                    key="service_cve_asset_" + key,
                    help="Only select a component if it is the verified affected software asset for the CVEs in this target. Otherwise leave blank. Scanner-only groups use service context.")
                if technical:
                    mapping[target] = technical
                    technical_asset_targets.append(target)
        effective_assets = set(mapping.values()) | {aid for service in service_scopes.values() for aid in service["asset_ids"]}
        if any(asset_by_id.get(aid, {}).get("is_synthetic") in (True, "true") for aid in effective_assets):
            st.warning("Some mapped asset profiles contain demo data. Verify those assumptions before acting on their recommendations.")
        ready_findings = [finding for finding in report["findings"]
                          if finding["import_status"] == "ready" and finding_assets.get(finding["finding_id"], mapping.get(finding["target"]))]
        if ready_findings:
            with st.expander("Evidence coverage before analysis", expanded=True):
                _render_evidence_coverage(effective_assets)
                gaps = []
                for aid in sorted(effective_assets - {""}):
                    asset = asset_by_id[aid]
                    missing = [label for key, label in (("business_criticality", "criticality"), ("data_sensitivity", "sensitivity"), ("internet_exposed", "exposure"))
                               if str(asset.get(key) or "").lower() in ("", "unknown", "none")]
                    if missing:
                        gaps.append({"Asset": aid, "Missing inventory": ", ".join(missing)})
                if gaps:
                    st.dataframe(pd.DataFrame(gaps), hide_index=True, width="stretch")
                    st.caption("You can still verify scanner findings. Missing facts will not be invented.")
        selected_model = model_name.strip() or (DEFAULT_MODEL if provider == DEFAULT_PROVIDER else "")
        provider_fingerprint = hashlib.sha256(base_url.strip().encode()).hexdigest() if provider == CUSTOM_PROVIDER else ""
        consent_key = f"custom_consent_{digest}_{provider_fingerprint}" if provider == CUSTOM_PROVIDER else "cloud_consent"
        with st.form("va_analysis_form"):
            consent = False
            if ready_findings:
                if provider == CUSTOM_PROVIDER and base_url.strip():
                    st.text(f"Custom API destination · {base_url.strip()}")
                consent = st.checkbox(f"I consent to send the sanitized scanner/CVE summary, asset context and accepted document excerpts to {provider_label} for AI assessment.",
                                      value=False, key=consent_key)
                st.caption("Enable AI assessment only for data approved for the selected destination.")
            submitted = st.form_submit_button("Run Analysis", type="primary", width="stretch")
        if submitted and not any(mapping.values()):
            st.warning("Save at least one confirmed service context before analysis.")
            submitted = False
        if submitted:
            if ready_findings:
                if not consent:
                    st.warning("Consent is required for AI assessment. This run will use local RAG and scanner guidance.")
                elif not api_key.strip():
                    st.warning("Enter an API key in Settings to enable AI assessment. This run will use local RAG and scanner guidance.")
                elif provider == CUSTOM_PROVIDER:
                    try:
                        custom_chat_endpoint(base_url)
                        if not selected_model:
                            raise ValueError("Enter the custom provider model name in Settings.")
                    except ValueError as exc:
                        st.error(str(exc))
                        return
            # Re-read exact IDs before analysis; do not trust a stale inventory preview.
            exact_assets = {aid: get_asset_by_id(vector_store, aid) for aid in effective_assets if aid}
            exact_assets = {aid: asset for aid, asset in exact_assets.items() if asset}
            context_store = None
            context_status = None
            if ready_findings:
                try:
                    context_store = load_context_db()
                except NotFoundError:
                    context_status = "collection_missing"
                    st.warning("Document collection missing. Use Upload evidence in Asset Inventory to add documents.")
                except Exception:
                    context_status = "retrieval_failed"
                    st.warning("Document store unavailable. Review the available scanner and asset profile evidence.")
            started = time.monotonic()
            progress_area = st.container()
            with progress_area:
                progress = st.progress(0.0, text="Preparing review queue…")
                elapsed_col, eta_col, units_col = st.columns(3)
                elapsed_box, eta_box, units_box = elapsed_col.empty(), eta_col.empty(), units_col.empty()
                current_box = st.empty()
            events = Queue()
            def update_work_progress(done, total, stage):
                events.put((done, total, stage, time.monotonic() - started))
            # The worker runs only the backend, never Streamlit. The UI thread polls
            # events so elapsed time updates even during a slow blocking model call.
            try:
                st.session_state.analysis_result = None
                st.session_state.analysis_record = None
                st.session_state.va_batch = None
                done, total, stage, last_completion = 0, 0, "Preparing review", None
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(run_va_batch, report, mapping, exact_assets,
                        api_key=api_key.strip(), model=selected_model, context_store=context_store,
                        provider=provider, base_url=base_url,
                        cloud_consent=consent, relevance_threshold=confidence_threshold, top_k=DEFAULT_TOP_K,
                        grouped=True, scanner_mode="full",
                        context_status=context_status, on_work_progress=update_work_progress,
                        operational_triage=True, service_scopes=service_scopes, technical_asset_targets=technical_asset_targets)
                    while True:
                        while True:
                            try:
                                next_done, total, stage, event_elapsed = events.get_nowait()
                            except Empty:
                                break
                            if next_done > done:
                                last_completion = event_elapsed
                            done = next_done
                        elapsed = time.monotonic() - started
                        progress.progress(done / total if total else 0.0,
                                          text=f"{done} of {total} review work units complete" if total else "Preparing review queue…")
                        elapsed_box.metric("Elapsed time", format_duration(elapsed))
                        eta_box.metric("Estimated remaining", remaining_text(done, total, elapsed, last_completion))
                        units_box.metric("Review units", f"{done}/{total}" if total else "—")
                        current_box.caption(stage + " · Estimates update as review units finish.")
                        if future.done():
                            batch = future.result()
                            break
                        time.sleep(0.5)
                batch["elapsed_seconds"] = time.monotonic() - started
                _restore_batch_reviews(batch)
                st.session_state.va_batch = batch
                st.session_state.va_provider_fingerprint = provider_fingerprint
                st.session_state.va_history_save_failed = False
                try:
                    save_scan_run(batch)
                except (OSError, TypeError, ValueError, sqlite3.Error):
                    st.session_state.va_history_save_failed = True
                st.success(f"Analysis finished in {format_duration(batch['elapsed_seconds'])}.")
                st.session_state.pop("va_group_select", None)
                st.session_state.pop("va_cve_select", None)
                st.session_state.pop("va_review_filter", None)
                st.session_state.pop("va_review_search", None)
            except ValueError as exc:
                st.error(str(exc))
            finally:
                progress.empty()
                elapsed_box.empty()
                eta_box.empty()
                units_box.empty()
                current_box.empty()
        if submitted and st.session_state.get("va_batch"):
            st.rerun()
    if st.session_state.get("va_batch"):
        batch = st.session_state.va_batch
        with results_area:
            if batch["target_assets"] != mapping or batch.get("finding_assets", {}) != finding_assets or batch.get("service_scopes", {}) != service_scopes or batch.get("technical_asset_targets", []) != sorted(technical_asset_targets):
                st.warning("Asset mapping changed. Open scan settings below and run analysis again.")
                return
            if st.session_state.get("va_history_save_failed"):
                st.warning("The scan ran, but its result could not be saved in Analysis History.")
            if (batch.get("requested_model") != selected_model or batch.get("requested_provider") != provider
                    or st.session_state.get("va_provider_fingerprint", "") != provider_fingerprint):
                st.info("Settings changed. The results below describe the previous run. Re-run to apply the new settings.")
            _render_va_batch_results(batch)


def _render_analysis_history():
    st.header(":material/history: Analysis History")
    if batch_id := st.session_state.get("history_open_run"):
        if st.button("← Back to history"):
            st.session_state.pop("history_open_run", None)
            for key in ("va_priority_filter", "va_review_search", "va_group_select", "va_cve_select"):
                st.session_state.pop(key, None)
            st.rerun()
        try:
            batch = load_scan_result(batch_id)
        except (OSError, ValueError, sqlite3.Error):
            st.error("This saved scan result could not be read.")
            return
        if not batch:
            st.info("Only the summary is available for this scan.")
            return
        st.subheader("Saved scan result")
        st.text(f"{batch['report']['filename']} · {batch['created_at'][:19].replace('T', ' ')} UTC")
        st.caption("Showing evidence from this run and the latest decisions for its groups.")
        _restore_batch_reviews(batch)
        _render_va_batch_results(batch)
        return
    try:
        runs, reviews = load_scanner_history()
    except (OSError, ValueError, sqlite3.Error):
        st.error("Scanner history could not be read.")
        runs, reviews = [], []
    st.subheader("Scanner runs")
    if runs:
        st.dataframe(pd.DataFrame([{
            "Date (UTC)": run["timestamp"][:19].replace("T", " "), "Report": run["filename"],
            "Detections": run["detections"], "Groups": run["groups"],
            "Provider": run["provider"].capitalize(), "Model": run["model"],
            "Accepted AI assessments": run["model_assessments"],
            "Result": "Available" if run["result_available"] else "Summary only",
        } for run in runs]), hide_index=True, width="stretch")
        available = {run["batch_id"]: run for run in runs if run["result_available"]}
        if available:
            selected_run = st.selectbox(
                "Saved scan result", list(available), key="history_run_select",
                format_func=lambda key: f"{available[key]['timestamp'][:19].replace('T', ' ')} UTC · {available[key]['filename']}",
            )
            if st.button("Open result", key="history_open_result", type="primary"):
                st.session_state.history_open_run = selected_run
                for key in ("va_priority_filter", "va_review_search", "va_group_select", "va_cve_select"):
                    st.session_state.pop(key, None)
                st.rerun()
    else:
        st.info("New scanner runs appear here automatically after analysis.")
    st.subheader("Group reviews")
    if reviews:
        st.dataframe(pd.DataFrame([{
            "Date (UTC)": review["timestamp"][:19].replace("T", " "), "Report": review["report"],
            "Finding": review["finding"], "Assets": review["assets"], "Decision": review["decision"],
            "Note": review["note"],
        } for review in reviews]), hide_index=True, width="stretch")
    else:
        st.info("Save a decision using Record group review on a finding.")

    st.subheader("Saved CVE assessments")
    try:
        history = load_history(strict=True)
    except HistoryReadError as exc:
        st.error(f"History could not be loaded: {exc}")
        return
    if not history:
        st.info("Use Save to history on a CVE assessment to keep its full details here.")
        return

    st.caption(f"{len(history)} assessment(s) recorded")

    history_table = pd.DataFrame([
        {"Date": record.timestamp[:19].replace("T", " "), "CVE ID": record.cve_id,
         "Asset": record.asset_id, "Priority": record.priority or "—",
         "Investigation Priority": getattr(record, "investigation_priority", None) or "—",
         "Base CVSS": record.base_score, "Env CVSS": record.context_score,
         "Applicability": record.applicability or "Unknown"}
        for record in reversed(history)
    ])
    st.dataframe(history_table, hide_index=True, width="stretch")
    st.download_button("Export history (JSON)", data=json.dumps([asdict(record) for record in history], indent=2),
                       file_name="assessment_history.json", mime="application/json", key="export_history")
    ordered = list(reversed(history))
    if st.session_state.get("history_selected", 0) not in range(len(ordered)):
        del st.session_state["history_selected"]
    selected = st.selectbox("Assessment details", options=range(len(ordered)), key="history_selected",
                            format_func=lambda index: f"{ordered[index].timestamp[:19]} · {ordered[index].cve_id} · {ordered[index].asset_id}")

    for idx, record in [(selected, ordered[selected])]:
        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 1, 1])
            with c1:
                st.markdown(f"**{record.cve_id}** on {record.asset_name or record.asset_id}")
                st.caption(f"{record.timestamp[:19].replace('T', ' ')}")
            with c2:
                st.badge(str(record.priority) if record.priority else "No remediation priority", color="blue")
            with c3:
                if st.button("Delete", key=f"del_hist_{idx}"):
                    try:
                        delete_record(record)
                        remaining = load_history(strict=True)
                        still_present = any(item.id == record.id for item in remaining) if record.id else any(
                            asdict(item) == asdict(record) for item in remaining
                        )
                        if still_present:
                            st.error("History deletion could not be verified.")
                        else:
                            st.rerun()
                    except (HistoryReadError, OSError) as exc:
                        st.error(f"History delete failed: {exc}")

            with st.expander("Details"):
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Base CVSS", record.base_score, border=True)
                col_b.metric("Environmental CVSS", record.context_score if record.context_score is not None else "—", border=True)
                col_c.metric("LLM priority", record.llm_priority, border=True)

                st.markdown("**Organizational Priority (deterministic):**")
                if getattr(record, "investigation_priority", None):
                    st.write(f"Investigation priority only: {record.investigation_priority}; not a remediation priority.")
                if record.priority_status:
                    st.write(f"{record.priority or 'Not assigned'} ({record.priority_status}) — rubric score {record.priority_score}/100")
                else:
                    st.write(record.priority or "Not assigned")
                if record.priority_explanation:
                    st.info(record.priority_explanation)
                if record.priority_missing_evidence:
                    st.error("Missing evidence: " + ", ".join(record.priority_missing_evidence))
                if record.priority_unknown_factors:
                    st.caption("Optional evidence unavailable: " + ", ".join(record.priority_unknown_factors))
                if record.priority_contributions:
                    with st.expander("Rubric contributions"):
                        st.json(record.priority_contributions)
                if record.graph_dependencies:
                    with st.expander("Recorded dependency context"):
                        st.json(record.graph_dependencies)

                if record.applicability:
                    st.markdown("**CVE applicability:**")
                    st.write(f"`{record.applicability}` — {record.applicability_explanation or ''}")
                    if record.applicability_evidence:
                        with st.expander("CPE match evidence"):
                            st.json(record.applicability_evidence)
                st.markdown("**Original vector:**")
                st.code(record.vector_string, language="text")
                st.markdown("**Environmental vector:**")
                st.code(record.modified_vector, language="text")
                st.markdown("**Retrieval relevance:**")
                st.write(record.retrieval_confidence)
                st.caption("Similarity score, not a calibrated probability.")
                if record.evidence and record.evidence.get("llm_justification"):
                    st.markdown("**LLM justification:**")
                    st.info(record.evidence["llm_justification"])
                st.markdown("**Evidence and model input**")
                st.json(record.evidence or {})
                st.markdown("**Validated model output**")
                st.json(getattr(record, "model_output", None) or {})
                st.markdown("**Provenance**")
                st.json(getattr(record, "provenance", None) or {})


if page == "Asset Inventory":
    _render_asset_inventory()
elif page == "Vulnerability Analysis":
    _render_vulnerability_analysis()
elif page == "Analysis History":
    _render_analysis_history()
