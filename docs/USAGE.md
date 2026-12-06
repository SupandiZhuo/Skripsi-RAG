# Using Skripsi-RAG

## Asset Inventory

1. Open **Asset Inventory** to search your asset table. Use **Import assets**
   to download the template or upload a filled CSV. Each row requires
   `asset_id` and `asset_name`. The app uses `scan_target` to suggest assets
   when you configure service context for a scan target.
2. Review the preview for new assets, updates, unchanged rows, and errors.
   Confirm the import to apply valid changes. The app matches existing assets
   by `asset_id` and preserves their values when optional cells are blank.
   Use **Edit asset** under **Asset details** for occasional corrections.
3. Optionally open **Upload evidence** on the same page and use its CSV
   template or an attributed JSONL file. Each CSV document needs an existing
   `asset_id`, a `source_reference`,
   a `last_updated` date in YYYY-MM-DD format, an explicit `is_synthetic`
   value of `true` or `false`, and the document `content`. The `title` is
   optional. Confirm valid rows after preview. Reuse the same asset ID and
   source reference to update a document.

A fresh inventory is empty. The private demo and Orion inventory/evidence pairs
are listed in the [data guide](../data/README.md). The [setup guide](SETUP.md)
also covers explicit CLI imports.

## VA CSV workflow

1. Open **Vulnerability Analysis** and upload an existing Acunetix
   **Vulnerabilities** CSV. Locations exports are rejected. Supported input is
   UTF-8/BOM CSV, up to 10 MB and 10,000 findings.
2. Under **Configure service context (once)**, give the service a name and
   confirm the inventory assets that belong to that scan target. For a
   CVE-backed group, select a **Verified software asset for CVE assessments**
   when you know which component the finding affects. Leave it blank to defer
   CVE assessment when the affected component is uncertain.
3. Choose **Run Analysis**. Mapped detections group automatically by asset,
   scan target, Acunetix `ModuleName`, and finding `Name`. `CVEList` supplies
   reported CVEs and optional `CWEList` supplies weakness categories. Use
   **Settings** to change the model provider.
4. When Gemini is selected, mapped CVEs require an API key and cloud consent
   before NVD lookup or Gemini processing. If either is missing, the findings
   enter local scanner-based review and show that NVD enrichment was blocked.
5. Open a group from **Select a finding to review**. Compare the original
   Acunetix result with the current verdict. **Organizational evidence (RAG)**
   shows the quoted passages, their sources and how they were used. Check
   **Still to verify** for unresolved questions. Use **More information** to
   see affected detections or CVE details.
6. If locations need different outcomes, open **More actions** and split only
   those detections. Use **Record group review** to save the next step and
   your reasoning. For a finding without a CVE, **Confirmed with verified
   evidence** lets you select passages you checked, record their impact, and
   assign a remediation priority when there is enough evidence. The app
   restores decisions and splits when you analyze the same CSV with matching
   group scope again.
7. Under **More information → Export review data**, use **Export group summaries (CSV)**, **Export detections (CSV)**, or
   **Export evidence (JSON)**. The detections CSV has one row per imported
   detection and links each row to its group. Save eligible NVD assessments
   to **Analysis History**.

The importer preserves CVE-less, invalid, scanner-marked false-positive and
unmapped findings. NVD/API/schema failures remain visible instead of disappearing
from the report. Grouped detections retain their original rows, locations,
parameters, and scanner ratings. The importer repairs the recognized Acunetix
layout that omits two empty trailing CVSS4 cells and records the repair. Other
column mismatches remain visible for review.

Malformed NVD/assessment adapter responses fail only their affected cases.
JSON evidence records failure stages/types and exception classes; the Issues
column includes those diagnostics without raw exception messages. Python's CSV
field-size limit also applies; oversized-field errors are reported separately
from malformed quoting or an absent header.

| Next action | When it applies |
| --- | --- |
| Map asset | The target awaits a confirmed inventory asset. |
| Remediate | The NVD assessment supports a remediation priority. |
| Investigate | Applicability is unknown or scanner and inventory evidence disagree. |
| Review | The scanner finding and asset evidence support review without an NVD baseline. |
| Collect evidence | Evidence is missing or the assessment needs verification. |

Review details keep Acunetix ratings, NVD Technical Severity, deterministic
Environmental CVSS, and Organizational Priority in separate fields. Each
distinct CVE in the review item has its own applicability and scores. Supported
NVD CVSS v3.1 Base vectors enter the scoring pipeline. Unknown applicability can
produce an investigation priority and a provisional Environmental CVSS score.
Missing CVEs, unavailable NVD records and unsupported vectors lead to
scanner-based review with the limitation visible in the result.

Document retrieval runs once per mapped review item and searches the approved
service assets for scanner-only groups or the selected component for CVE
assessment. Evidence records include source IDs, relevance scores, and acceptance
decisions. The queue identifies synthetic asset profiles and distinguishes a
missing document collection, an asset without documents, a search with no relevant
results, and a retrieval error. When document evidence is unavailable, review can
use the available scanner evidence and asset profile.

Gemini receives minimized NVD information and organizational evidence after
consent. Scanner-based review uses local retrieval and deterministic rules.
Gemini and Ollama can also interpret scanner findings using a minimized summary.
**RAG only (fast)** retrieves documents for manual review without a scanner AI
assessment. **AI without documents (comparison)** uses the selected model and
asset profiles with document excerpts withheld from scanner review. See the
[research scope](RESEARCH_SCOPE.md) for a paired comparison. The NVD assessment
uses schema-validated CR/IR/AR and per-metric
citations. The CVSS library computes numerical scores. Missing evidence can
produce `X`.

Local inputs belong in `data/private/`. History and exported evidence can contain
target and organization information and must be reviewed before sharing.
History is a JSON array of assessment traces, including evidence and model
payloads. Saves and deletions refuse malformed history rather than replacing it;
repair or restore the file before retrying. Writes use atomic replacement, but
this single-user store does not coordinate concurrent writers.
Retrieval relevance is a similarity score, not a calibrated probability. The
stored `retrieval_confidence` field retains its old name for history compatibility.

Asset metadata edits preserve the existing software-inventory JSON without
rewriting it. Invalid inventory JSON, non-object entries or records without
software names show an editor error instead of silently becoming an empty
inventory. Repair the inventory source before editing its software records.
A primary CPE of `unknown` is accepted as missing evidence, not a verified CPE.

Orion demo business categories are synthetic, and questionnaire summaries
are reported context. The application accepts existing Acunetix exports.
