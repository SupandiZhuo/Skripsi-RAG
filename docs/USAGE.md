# Using Skripsi-RAG

## Asset Inventory

1. Open **Asset Inventory** to search your asset table. Use **Import assets**
   to download the template or select one or more filled CSVs. Each row requires
   `asset_id` and `asset_name`. The app uses `scan_target` to suggest assets
   when you configure service context for a scan target.
2. Check the combined preview. It shows the source file for each new asset,
   update, unchanged row, or error.
   Confirm the import to apply valid changes. The app matches existing assets
   by `asset_id` and preserves their values when optional cells are blank.
   Supply each asset ID once per batch.
   Use **Edit asset** under **Asset details** for occasional corrections.
3. Optionally open **Upload evidence** on the same page and select multiple
   evidence files. CSV and attributed JSONL can be included in the same batch.
   Each CSV document needs an existing
   `asset_id`, a `source_reference`,
   a `last_updated` date in YYYY-MM-DD format, an explicit `is_synthetic`
   value of `true` or `false`, and the document `content`. The `title` is
   optional. Confirm rows marked **Ready** after preview. Use one file format
   for a given asset and source reference within a batch. Reuse the same asset ID
   and source reference in a later CSV upload to update a document.

A fresh inventory is empty. The private demo and Orion inventory/evidence pairs
are listed in the [data guide](../data/README.md). The [setup guide](SETUP.md)
also covers explicit CLI imports.

## VA CSV workflow

1. Open **Vulnerability Analysis** and upload an existing Acunetix
   **Vulnerabilities** CSV. Locations exports are rejected. Supported input is
   UTF-8/BOM CSV, up to 10 MB and 10,000 findings.
2. Under **Configure service context (once)**, give the service a name and
   confirm the inventory assets that belong to that scan target. For a
   CVE-backed group, use **Verified software asset for CVE assessments
   (optional)** when you know which component the finding affects. Leave it
   blank to defer CVE assessment when the affected component is uncertain.
3. In **Settings**, choose **Gemini** and enter its API key, or choose **Custom**
   and enter an OpenAI-compatible API URL, API key, and model name. Use the
   provider's base URL, including its version path (for example `https://provider.example/v1`),
   or the full `/chat/completions` URL. The URL must be reachable from the running
   app container. Grant consent for that destination and choose **Run Analysis**. Scanner review runs
   **Full AI + RAG**. If the key or consent is missing, the batch continues
   with local retrieval and scanner verification guidance. The result records
   blocked CVE enrichment when applicable.
4. Mapped detections group automatically by asset, scan target, Acunetix
   `ModuleName`, and finding `Name`. `CVEList` supplies reported CVEs and
   optional `CWEList` supplies weakness categories.
5. Open a group from **Select a finding to review**. Compare the original
   Acunetix result with the current verdict. The app's **Scanner-only** baseline
   is its provisional P1–P4 priority from scanner signals.
   **Organizational evidence (RAG)**
   shows the quoted passages, their sources and how they were used. Check
   **Still to verify** for unresolved questions. Open **Finding details** to
   see affected detections, the scanner description and recommendation, and
   any additional retrieved excerpts or CVE results.
6. Use **Record group review** to save your next step and reasoning. For a
   finding without a CVE, **Confirmed with verified evidence** lets you select
   passages you checked, record their impact, and assign a remediation priority
   when there is enough evidence. The app restores group decisions when you
   analyze the same CSV with matching group scope again.
7. Open **Export review data** for **Export group summaries (CSV)**,
   **Export detections (CSV)**, or **Export evidence (JSON)**. The detections
   CSV has one row per imported detection and links each row to its group.
   **Analysis History** automatically saves new scanner results, including
   reports without CVEs. Select a saved scan and choose **Open result** to
   revisit the ranked findings, evidence, CVE assessments, and exports. You can
   also continue group review there. The app uses evidence saved with that run
   and applies the latest group decisions for the same report and scope.
   Older entries marked **Summary only** were recorded before full results
   were saved. **Save to history** still saves a CVE as an individual record.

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
| Map asset / Confirm CVE asset | The target needs an inventory mapping or the CVE needs a verified software component. |
| Remediate | The NVD assessment supports a remediation priority. |
| Verify CVE applicability / Investigate | Applicability is unknown or scanner and inventory evidence disagree. |
| Verify finding / Review configuration | A scanner detection needs technical verification or comparison with configuration policy. |
| Record observation | The scanner reported an informational observation, such as technology detection. |
| Collect evidence | Evidence is missing or the assessment needs verification. |

Review details keep Acunetix ratings, NVD Technical Severity, deterministic
Environmental CVSS, and Organizational Priority in separate fields. Each
distinct CVE in the review item has its own applicability and scores. The app
looks up public NVD records even when the software asset is unconfirmed or AI
is disabled. **Reported CVEs** shows the NVD lookup status and published score
when available. Scores from versions other than v3.1 are marked **Reference only**.
Rejected records remain visible for audit.
The app excludes them from contextual assessment and remediation priority. Supported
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

With consent, the selected AI provider receives a minimized scanner or NVD summary, allowed
asset fields, and accepted evidence excerpts. Scanner retrieval runs locally.
Deterministic rules use the validated assessment to set the provisional
verification priority. Exposure evidence on its own does not raise that
priority. The NVD assessment uses schema-validated CR/IR/AR and per-metric
citations. The CVSS library computes numerical scores. Missing evidence can
produce `X`.

Local inputs belong in `data/private/`. History and exported evidence can contain
target and organization information and must be reviewed before sharing.
Full scanner results and group decisions are kept in `data/scanner_reviews.sqlite3`.
Full CVE history is a JSON array of assessment traces, including evidence and model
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
