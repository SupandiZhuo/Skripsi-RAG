"""Build review groups without changing the scanner report."""

import hashlib
import json


def _group_id(asset_id, target, finding_ids):
    key = json.dumps((asset_id, target, finding_ids), separators=(",", ":"))
    return "group-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def group_findings(report, target_assets, *, finding_assets=None):
    """Group repeats of the same scanner check on one mapped asset and target."""
    buckets = {}
    for finding in report["findings"]:
        finding_id = finding["finding_id"]
        target = finding["target"]
        asset_id = (finding_assets or {}).get(finding_id, target_assets.get(target)) or ""
        name = finding.get("name") or ""
        module = finding.get("module") or ""
        status = "confirmed"
        key = (finding_id,)
        if finding["import_status"] != "ready":
            status = "excluded"
        elif not asset_id:
            status = "unmapped"
        elif target.strip() and module.strip() and name.strip():
            key = (asset_id, target, module, name)

        if key not in buckets:
            buckets[key] = {
                "asset_id": asset_id,
                "target": target,
                "name": name,
                "module": module,
                "finding_ids": [],
                "grouping_status": status,
            }
        buckets[key]["finding_ids"].append(finding_id)

    groups = list(buckets.values())
    for group in groups:
        finding_ids = group["finding_ids"]
        group["group_id"] = _group_id(group["asset_id"], group["target"], finding_ids)
        if len(finding_ids) > 1:
            group["grouping_status"] = "grouped"
    return groups
