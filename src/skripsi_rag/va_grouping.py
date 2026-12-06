"""Build and resolve review groups without changing the scanner report."""

import hashlib
import json
from collections.abc import Iterable, Mapping


def _group_id(asset_id, target, finding_ids):
    key = json.dumps((asset_id, target, finding_ids), separators=(",", ":"))
    return "group-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def suggest_groups(report, target_assets, *, finding_assets=None):
    """Propose repeats of the same scanner check on one mapped asset and target."""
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
            group["grouping_status"] = "suggested"
    return groups


def _split_group(group, partitions):
    if not isinstance(partitions, (list, tuple)) or len(partitions) < 2:
        raise ValueError("A split needs at least two partitions.")

    positions = {finding_id: index for index, finding_id in enumerate(group["finding_ids"])}
    assigned = set()
    children = []
    for partition in partitions:
        if not isinstance(partition, (list, tuple)) or not partition:
            raise ValueError("Each split partition must contain finding IDs.")
        for finding_id in partition:
            if not isinstance(finding_id, str) or finding_id not in positions or finding_id in assigned:
                raise ValueError("A split must assign each finding in the group exactly once.")
            assigned.add(finding_id)

        finding_ids = sorted(partition, key=positions.__getitem__)
        children.append({
            **group,
            "finding_ids": finding_ids,
            "group_id": _group_id(group["asset_id"], group["target"], finding_ids),
            "grouping_status": "confirmed",
        })
    if len(assigned) != len(positions):
        raise ValueError("A split must cover every finding in its group.")
    return children


def resolve_groups(report, target_assets, *, confirmed=(), splits=None, auto_group=False, finding_assets=None):
    """Apply decisions against current suggestions and keep every occurrence."""
    if isinstance(confirmed, (str, bytes)) or not isinstance(confirmed, Iterable):
        raise ValueError("Confirmed groups must be a collection of group IDs.")
    confirmed_ids = set()
    for group_id in confirmed:
        if not isinstance(group_id, str):
            raise ValueError("Confirmed groups must contain group IDs.")
        confirmed_ids.add(group_id)
    if splits is None:
        splits = {}
    if not isinstance(splits, Mapping):
        raise ValueError("Splits must map group IDs to partitions.")

    groups = suggest_groups(report, target_assets, finding_assets=finding_assets)
    editable = {group["group_id"] for group in groups if group["grouping_status"] == "suggested"}
    if not confirmed_ids <= editable or splits.keys() - editable:
        raise ValueError("A grouping decision refers to a stale or unknown suggestion.")
    if confirmed_ids.intersection(splits):
        raise ValueError("Confirm or split a suggestion once.")

    resolved = []
    for group in groups:
        group_id = group["group_id"]
        if group_id in splits:
            resolved.extend(_split_group(group, splits[group_id]))
        else:
            if group_id in confirmed_ids:
                group["grouping_status"] = "confirmed"
            elif auto_group and group["grouping_status"] == "suggested":
                group["grouping_status"] = "grouped"
            resolved.append(group)

    positions = {finding["finding_id"]: index for index, finding in enumerate(report["findings"])}
    return sorted(resolved, key=lambda group: positions[group["finding_ids"][0]])
