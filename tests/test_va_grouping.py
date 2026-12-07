import sqlite3
from contextlib import closing

from skripsi_rag.review_store import load_report_reviews, review_key, save_report_review
from skripsi_rag.va_grouping import group_findings
from skripsi_rag.va_import import parse_acunetix_csv
from test_va_import import HEADERS, csv_bytes, finding


_TARGET = finding()["Target"]
_MAPPING = {_TARGET: "ASSET-A"}


def _parse(*rows):
    return parse_acunetix_csv(csv_bytes(rows, headers=[*HEADERS, "CWEList", "Parameter"]))


def test_grouping_keeps_locations_and_metadata_as_occurrences():
    report = _parse(
        finding(CWEList="CWE-79", Affects="/one", Parameter="first"),
        finding(CWEList="CWE-89", Affects="/two", Parameter="second"),
        finding(CWEList="CWE-79", ModuleName="other-check"),
        finding(CWEList="CWE-79", Name="Other finding"),
        finding(CWEList="CWE-79", Target="https://other.example.test"),
    )
    mapping = {**_MAPPING, "https://other.example.test": "ASSET-A"}
    identifiers = [occurrence["finding_id"] for occurrence in report["findings"]]
    groups = group_findings(report, mapping)

    assert [group["finding_ids"] for group in groups] == [
        identifiers[:2], [identifiers[2]], [identifiers[3]], [identifiers[4]],
    ]
    assert [group["grouping_status"] for group in groups] == ["grouped", "confirmed", "confirmed", "confirmed"]
    assert [occurrence["parameter"] for occurrence in report["findings"][:2]] == ["first", "second"]
    assert groups == group_findings(report, mapping)


def test_unmapped_excluded_and_missing_module_rows_are_isolated():
    report = _parse(
        finding(ModuleName=""),
        finding(ModuleName="", Affects="/another"),
        finding(IsFalsePositive="true"),
        finding(Name=""),
        finding(Target="https://unknown.example.test"),
    )
    groups = group_findings(report, _MAPPING)
    assert all(len(group["finding_ids"]) == 1 for group in groups)
    assert [group["grouping_status"] for group in groups] == [
        "confirmed", "confirmed", "excluded", "excluded", "unmapped",
    ]


def test_repeated_findings_stay_in_one_group_across_nonconsecutive_rows():
    report = _parse(finding(), finding(Name="Other"), finding(Affects="/three"), finding(Affects="/four"))
    repeated, singleton = group_findings(report, _MAPPING)
    first, second, third, fourth = [item["finding_id"] for item in report["findings"]]
    assert repeated["finding_ids"] == [first, third, fourth]
    assert singleton["finding_ids"] == [second]


def test_changed_asset_mapping_changes_group_identity():
    report = _parse(finding(), finding(Affects="/two"))
    group, = group_findings(report, _MAPPING)
    new_mapping = {_TARGET: "ASSET-B"}
    new_group, = group_findings(report, new_mapping)
    assert new_group["group_id"] != group["group_id"]


def test_group_decision_is_restored_without_replaying_legacy_split(tmp_path):
    path = tmp_path / "reviews.sqlite3"
    report = _parse(finding(), finding(Affects="/two"))
    report_id = report["report_id"]
    parent, = group_findings(report, _MAPPING)
    child, = group_findings({**report, "findings": report["findings"][:1]}, _MAPPING)
    split_key = f"split:{parent['group_id']}"

    save_report_review(report_id, review_key(parent), {"note": "Both locations reviewed."}, path)
    save_report_review(report_id, review_key(child), {"note": "Only the first location reviewed."}, path)
    save_report_review(report_id, split_key, {"partitions": [[item] for item in parent["finding_ids"]]}, path)

    reviews = load_report_reviews(report_id, path)
    current, = group_findings(report, _MAPPING)
    assert reviews[review_key(current)]["note"] == "Both locations reviewed."
    assert reviews[review_key(child)]["note"] == "Only the first location reviewed."
    assert split_key not in reviews
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT 1 FROM reviews WHERE record_key = ?", (split_key,)).fetchone()
