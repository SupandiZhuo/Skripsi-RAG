import pytest

from skripsi_rag.va_grouping import resolve_groups, suggest_groups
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
    groups = suggest_groups(report, mapping)

    assert [group["finding_ids"] for group in groups] == [
        identifiers[:2], [identifiers[2]], [identifiers[3]], [identifiers[4]],
    ]
    assert [group["grouping_status"] for group in groups] == ["suggested", "confirmed", "confirmed", "confirmed"]
    assert [occurrence["parameter"] for occurrence in report["findings"][:2]] == ["first", "second"]
    assert groups == suggest_groups(report, mapping)


def test_unmapped_excluded_and_missing_module_rows_are_isolated():
    report = _parse(
        finding(ModuleName=""),
        finding(ModuleName="", Affects="/another"),
        finding(IsFalsePositive="true"),
        finding(Name=""),
        finding(Target="https://unknown.example.test"),
    )
    groups = suggest_groups(report, _MAPPING)
    assert all(len(group["finding_ids"]) == 1 for group in groups)
    assert [group["grouping_status"] for group in groups] == [
        "confirmed", "confirmed", "excluded", "excluded", "unmapped",
    ]


def test_analyst_can_confirm_or_split_suggestions():
    report = _parse(finding(), finding(Name="Other"), finding(Affects="/three"), finding(Affects="/four"))
    proposed, singleton = suggest_groups(report, _MAPPING)
    first, third, fourth = proposed["finding_ids"]
    group_id = proposed["group_id"]

    confirmed, _ = resolve_groups(report, _MAPPING, confirmed={group_id})
    assert confirmed["grouping_status"] == "confirmed"
    assert confirmed["group_id"] == group_id

    groups = resolve_groups(report, _MAPPING, splits={group_id: [[third], [fourth, first]]})
    assert [group["finding_ids"] for group in groups] == [[first, fourth], singleton["finding_ids"], [third]]
    assert all(group["grouping_status"] == "confirmed" for group in groups)
    assert len({group["group_id"] for group in groups}) == 3
    assert groups == resolve_groups(report, _MAPPING, splits={group_id: [[first, fourth], [third]]})


def test_changed_asset_mapping_invalidates_saved_confirmation():
    report = _parse(finding(), finding(Affects="/two"))
    group, = suggest_groups(report, _MAPPING)
    new_mapping = {_TARGET: "ASSET-B"}
    new_group, = suggest_groups(report, new_mapping)
    assert new_group["group_id"] != group["group_id"]
    with pytest.raises(ValueError, match="stale or unknown"):
        resolve_groups(report, new_mapping, confirmed=[group["group_id"]])


@pytest.mark.parametrize("edit", ["overlap", "incomplete", "foreign", "empty", "both", "malformed"])
def test_split_cannot_duplicate_drop_or_import_occurrences(edit):
    report = _parse(finding(), finding(Affects="/two"), finding(Affects="/three"))
    group, = suggest_groups(report, _MAPPING)
    first, second, third = group["finding_ids"]
    group_id = group["group_id"]
    partitions = {
        "overlap": [[first, second], [second, third]],
        "incomplete": [[first], [second]],
        "foreign": [[first, second], ["other-report:5"]],
        "empty": [[first, second, third], []],
        "both": [[first], [second, third]],
        "malformed": [first, [second, third]],
    }
    confirmed = [group_id] if edit == "both" else []
    with pytest.raises(ValueError):
        resolve_groups(report, _MAPPING, confirmed=confirmed, splits={group_id: partitions[edit]})
