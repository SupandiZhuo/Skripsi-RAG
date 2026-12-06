import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def asset_csv_files(tmp_path_factory):
    """Build isolated schema inputs without using any local demo inventory."""
    from skripsi_rag.asset_schema_v2 import V2_COLUMNS

    directory = tmp_path_factory.mktemp("asset-schema")
    rows = []
    profiles = [
        ("Restricted", "Mission Critical", "Restricted"),
        ("DMZ", "High", "Public"),
        ("Internal", "Low", "Internal"),
        ("Restricted", "Mission Critical", "Restricted"),
        ("Internal", "High", "Confidential"),
        ("DMZ", "High", "Public"),
        ("Internal", "Medium", "Internal"),
    ]
    for index, (zone, criticality, sensitivity) in enumerate(profiles, 1):
        row = dict.fromkeys(V2_COLUMNS, "unknown") | {
            "asset_id": f"SRV-{index:03d}",
            "asset_name": f"Schema fixture {index}",
            "ip_address": f"192.0.2.{index}",
            "network_zone": zone,
            "business_criticality": criticality,
            "data_sensitivity": sensitivity,
            "description": "Invented asset for automated schema tests.",
            "confidentiality_requirement": "X",
            "integrity_requirement": "X",
            "availability_requirement": "X",
            "last_updated": "2026-01-01",
            "source": "synthetic_sample",
            "source_reference": "automated schema fixture",
            "is_synthetic": "true",
            "schema_version": "2.0",
        }
        rows.append(row)
    rows[0].update(internet_exposed="no", asset_type="database", data_classification="PCI-DSS")
    rows[1].update(internet_exposed="yes", asset_type="web_server")
    rows[5].update(software_name="Example CMS", asset_type="cms")
    paths = {}
    for version, columns in (("v1", V2_COLUMNS[:7]), ("v2", V2_COLUMNS)):
        path = directory / f"schema-{version}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        paths[version] = path
    return paths
