# Data layout

Everything under `data/` except this guide is local. Git ignores it, and the
Docker build excludes the entire directory. A fresh checkout has no inventories
or organizational documents.

| Local files | Asset Inventory import | Optional Upload evidence |
| --- | --- | --- |
| `private/manual-import/demo/` | `01_demo_asset_inventory.csv` | `02_demo_organizational_evidence.csv` |
| `private/manual-import/orion/` | `03_orion_baseline_inventory.csv` | `04_orion_baseline_evidence.csv` |
| `private/manual-import/orion/` synthetic scenarios | `05_orion_synthetic_inventory.csv` | `06_orion_synthetic_evidence.csv` |

Choose one pair for a test, preview the inventory, and confirm the asset
import before uploading evidence. The earlier v1 and v2 demos live beside the
demo pair. Orion source files and the original archive live beside the Orion
pairs. Keep separate raw VA exports under `private/va-reports/`.

`private/archive/` holds superseded implementation and validation notes.
The app writes local service mappings and review history under `data/`.
