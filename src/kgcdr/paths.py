"""Project-relative paths used by KGCDR."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
PROCESSED_DATA_ROOT = DATA_ROOT / "processed"
KG_DATA_ROOT = PROCESSED_DATA_ROOT / "dc-data" / "data4"

