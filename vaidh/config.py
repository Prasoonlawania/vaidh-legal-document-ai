from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = Path(
    os.environ.get(
        "VAIDH_DATA_ROOT",
        str(PROJECT_ROOT.parent / "pack" / "Applied_AI_Student_Pack"),
    )
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

for _d in (ARTIFACTS_DIR, MODELS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def get_data_root(data_root: str | Path | None = None) -> Path:
    root = Path(data_root) if data_root else DEFAULT_DATA_ROOT
    if not root.exists():
        raise FileNotFoundError(
            f"Student pack data root not found at {root}. "
            "Set VAIDH_DATA_ROOT to your Applied_AI_Student_Pack directory."
        )
    return root


def load_label_schema(data_root: Path | None = None) -> tuple[list[str], dict[str, int]]:
    root = get_data_root(data_root)
    schema = json.loads((root / "data" / "meetings" / "label_schema.json").read_text(encoding="utf-8"))
    labels = sorted(schema["labels"], key=lambda x: x["id"])
    id_to_name = [item["name"] for item in labels]
    name_to_id = {item["name"]: item["id"] for item in labels}
    return id_to_name, name_to_id


REQUIRED_PUBLIC_PAGES = [
    ("statute-contract-en-p31", "data/raw_pdfs/statute-contract_source_en.pdf", 31, "en", "shared_public_law"),
    ("statute-contract-hi-p2", "data/raw_pdfs/statute_contract_source_hi.pdf", 2, "hi", "shared_public_law"),
    ("controlled-ocr-en", "data/raw_pdfs/controlled_ocr_en_scan.pdf", 1, "en", "synthetic_public_ocr"),
    ("controlled-ocr-hi", "data/raw_pdfs/controlled_ocr_hi_scan.pdf", 1, "hi", "synthetic_public_ocr"),
]

CLIENT_FILES = [
    ("matter-a-petition", "matter-a", "v1", "data/matters/matter-a/petition.pdf", "petition", "Aster Components"),
    ("matter-a-response", "matter-a", "v1", "data/matters/matter-a/response_v1.pdf", "response", "Horizon Assemblies"),
    ("matter-a-response", "matter-a", "v2", "data/matters/matter-a/response_v2.pdf", "response", "Horizon Assemblies"),
    ("matter-b-note", "matter-b", "v1", "data/matters/matter-b/private_note.pdf", "private_note", "Malabar Trading"),
    ("matter-b-response", "matter-b", "v1", "data/matters/matter-b/response.pdf", "response", "Coastal Devices"),
]

DUPLICATE_CHECK_PAIR = (
    "data/raw_pdfs/statute_contract_source_hi.pdf",
    "data/raw_pdfs/statute_contract_source_hi_duplicate.pdf",
)
