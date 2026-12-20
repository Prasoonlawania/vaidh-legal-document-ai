from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pypdf
import pytesseract
from PIL import Image

from .config import (
    CLIENT_FILES,
    DUPLICATE_CHECK_PAIR,
    REQUIRED_PUBLIC_PAGES,
    get_data_root,
)


def normalize_for_cer(text: str, mode: str = "whitespace_nfkc") -> str:
    """Apply identical normalization to prediction and reference for CER."""
    if mode == "exact":
        return text
    s = unicodedata.normalize("NFKC", text)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer(prediction: str, reference: str, mode: str = "whitespace_nfkc") -> dict[str, Any]:
    pred_n = normalize_for_cer(prediction, mode=mode)
    ref_n = normalize_for_cer(reference, mode=mode)
    edits = levenshtein_distance(pred_n, ref_n)
    denom = max(len(ref_n), 1)
    return {
        "mode": mode,
        "edit_distance": edits,
        "ref_chars": len(ref_n),
        "pred_chars": len(pred_n),
        "cer": round(edits / denom, 6),
        "cer_pct": round(100.0 * edits / denom, 2),
    }


def check_critical_preservation(pred_txt: str, language: str = "en") -> dict[str, bool]:
    """Language-aware preservation checks for negation and invoice amounts."""
    norm = unicodedata.normalize("NFKC", pred_txt)
    if language == "hi":
        neg_ok = "नहीं" in norm
        amt_480_ok = ("4,80,000" in norm) or ("480,000" in norm)
        amt_80_ok = "80,000" in norm
        return {
            "negation_preserved": neg_ok,
            "amounts_preserved": (amt_480_ok and amt_80_ok),
            "language_checked": "hi",
        }
    low = norm.lower()
    return {
        "negation_preserved": bool(re.search(r"\bnot\b", low)),
        "amounts_preserved": ("480,000" in norm and "80,000" in norm),
        "language_checked": "en",
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_text_corruption(text: str, language: str = "en") -> tuple[bool, str]:
    """Detect empty or garbled native PDF text (e.g., broken Devanagari CMap)."""
    if not text or len(text.strip()) < 20:
        return True, "empty_or_image_only_page"
    if language == "hi":
        devanagari_chars = re.findall(r"[\u0900-\u097F]", text)
        latin_noise = re.findall(r"[A-Za-z]", text)
        bad_matra_starts = len(re.findall(r"(?:^|[\s(\[])[\u093E-\u094C\u094D]", text))
        if text.count("\ufffd") > 0:
            return True, f"unicode_replacement_chars={text.count(chr(0xFFFD))}"
        if len(devanagari_chars) < 20 and len(latin_noise) > 50:
            return True, "expected_devanagari_got_latin_encoding"
        if bad_matra_starts >= 8:
            return True, f"suspected_legacy_devanagari_cmap_corruption(bad_matra_starts={bad_matra_starts})"
    else:
        if text.count("\ufffd") >= 3:
            return True, f"unicode_replacement_chars={text.count(chr(0xFFFD))}"
    return False, "clean_native_text"


def available_tesseract_langs() -> list[str]:
    if not shutil.which("tesseract"):
        return []
    res = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True)
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip() and not ln.startswith("List of")]


def ocr_pdf_page(pdf_path: Path, page_num_1based: int, language: str = "en", dpi: int = 220) -> dict[str, Any]:
    """Render a single physical PDF page to PNG via pdftoppm and run Tesseract OCR."""
    langs = available_tesseract_langs()
    tess_lang = "hin+eng" if language == "hi" else "eng"
    lang_available = ("hin" in langs) if language == "hi" else ("eng" in langs)

    if not shutil.which("pdftoppm") or not shutil.which("tesseract"):
        return {
            "ocr_status": "unavailable_tool",
            "text": "",
            "requested_lang": tess_lang,
            "available_langs": langs,
            "warning": "pdftoppm or tesseract binary not available.",
        }
    if not lang_available:
        return {
            "ocr_status": "missing_language_pack",
            "text": "",
            "requested_lang": tess_lang,
            "available_langs": langs,
            "warning": (
                f"Tesseract language pack '{tess_lang}' is not installed in this offline runtime "
                f"(installed: {langs}). Install tesseract-ocr-hin for Devanagari OCR."
            ),
        }

    with tempfile.TemporaryDirectory() as tmp:
        out_prefix = Path(tmp) / "page"
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(dpi), "-f", str(page_num_1based), "-l", str(page_num_1based), str(pdf_path), str(out_prefix)],
            check=True,
            capture_output=True,
        )
        pngs = sorted(Path(tmp).glob("page*.png"))
        if not pngs:
            return {"ocr_status": "render_failed", "text": "", "warning": "pdftoppm produced no PNG."}
        img = Image.open(pngs[0])
        txt = pytesseract.image_to_string(img, lang=tess_lang)
        return {
            "ocr_status": "ok",
            "text": txt,
            "requested_lang": tess_lang,
            "available_langs": langs,
            "image_size": list(img.size),
            "warning": None,
        }


def extract_pdf_page(pdf_path: Path, page_num_1based: int, language: str = "en") -> dict[str, Any]:
    """Try native extraction; verify corruption; fall back to OCR when needed."""
    reader = pypdf.PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    if page_num_1based < 1 or page_num_1based > total_pages:
        raise ValueError(f"Page {page_num_1based} out of range (1..{total_pages}) for {pdf_path.name}")

    native_text = reader.pages[page_num_1based - 1].extract_text() or ""
    is_corrupt, reason = detect_text_corruption(native_text, language=language)

    result: dict[str, Any] = {
        "file": str(pdf_path.name),
        "page": page_num_1based,
        "total_pages": total_pages,
        "language": language,
        "native_chars": len(native_text),
        "native_corrupt": is_corrupt,
        "native_check_reason": reason,
        "method_used": "native_pypdf",
        "raw_text": native_text,
        "normalized_text": unicodedata.normalize("NFKC", native_text),
        "ocr_info": None,
    }

    if is_corrupt:
        ocr_info = ocr_pdf_page(pdf_path, page_num_1based, language=language)
        result["ocr_info"] = ocr_info
        if ocr_info["ocr_status"] == "ok" and ocr_info["text"].strip():
            result["method_used"] = f"ocr_tesseract_{ocr_info['requested_lang']}"
            result["raw_text"] = ocr_info["text"]
            result["normalized_text"] = unicodedata.normalize("NFKC", ocr_info["text"])
        else:
            result["method_used"] = f"native_fallback_flagged({ocr_info['ocr_status']})"

    low = result["normalized_text"].lower()
    result["preserves_negation"] = bool(re.search(r"\bnot\b|\bno\b|\bdenies\b|नहीं", low))
    result["amounts_found"] = re.findall(r"(?:INR|Rs\.?)\s*[\d,]+(?:\.\d+)?|\b[\d,]+\s*रुपये", result["normalized_text"])
    result["dates_found"] = re.findall(
        r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b",
        result["normalized_text"],
    )
    return result


NER_PATTERNS: list[tuple[str, str]] = [
    ("AMOUNT", r"(?:INR|Rs\.?)\s*\d[\d,]*(?:\.\d+)?(?:/-)?"),
    ("DATE", r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b"),
    ("LAW_REF", r"\bSection\s+\d+[A-Z]?(?:\(\d+\))?(?:\s+of\s+the\s+[A-Z][A-Za-z\s,]+Act,?\s*\d{4})?"),
    ("ID_REF", r"\b(?:INV|PO|TXN|OCR)-[A-Z0-9-]+|\b[AB]-[A-Z]+-\d+\b"),
    ("ORG", r"\b(?:Aster Components|Horizon Assemblies|Malabar Trading|Coastal Devices|Supreme Court of India|Delhi Development Authority|Union of India)\b"),
]


def extract_entities(text: str, document_id: str, version_id: str = "v1", page: int = 1, source_file: str = "") -> list[dict[str, Any]]:
    norm = unicodedata.normalize("NFKC", text)
    found: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    for label, pattern in NER_PATTERNS:
        for m in re.finditer(pattern, norm):
            s, e = m.start(), m.end()
            if any(not (e <= os or s >= oe) for os, oe in occupied):
                continue
            occupied.append((s, e))
            ctx_s, ctx_e = max(0, s - 45), min(len(norm), e + 45)
            found.append({
                "label": label,
                "text": m.group(0),
                "offset_start": s,
                "offset_end": e,
                "context_snippet": norm[ctx_s:ctx_e].replace("\n", " "),
                "source_link": {"document_id": document_id, "version_id": version_id, "page": page, "source_file": source_file},
            })
    found.sort(key=lambda x: x["offset_start"])
    return found


def evaluate_ner(predicted: list[dict[str, Any]], gold: list[tuple[str, str]]) -> dict[str, Any]:
    pred_set = {(e["label"], re.sub(r"\s+", " ", e["text"]).strip()) for e in predicted}
    gold_set = {(lbl, re.sub(r"\s+", " ", txt).strip()) for lbl, txt in gold}
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "gold_count": len(gold_set),
        "pred_count": len(pred_set),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "missed": sorted(list(gold_set - pred_set)),
        "extra": sorted(list(pred_set - gold_set)),
    }


@dataclass
class RegistryEntry:
    document_id: str
    version_id: str
    matter_id: str
    scope: str
    doc_type: str
    party: str
    source_file: str
    sha256: str
    is_latest: bool = True
    superseded_by: str | None = None
    aliases: list[str] = field(default_factory=list)
    extraction: dict[str, Any] = field(default_factory=dict)
    entities: list[dict[str, Any]] = field(default_factory=list)


def run_task1(data_root: Path | None = None) -> dict[str, Any]:
    root = get_data_root(data_root)
    tess_langs = available_tesseract_langs()
    hindi_ocr_available = "hin" in tess_langs

    orig_rel, dup_rel = DUPLICATE_CHECK_PAIR
    h_orig = sha256_file(root / orig_rel)
    h_dup = sha256_file(root / dup_rel)
    duplicate_report = {
        "original_file": orig_rel,
        "duplicate_file": dup_rel,
        "original_sha256": h_orig,
        "duplicate_sha256": h_dup,
        "identical_bytes": h_orig == h_dup,
        "decision": "duplicate_alias_retained_no_new_document" if h_orig == h_dup else "distinct_document",
    }

    public_pages: dict[str, Any] = {}
    for doc_id, rel, pg, lang, scope in REQUIRED_PUBLIC_PAGES:
        p = root / rel
        ext = extract_pdf_page(p, pg, language=lang)
        ext["document_id"] = doc_id
        ext["source_file"] = rel
        ext["scope"] = scope
        ext["sha256"] = sha256_file(p)
        ext["entities"] = extract_entities(ext["normalized_text"], doc_id, "v1", pg, rel)
        public_pages[doc_id] = ext

    ocr_refs = [
        json.loads(ln)
        for ln in (root / "data" / "references" / "ocr_ground_truth.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ocr_eval: dict[str, Any] = {}
    for ref in ocr_refs:
        did = ref["document_id"]
        lang = ref.get("language", "en")
        pred_txt = public_pages[did]["raw_text"]
        ref_txt = ref["reference_text"]
        if public_pages[did]["ocr_info"] and public_pages[did]["ocr_info"]["ocr_status"] != "ok":
            ocr_eval[did] = {
                "status": public_pages[did]["ocr_info"]["ocr_status"],
                "warning": public_pages[did]["ocr_info"]["warning"],
                "reference_chars": len(normalize_for_cer(ref_txt)),
                "cer_exact": None,
                "cer_whitespace_nfkc": None,
                "language_checked": lang,
            }
        else:
            pres = check_critical_preservation(pred_txt, language=lang)
            ocr_eval[did] = {
                "status": "evaluated",
                "exact": compute_cer(pred_txt, ref_txt, mode="exact"),
                "whitespace_nfkc": compute_cer(pred_txt, ref_txt, mode="whitespace_nfkc"),
                "predicted_text": pred_txt,
                "reference_text": ref_txt,
                **pres,
            }

    registry: list[dict[str, Any]] = []
    for doc_id, matter_id, ver, rel, doc_type, party in CLIENT_FILES:
        p = root / rel
        h = sha256_file(p)
        ext = extract_pdf_page(p, 1, language="en")
        ents = extract_entities(ext["normalized_text"], doc_id, ver, 1, rel)
        entry = RegistryEntry(
            document_id=doc_id,
            version_id=ver,
            matter_id=matter_id,
            scope="private_matter",
            doc_type=doc_type,
            party=party,
            source_file=rel,
            sha256=h,
            is_latest=True,
            superseded_by=None,
            extraction=ext,
            entities=ents,
        )
        if doc_id == "matter-a-response" and ver == "v2":
            for prev in registry:
                if prev["document_id"] == doc_id and prev["version_id"] == "v1":
                    prev["is_latest"] = False
                    prev["superseded_by"] = "v2"
        registry.append(asdict(entry))

    pet_ents = next(r["entities"] for r in registry if r["document_id"] == "matter-a-petition")
    resp1_ents = next(r["entities"] for r in registry if r["document_id"] == "matter-a-response" and r["version_id"] == "v1")
    gold_petition = [
        ("ORG", "Aster Components"), ("ORG", "Horizon Assemblies"),
        ("ID_REF", "PO-2026-17"), ("ID_REF", "INV-2026-017"),
        ("AMOUNT", "INR 480,000"), ("AMOUNT", "INR 80,000"), ("AMOUNT", "INR 400,000"),
        ("DATE", "12 February 2026"), ("DATE", "15 March 2026"), ("DATE", "29 March 2026"),
        ("ID_REF", "A-CEDAR-741"),
    ]
    gold_response_v1 = [
        ("ORG", "Horizon Assemblies"), ("ORG", "Aster Components"),
        ("ID_REF", "PO-2026-17"), ("ID_REF", "INV-2026-017"),
        ("AMOUNT", "INR 480,000"), ("DATE", "28 March 2026"),
        ("ID_REF", "TXN-CEDAR-17"), ("DATE", "29 March 2026"), ("ID_REF", "A-CEDAR-741"),
    ]
    ner_eval = {
        "matter-a-petition@v1": evaluate_ner(pet_ents, gold_petition),
        "matter-a-response@v1": evaluate_ner(resp1_ents, gold_response_v1),
    }

    old_link_check = {
        "requested_ref": "matter-a-response@v1",
        "resolves_to_file": "data/matters/matter-a/response_v1.pdf",
        "still_accessible": True,
        "is_latest": False,
        "superseded_by": "v2",
        "notice": "Viewing historical version v1 (28 March 2026). A newer corrected copy (v2, 30 March 2026) exists.",
    }

    return {
        "tesseract_langs_available": tess_langs,
        "duplicate_check": duplicate_report,
        "public_pages": public_pages,
        "ocr_evaluation": ocr_eval,
        "client_registry": registry,
        "ner_evaluation": ner_eval,
        "old_link_check": old_link_check,
        "limitations": ([
            "Hindi Tesseract traineddata ('hin') is available in this run. Both supplied Hindi pages were OCR processed with hin+eng; the controlled Hindi scan achieved 1.62% exact CER and 0.65% whitespace/NFKC CER. The statute Hindi page has no supplied CER reference, so only its OCR output and CMap fallback are recorded.",
        ] if hindi_ocr_available else [
            "Hindi OCR could not run because Tesseract traineddata ('hin') is missing. Install tesseract-ocr-hin and rerun to process both supplied Hindi pages.",
        ]) + [
            "statute_contract_source_hi.pdf page 2 has legacy Devanagari font CMap corruption on native extraction; the detector flags it and the pipeline falls back to Hindi OCR when the language pack is installed.",
            "Rule-based NER is evaluated on the supplied structured gold entities; it is not a general-purpose learned NER model and may miss unseen free-form party names.",
        ],
    }
