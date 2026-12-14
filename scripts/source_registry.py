#!/usr/bin/env python3
"""Pharmeazor Week 5 - source / version registry.

One record per indexed source document. Only facts that are documented in the
repository are filled in (docs/sources.md, data/processed/manifest.json, the raw
files themselves). Anything not documented stays None and is shown as
"unavailable" - nothing is guessed.

    python scripts/source_registry.py --build    # (re)write data/source_registry.json
    python scripts/source_registry.py --show     # print the registry
    python scripts/source_registry.py --check    # verify hashes + chunk links

file_sha256 identifies the raw file we hold (text files are hashed with LF line
endings so Windows/Linux checkouts agree). It is NOT the publisher's official
version identifier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS_PATH = os.path.join(ROOT, "data", "chunks", "chunks.jsonl")
REGISTRY_PATH = os.path.join(ROOT, "data", "source_registry.json")

UNAVAILABLE = "unavailable"

# Documented facts only. `clean_file` is the value of chunk["source_file"].
# version_basis / retrieved_at_basis say where each non-null value comes from.
_SOURCES = [
    {
        "document_id": "ansm-thesaurus-2023-09",
        "source": "ANSM Thesaurus",
        "organization": "ANSM",
        "display_name": "Thesaurus des interactions médicamenteuses (septembre 2023)",
        "raw_file": "data/raw/ansm/20230915-thesaurus-interactions-medicamenteuses-septembre-2023.pdf",
        "clean_file": "clean_data/ansm/20230915-thesaurus-interactions-medicamenteuses-septembre-2023_pdf.txt",
        "url": "https://ansm.sante.fr/documents/reference/thesaurus-des-interactions-medicamenteuses-1",
        "version_label": "Septembre 2023",
        "publication_date": "2023-09-15",
        "version_basis": "docs/sources.md: 'September 2023 edition (file dated 2023-09-15)'; date taken from the file name",
        "retrieved_at": "2026-11-20",
        "retrieved_at_basis": "data/processed/manifest.json collected_at 2026-11-20T18:36:08Z (ingestion)",
    },
    {
        "document_id": "miph-nomenclature-2026-08",
        "source": "Nomenclature officielle (MIPH)",
        "organization": "MIPH",
        "display_name": "Nomenclature nationale des médicaments (version août 2026)",
        "raw_file": "data/raw/miph/clean_NOMENCLATURE.VERSION.AOUT_.2026-.xlsx",
        "clean_file": "clean_data/miph/nomenclature_40_drugs_clean.csv",
        "url": "https://www.miph.gov.dz/fr/telechargements/",
        "version_label": "Août 2026",
        "publication_date": None,
        "version_basis": "docs/sources.md: 'Nomenclature version August 2026' (also in the file name); no exact publication date documented",
        "retrieved_at": None,
        "retrieved_at_basis": None,
    },
]

_PHARMNET = [
    ("IBUPROFENE BEKER", "https://pharmnet-dz.com/m-925-ibuprofene-beker-600mg-comprime-pellicule-b-20"),
    ("IBUPROFENE PHYSIOPHARM", "https://pharmnet-dz.com/m-903-ibuprofene-physiopharm-200mg-comprime-pellicule-b-30"),
    ("RAMIPRIL BEKER", "https://pharmnet-dz.com/m-167-ramipril-beker-2-5mg-comprime-secable-b-30"),
    ("RAMIPRIL PHYSIOPHARM", "https://pharmnet-dz.com/m-176-ramipril-physiopharm-5mg-comprime-secable-b-30"),
    ("SPIRONOLONE", "https://pharmnet-dz.com/m-1482-spironolone-75mg-comprime-pellicule-secable-b-30"),
]
for _name, _url in _PHARMNET:
    _SOURCES.append({
        "document_id": "pharmnet-" + _name.lower().replace(" ", "-"),
        "source": "Pharm'Net",
        "organization": "Pharm'Net (pharmnet-dz.com)",
        "display_name": f"Pharm'Net page: {_name}",
        "raw_file": f"data/raw/pharmnet/{_name} \u2014 Pharm'Net.pdf",
        "clean_file": f"clean_data/pharmnet/{_name} \u2014 Pharm'Net_pdf.txt",
        "url": _url,
        "version_label": None,
        "publication_date": None,
        "version_basis": "no version or publication date on the saved page",
        "retrieved_at": "2026-11-20",
        "retrieved_at_basis": "docs/sources.md: print stamp '11/20/26' on the saved page",
    })

for _raw, _clean, _url in (
    ("amoxicilline.html", "amoxicilline_html.txt",
     "https://medal-dz.com/search.php?filter=DCI&dci=AMOXICILLINE&dosage=all&forme=all"),
    ("medal_data_raw.json", "medal_data_raw_json.txt", None),
    ("medal_data_raw.xls", "medal_data_raw_xls.txt", None),
):
    _SOURCES.append({
        "document_id": "medalgerie-" + _raw.replace("_", "-").replace(".", "-"),
        "source": "Med'Algerie",
        "organization": "Med'Algerie (medal-dz.com)",
        "display_name": f"Med'Algerie collection: {_raw}",
        "raw_file": f"data/raw/MEDAlgerie/{_raw}",
        "clean_file": f"clean_data/medalgerie/{_clean}",
        "url": _url,
        "version_label": None,
        "publication_date": None,
        "version_basis": "no version or publication date on the collected pages",
        "retrieved_at": "2026-11-20",
        "retrieved_at_basis": "docs/sources.md: collected_at 2026-11-20 (medal_data_raw.json records 2026-11-20T21:00:02Z)",
    })


# Text files are hashed with LF line endings: git on Windows may check them out with CRLF
# (no .gitattributes in this repo), which would change the bytes but not the content.
# Binary files (pdf, xlsx, xls, ...) are hashed exactly as stored.
_TEXT_EXTENSIONS = {".html", ".htm", ".json", ".txt", ".csv", ".md"}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    if os.path.splitext(path)[1].lower() in _TEXT_EXTENSIONS:
        with open(path, "rb") as fh:
            h.update(fh.read().replace(b"\r\n", b"\n"))
        return h.hexdigest()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _chunk_counts(chunks_path: str) -> Counter:
    counts: Counter = Counter()
    with open(chunks_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                counts[json.loads(line).get("source_file")] += 1
    return counts


def build_registry(root: str = ROOT, chunks_path: str = CHUNKS_PATH) -> Dict[str, Any]:
    counts = _chunk_counts(chunks_path)
    docs: List[Dict[str, Any]] = []
    for src in _SOURCES:
        rec = {k: v for k, v in src.items()}
        raw = os.path.join(root, rec["raw_file"])
        if os.path.isfile(raw):
            rec["file_sha256"] = sha256_file(raw)
            rec["file_size_bytes"] = os.path.getsize(raw)
        else:
            rec["file_sha256"] = None          # unknown: raw file not present, never invented
            rec["file_size_bytes"] = None
        rec["supersedes"] = None               # no earlier version of any source is held
        rec["chunk_count"] = counts.get(rec["clean_file"], 0)
        docs.append(rec)
    return {
        "schema_version": 1,
        "generated_by": "scripts/source_registry.py --build",
        "notes": [
            "Null / 'unavailable' means the information is not documented; it is not an error.",
            "file_sha256 identifies the file we hold, not the publisher's official version. Text files (.html, .json, ...) are hashed with LF line endings so the value is identical on Windows and Linux; binary files are hashed as stored.",
            "supersedes is null everywhere: only one version of each source is held.",
            "Raw files not present in the index (ANPP, cefixime/clindamycine pages) are not registered.",
        ],
        "documents": docs,
    }


def write_registry(path: str = REGISTRY_PATH) -> Dict[str, Any]:
    reg = build_registry()
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(reg, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return reg


def load_registry(path: str = REGISTRY_PATH) -> Optional[Dict[str, Any]]:
    """Return the registry, or None if the file is missing/unreadable (callers show 'unavailable')."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def document_for_chunk(chunk: Dict[str, Any], registry: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Registry record of the document a chunk came from (matched on chunk['source_file']), or None."""
    if not registry or not chunk:
        return None
    sf = chunk.get("source_file")
    for doc in registry.get("documents", []):
        if sf and doc.get("clean_file") == sf:
            return doc
    return None


def check_registry(registry: Dict[str, Any], root: str = ROOT, chunks_path: str = CHUNKS_PATH) -> List[str]:
    """Problems found (empty list = consistent). Verifies hashes and that every chunk links to a document."""
    problems: List[str] = []
    for doc in registry["documents"]:
        raw = os.path.join(root, doc["raw_file"])
        if doc.get("file_sha256") and os.path.isfile(raw) and sha256_file(raw) != doc["file_sha256"]:
            problems.append(f"{doc['document_id']}: file hash differs from the registry (file changed?)")
        if doc["chunk_count"] == 0:
            problems.append(f"{doc['document_id']}: no chunk references this document")
    known = {d["clean_file"] for d in registry["documents"]}
    for sf, n in _chunk_counts(chunks_path).items():
        if sf not in known:
            problems.append(f"{n} chunk(s) from '{sf}' are not linked to any registry document")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true")
    g.add_argument("--show", action="store_true")
    g.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.build:
        reg = write_registry()
        print(f"Wrote {REGISTRY_PATH} ({len(reg['documents'])} documents)")
        return 0
    reg = load_registry()
    if reg is None:
        print("No registry found. Run: python scripts/source_registry.py --build", file=sys.stderr)
        return 1
    if args.show:
        for d in reg["documents"]:
            print(f"{d['document_id']}: {d['source']} | version={d['version_label'] or UNAVAILABLE} | "
                  f"published={d['publication_date'] or UNAVAILABLE} | retrieved={d['retrieved_at'] or UNAVAILABLE} | "
                  f"chunks={d['chunk_count']}")
        return 0
    problems = check_registry(reg)
    print("Registry consistent." if not problems else "\n".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())