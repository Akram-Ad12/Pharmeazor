#!/usr/bin/env python3
"""Pharmeazor Week 5 - citations built from real evidence chunks.

A citation is never reconstructed from the LLM's prose. It is built from the chunk
object that retrieval returned (or from the graph evidence record) and cross-checked
against data/chunks/chunks.jsonl. Missing values stay None.

No LLM, no network.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional

from source_registry import document_for_chunk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS_PATH = os.path.join(ROOT, "data", "chunks", "chunks.jsonl")

# Chunk IDs in this corpus always end in digits (ansm-p4-int-00005, nomenclature-00548, ...).
_ID_TOKEN = re.compile(r"(?<![\w-])([a-z][a-z0-9]*(?:-[a-z0-9]+)*-\d+)(?![\w-])", re.IGNORECASE)


# LLMs often write IDs with look-alike Unicode hyphens (e.g. U+2011 non-breaking hyphen).
# They look identical on screen but do not match the real ID, so they are mapped to "-" before matching.
_HYPHENS = {c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe63\uff0d"}


def _normalise_answer(text: str) -> str:
    return (text or "").translate(str.maketrans(_HYPHENS))


def load_corpus_index(path: str = CHUNKS_PATH) -> Dict[str, Dict[str, Any]]:
    """chunk_id -> chunk record, read from chunks.jsonl (the source of truth)."""
    index: Dict[str, Dict[str, Any]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                index[rec["chunk_id"]] = rec
    return index


def collect_retrieved_chunks(search_output: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Chunk objects exactly as semantic_search returned them (primary + grouped members),
    keyed by chunk_id, in retrieval order. Does not re-run retrieval."""
    out: Dict[str, Dict[str, Any]] = {}
    for group in (search_output or {}).get("results", []):
        chunks = [group.get("chunk") or {}] + [(m.get("chunk") or {}) for m in group.get("members", [])]
        for chunk in chunks:
            cid = chunk.get("chunk_id")
            if cid and cid not in out:
                out[cid] = chunk
    return out


def _summarise_document(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not doc:
        return None
    keys = ("document_id", "display_name", "organization", "version_label", "publication_date",
            "retrieved_at", "file_sha256", "url")
    return {k: doc.get(k) for k in keys}


def citation_from_chunk(chunk: Dict[str, Any], origin: Iterable[str],
                        registry: Optional[Dict[str, Any]] = None,
                        corpus_index: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Normalise one chunk into a citation. Absent fields stay None."""
    metadata = chunk.get("metadata") or {}
    cid = chunk.get("chunk_id")
    text = chunk.get("text")
    verified: Optional[bool] = None
    if corpus_index is not None and cid in corpus_index and text is not None:
        verified = corpus_index[cid].get("text") == text
    return {
        "chunk_id": cid,
        "source": chunk.get("source"),
        "page": chunk.get("page") if chunk.get("page") is not None else metadata.get("page"),
        "authority_level": chunk.get("authority_level"),
        "chunk_type": chunk.get("chunk_type"),
        "title": chunk.get("title"),
        "source_file": chunk.get("source_file"),
        "text": text,
        "origin": sorted(set(origin)),                 # "retrieval" and/or "graph"
        "document": _summarise_document(document_for_chunk(chunk, registry)),
        "verified_against_corpus": verified,           # None = could not be checked
        "referenced_in_answer": None,                  # filled by mark_references()
    }


def build_citations(chunk_ids: Iterable[str],
                    retrieved: Dict[str, Dict[str, Any]],
                    graph_evidence: Iterable[Dict[str, Any]] = (),
                    registry: Optional[Dict[str, Any]] = None,
                    corpus_index: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """One citation per chunk ID, in the order of chunk_ids. The chunk object comes from retrieval
    when available, else from the graph evidence record. An ID that resolves to neither is
    returned with text=None (visible defect) rather than dropped or invented."""
    graph_by_id = {e["chunk_id"]: e for e in graph_evidence if e.get("chunk_id")}
    citations: List[Dict[str, Any]] = []
    seen = set()
    for cid in chunk_ids:
        if cid in seen:
            continue
        seen.add(cid)
        origin = []
        if cid in retrieved:
            origin.append("retrieval")
        if cid in graph_by_id:
            origin.append("graph")
        chunk = retrieved.get(cid) or graph_by_id.get(cid)
        if chunk is None and corpus_index and cid in corpus_index:
            chunk, origin = corpus_index[cid], ["corpus"]
        citations.append(citation_from_chunk(chunk or {"chunk_id": cid}, origin, registry, corpus_index))
    return citations


def check_answer_references(answer: str, citations: List[Dict[str, Any]],
                            corpus_index: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Compare the chunk IDs written in the LLM answer with the evidence actually provided.

    referenced_ids        provided citations whose ID the answer mentions
    unverified_references chunk-ID-shaped tokens in the answer that were NOT provided as evidence
                          (in_corpus tells whether the ID exists at all)
    """
    answer = _normalise_answer(answer)
    provided = {c["chunk_id"] for c in citations if c.get("chunk_id")}
    referenced = [cid for cid in (c["chunk_id"] for c in citations)
                  if cid and re.search(r"(?<![\w-])" + re.escape(cid) + r"(?![\w-])", answer)]
    prefixes = {cid.split("-")[0].lower() for cid in (corpus_index or {})} | {p.split("-")[0].lower() for p in provided}
    unverified, seen = [], set()
    for match in _ID_TOKEN.finditer(answer):
        token = match.group(1)
        if token in provided or token in seen or token.split("-")[0].lower() not in prefixes:
            continue
        seen.add(token)
        unverified.append({"chunk_id": token, "in_corpus": bool(corpus_index and token in corpus_index)})
    return {"referenced_ids": referenced, "unverified_references": unverified}


def mark_references(citations: List[Dict[str, Any]], referenced_ids: Iterable[str]) -> None:
    ref = set(referenced_ids)
    for c in citations:
        c["referenced_in_answer"] = c.get("chunk_id") in ref


def citation_warnings(status: str, citations: List[Dict[str, Any]], refs: Dict[str, Any]) -> List[str]:
    """Integration-defect warnings. These are shown to the user, never silently dropped."""
    warnings: List[str] = []
    if status == "ok" and not citations:
        warnings.append("Citation check: answer was generated but no citation was returned (integration defect).")
    for c in citations:
        if c.get("text") is None:
            warnings.append(f"Citation check: chunk '{c.get('chunk_id')}' could not be resolved to a source passage.")
        elif c.get("verified_against_corpus") is False:
            warnings.append(f"Citation check: text of chunk '{c.get('chunk_id')}' differs from data/chunks/chunks.jsonl.")
    if status == "ok" and citations and not refs["referenced_ids"]:
        warnings.append("Citation check: the generated answer does not mention any provided chunk ID; "
                        "the listed passages are the evidence supplied to the model, not verified claim-by-claim support.")
    for u in refs["unverified_references"]:
        where = "exists in the corpus but was not provided as evidence" if u["in_corpus"] else "does not exist in the corpus"
        warnings.append(f"Citation check: the answer cites chunk ID '{u['chunk_id']}', which {where}.")
    return warnings
