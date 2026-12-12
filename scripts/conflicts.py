#!/usr/bin/env python3
"""Pharmeazor Week 5 - conflict records (conservative; no silent winner).

A conflict exists only where the Week 4 rule R7 found it: several accepted records
for the SAME substance pair whose source level codes differ. Different wording alone
is never a conflict. Every conflict is reported as 'unresolved' with all competing
passages; nothing selects a winner.

    python scripts/conflicts.py --scan     # scan the real corpus for such conflicts

No LLM, no network.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from typing import Any, Dict, List, Optional

from source_registry import document_for_chunk, load_registry


def _claim(chunk_id: str, claim: str, evidence: Optional[Dict[str, Any]],
           registry: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    ev = evidence or {}
    doc = document_for_chunk(ev, registry)
    return {
        "chunk_id": chunk_id,
        "claim": claim,
        "source": ev.get("source"),
        "page": ev.get("page"),
        "authority_level": ev.get("authority_level"),
        "text": ev.get("text"),
        "version_label": doc.get("version_label") if doc else None,
        "document_id": doc.get("document_id") if doc else None,
    }


def _conflict_id(chunk_ids: List[str]) -> str:
    return "conflict-" + hashlib.sha1("|".join(sorted(chunk_ids)).encode("utf-8")).hexdigest()[:8]


def _record(topic: str, claims: List[Dict[str, Any]], synthetic: bool = False,
            conflict_id: Optional[str] = None) -> Dict[str, Any]:
    return {
        "conflict_id": conflict_id or _conflict_id([c["chunk_id"] for c in claims]),
        "topic": topic,
        "claims": claims,
        "status": "unresolved",
        "resolution_note": None,
        "synthetic": synthetic,
    }


def conflict_records_from_trace(trace: Optional[Dict[str, Any]],
                                registry: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Conflict records from a reasoning_trace() whose status is 'conflict' (rule R7); else []."""
    if not trace or trace.get("status") != "conflict":
        return []
    evidence = {e["chunk_id"]: e for e in trace.get("evidence", [])}
    claims = [
        _claim(c["chunk_id"],
               f"Level '{c['raw_label']}' (codes: {', '.join(c['codes']) or 'none'})",
               evidence.get(c["chunk_id"]), registry)
        for c in trace.get("classifications", [])
    ]
    if len(claims) < 2:
        return []
    pair = " + ".join(trace.get("entities", [])) or "queried pair"
    return [_record(f"Interaction level for {pair}", claims)]


def find_corpus_conflicts(graph, registry: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Scan every logical interaction in the graph for R7 conflicts."""
    found = []
    for iid, records in graph.interaction_records.items():
        if len({tuple(sorted(r["codes"])) for r in records}) < 2:
            continue
        claims = []
        for r in records:
            ev = graph.evidence.get(r["chunk_id"])
            claims.append(_claim(r["chunk_id"], f"Level '{r['level_raw']}' (codes: {', '.join(r['codes']) or 'none'})",
                                 ev.to_dict() if ev else None, registry))
        found.append(_record(f"Interaction level for {graph.nodes[iid].name}", claims))
    return found


def synthetic_conflict_fixture() -> Dict[str, Any]:
    """Clearly labelled TEST DATA used to exercise the conflict display. Not from the corpus."""
    claims = [
        {"chunk_id": "SYNTHETIC-A", "claim": "Level 'Association DECONSEILLEE' (codes: ASDEC)",
         "source": "SYNTHETIC SOURCE A", "page": None, "authority_level": None,
         "text": "SYNTHETIC TEST PASSAGE A - invented for testing; not real evidence.",
         "version_label": None, "document_id": None},
        {"chunk_id": "SYNTHETIC-B", "claim": "Level 'CONTRE-INDICATION' (codes: CI)",
         "source": "SYNTHETIC SOURCE B", "page": None, "authority_level": None,
         "text": "SYNTHETIC TEST PASSAGE B - invented for testing; not real evidence.",
         "version_label": None, "document_id": None},
    ]
    return _record("SYNTHETIC FIXTURE - not real data", claims, synthetic=True,
                   conflict_id="conflict-synthetic-001")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", action="store_true", required=True)
    ap.parse_args(argv)
    import knowledge_graph as kg
    graph = kg.KnowledgeGraph.from_jsonl(kg.DEFAULT_CORPUS)
    multi = sum(1 for r in graph.interaction_records.values() if len(r) > 1)
    found = find_corpus_conflicts(graph, load_registry())
    print(f"Logical interactions: {len(graph.interaction_records)}; with >1 record: {multi}; "
          f"with differing level codes (R7 conflicts): {len(found)}")
    for c in found:
        print(f"- {c['conflict_id']}: {c['topic']}")
        for cl in c["claims"]:
            print(f"    [{cl['chunk_id']}] {cl['claim']}")
    if not found:
        print("No real conflict found in the current corpus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
