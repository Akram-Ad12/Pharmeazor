#!/usr/bin/env python3
"""Pharmeazor Week 4 - evidence-grounded in-memory knowledge graph.

Standard library only. Every edge carries the chunk IDs of the corpus records
that produced it; an edge without evidence cannot be created.

Usage (from the project root):
    python scripts/knowledge_graph.py --inspect   # schema inspection of the corpus
    python scripts/knowledge_graph.py --stats     # graph statistics
    python scripts/knowledge_graph.py --demo      # offline multi-hop demonstration
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CORPUS = os.path.join(PROJECT_ROOT, "data", "chunks", "chunks.jsonl")

# Level codes confirmed by records quoted in the Week 4 brief (ASDEC, APEC).
# CI and PE are named by the Week 3 ontology but are NOT assumed: run
# `--inspect`, and add a code here only if it is observed in the corpus.
# Codes outside this set are preserved as "unsupported" (no CLASSIFIED_BY edge).
RECOGNIZED_LEVEL_CODES: Tuple[str, ...] = ("ASDEC", "PE", "APEC", "CI")

# Metadata keys searched for a manufacturer. The brief's sample record has no
# manufacturer key, so this is expected to yield nothing until verified.
MANUFACTURER_KEYS: Tuple[str, ...] = ("manufacturer",)

MAX_STORED_NOTES = 50


# --------------------------------------------------------------------------
# Name normalisation (conservative: trim, collapse spaces, casefold only)
# --------------------------------------------------------------------------
def display_name(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def canonical_key(value: Any) -> str:
    return display_name(value).casefold()


# --------------------------------------------------------------------------
# Data records
# --------------------------------------------------------------------------
@dataclass
class Node:
    id: str
    type: str
    name: str
    attrs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Edge:
    source: str
    relation: str
    target: str
    evidence_ids: List[str] = field(default_factory=list)


@dataclass
class Evidence:
    chunk_id: str
    source: Optional[str]
    page: Optional[int]
    authority_level: Optional[int]
    source_file: Optional[str]
    chunk_type: Optional[str]
    title: Optional[str]
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "page": self.page,
            "authority_level": self.authority_level,
            "source_file": self.source_file,
            "chunk_type": self.chunk_type,
            "title": self.title,
            "text": self.text,
        }


@dataclass(frozen=True)
class PathStep:
    """One hop. `source`/`target` follow the traversal direction; `relation`
    is always the ORIGINAL stored label. direction='reverse' means the stored
    edge is target --relation--> source (no inverse edge is ever created)."""
    source: str
    relation: str
    target: str
    direction: str
    evidence_ids: Tuple[str, ...]


def interaction_rejection_reason(metadata: Any) -> Optional[str]:
    """None if the structured header/partner pair is a complete pair."""
    if not isinstance(metadata, dict):
        return "missing_metadata"
    if metadata.get("orphan_header") is True:
        return "orphan_header"
    header = canonical_key(metadata.get("header"))
    partner = canonical_key(metadata.get("partner"))
    if not header and not partner:
        return "missing_header_and_partner"
    if not header:
        return "missing_header"
    if not partner:
        return "missing_partner"
    if header == partner:
        return "self_pair"
    return None


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------
class KnowledgeGraph:
    def __init__(self, recognized_levels: Sequence[str] = RECOGNIZED_LEVEL_CODES):
        self.recognized_levels = tuple(recognized_levels)
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[Tuple[str, str, str], Edge] = {}
        self._out: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
        self._in: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
        self.evidence: Dict[str, Evidence] = {}
        self.interaction_records: Dict[str, List[Dict[str, Any]]] = {}
        self.rejected: List[Dict[str, Any]] = []
        self.rejected_by_reason: Counter = Counter()
        self.malformed: List[Dict[str, Any]] = []
        self.malformed_count = 0
        self.duplicate_chunk_ids = 0
        self.chunks_read = 0
        self.chunks_by_type: Counter = Counter()
        self.skipped_chunk_types: Counter = Counter()
        self.observed_levels: Counter = Counter()
        self.unsupported_levels: Counter = Counter()
        self.drug_records_without_dci = 0
        self.warnings: List[str] = []
        self._brand_index: Dict[str, List[str]] = defaultdict(list)
        self._name_index_cache: Optional[Dict[str, Dict[str, List[str]]]] = None

    # ----- loading ---------------------------------------------------------
    @classmethod
    def from_jsonl(cls, path: str, recognized_levels: Sequence[str] = RECOGNIZED_LEVEL_CODES
                   ) -> "KnowledgeGraph":
        graph = cls(recognized_levels)
        with open(path, "rb") as handle:
            for line_no, raw in enumerate(handle, start=1):
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    graph._note_malformed(line_no, "invalid_utf8")
                    continue
                if line_no == 1:
                    text = text.lstrip("\ufeff")
                if not text.strip():
                    continue
                try:
                    chunk = json.loads(text)
                except json.JSONDecodeError:
                    graph._note_malformed(line_no, "invalid_json")
                    continue
                if not isinstance(chunk, dict):
                    graph._note_malformed(line_no, "not_a_json_object")
                    continue
                graph.ingest_chunk(chunk, line_no)
        graph.validate_or_warn()
        return graph

    def _note_malformed(self, line_no: Any, reason: str) -> None:
        self.malformed_count += 1
        if len(self.malformed) < MAX_STORED_NOTES:
            self.malformed.append({"line": line_no, "reason": reason})

    def ingest_chunk(self, chunk: Dict[str, Any], line_no: Any = None) -> None:
        self.chunks_read += 1
        chunk_id = chunk.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            self._note_malformed(line_no, "missing_chunk_id")
            return
        chunk_type = chunk.get("chunk_type")
        self.chunks_by_type[str(chunk_type)] += 1
        if chunk_id in self.evidence:
            self.duplicate_chunk_ids += 1
            return
        if chunk_type == "drug_record":
            self._ingest_drug_record(chunk)
        elif chunk_type == "interaction":
            self._ingest_interaction(chunk)
        elif chunk_type == "class_definition":
            self._ingest_class_definition(chunk)
        else:
            self.skipped_chunk_types[str(chunk_type)] += 1

    # ----- primitives ------------------------------------------------------
    def register_evidence(self, chunk: Dict[str, Any]) -> Evidence:
        page = chunk.get("page")
        ev = Evidence(
            chunk_id=chunk["chunk_id"],
            source=chunk.get("source"),
            page=page if isinstance(page, int) else None,
            authority_level=chunk.get("authority_level"),
            source_file=chunk.get("source_file"),
            chunk_type=chunk.get("chunk_type"),
            title=chunk.get("title"),
            text=chunk.get("text") if isinstance(chunk.get("text"), str) else "",
        )
        self.evidence[ev.chunk_id] = ev
        return ev

    def add_node(self, node_id: str, node_type: str, name: str,
                 attrs: Optional[Dict[str, Any]] = None) -> Node:
        node = self.nodes.get(node_id)
        if node is None:
            node = Node(node_id, node_type, name, dict(attrs or {}))
            self.nodes[node_id] = node
            self._name_index_cache = None
        return node

    def add_edge(self, source: str, relation: str, target: str,
                 evidence_ids: Iterable[str]) -> Edge:
        ids = [e for e in evidence_ids if e]
        if not ids:
            raise ValueError(f"edge {source} -{relation}-> {target} has no evidence")
        unknown = [e for e in ids if e not in self.evidence]
        if unknown:
            raise ValueError(f"edge {source} -{relation}-> {target}: unknown evidence {unknown}")
        if source not in self.nodes or target not in self.nodes:
            raise ValueError(f"edge {source} -{relation}-> {target}: missing endpoint node")
        key = (source, relation, target)
        edge = self.edges.get(key)
        if edge is None:
            edge = Edge(source, relation, target, [])
            self.edges[key] = edge
            self._out[source].append(key)
            self._in[target].append(key)
        for e in ids:
            if e not in edge.evidence_ids:
                edge.evidence_ids.append(e)
        return edge

    # ----- ingestion of record types --------------------------------------
    def _substance_node(self, name: str) -> Node:
        return self.add_node("substance:" + canonical_key(name), "substance", display_name(name))

    def _ingest_class_definition(self, chunk: Dict[str, Any]) -> None:
        """Create evidence-backed substance-to-pharmaceutical-class membership."""
        md = chunk.get("metadata")
        if not isinstance(md, dict):
            self._reject(chunk, "class_definition_missing_metadata")
            return

        class_name = display_name(md.get("header"))
        members = md.get("members")

        if not class_name:
            self._reject(chunk, "class_definition_missing_header")
            return
        if not isinstance(members, list) or not members:
            self._reject(chunk, "class_definition_missing_members")
            return

        clean_members = []
        seen_members = set()
        for member in members:
            if not isinstance(member, str) or not display_name(member):
                self._reject(chunk, "class_definition_invalid_member")
                return
            name = display_name(member)
            key = canonical_key(name)
            if key not in seen_members:
                clean_members.append(name)
                seen_members.add(key)

        if not clean_members:
            self._reject(chunk, "class_definition_missing_members")
            return

        cid = chunk["chunk_id"]
        self.register_evidence(chunk)

        class_node = self.add_node(
            "class:" + canonical_key(class_name),
            "pharmaceutical_class",
            class_name,
        )

        for member_name in clean_members:
            substance = self._substance_node(member_name)
            self.add_edge(substance.id, "MEMBER_OF", class_node.id, [cid])

    def _ingest_drug_record(self, chunk: Dict[str, Any]) -> None:
        md = chunk.get("metadata")
        if not isinstance(md, dict):
            self._reject(chunk, "drug_record_missing_metadata")
            return
        cid = chunk["chunk_id"]
        self.register_evidence(chunk)
        brand = display_name(md.get("brand"))
        dci = display_name(md.get("dci"))
        product = self.add_node(
            "product:" + cid, "product",
            brand or display_name(chunk.get("title")) or cid,
            {"brand": brand, "dci": dci, "dosage": display_name(md.get("dosage")),
             "form": display_name(md.get("form")),
             "registration_no": display_name(md.get("registration_no")),
             "registration_status": display_name(md.get("registration_status")),
             "atc_indicative": display_name(md.get("atc_indicative")),
             "chunk_id": cid})
        if brand:
            self._brand_index[canonical_key(brand)].append(product.id)
        if dci:
            sub = self._substance_node(dci)
            self.add_edge(product.id, "HAS_DCI", sub.id, [cid])
        else:
            self.drug_records_without_dci += 1
        for key in MANUFACTURER_KEYS:
            maker = display_name(md.get(key))
            if maker:
                m = self.add_node("manufacturer:" + canonical_key(maker), "manufacturer", maker)
                self.add_edge(product.id, "MANUFACTURED_BY", m.id, [cid])
                break
        form = display_name(md.get("form"))
        if form:
            dosage = display_name(md.get("dosage"))
            f = self.add_node("dosageform:%s|%s" % (canonical_key(form), canonical_key(dosage)),
                              "dosage_form", form + (" " + dosage if dosage else ""),
                              {"form": form, "dosage": dosage})
            self.add_edge(product.id, "HAS_USAGE", f.id, [cid])
        reg = display_name(md.get("registration_no"))
        if reg:
            r = self.add_node("registration:" + canonical_key(reg), "registration", reg,
                              {"status": display_name(md.get("registration_status"))})
            self.add_edge(product.id, "HAS_REGISTRATION", r.id, [cid])

    def _reject(self, chunk: Dict[str, Any], reason: str) -> None:
        md = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
        self.rejected_by_reason[reason] += 1
        self.rejected.append({"chunk_id": chunk.get("chunk_id"), "reason": reason,
                              "title": chunk.get("title"), "header": md.get("header"),
                              "partner": md.get("partner")})

    def _ingest_interaction(self, chunk: Dict[str, Any]) -> None:
        md = chunk.get("metadata")
        reason = interaction_rejection_reason(md)
        if reason:
            self._reject(chunk, reason)
            return
        cid = chunk["chunk_id"]
        self.register_evidence(chunk)
        header, partner = display_name(md["header"]), display_name(md["partner"])
        ka, kb = canonical_key(header), canonical_key(partner)
        iid = self.interaction_id(header, partner)
        sub_a, sub_b = self._substance_node(header), self._substance_node(partner)
        node = self.add_node(iid, "interaction", f"{header} + {partner}",
                             {"pair_keys": sorted((ka, kb))})
        self.add_edge(iid, "INVOLVES", sub_a.id, [cid])
        self.add_edge(iid, "INVOLVES", sub_b.id, [cid])

        codes = md.get("level_codes")
        codes = [display_name(c) for c in codes if display_name(c)] if isinstance(codes, list) else []
        if not codes and display_name(md.get("most_severe")):
            codes = [display_name(md.get("most_severe"))]
        names = md.get("level_names") if isinstance(md.get("level_names"), list) else []
        recognized, unsupported = [], []
        for i, code in enumerate(codes):
            self.observed_levels[code] += 1
            if code in self.recognized_levels:
                label = display_name(names[i]) if len(names) == len(codes) else ""
                lvl = self.add_node("level:" + code, "interaction_level", code,
                                    {"label": label})
                if label and not lvl.attrs.get("label"):
                    lvl.attrs["label"] = label
                self.add_edge(iid, "CLASSIFIED_BY", lvl.id, [cid])
                recognized.append({"code": code, "label": label})
            else:
                self.unsupported_levels[code] += 1
                unsupported.append(code)
        self.interaction_records.setdefault(node.id, []).append({
            "chunk_id": cid, "header": header, "partner": partner,
            "level_raw": md.get("level_raw"), "codes": codes,
            "most_severe": md.get("most_severe"),
            "recognized": recognized, "unsupported": unsupported})

    # ----- lookup ----------------------------------------------------------
    @staticmethod
    def interaction_id(a: str, b: str) -> str:
        return "interaction:" + "|".join(sorted((canonical_key(a), canonical_key(b))))

    def get_node(self, node_id: str) -> Optional[Node]:
        return self.nodes.get(node_id)

    def get_neighbors(self, node_id: str, relation: Optional[str] = None) -> List[Edge]:
        """Outgoing stored edges only (no inverse edges)."""
        edges = [self.edges[k] for k in self._out.get(node_id, [])
                 if relation is None or k[1] == relation]
        return sorted(edges, key=lambda e: (e.relation, e.target))

    def get_incoming(self, node_id: str, relation: Optional[str] = None) -> List[Edge]:
        edges = [self.edges[k] for k in self._in.get(node_id, [])
                 if relation is None or k[1] == relation]
        return sorted(edges, key=lambda e: (e.relation, e.source))

    def get_edge(self, source: str, relation: str, target: str) -> Optional[Edge]:
        return self.edges.get((source, relation, target))

    def find_substance(self, name: str) -> Optional[Node]:
        key = canonical_key(name)
        return self.nodes.get("substance:" + key) if key else None

    def find_products(self, brand: str) -> List[Node]:
        key = canonical_key(brand)
        return sorted((self.nodes[i] for i in self._brand_index.get(key, [])), key=lambda n: n.id)

    def find_interaction(self, substance_a: str, substance_b: str) -> Optional[Node]:
        if not canonical_key(substance_a) or not canonical_key(substance_b):
            return None
        return self.nodes.get(self.interaction_id(substance_a, substance_b))

    def name_index(self) -> Dict[str, Dict[str, List[str]]]:
        """canonical name -> {'substance': [ids], 'brand': [ids]} (exact keys only)."""
        if self._name_index_cache is None:
            idx: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: {"substance": [], "brand": []})
            for node in self.nodes.values():
                if node.type == "substance":
                    idx[canonical_key(node.name)]["substance"].append(node.id)
            for key, ids in self._brand_index.items():
                idx[key]["brand"].extend(sorted(ids))
            self._name_index_cache = dict(idx)
        return self._name_index_cache

    # ----- traversal -------------------------------------------------------
    def neighbors_with_direction(self, node_id: str, relations: Optional[Iterable[str]] = None,
                                 follow_inverse: bool = False) -> List[PathStep]:
        allowed = set(relations) if relations else None
        steps: List[PathStep] = []
        for key in self._out.get(node_id, []):
            e = self.edges[key]
            if allowed is None or e.relation in allowed:
                steps.append(PathStep(node_id, e.relation, e.target, "forward", tuple(e.evidence_ids)))
        if follow_inverse:
            for key in self._in.get(node_id, []):
                e = self.edges[key]
                if allowed is None or e.relation in allowed:
                    steps.append(PathStep(node_id, e.relation, e.source, "reverse", tuple(e.evidence_ids)))
        steps.sort(key=lambda s: (s.target, s.relation, s.direction))
        return steps

    def shortest_path(self, start: str, target: str, max_depth: int = 4,
                      relations: Optional[Iterable[str]] = None,
                      follow_inverse: bool = False) -> Optional[List[PathStep]]:
        """Bounded BFS. Returns [] if start == target, None if no path within
        max_depth hops. Cycles are impossible (visited set)."""
        if start not in self.nodes or target not in self.nodes:
            return None
        if start == target:
            return []
        parents: Dict[str, Tuple[str, PathStep]] = {}
        seen = {start}
        queue = deque([(start, 0)])
        rel = list(relations) if relations else None
        while queue:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for step in self.neighbors_with_direction(current, rel, follow_inverse):
                if step.target in seen:
                    continue
                seen.add(step.target)
                parents[step.target] = (current, step)
                if step.target == target:
                    path: List[PathStep] = []
                    node = target
                    while node != start:
                        prev, st = parents[node]
                        path.append(st)
                        node = prev
                    path.reverse()
                    return path
                queue.append((step.target, depth + 1))
        return None

    def path_to_dicts(self, path: Sequence[PathStep]) -> List[Dict[str, Any]]:
        out = []
        for i, s in enumerate(path, start=1):
            src, tgt = self.nodes[s.source], self.nodes[s.target]
            out.append({"hop": i, "from": src.id, "from_type": src.type, "from_label": src.name,
                        "relation": s.relation, "direction": s.direction,
                        "to": tgt.id, "to_type": tgt.type, "to_label": tgt.name,
                        "evidence": list(s.evidence_ids)})
        return out

    def explain_path(self, path: Sequence[PathStep]) -> str:
        if not path:
            return "(empty path)"
        lines = []
        for i, s in enumerate(path, start=1):
            src, tgt = self.nodes[s.source], self.nodes[s.target]
            a, b = f'{src.type} "{src.name}"', f'{tgt.type} "{tgt.name}"'
            if s.direction == "forward":
                arrow = f"{a} --{s.relation}--> {b}"
            else:
                arrow = (f"{a} <--{s.relation}-- {b}   "
                         f"[reverse traversal of stored edge {tgt.type} -{s.relation}-> {src.type}]")
            ev = "; ".join(self._cite(c) for c in s.evidence_ids)
            lines.append(f"  hop {i}: {arrow}\n          evidence: {ev}")
        return "\n".join(lines)

    def _cite(self, chunk_id: str) -> str:
        ev = self.evidence.get(chunk_id)
        if ev is None:
            return f"{chunk_id} (NOT IN EVIDENCE STORE)"
        page = f", p.{ev.page}" if ev.page is not None else ""
        return f"{ev.chunk_id} [{ev.source}{page}, authority {ev.authority_level}]"

    # ----- integrity & stats ----------------------------------------------
    def validate(self) -> List[str]:
        problems = []
        for key, e in self.edges.items():
            if not e.evidence_ids:
                problems.append(f"edge {key} has no evidence")
            for c in e.evidence_ids:
                if c not in self.evidence:
                    problems.append(f"edge {key} cites unknown evidence {c}")
        return problems

    def validate_or_warn(self) -> None:
        for p in self.validate():
            self.warnings.append(p)

    def stats(self) -> Dict[str, Any]:
        return {
            "chunks_read": self.chunks_read,
            "chunks_by_type": dict(self.chunks_by_type),
            "skipped_chunk_types_no_edges": dict(self.skipped_chunk_types),
            "nodes": len(self.nodes),
            "nodes_by_type": dict(Counter(n.type for n in self.nodes.values())),
            "edges": len(self.edges),
            "edges_by_relation": dict(Counter(k[1] for k in self.edges)),
            "evidence_records": len(self.evidence),
            "interaction_records_accepted": sum(len(v) for v in self.interaction_records.values()),
            "logical_interactions": len(self.interaction_records),
            "interaction_records_rejected": len(self.rejected),
            "rejected_by_reason": dict(self.rejected_by_reason),
            "malformed_lines": self.malformed_count,
            "duplicate_chunk_ids_ignored": self.duplicate_chunk_ids,
            "drug_records_without_dci": self.drug_records_without_dci,
            "observed_level_codes": dict(self.observed_levels),
            "unsupported_level_codes": dict(self.unsupported_levels),
            "recognized_level_codes": list(self.recognized_levels),
            "integrity_problems": len(self.validate()),
        }


# --------------------------------------------------------------------------
# Corpus inspection (Section 7.1)
# --------------------------------------------------------------------------
def inspect_corpus(path: str) -> Dict[str, Any]:
    types: Counter = Counter()
    md_keys: Dict[str, Counter] = defaultdict(Counter)
    level_codes: Counter = Counter()
    level_pairs: Counter = Counter()
    problems: Counter = Counter()
    samples: Dict[str, Dict[str, Any]] = {}
    with open(path, "rb") as handle:
        for raw in handle:
            try:
                chunk = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                problems["malformed_line"] += 1
                continue
            if not isinstance(chunk, dict):
                problems["not_object"] += 1
                continue
            t = str(chunk.get("chunk_type"))
            types[t] += 1
            md = chunk.get("metadata")
            if not isinstance(md, dict):
                problems[f"{t}:missing_metadata"] += 1
                continue
            samples.setdefault(t, {"chunk_id": chunk.get("chunk_id"), "metadata_keys": sorted(md)})
            md_keys[t].update(k for k, v in md.items() if v not in (None, "", []))
            if t == "interaction":
                reason = interaction_rejection_reason(md)
                if reason:
                    problems[f"interaction:{reason}"] += 1
                codes = md.get("level_codes") or []
                names = md.get("level_names") or []
                level_codes.update(codes)
                if len(codes) == len(names):
                    level_pairs.update(zip(codes, names))
    return {"chunk_types": dict(types),
            "non_empty_metadata_keys_by_type": {t: dict(c) for t, c in md_keys.items()},
            "sample_ids": samples,
            "interaction_level_codes": dict(level_codes),
            "interaction_level_code_to_name": {f"{c} = {n}": k for (c, n), k in level_pairs.items()},
            "problems": dict(problems)}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def run_demo(graph: KnowledgeGraph) -> int:
    import reasoning_rules as rr

    print("=== Week 4 demo (offline; no Groq, no credentials) ===")
    candidate = None
    for iid in sorted(graph.interaction_records):
        if not graph.get_neighbors(iid, "CLASSIFIED_BY"):
            continue
        for edge in graph.get_neighbors(iid, "INVOLVES"):
            products = graph.get_incoming(edge.target, "HAS_DCI")
            if products:
                other = [e.target for e in graph.get_neighbors(iid, "INVOLVES") if e.target != edge.target]
                if other:
                    candidate = (graph.nodes[products[0].source], graph.nodes[other[0]])
                    break
        if candidate:
            break
    if candidate is None:
        print("No product's DCI matches an interaction endpoint by exact normalised name "
              "in this corpus; falling back to a substance-pair trace.")
        for iid in sorted(graph.interaction_records):
            if graph.get_neighbors(iid, "CLASSIFIED_BY"):
                a, b = (graph.nodes[e.target].name for e in graph.get_neighbors(iid, "INVOLVES"))
                out = rr.check_interaction(graph, a, b)
                print(rr.render_outcome(graph, out))
                return 0
        print("No classified interaction found in the corpus.")
        return 1
    product, other = candidate
    print(f'Question: product "{product.name}" ({product.id}) vs substance "{other.name}"')
    out = rr.trace_product_interaction(graph, product.name, other.name)
    print(rr.render_outcome(graph, out))
    return 0 if out.status in ("documented", "conflict") else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pharmeazor knowledge graph (Week 4)")
    ap.add_argument("--corpus", default=DEFAULT_CORPUS)
    ap.add_argument("--inspect", action="store_true", help="inspect corpus schema")
    ap.add_argument("--stats", action="store_true", help="print graph statistics")
    ap.add_argument("--demo", action="store_true", help="offline multi-hop demonstration")
    args = ap.parse_args(argv)
    if not (args.inspect or args.stats or args.demo):
        ap.print_help()
        return 0
    if not os.path.exists(args.corpus):
        print(f"Corpus not found: {args.corpus}", file=sys.stderr)
        return 2
    if args.inspect:
        print(json.dumps(inspect_corpus(args.corpus), indent=2, ensure_ascii=False))
    graph = None
    if args.stats or args.demo:
        graph = KnowledgeGraph.from_jsonl(args.corpus)
    if args.stats:
        print(json.dumps(graph.stats(), indent=2, ensure_ascii=False))
        for w in graph.warnings[:10]:
            print("WARNING:", w)
        if graph.malformed:
            print("Malformed lines (first few):", graph.malformed[:5])
    if args.demo:
        return run_demo(graph)
    return 0


if __name__ == "__main__":
    from knowledge_graph import main as _main  # single module instance (shared with reasoning_rules)
    sys.exit(_main())
