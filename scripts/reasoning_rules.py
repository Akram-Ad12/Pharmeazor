#!/usr/bin/env python3
"""Pharmeazor Week 4 - deterministic reasoning rules over the knowledge graph.

No LLM, no network. Rules return structured, auditable outcomes.

R1 Explicit interaction     R5 No negative inference
R2 Classification           R6 Multi-hop trace
R3 Evidence requirement     R7 Conflicting evidence
R4 Incomplete record rejection
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from knowledge_graph import (KnowledgeGraph, PathStep, canonical_key,  # noqa: E402
                             display_name, interaction_rejection_reason)

RULE_DESCRIPTIONS = {
    "R1": "Explicit interaction: two queried substances match a valid structured interaction record.",
    "R2": "Classification: source level codes/labels are reported as written, never reinterpreted.",
    "R3": "Evidence requirement: a conclusion is valid only if every relation used has provenance.",
    "R4": "Incomplete record rejection: records without a complete header/partner pair establish nothing.",
    "R5": "No negative inference: not found in indexed evidence is NOT 'no interaction' or 'safe'.",
    "R6": "Multi-hop trace: every hop is returned with its relation, direction and evidence.",
    "R7": "Conflicting evidence: differing records are all reported; none is selected.",
}

NOT_SAFE_NOTICE = ("This does not mean that no interaction exists, nor that the combination is safe; "
                   "it only means nothing was found in the available indexed evidence.")

GRAPH_PROMPT_INSTRUCTION = (
    "The block labelled GRAPH REASONING contains deterministic, rule-based results computed from "
    "structured source records. Treat them as fixed structured evidence: do not alter, soften or "
    "reinterpret a classification, and do not add clinical recommendations, doses, or monitoring "
    "advice that is not in the retrieved passages. 'not_found' means nothing was found in the "
    "indexed evidence and must never be presented as 'no interaction' or 'safe'. Distinguish "
    "documented findings, not-found results, insufficient data and conflicting evidence. If the "
    "graph result and the retrieved passages disagree, state the discrepancy explicitly. Cite chunk "
    "IDs and rule IDs."
)


@dataclass
class RuleOutcome:
    status: str                      # documented | not_found | insufficient_data | conflict
    conclusion: str
    rules_applied: List[str] = field(default_factory=list)
    path: List[Dict[str, Any]] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)
    steps: List[PathStep] = field(default_factory=list, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "conclusion": self.conclusion,
                "rules_applied": self.rules_applied, "path": self.path,
                "evidence": self.evidence, "warnings": self.warnings,
                "details": self.details}

    @property
    def evidence_ids(self) -> List[str]:
        return [e["chunk_id"] for e in self.evidence]


def _evidence_dicts(graph: KnowledgeGraph, ids: Sequence[str]) -> List[Dict[str, Any]]:
    out, seen = [], set()
    for cid in ids:
        if cid in seen or cid not in graph.evidence:
            continue
        seen.add(cid)
        out.append(graph.evidence[cid].to_dict())
    return out


def _unique(items: Sequence[str]) -> List[str]:
    seen, out = set(), []
    for i in items:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def r3_missing_evidence(graph: KnowledgeGraph, steps: Sequence[PathStep]) -> List[str]:
    """R3: returns descriptions of hops lacking resolvable evidence."""
    missing = []
    for s in steps:
        if not s.evidence_ids or any(c not in graph.evidence for c in s.evidence_ids):
            missing.append(f"{s.source} -{s.relation}- {s.target}")
    return missing


def r4_check_record(chunk: Dict[str, Any]) -> Optional[str]:
    """R4: rejection reason for an interaction chunk, or None if it is a complete pair."""
    return interaction_rejection_reason(chunk.get("metadata"))


def _r4_warnings(graph: KnowledgeGraph, keys: Sequence[str]) -> List[str]:
    warnings = []
    for key in keys:
        hits = [r for r in graph.rejected
                if canonical_key(r.get("partner")) == key or canonical_key(r.get("header")) == key]
        if hits:
            ids = ", ".join(str(h["chunk_id"]) for h in hits[:10])
            more = f" (+{len(hits) - 10} more)" if len(hits) > 10 else ""
            warnings.append(
                f"R4: {len(hits)} incomplete interaction record(s) mention '{key}' but lack a valid "
                f"header/partner pair [{ids}{more}]; they were excluded and cannot establish an interaction.")
    return warnings


# --------------------------------------------------------------------------
# R1 + R2 + R3 + R5 + R7: pairwise check
# --------------------------------------------------------------------------
def check_interaction(graph: KnowledgeGraph, substance_a: str, substance_b: str) -> RuleOutcome:
    ka, kb = canonical_key(substance_a), canonical_key(substance_b)
    if not ka or not kb:
        return RuleOutcome("insufficient_data", "Two non-empty substance names are required.",
                           ["R3"], details={"query": [substance_a, substance_b]})
    if ka == kb:
        return RuleOutcome("insufficient_data",
                           "Both names normalise to the same substance; a pair is required.",
                           ["R3"], details={"query": [substance_a, substance_b]})
    r4 = _r4_warnings(graph, [ka, kb])
    rules = ["R4"] if r4 else []
    details: Dict[str, Any] = {"query": [display_name(substance_a), display_name(substance_b)]}
    iid = graph.interaction_id(substance_a, substance_b)
    node = graph.get_node(iid)
    if node is None:
        warnings = list(r4)
        for name, key in ((substance_a, ka), (substance_b, kb)):
            if graph.find_substance(name) is None:
                warnings.append(f"'{display_name(name)}' is not a known substance in the graph "
                                "(exact normalised-name match only; aliases are not assumed).")
        return RuleOutcome(
            "not_found",
            f"No interaction record between '{display_name(substance_a)}' and "
            f"'{display_name(substance_b)}' was found in the available indexed evidence. {NOT_SAFE_NOTICE}",
            rules + ["R5"], [], [], warnings, details)

    # Build the hop path: A <-INVOLVES- I -INVOLVES-> B, then I -CLASSIFIED_BY-> level(s)
    sub_a, sub_b = "substance:" + ka, "substance:" + kb
    steps = graph.shortest_path(sub_a, sub_b, max_depth=2, relations=["INVOLVES"], follow_inverse=True)
    if not steps:
        return RuleOutcome("insufficient_data",
                           "Interaction node exists but could not be traced to both substances.",
                           rules + ["R3"], warnings=r4, details=details)
    for e in graph.get_neighbors(iid, "CLASSIFIED_BY"):
        steps.append(PathStep(iid, "CLASSIFIED_BY", e.target, "forward", tuple(e.evidence_ids)))
    missing = r3_missing_evidence(graph, steps)
    if missing:
        return RuleOutcome("insufficient_data",
                           "A relation required for the conclusion has no evidence provenance.",
                           rules + ["R3"], warnings=r4 + [f"R3: no evidence for {m}" for m in missing],
                           details=details)

    records = graph.interaction_records.get(iid, [])
    classifications = [{"chunk_id": r["chunk_id"], "header": r["header"], "partner": r["partner"],
                        "raw_label": r["level_raw"], "codes": r["codes"],
                        "recognized": r["recognized"], "unsupported_codes": r["unsupported"]}
                       for r in records]
    details["classifications"] = classifications
    details["display_pair"] = [records[0]["header"], records[0]["partner"]] if records else []
    warnings = list(r4)
    for c in classifications:
        if c["unsupported_codes"]:
            warnings.append(f"Level code(s) {c['unsupported_codes']} in {c['chunk_id']} are not in the "
                            "recognised set; raw label preserved, no classification edge created.")
        if not c["codes"]:
            warnings.append(f"Record {c['chunk_id']} has no level code; classification unavailable.")

    evidence_ids = _unique([c for s in steps for c in s.evidence_ids] + [r["chunk_id"] for r in records])
    evidence = _evidence_dicts(graph, evidence_ids)
    pair = f"{records[0]['header']} + {records[0]['partner']}" if records else node.name

    signatures = {tuple(sorted(c["codes"])) for c in classifications}
    if len(signatures) > 1:
        listing = "; ".join(f"[{c['chunk_id']}] '{c['raw_label']}' {c['codes']}" for c in classifications)
        return RuleOutcome(
            "conflict",
            f"CONFLICT for {pair}: {len(classifications)} records give differing classifications: "
            f"{listing}. No single classification is selected.",
            rules + ["R1", "R2", "R3", "R7"], graph.path_to_dicts(steps), evidence, warnings, details, steps)

    c0 = classifications[0]
    coded = ", ".join(f"{x['code']}" + (f" = '{x['label']}'" if x["label"] else "")
                      for x in c0["recognized"]) or "no recognised code"
    n = len(classifications)
    extra = f" ({n} supporting records)" if n > 1 else ""
    return RuleOutcome(
        "documented",
        f"Documented interaction {pair}: source label '{c0['raw_label']}' [{coded}]{extra}. "
        "Reported as written in the indexed source; not a clinical recommendation.",
        rules + ["R1", "R2", "R3"], graph.path_to_dicts(steps), evidence, warnings, details, steps)


# --------------------------------------------------------------------------
# R6: product -> substance -> interaction -> level
# --------------------------------------------------------------------------
def trace_product_interaction(graph: KnowledgeGraph, product_name: str, other_name: str,
                              max_depth: int = 4) -> RuleOutcome:
    """Given a brand and another substance (or brand), identify the product's
    active substance, then check for a documented interaction, hop by hop."""
    pk, ok = canonical_key(product_name), canonical_key(other_name)
    details: Dict[str, Any] = {"product_query": display_name(product_name),
                               "other_query": display_name(other_name)}
    if not pk or not ok:
        return RuleOutcome("insufficient_data", "A product name and a second name are required.",
                           ["R3"], details=details)
    products = graph.find_products(product_name)
    if not products:
        warn = []
        if graph.find_substance(product_name):
            warn.append(f"'{display_name(product_name)}' is a substance name, not a registered brand; "
                        "brands and substances are not conflated. Use check_interaction instead.")
        return RuleOutcome("not_found",
                           f"No product with brand '{display_name(product_name)}' was found in the indexed "
                           "drug records.", ["R6"], warnings=warn, details=details)

    dci_by_product = {p.id: [e.target for e in graph.get_neighbors(p.id, "HAS_DCI")] for p in products}
    sub_ids = sorted({t for ts in dci_by_product.values() for t in ts})
    if not sub_ids:
        return RuleOutcome("insufficient_data",
                           f"Product '{products[0].name}' has no DCI in its record; its active substance "
                           "cannot be established.", ["R3", "R6"], details=details)
    if len(sub_ids) > 1:
        details["candidate_substances"] = [graph.nodes[s].name for s in sub_ids]
        return RuleOutcome("insufficient_data",
                           f"Brand '{products[0].name}' maps to several active substances "
                           f"({', '.join(details['candidate_substances'])}); ambiguous, no conclusion drawn.",
                           ["R3", "R6"], details=details)
    sub_id = sub_ids[0]
    product = next(p for p in products if sub_id in dci_by_product[p.id])
    details["product_records"] = [p.id for p in products]
    details["active_substance"] = graph.nodes[sub_id].name

    # resolve the second name: substance first; brand only if it maps to one substance
    other_id, other_prod_edge = None, None
    if graph.find_substance(other_name):
        other_id = "substance:" + ok
        if graph.find_products(other_name):
            return RuleOutcome("insufficient_data",
                               f"'{display_name(other_name)}' is both a substance name and a brand name; "
                               "ambiguous, no conclusion drawn.", ["R3", "R6"], details=details)
    else:
        others = graph.find_products(other_name)
        subs = sorted({e.target for p in others for e in graph.get_neighbors(p.id, "HAS_DCI")})
        if len(subs) == 1:
            other_id = subs[0]
            op = next(p for p in others if graph.get_edge(p.id, "HAS_DCI", other_id))
            other_prod_edge = graph.get_edge(op.id, "HAS_DCI", other_id)
            details["other_resolved_via_product"] = op.id
        elif len(subs) > 1:
            return RuleOutcome("insufficient_data",
                               f"Brand '{display_name(other_name)}' maps to several active substances; "
                               "ambiguous.", ["R3", "R6"], details=details)
    if other_id is None:
        return RuleOutcome("not_found",
                           f"'{display_name(other_name)}' is not a known substance or brand in the graph "
                           "(exact normalised-name match only). " + NOT_SAFE_NOTICE,
                           ["R5", "R6"], details=details)
    if other_id == sub_id:
        return RuleOutcome("insufficient_data",
                           "Both names resolve to the same active substance; a pair is required.",
                           ["R3", "R6"], details=details)

    direct = check_interaction(graph, graph.nodes[sub_id].name, graph.nodes[other_id].name)
    first_hop = PathStep(product.id, "HAS_DCI", sub_id, "forward",
                         tuple(graph.get_edge(product.id, "HAS_DCI", sub_id).evidence_ids))
    if direct.status not in ("documented", "conflict"):
        steps = [first_hop]
        ev = _unique([c for s in steps for c in s.evidence_ids] + direct.evidence_ids)
        return RuleOutcome(direct.status, direct.conclusion,
                           _unique(["R6"] + direct.rules_applied), graph.path_to_dicts(steps),
                           _evidence_dicts(graph, ev), direct.warnings,
                           {**details, **direct.details}, steps)

    walk = graph.shortest_path(product.id, other_id, max_depth=max_depth,
                               relations=["HAS_DCI", "INVOLVES"], follow_inverse=True)
    if not walk or len(walk) != 3 or walk[1].relation != "INVOLVES":
        return RuleOutcome("insufficient_data",
                           "A documented pair exists but the bounded traversal did not return the expected "
                           "product -> substance -> interaction -> substance path.",
                           ["R3", "R6"], warnings=direct.warnings, details=details)
    steps = list(walk) + [s for s in direct.steps if s.relation == "CLASSIFIED_BY"]
    missing = r3_missing_evidence(graph, steps)
    if missing:
        return RuleOutcome("insufficient_data", "A hop lacks evidence provenance.", ["R3", "R6"],
                           warnings=[f"R3: no evidence for {m}" for m in missing], details=details)
    ids = [c for s in steps for c in s.evidence_ids]
    if other_prod_edge:
        ids += other_prod_edge.evidence_ids
    conclusion = (f"Product '{product.name}' (active substance '{graph.nodes[sub_id].name}') vs "
                  f"'{graph.nodes[other_id].name}': " + direct.conclusion)
    return RuleOutcome(direct.status, conclusion, _unique(["R6"] + direct.rules_applied),
                       graph.path_to_dicts(steps), _evidence_dicts(graph, _unique(ids)),
                       direct.warnings, {**details, **direct.details}, steps)


# --------------------------------------------------------------------------
# Deterministic entity matching for free-text questions (RAG integration)
# --------------------------------------------------------------------------
_PUNCT = ".,;:!?()[]{}\"«»“”"


def _tokens(text: str) -> List[str]:
    text = canonical_key(text).replace("’", " ").replace("'", " ")
    return [t.strip(_PUNCT) for t in text.split() if t.strip(_PUNCT)]


def extract_entities(graph: KnowledgeGraph, text: str, max_words: int = 6) -> List[Dict[str, Any]]:
    """Exact (normalised) longest-match against known substance and brand names.
    No fuzzy matching. Names containing apostrophes or '+' are not matched."""
    index = graph.name_index()
    toks, i, found = _tokens(text), 0, []
    while i < len(toks):
        hit = None
        for n in range(min(max_words, len(toks) - i), 0, -1):
            key = " ".join(toks[i:i + n])
            if key in index:
                hit = (key, n)
                break
        if hit:
            key, n = hit
            e = index[key]
            kind = ("ambiguous" if e["substance"] and e["brand"]
                    else "substance" if e["substance"] else "brand")
            found.append({"text": key, "kind": kind, "substance_ids": e["substance"],
                          "product_ids": e["brand"]})
            i += n
        else:
            i += 1
    seen, unique = set(), []
    for f in found:
        if f["text"] not in seen:
            seen.add(f["text"])
            unique.append(f)
    return unique


def graph_reasoning_for_question(graph: KnowledgeGraph, question: str) -> Dict[str, Any]:
    """Run rules only when exactly two unambiguous entities are recognised."""
    ents = extract_entities(graph, question)
    result: Dict[str, Any] = {"applicable": False, "entities": [e["text"] for e in ents],
                              "outcome": None, "notes": []}
    if len(ents) != 2:
        result["notes"].append(f"{len(ents)} known entities recognised; exactly two are required.")
        return result
    if any(e["kind"] == "ambiguous" for e in ents):
        result["notes"].append("An entity matches both a substance and a brand; not resolved automatically.")
        return result
    a, b = ents
    if a["kind"] == "substance" and b["kind"] == "substance":
        out = check_interaction(graph, a["text"], b["text"])
    elif a["kind"] == "brand":
        out = trace_product_interaction(graph, a["text"], b["text"])
    else:
        out = trace_product_interaction(graph, b["text"], a["text"])
    result.update(applicable=True, outcome=out)
    return result


def render_outcome(graph: KnowledgeGraph, outcome: RuleOutcome) -> str:
    lines = [f"status: {outcome.status}", f"conclusion: {outcome.conclusion}",
             f"rules applied: {', '.join(outcome.rules_applied)}"]
    if outcome.steps:
        lines += ["reasoning path:", graph.explain_path(outcome.steps)]
    if outcome.evidence:
        lines.append("evidence:")
        for e in outcome.evidence:
            page = f", p.{e['page']}" if e["page"] is not None else ""
            lines.append(f"  [{e['chunk_id']}] {e['source']}{page}, authority {e['authority_level']}")
            lines.append(f"    text: {e['text']}")
    for w in outcome.warnings:
        lines.append(f"warning: {w}")
    return "\n".join(lines)


def format_for_prompt(reasoning: Dict[str, Any], max_text: int = 1500) -> str:
    """Labelled block to append to the LLM context (after the RAG passages)."""
    out = reasoning.get("outcome")
    if not reasoning.get("applicable") or out is None:
        return ""
    lines = ["=== GRAPH REASONING (deterministic rule engine; structured evidence) ===",
             f"Entities matched: {', '.join(reasoning['entities'])}",
             f"Status: {out.status}", f"Conclusion: {out.conclusion}",
             f"Rules applied: {', '.join(out.rules_applied)}", "Reasoning path:"]
    for h in out.path:
        arrow = "-->" if h["direction"] == "forward" else "<-- (reverse traversal)"
        lines.append(f"  hop {h['hop']}: {h['from_label']} {arrow} {h['relation']} {h['to_label']} "
                     f"[evidence: {', '.join(h['evidence'])}]")
    lines.append("Evidence records:")
    for e in out.evidence:
        text = e["text"] if len(e["text"]) <= max_text else e["text"][:max_text] + " [truncated]"
        page = f", page {e['page']}" if e["page"] is not None else ""
        lines.append(f"  [GRAPH:{e['chunk_id']}] source={e['source']}{page}, "
                     f"authority={e['authority_level']}, text=\"{text}\"")
    for w in out.warnings:
        lines.append(f"Warning: {w}")
    lines.append("=== END GRAPH REASONING ===")
    return "\n".join(lines)


def reasoning_trace(reasoning: Dict[str, Any]) -> Dict[str, Any]:
    """Machine-readable trace for the returned result object.

    Week 4 keys (unchanged): applicable, entities, notes, status, rules_applied, chunk_ids.
    Week 5 additive keys, taken from the same RuleOutcome (nothing re-derived):
    conclusion, path (every hop with relation, direction, evidence IDs), evidence
    (resolved source passages), warnings, classifications (per-record level codes).
    """
    out = reasoning.get("outcome")
    return {"applicable": reasoning.get("applicable", False), "entities": reasoning.get("entities", []),
            "notes": reasoning.get("notes", []),
            "status": out.status if out else None,
            "rules_applied": out.rules_applied if out else [],
            "chunk_ids": out.evidence_ids if out else [],
            "conclusion": out.conclusion if out else None,
            "path": out.path if out else [],
            "evidence": out.evidence if out else [],
            "warnings": out.warnings if out else [],
            "classifications": out.details.get("classifications", []) if out else []}
