#!/usr/bin/env python3
"""Offline unit tests for scripts/reasoning_rules.py (unittest; no Groq, no .env)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_knowledge_graph import ACZ, ASA, build, drug, inter  # noqa: E402
import reasoning_rules as rr  # noqa: E402


def corpus():
    return [
        drug("d1", "TESTBRAND", ASA),                       # SYNTH product
        drug("d2", "COMBO", "A + B"),                       # SYNTH combined DCI (not split)
        drug("d3", "DUP", ASA), drug("d4", "DUP", "OTHERSUB"),   # SYNTH ambiguous brand
        inter("i1", ASA, ACZ),
        inter("c1", "PAIRX", "PAIRY", code="ASDEC"),
        inter("c2", "PAIRY", "PAIRX", code="APEC", raw="A prendre en compte", name="A prendre en compte"),
        inter("u1", "UNK1", "UNK2", code="ZZZ", raw="Niveau inconnu", name="Inconnu"),
        inter("o1", None, "FER", orphan_header=True),
    ]


class TestRules(unittest.TestCase):
    def setUp(self):
        self.g = build(corpus())

    def test_r1_r2_r3_documented(self):
        out = rr.check_interaction(self.g, ACZ, ASA)          # reversed query order
        self.assertEqual(out.status, "documented")
        self.assertTrue({"R1", "R2", "R3"} <= set(out.rules_applied))
        self.assertEqual(out.evidence_ids, ["i1"])
        self.assertIn("Association DECONSEILLEE", out.conclusion)
        self.assertIn("ASDEC", out.conclusion)
        self.assertEqual(out.details["display_pair"], [ASA, ACZ])    # original source ordering
        ev = out.evidence[0]
        for k in ("chunk_id", "source", "page", "authority_level", "text"):
            self.assertIn(k, ev)

    def test_every_documented_conclusion_has_evidence(self):
        for a, b in ((ASA, ACZ), ("PAIRX", "PAIRY"), ("UNK1", "UNK2")):
            out = rr.check_interaction(self.g, a, b)
            self.assertIn(out.status, ("documented", "conflict"))
            self.assertTrue(out.evidence_ids)
            self.assertTrue(all(h["evidence"] for h in out.path))

    def test_r5_not_found_is_not_safe(self):
        out = rr.check_interaction(self.g, ASA, "PAIRX")
        self.assertEqual(out.status, "not_found")
        self.assertIn("R5", out.rules_applied)
        self.assertIn("not mean", out.conclusion)
        self.assertIn("safe", out.conclusion)
        self.assertEqual(out.evidence, [])
        self.assertNotIn("no interaction exists", out.conclusion.replace("that no interaction exists", ""))

    def test_r7_conflict_surfaced(self):
        out = rr.check_interaction(self.g, "PAIRX", "PAIRY")
        self.assertEqual(out.status, "conflict")
        self.assertIn("R7", out.rules_applied)
        self.assertEqual(sorted(out.evidence_ids), ["c1", "c2"])
        self.assertIn("ASDEC", out.conclusion)
        self.assertIn("APEC", out.conclusion)
        self.assertIn("No single classification", out.conclusion)

    def test_unknown_level_reported_as_unsupported(self):
        out = rr.check_interaction(self.g, "UNK1", "UNK2")
        self.assertEqual(out.status, "documented")
        self.assertIn("Niveau inconnu", out.conclusion)
        self.assertTrue(any("ZZZ" in w for w in out.warnings))
        self.assertEqual(out.details["classifications"][0]["recognized"], [])

    def test_r4_incomplete_record_cannot_establish_pair(self):
        self.assertEqual(rr.r4_check_record({"metadata": {"header": None, "partner": "FER",
                                                          "orphan_header": True}}), "orphan_header")
        out = rr.check_interaction(self.g, "FER", ASA)
        self.assertEqual(out.status, "not_found")
        self.assertIn("R4", out.rules_applied)
        self.assertTrue(any("o1" in w for w in out.warnings))

    def test_insufficient_inputs(self):
        self.assertEqual(rr.check_interaction(self.g, "", ASA).status, "insufficient_data")
        self.assertEqual(rr.check_interaction(self.g, ASA, ASA.lower()).status, "insufficient_data")

    def test_r3_blocks_conclusion_without_evidence(self):
        g = build(corpus())
        del g.evidence["i1"]                                   # simulate lost provenance
        out = rr.check_interaction(g, ASA, ACZ)
        self.assertEqual(out.status, "insufficient_data")
        self.assertIn("R3", out.rules_applied)

    def test_r6_multihop_product_trace(self):
        out = rr.trace_product_interaction(self.g, "testbrand", ACZ)
        self.assertEqual(out.status, "documented")
        self.assertIn("R6", out.rules_applied)
        rels = [(h["relation"], h["direction"]) for h in out.path]
        self.assertEqual(rels, [("HAS_DCI", "forward"), ("INVOLVES", "reverse"),
                                ("INVOLVES", "forward"), ("CLASSIFIED_BY", "forward")])
        self.assertEqual(out.path[0]["from_type"], "product")
        self.assertEqual(out.path[-1]["to"], "level:ASDEC")
        self.assertEqual(set(out.evidence_ids), {"d1", "i1"})
        self.assertEqual(out.details["active_substance"], ASA)

    def test_brand_not_conflated_with_substance(self):
        out = rr.trace_product_interaction(self.g, ASA, ACZ)
        self.assertEqual(out.status, "not_found")
        self.assertTrue(any("not conflated" in w for w in out.warnings))

    def test_ambiguous_brand_no_conclusion(self):
        out = rr.trace_product_interaction(self.g, "DUP", ACZ)
        self.assertEqual(out.status, "insufficient_data")
        self.assertEqual(sorted(out.details["candidate_substances"]), sorted([ASA, "OTHERSUB"]))

    def test_combined_dci_not_split(self):
        out = rr.trace_product_interaction(self.g, "COMBO", ACZ)
        self.assertEqual(out.details.get("active_substance"), "A + B")
        self.assertEqual(out.status, "not_found")

    def test_product_with_no_documented_pair_is_not_found_not_safe(self):
        out = rr.trace_product_interaction(self.g, "TESTBRAND", "PAIRX")
        self.assertEqual(out.status, "not_found")
        self.assertIn("safe", out.conclusion)
        self.assertEqual(out.evidence_ids, ["d1"])          # only the DCI resolution is evidenced

    def test_entity_extraction_exact_only(self):
        ents = rr.extract_entities(self.g, f"Y a-t-il une interaction entre {ASA.lower()} et l'{ACZ}?")
        self.assertEqual([e["kind"] for e in ents], ["substance", "substance"])
        self.assertEqual(rr.extract_entities(self.g, "acetazolamid et aspirine"), [])   # no fuzzy match

    def test_question_flow_and_prompt_block(self):
        r = rr.graph_reasoning_for_question(self.g, f"interaction {ASA} avec {ACZ} ?")
        self.assertTrue(r["applicable"])
        block = rr.format_for_prompt(r)
        self.assertIn("GRAPH REASONING", block)
        self.assertIn("[GRAPH:i1]", block)
        self.assertIn("R1", block)
        trace = rr.reasoning_trace(r)
        self.assertEqual(trace["chunk_ids"], ["i1"])

    def test_question_not_applicable_when_not_two_entities(self):
        for q in ("que prendre pour la douleur ?", f"{ASA}, {ACZ} et PAIRX ensemble ?"):
            r = rr.graph_reasoning_for_question(self.g, q)
            self.assertFalse(r["applicable"])
            self.assertEqual(rr.format_for_prompt(r), "")

    def test_to_dict_is_machine_readable(self):
        d = rr.check_interaction(self.g, ASA, ACZ).to_dict()
        for k in ("status", "conclusion", "rules_applied", "path", "evidence", "warnings"):
            self.assertIn(k, d)


if __name__ == "__main__":
    unittest.main()
