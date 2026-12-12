#!/usr/bin/env python3
"""Offline unit tests for scripts/knowledge_graph.py (unittest; no Groq, no .env).

Fixtures: records copied from the Week 4 brief (text abbreviated where the brief
elides it) plus clearly synthetic records marked SYNTH.
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from knowledge_graph import KnowledgeGraph, canonical_key  # noqa: E402


def drug(cid, brand, dci, **extra):
    md = {"brand": brand, "dci": dci, "registration_no": "503/03 B 061/16",
          "registration_status": "current", "form": "SOLUTION BUVABLE", "dosage": "0,03",
          "atc_indicative": "N02BE01"}
    md.update(extra)
    return {"chunk_id": cid, "source": "Nomenclature officielle (MIPH)", "authority_level": 2,
            "chunk_type": "drug_record", "page": None, "title": f"{brand} ({dci})",
            "text": f"Marque : {brand} | DCI : {dci}", "metadata": md,
            "source_file": "clean_data/miph/nomenclature_40_drugs_clean.csv"}


def inter(cid, header, partner, code="ASDEC", raw="Association DECONSEILLEE",
          name="Association déconseillée", page=4, **md_extra):
    md = {"header": header, "partner": partner, "level_raw": raw, "level_codes": [code],
          "level_names": [name], "most_severe": code, "orphan_header": False,
          "header_members": [], "partner_members": []}
    md.update(md_extra)
    return {"chunk_id": cid, "source": "ANSM Thesaurus", "authority_level": 3,
            "chunk_type": "interaction", "page": page, "title": f"{header} + {partner}",
            "text": f"{header} + {partner} {raw}", "metadata": md,
            "source_file": "clean_data/ansm/thesaurus.txt"}


def build(chunks, lines_extra=()):
    f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    try:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
        for raw in lines_extra:
            f.write(raw + "\n")
        f.close()
        return KnowledgeGraph.from_jsonl(f.name)
    finally:
        os.unlink(f.name)


ASA, ACZ = "ACIDE ACETYLSALICYLIQUE", "ACETAZOLAMIDE"


class TestLoading(unittest.TestCase):
    def test_drug_record_facts(self):
        g = build([drug("nomenclature-00000", "ACETADOL", "PARACETAMOL")])
        pid = "product:nomenclature-00000"
        self.assertEqual(g.nodes[pid].type, "product")
        self.assertIsNotNone(g.get_edge(pid, "HAS_DCI", "substance:paracetamol"))
        self.assertEqual(g.get_neighbors(pid, "HAS_USAGE")[0].evidence_ids, ["nomenclature-00000"])
        self.assertEqual(len(g.get_neighbors(pid, "HAS_REGISTRATION")), 1)
        # ATC is indicative only: stored as an attribute, never as a class node/edge
        self.assertEqual(g.nodes[pid].attrs["atc_indicative"], "N02BE01")
        self.assertNotIn("MEMBER_OF", {k[1] for k in g.edges})

    def test_manufacturer_only_when_present(self):
        g = build([drug("d1", "A", "X"), drug("d2", "B", "Y", manufacturer="LABO  Test")])
        self.assertEqual(g.get_neighbors("product:d1", "MANUFACTURED_BY"), [])
        self.assertEqual(g.get_neighbors("product:d2", "MANUFACTURED_BY")[0].target, "manufacturer:labo test")

    def test_valid_interaction(self):
        g = build([inter("ansm-p4-int-00005", ASA, ACZ)])
        node = g.find_interaction(ASA, ACZ)
        self.assertIsNotNone(node)
        targets = {e.target for e in g.get_neighbors(node.id, "INVOLVES")}
        self.assertEqual(targets, {"substance:" + canonical_key(ASA), "substance:acetazolamide"})
        cls = g.get_neighbors(node.id, "CLASSIFIED_BY")
        self.assertEqual([e.target for e in cls], ["level:ASDEC"])
        for e in g.edges.values():
            self.assertEqual(e.evidence_ids and e.evidence_ids[0] in g.evidence, True)

    def test_orphan_rejected(self):
        c = inter("o1", None, "FER", orphan_header=True)
        g = build([c])
        self.assertEqual(g.stats()["logical_interactions"], 0)
        self.assertEqual(g.rejected_by_reason["orphan_header"], 1)
        self.assertNotIn("o1", g.evidence)

    def test_missing_header_or_partner_rejected(self):
        g = build([inter("m1", None, "FER"), inter("m2", "FER", ""), inter("m3", "", None)])
        self.assertEqual(g.stats()["logical_interactions"], 0)
        self.assertEqual(g.rejected_by_reason["missing_header"], 1)
        self.assertEqual(g.rejected_by_reason["missing_partner"], 1)
        self.assertEqual(g.rejected_by_reason["missing_header_and_partner"], 1)

    def test_unknown_level_preserved_not_mapped(self):
        g = build([inter("u1", "AAA", "BBB", code="ZZZ", raw="Niveau inconnu", name="Inconnu")])
        node = g.find_interaction("AAA", "BBB")
        self.assertIsNotNone(node)
        self.assertEqual(g.get_neighbors(node.id, "CLASSIFIED_BY"), [])
        rec = g.interaction_records[node.id][0]
        self.assertEqual(rec["unsupported"], ["ZZZ"])
        self.assertEqual(rec["level_raw"], "Niveau inconnu")
        self.assertEqual(g.unsupported_levels["ZZZ"], 1)

    def test_pair_lookup_order_independent(self):
        g = build([inter("i1", ASA, ACZ)])
        self.assertIs(g.find_interaction(ASA, ACZ), g.find_interaction("  acetazolamide ", ASA.lower()))

    def test_duplicate_evidence_one_logical_fact(self):
        g = build([inter("i1", ASA, ACZ), inter("i2", ACZ, ASA, page=9)])
        self.assertEqual(g.stats()["logical_interactions"], 1)
        node = g.find_interaction(ASA, ACZ)
        self.assertEqual(len(g.get_neighbors(node.id, "INVOLVES")), 2)
        self.assertEqual(g.get_neighbors(node.id, "CLASSIFIED_BY")[0].evidence_ids, ["i1", "i2"])
        self.assertEqual(len(g.interaction_records[node.id]), 2)
        self.assertEqual(g.interaction_records[node.id][0]["header"], ASA)   # original order kept
        self.assertEqual(g.interaction_records[node.id][1]["header"], ACZ)

    def test_duplicate_chunk_id_ignored_and_counted(self):
        g = build([inter("i1", ASA, ACZ), inter("i1", "X", "Y")])
        self.assertEqual(g.duplicate_chunk_ids, 1)
        self.assertEqual(g.stats()["logical_interactions"], 1)

    def test_malformed_lines_counted_not_fabricated(self):
        g = build([inter("i1", ASA, ACZ)], ["{not json", "[1,2]", '{"chunk_type":"interaction"}'])
        s = g.stats()
        self.assertEqual(s["malformed_lines"], 3)
        self.assertEqual(s["logical_interactions"], 1)
        self.assertEqual(s["integrity_problems"], 0)

    def test_class_definition_creates_evidence_backed_memberships(self):
        cd = {
            "chunk_id": "class1",
            "chunk_type": "class_definition",
            "source": "ANSM Thesaurus",
            "authority_level": 3,
            "text": "ALCALINISANTS URINAIRES",
            "metadata": {
                "header": "ALCALINISANTS URINAIRES",
                "members": ["acetazolamide", "sodium (bicarbonate de)", "trometamol"],
            },
        }
        g = build([cd])
        class_id = "class:alcalinisants urinaires"

        self.assertEqual(g.nodes[class_id].type, "pharmaceutical_class")
        self.assertEqual(
            g.nodes[class_id].name,
            "ALCALINISANTS URINAIRES",
        )

        for name in ["acetazolamide", "sodium (bicarbonate de)", "trometamol"]:
            substance_id = "substance:" + canonical_key(name)
            edge = g.get_edge(substance_id, "MEMBER_OF", class_id)
            self.assertIsNotNone(edge)
            self.assertEqual(edge.evidence_ids, ["class1"])

        self.assertEqual(g.stats()["integrity_problems"], 0)
        self.assertNotIn("class_definition", g.skipped_chunk_types)

    def test_duplicate_class_membership_merges_evidence(self):
        def class_chunk(cid):
            return {
                "chunk_id": cid,
                "chunk_type": "class_definition",
                "text": "Class evidence",
                "metadata": {"header": "TEST CLASS", "members": ["drug x"]},
            }

        g = build([class_chunk("class1"), class_chunk("class2")])
        edge = g.get_edge(
            "substance:drug x",
            "MEMBER_OF",
            "class:test class",
        )
        self.assertIsNotNone(edge)
        self.assertEqual(edge.evidence_ids, ["class1", "class2"])

    def test_malformed_class_definition_is_rejected(self):
        cd = {
            "chunk_id": "bad-class",
            "chunk_type": "class_definition",
            "text": "Bad class",
            "metadata": {"header": "", "members": ["drug x"]},
        }
        g = build([cd])
        self.assertEqual(len(g.edges), 0)
        self.assertEqual(g.rejected_by_reason["class_definition_missing_header"], 1)
        self.assertNotIn("bad-class", g.evidence)

    def test_text_window_remains_skipped(self):
        chunk = {
            "chunk_id": "window1",
            "chunk_type": "text_window",
            "text": "Some source text",
            "metadata": {},
        }
        g = build([chunk])
        self.assertEqual(len(g.edges), 0)
        self.assertEqual(g.skipped_chunk_types["text_window"], 1)

    def test_edge_without_evidence_impossible(self):
        g = build([drug("d1", "A", "X")])
        with self.assertRaises(ValueError):
            g.add_edge("product:d1", "HAS_DCI", "substance:x", [])
        with self.assertRaises(ValueError):
            g.add_edge("product:d1", "HAS_DCI", "substance:x", ["nope"])


class TestTraversal(unittest.TestCase):
    def setUp(self):
        self.g = build([drug("d1", "TESTBRAND", ASA),   # SYNTH product
                        inter("i1", ASA, ACZ)])

    def test_multi_hop_sequence_and_labels(self):
        path = self.g.shortest_path("product:d1", "substance:acetazolamide", 4,
                                    relations=["HAS_DCI", "INVOLVES"], follow_inverse=True)
        self.assertEqual([(s.relation, s.direction) for s in path],
                         [("HAS_DCI", "forward"), ("INVOLVES", "reverse"), ("INVOLVES", "forward")])
        self.assertTrue(all(s.evidence_ids for s in path))
        text = self.g.explain_path(path)
        self.assertIn("reverse traversal of stored edge", text)
        self.assertIn("i1", text)

    def test_no_inverse_by_default(self):
        self.assertIsNone(self.g.shortest_path("product:d1", "substance:acetazolamide", 4))

    def test_depth_limit(self):
        kw = dict(relations=["HAS_DCI", "INVOLVES"], follow_inverse=True)
        self.assertIsNone(self.g.shortest_path("product:d1", "substance:acetazolamide", 2, **kw))
        self.assertIsNotNone(self.g.shortest_path("product:d1", "substance:acetazolamide", 3, **kw))

    def test_cycle_terminates(self):
        g = KnowledgeGraph()
        g.register_evidence({"chunk_id": "e", "text": "t"})
        for n in "abcd":
            g.add_node(n, "t", n)
        for s, t in (("a", "b"), ("b", "c"), ("c", "a")):
            g.add_edge(s, "R", t, ["e"])
        self.assertIsNone(g.shortest_path("a", "d", 10, follow_inverse=True))
        self.assertEqual(len(g.shortest_path("a", "c", 10)), 2)

    def test_stats_keys(self):
        s = self.g.stats()
        for k in ("nodes", "edges", "evidence_records", "interaction_records_rejected", "malformed_lines"):
            self.assertIn(k, s)


if __name__ == "__main__":
    unittest.main()
