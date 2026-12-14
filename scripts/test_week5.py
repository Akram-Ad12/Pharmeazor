#!/usr/bin/env python3
"""Week 5 tests: citations, source registry, conflicts, explainability trace, answer() integration, app.

Offline: no Groq, no network, no model download. Real corpus files are used wherever possible.
Retrieval and the LLM call are replaced by stubs ONLY inside the integration tests; everything else
(graph, rules, citations, conflicts, registry) is the real code. Synthetic data is labelled SYNTH/SYNTHETIC.
"""
import json
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

try:  # the embedding library is not needed by these tests
    import sentence_transformers  # noqa: F401
except ImportError:
    _stub = types.ModuleType("sentence_transformers")
    _stub.SentenceTransformer = object
    sys.modules["sentence_transformers"] = _stub

import citations as ct  # noqa: E402
import conflicts as cf  # noqa: E402
import knowledge_graph as kg  # noqa: E402
import reasoning_rules as rr  # noqa: E402
import source_registry as sr  # noqa: E402
from test_knowledge_graph import ACZ, ASA, build, inter  # noqa: E402

ACEPRAL_Q = "Is ACEPRAL documented as interacting with acetazolamide?"
INT_ID, PRODUCT_ID = "ansm-p4-int-00005", "nomenclature-00548"

CORPUS = ct.load_corpus_index()
GRAPH = kg.KnowledgeGraph.from_jsonl(kg.DEFAULT_CORPUS)
REGISTRY = sr.load_registry()


def search_output(ids):
    """SYNTH wrapper in the shape semantic_search returns, around REAL chunk records."""
    return {"status": "ok", "warnings": [],
            "results": [{"chunk": CORPUS[i], "score": 0.9, "match": "exact", "members": []} for i in ids]}


def make_pipeline(retrieve_ids, answer_text, calls=None):
    import rag_answer
    p = rag_answer.RAGPipeline.__new__(rag_answer.RAGPipeline)   # skip model/embedding loading
    p.graph, p.registry, p.corpus_index = GRAPH, REGISTRY, CORPUS
    if retrieve_ids is None:
        p.retrieve = lambda q, t=None: {"status": "abstain", "results": [], "warnings": ["no evidence"]}
    else:
        p.retrieve = lambda q, t=None: search_output(retrieve_ids)

    def fake_groq(messages):
        if calls is not None:
            calls.append(messages)
        return {"answer": answer_text, "finish_reason": "stop", "total_tokens": 1}
    p.call_groq = fake_groq
    return p


class TestRegistry(unittest.TestCase):
    def test_registry_exists_and_is_consistent(self):
        self.assertIsNotNone(REGISTRY)
        self.assertEqual(sr.check_registry(REGISTRY), [])          # hashes match, every chunk linked
        self.assertEqual(sum(d["chunk_count"] for d in REGISTRY["documents"]), len(CORPUS))

    def test_ansm_hash_matches_extraction_manifest(self):
        with open(os.path.join(ROOT, "data", "processed", "manifest.json"), encoding="utf-8") as fh:
            manifest_hash = json.load(fh)[0]["sha256"]
        ansm = next(d for d in REGISTRY["documents"] if d["document_id"] == "ansm-thesaurus-2023-09")
        self.assertEqual(ansm["file_sha256"], manifest_hash)

    def test_hash_is_platform_independent_for_text_files_only(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            def write(name, data):
                path = os.path.join(d, name)
                with open(path, "wb") as fh:
                    fh.write(data)
                return sr.sha256_file(path)
            self.assertEqual(write("a.json", b"x\ny\n"), write("b.json", b"x\r\ny\r\n"))   # LF == CRLF
            self.assertEqual(write("a.html", b"x\ny\n"), write("b.html", b"x\r\ny\r\n"))
            self.assertNotEqual(write("a.pdf", b"x\ny\n"), write("b.pdf", b"x\r\ny\r\n"))  # binary: exact bytes

    def test_unknown_fields_stay_unknown(self):
        miph = next(d for d in REGISTRY["documents"] if d["source"].startswith("Nomenclature"))
        self.assertIsNone(miph["publication_date"])
        self.assertIsNone(miph["retrieved_at"])
        for d in REGISTRY["documents"]:
            self.assertIsNone(d["supersedes"])
            if d["source"] == "Pharm'Net":
                self.assertIsNone(d["version_label"])

    def test_document_ids_unique_and_chunk_lookup(self):
        ids = [d["document_id"] for d in REGISTRY["documents"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(sr.document_for_chunk(CORPUS[INT_ID], REGISTRY)["version_label"], "Septembre 2023")
        self.assertIsNone(sr.document_for_chunk(CORPUS[INT_ID], None))      # missing registry -> unavailable
        self.assertIsNone(sr.document_for_chunk({"source_file": "nope"}, REGISTRY))


class TestCitations(unittest.TestCase):
    def test_citation_text_is_identical_to_chunks_jsonl(self):
        cites = ct.build_citations([INT_ID], ct.collect_retrieved_chunks(search_output([INT_ID])),
                                   (), REGISTRY, CORPUS)
        c = cites[0]
        self.assertEqual(c["text"], CORPUS[INT_ID]["text"])
        self.assertTrue(c["verified_against_corpus"])
        self.assertEqual((c["source"], c["page"], c["authority_level"]), ("ANSM Thesaurus", 4, 3))
        self.assertEqual(c["origin"], ["retrieval"])
        self.assertEqual(c["document"]["version_label"], "Septembre 2023")

    def test_missing_values_stay_none(self):
        c = ct.citation_from_chunk({"chunk_id": "x-1"}, ["retrieval"], REGISTRY, CORPUS)
        self.assertIsNone(c["page"])
        self.assertIsNone(c["text"])
        self.assertIsNone(c["document"])
        self.assertIsNone(c["verified_against_corpus"])

    def test_tampered_text_is_flagged(self):
        bad = dict(CORPUS[INT_ID], text=CORPUS[INT_ID]["text"] + " TAMPERED")
        cites = ct.build_citations([INT_ID], {INT_ID: bad}, (), REGISTRY, CORPUS)
        self.assertFalse(cites[0]["verified_against_corpus"])
        warns = ct.citation_warnings("ok", cites, {"referenced_ids": [INT_ID], "unverified_references": []})
        self.assertTrue(any("differs" in w for w in warns))

    def test_unresolvable_id_is_visible_not_dropped(self):
        cites = ct.build_citations(["ghost-00001"], {}, (), REGISTRY, CORPUS)
        self.assertEqual(len(cites), 1)
        self.assertIsNone(cites[0]["text"])
        warns = ct.citation_warnings("ok", cites, {"referenced_ids": [], "unverified_references": []})
        self.assertTrue(any("could not be resolved" in w for w in warns))

    def test_no_citation_with_ok_status_is_an_integration_defect(self):
        warns = ct.citation_warnings("ok", [], {"referenced_ids": [], "unverified_references": []})
        self.assertTrue(any("no citation was returned" in w for w in warns))
        self.assertEqual(ct.citation_warnings("abstain", [], {"referenced_ids": [], "unverified_references": []}), [])

    def test_answer_reference_check(self):
        cites = ct.build_citations([INT_ID], {INT_ID: CORPUS[INT_ID]}, (), REGISTRY, CORPUS)
        answer = ("Documented [ansm-p4-int-00005]. Also ansm-p9-int-99999 (invented), "
                  "nomenclature-00001 (real but not provided), and ramipril-hydrochlorothiazide (a drug name).")
        refs = ct.check_answer_references(answer, cites, CORPUS)
        self.assertEqual(refs["referenced_ids"], [INT_ID])
        got = {u["chunk_id"]: u["in_corpus"] for u in refs["unverified_references"]}
        self.assertEqual(got, {"ansm-p9-int-99999": False, "nomenclature-00001": True})

    def test_lookalike_unicode_hyphens_in_answer_still_match(self):
        cites = ct.build_citations([INT_ID], {INT_ID: CORPUS[INT_ID]}, (), REGISTRY, CORPUS)
        for ch in ("\u2010", "\u2011", "\u2013", "\u2212"):
            answer = "Chunk " + INT_ID.replace("-", ch)
            self.assertEqual(ct.check_answer_references(answer, cites, CORPUS)["referenced_ids"], [INT_ID], repr(ch))

    def test_id_boundary_is_respected(self):
        cites = ct.build_citations([INT_ID], {INT_ID: CORPUS[INT_ID]}, (), REGISTRY, CORPUS)
        refs = ct.check_answer_references("see ansm-p4-int-000050", cites, CORPUS)
        self.assertEqual(refs["referenced_ids"], [])


class TestExplainability(unittest.TestCase):
    def setUp(self):
        self.trace = rr.reasoning_trace(rr.graph_reasoning_for_question(GRAPH, ACEPRAL_Q))

    def test_acepral_trace_is_the_real_four_hop_chain(self):
        t = self.trace
        self.assertTrue(t["applicable"])
        self.assertEqual(t["status"], "documented")
        self.assertTrue({"R1", "R2", "R3", "R6"} <= set(t["rules_applied"]))
        self.assertEqual([h["relation"] for h in t["path"]], ["HAS_DCI", "INVOLVES", "INVOLVES", "CLASSIFIED_BY"])
        self.assertEqual(t["path"][1]["direction"], "reverse")
        self.assertEqual(t["path"][-1]["to_label"], "ASDEC")

    def test_every_hop_evidence_id_resolves_to_exact_corpus_text(self):
        evidence = {e["chunk_id"]: e for e in self.trace["evidence"]}
        for hop in self.trace["path"]:
            self.assertTrue(hop["evidence"])
            for cid in hop["evidence"]:
                self.assertIn(cid, evidence)
                self.assertEqual(evidence[cid]["text"], CORPUS[cid]["text"])
        self.assertEqual(self.trace["path"][0]["evidence"], [PRODUCT_ID])
        self.assertEqual(self.trace["path"][1]["evidence"], [INT_ID])

    def test_week4_trace_keys_unchanged(self):
        for k in ("applicable", "entities", "notes", "status", "rules_applied", "chunk_ids"):
            self.assertIn(k, self.trace)

    def test_not_applicable_has_no_fake_path(self):
        t = rr.reasoning_trace(rr.graph_reasoning_for_question(GRAPH, "paracetamol"))
        self.assertFalse(t["applicable"])
        self.assertEqual((t["path"], t["evidence"], t["chunk_ids"]), ([], [], []))

    def test_not_found_is_not_described_as_safe(self):
        t = rr.reasoning_trace(rr.graph_reasoning_for_question(GRAPH, "interaction ibuprofene ketoprofene"))
        self.assertEqual(t["status"], "not_found")
        self.assertIn("R5", t["rules_applied"])
        self.assertIn("nor that the combination is safe", t["conclusion"])
        self.assertEqual(t["path"], [])


class TestConflicts(unittest.TestCase):
    def conflict_graph(self):
        # SYNTH: two records for the same pair with different level codes.
        return build([inter("c1", "PAIRX", "PAIRY", code="ASDEC"),
                      inter("c2", "PAIRY", "PAIRX", code="APEC", raw="A prendre en compte", name="A prendre en compte")])

    def test_r7_conflict_becomes_unresolved_record_with_all_claims(self):
        g = self.conflict_graph()
        trace = rr.reasoning_trace(rr.graph_reasoning_for_question(g, "interaction pairx pairy"))
        self.assertEqual(trace["status"], "conflict")
        records = cf.conflict_records_from_trace(trace, REGISTRY)
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["status"], "unresolved")
        self.assertIsNone(rec["resolution_note"])
        self.assertEqual({c["chunk_id"] for c in rec["claims"]}, {"c1", "c2"})
        self.assertTrue(all(c["text"] for c in rec["claims"]))
        self.assertFalse(rec["synthetic"])                      # built from graph evidence, not the fixture

    def test_corpus_scan_finds_synth_conflict_only_when_codes_differ(self):
        self.assertEqual(len(cf.find_corpus_conflicts(self.conflict_graph(), REGISTRY)), 1)
        agree = build([inter("a1", "PAIRX", "PAIRY", code="ASDEC"), inter("a2", "PAIRY", "PAIRX", code="ASDEC")])
        self.assertEqual(cf.find_corpus_conflicts(agree, REGISTRY), [])   # same codes: not a conflict

    def test_documented_pair_has_no_conflict_records(self):
        trace = rr.reasoning_trace(rr.graph_reasoning_for_question(GRAPH, ACEPRAL_Q))
        self.assertEqual(cf.conflict_records_from_trace(trace, REGISTRY), [])
        self.assertEqual(cf.conflict_records_from_trace(None), [])

    def test_synthetic_fixture_is_clearly_labelled(self):
        fx = cf.synthetic_conflict_fixture()
        self.assertTrue(fx["synthetic"])
        self.assertIn("SYNTHETIC", fx["topic"])
        self.assertEqual(fx["status"], "unresolved")
        self.assertEqual(len(fx["claims"]), 2)
        self.assertTrue(all(c["chunk_id"].startswith("SYNTHETIC") for c in fx["claims"]))

    def test_conflict_answer_adds_visible_warning(self):
        g = self.conflict_graph()
        p = make_pipeline([INT_ID], "ok")
        p.graph = g
        result = p.answer("interaction pairx pairy")
        self.assertEqual(len(result["conflicts"]), 1)
        self.assertTrue(any(w.startswith("Sources disagree") for w in result["warnings"]))


class TestAnswerIntegration(unittest.TestCase):
    def test_ok_answer_returns_citations_sources_trace_and_graph_instruction(self):
        calls = []
        answer = f"Interaction documentée [{INT_ID}], produit [{PRODUCT_ID}]."
        result = make_pipeline([INT_ID], answer, calls).answer(ACEPRAL_Q)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["chunk_ids"], [INT_ID, PRODUCT_ID])
        by_id = {c["chunk_id"]: c for c in result["citations"]}
        self.assertEqual(set(by_id), {INT_ID, PRODUCT_ID})
        self.assertEqual(by_id[INT_ID]["origin"], ["graph", "retrieval"])
        self.assertEqual(by_id[PRODUCT_ID]["origin"], ["graph"])
        self.assertTrue(all(c["verified_against_corpus"] and c["referenced_in_answer"] for c in by_id.values()))
        self.assertEqual({d["version_label"] for d in result["sources"]}, {"Septembre 2023", "Août 2026"})
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["graph_trace"]["status"], "documented")
        self.assertEqual(result["conflicts"], [])
        # Week 4 gap closed: the graph instruction reaches the model's system prompt.
        self.assertIn(rr.GRAPH_PROMPT_INSTRUCTION, calls[0][0]["content"])
        self.assertIn("GRAPH REASONING", calls[0][1]["content"])

    def test_invented_chunk_id_in_answer_is_flagged(self):
        result = make_pipeline([INT_ID], f"[{INT_ID}] and [ansm-p9-int-99999]").answer(ACEPRAL_Q)
        self.assertTrue(any("ansm-p9-int-99999" in w and "does not exist" in w for w in result["warnings"]))

    def test_abstention_never_calls_the_llm_and_has_no_citations(self):
        calls = []
        result = make_pipeline(None, "SHOULD NOT BE USED", calls).answer("INTERACTION_INEXISTANTE_XYZ")
        self.assertEqual(result["status"], "abstain")
        self.assertEqual(calls, [])
        self.assertEqual((result["citations"], result["chunk_ids"], result["sources"]), ([], [], []))
        self.assertNotIn("SHOULD NOT BE USED", result["answer"])
        self.assertFalse(result["graph_trace"]["applicable"])

    def test_not_found_pair_keeps_not_safe_wording_in_trace(self):
        result = make_pipeline(["ansm-p4-int-00005"], "ok").answer("interaction ibuprofene ketoprofene")
        self.assertEqual(result["graph_trace"]["status"], "not_found")
        self.assertIn("nor that the combination is safe", result["graph_trace"]["conclusion"])


class TestApp(unittest.TestCase):
    """Runs app.py headlessly with a stand-in rag_answer module wrapping the stubbed real pipeline."""

    @classmethod
    def setUpClass(cls):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            raise unittest.SkipTest("streamlit not installed")
        cls.AppTest = AppTest

    def run_app(self, pipeline, question):
        import streamlit as st
        st.cache_resource.clear()                       # pipelines are cached per process
        fake = types.ModuleType("rag_answer")
        fake.RAGPipeline = lambda top_k=5: pipeline
        saved = sys.modules.get("rag_answer")
        sys.modules["rag_answer"] = fake
        try:
            at = self.AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=30).run()
            at.text_input[0].set_value(question).run()
            at.button[0].click().run()
            return at
        finally:
            if saved is not None:
                sys.modules["rag_answer"] = saved
            else:
                sys.modules.pop("rag_answer", None)

    def test_app_renders_ok_answer_with_citations_and_trace(self):
        p = make_pipeline([INT_ID], f"Documenté [{INT_ID}] [{PRODUCT_ID}]")
        at = self.run_app(p, ACEPRAL_Q)
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(any("Status: ok" in s.value for s in at.success))
        labels = [e.label for e in at.expander]
        self.assertTrue(any(INT_ID in l for l in labels))
        self.assertTrue(any(PRODUCT_ID in l for l in labels))

    def test_app_renders_abstention_without_citations(self):
        at = self.run_app(make_pipeline(None, "x"), "INTERACTION_INEXISTANTE_XYZ")
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(any("Status: abstain" in w.value for w in at.warning))
        self.assertTrue(any("No sources are cited" in c.value for c in at.caption))

    def test_app_reports_pipeline_start_failure_honestly(self):
        import streamlit as st
        st.cache_resource.clear()
        fake = types.ModuleType("rag_answer")

        def boom(top_k=5):
            raise RuntimeError("GROQ_API_KEY not found")
        fake.RAGPipeline = boom
        saved = sys.modules.get("rag_answer")
        sys.modules["rag_answer"] = fake
        try:
            at = self.AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=30).run()
            at.text_input[0].set_value("q").run()
            at.button[0].click().run()
        finally:
            if saved is not None:
                sys.modules["rag_answer"] = saved
            else:
                sys.modules.pop("rag_answer", None)
        self.assertTrue(any("GROQ_API_KEY" in e.value for e in at.error))


if __name__ == "__main__":
    unittest.main()
