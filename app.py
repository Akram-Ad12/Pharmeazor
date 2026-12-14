"""Pharmeazor - Week 5 demonstration application (Streamlit).

Presentation layer only. Everything shown comes from RAGPipeline.answer() or from
data/source_registry.json. Nothing is hardcoded as a result.

Run:  python -m streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

import conflicts as cf  # noqa: E402
import source_registry as sr  # noqa: E402

UNAVAILABLE = "unavailable"

st.set_page_config(page_title="Pharmeazor", layout="wide")


# --------------------------------------------------------------------------
# Resources
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embeddings, model and knowledge graph (once)...")
def load_pipeline():
    """Create the pipeline once. Returns (pipeline, error_message)."""
    try:
        import rag_answer
        return rag_answer.RAGPipeline(top_k=5), None
    except Exception as exc:  # missing key, missing model/data, ...
        return None, f"{type(exc).__name__}: {exc}"


def show(value):
    return UNAVAILABLE if value in (None, "") else value


# --------------------------------------------------------------------------
# Renderers
# --------------------------------------------------------------------------
def render_status(result):
    status = result.get("status")
    if status == "ok":
        st.success("Status: ok - answer generated from retrieved evidence.")
    elif status == "abstain":
        st.warning("Status: abstain - the available sources are insufficient. "
                   "This does NOT mean that no interaction exists or that the combination is safe.")
    else:
        st.info(f"Status: {show(status)}")


def render_citation(i, c):
    label = f"{i}. {c.get('source') or 'Unknown source'} - {c.get('chunk_id') or 'No chunk ID'}"
    with st.expander(label):
        st.write("**Page:**", show(c.get("page")))
        st.write("**Authority level:**", show(c.get("authority_level")))
        st.write("**Chunk type:**", show(c.get("chunk_type")))
        st.write("**Found via:**", ", ".join(c.get("origin") or []) or UNAVAILABLE)
        doc = c.get("document")
        if doc:
            st.write("**Document:**", show(doc.get("display_name")),
                     f"(version: {show(doc.get('version_label'))}; "
                     f"published: {show(doc.get('publication_date'))}; "
                     f"retrieved: {show(doc.get('retrieved_at'))})")
        else:
            st.write("**Document / version:**", UNAVAILABLE)
        verified = c.get("verified_against_corpus")
        st.write("**Text identical to data/chunks/chunks.jsonl:**",
                 {True: "yes", False: "NO - mismatch", None: "could not be checked"}[verified])
        ref = c.get("referenced_in_answer")
        st.write("**Chunk ID written in the generated answer:**",
                 {True: "yes", False: "no", None: UNAVAILABLE}[ref])
        st.markdown("**Source passage**")
        st.code(c.get("text") or "Evidence text unavailable", language=None, wrap_lines=True)


def render_conflict(conflict):
    if conflict.get("synthetic"):
        st.warning("SYNTHETIC TEST FIXTURE - invented to demonstrate this display. Not from the corpus.")
    st.error(f"Sources disagree - {conflict['topic']}  \nStatus: {conflict['status']}  |  "
             f"Resolution: {conflict.get('resolution_note') or 'none (no winner selected)'}")
    cols = st.columns(len(conflict["claims"]))
    for col, claim in zip(cols, conflict["claims"]):
        with col:
            st.markdown(f"**{claim['chunk_id']}**")
            st.write(claim["claim"])
            st.caption(f"Source: {show(claim.get('source'))} | page: {show(claim.get('page'))} | "
                       f"authority: {show(claim.get('authority_level'))} | "
                       f"version: {show(claim.get('version_label'))}")
            st.code(claim.get("text") or "Evidence text unavailable", language=None, wrap_lines=True)


def _dot_for_path(path):
    """Graphviz DOT drawn along the STORED edge direction (reverse hops are flipped back)."""
    def esc(x):
        return str(x).replace("\\", "\\\\").replace('"', '\\"')
    lines = ["digraph G { rankdir=LR; node [shape=box, style=rounded];"]
    seen = set()
    for hop in path:
        for nid, label, typ in ((hop["from"], hop["from_label"], hop["from_type"]),
                                (hop["to"], hop["to_label"], hop["to_type"])):
            if nid not in seen:
                seen.add(nid)
                lines.append(f'"{esc(nid)}" [label="{esc(label)}\\n({esc(typ)})"];')
        a, b = (hop["from"], hop["to"]) if hop["direction"] == "forward" else (hop["to"], hop["from"])
        lines.append(f'"{esc(a)}" -> "{esc(b)}" [label="{esc(hop["relation"])}"];')
    lines.append("}")
    return "\n".join(lines)


def render_trace(result):
    trace = result.get("graph_trace")
    if not trace:
        st.info("No graph trace was returned.")
        return
    if result.get("status") == "abstain":
        st.caption("The retrieval gate abstained, so no answer was generated. This trace is shown for "
                   "transparency only and was not used to produce an answer.")
    if not trace.get("applicable"):
        st.info("Graph reasoning is not applicable to this question. Retrieval still follows the evidence gate.")
        for note in trace.get("notes", []):
            st.caption(note)
        return

    st.write("**Entities recognised in the question:**", ", ".join(trace.get("entities") or []) or UNAVAILABLE)
    st.write("**Graph outcome:**", show(trace.get("status")))
    st.write("**Rules applied:**", ", ".join(trace.get("rules_applied") or []) or "none")
    if trace.get("conclusion"):
        st.write("**Rule-based conclusion:**", trace["conclusion"])

    path = trace.get("path") or []
    st.subheader("Traversal path")
    if not path:
        st.caption("No path hops were returned for this outcome.")
    else:
        st.graphviz_chart(_dot_for_path(path))
        evidence = {e["chunk_id"]: e for e in trace.get("evidence", [])}
        for hop in path:
            arrow = "-->" if hop["direction"] == "forward" else "<-- (stored edge traversed in reverse)"
            st.markdown(f"**Hop {hop['hop']}:** {hop['from_type']} \"{hop['from_label']}\" {arrow} "
                        f"`{hop['relation']}` {hop['to_type']} \"{hop['to_label']}\"")
            for cid in hop["evidence"]:
                ev = evidence.get(cid)
                with st.expander(f"evidence: {cid}" + (f" - {ev['source']}" if ev else " - NOT RESOLVED")):
                    if ev:
                        st.write("Page:", show(ev.get("page")), "| Authority:", show(ev.get("authority_level")))
                        st.code(ev.get("text") or "Evidence text unavailable", language=None, wrap_lines=True)
                    else:
                        st.error("This evidence ID did not resolve to a source passage.")
    for warning in trace.get("warnings", []):
        st.warning(warning)


def render_registry():
    registry = sr.load_registry()
    if registry is None:
        st.error("data/source_registry.json not found. Run: python scripts/source_registry.py --build")
        return None
    rows = [{
        "document": d["display_name"], "source": d["source"],
        "version": show(d["version_label"]), "published": show(d["publication_date"]),
        "retrieved": show(d["retrieved_at"]), "chunks": d["chunk_count"],
        "sha256 (file bytes)": (d["file_sha256"] or UNAVAILABLE)[:16] + ("..." if d["file_sha256"] else ""),
        "URL": show(d["url"]),
    } for d in registry["documents"]]
    st.dataframe(rows, hide_index=True)
    for note in registry.get("notes", []):
        st.caption(note)
    return registry


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.title("Pharmeazor")
st.caption("Evidence-grounded pharmaceutical information prototype - documentary only, not medical advice.")

tab_home, tab_ask, tab_sources, tab_reasoning, tab_about = st.tabs(
    ["Home", "Ask", "Sources", "Reasoning", "About / limitations"])

with tab_home:
    st.markdown(
        "Pharmeazor answers drug-interaction questions **only from indexed sources**, shows the exact "
        "passages it used, shows the rule-based reasoning path through a knowledge graph, and stops when "
        "the evidence is insufficient.\n\n"
        "**Pipeline:** collected sources -> cleaned text -> chunks and embeddings -> semantic search and RAG "
        "-> knowledge graph and explicit rules -> answer, citations and audit trail."
    )
    registry_home = sr.load_registry()
    if registry_home:
        docs = registry_home["documents"]
        c1, c2 = st.columns(2)
        c1.metric("Indexed chunks", sum(d["chunk_count"] for d in docs))
        c2.metric("Source documents", len(docs))
    st.caption("Go to the **Ask** tab to submit a question.")

with tab_ask:
    question = st.text_input("Ask a pharmaceutical question",
                             placeholder="Is ACEPRAL documented as interacting with acetazolamide?")
    if st.button("Ask", type="primary", disabled=not question.strip()):
        pipeline, error = load_pipeline()
        if error:
            st.error("The pipeline could not start. Nothing was answered.\n\n" + error)
        else:
            try:
                with st.spinner("Retrieving evidence and reasoning..."):
                    st.session_state["result"] = pipeline.answer(question.strip())
                    st.session_state["question"] = question.strip()
            except Exception as exc:
                st.session_state.pop("result", None)
                st.error(f"The question could not be answered: {type(exc).__name__}: {exc}")

    result = st.session_state.get("result")
    if result:
        st.markdown(f"**Question:** {st.session_state.get('question', '')}")
        render_status(result)
        st.markdown("### Answer")
        st.write(result.get("answer") or "No answer text returned.")
        for warning in result.get("warnings", []):
            st.warning(warning)
        n = len(result.get("citations", []))
        if n:
            st.caption(f"{n} supporting passage(s) - see the **Sources** tab. "
                       f"Rule-based path - see the **Reasoning** tab.")
        elif result.get("status") == "abstain":
            st.caption("No sources are cited because the system abstained.")
        else:
            st.error("No citation returned. This is an integration defect to investigate.")
        if result.get("conflicts"):
            st.error("Sources disagree - see the **Sources** tab.")
    else:
        st.caption("No question asked yet.")

with tab_sources:
    result = st.session_state.get("result")
    st.subheader("Citations for the current answer")
    if not result:
        st.caption("Ask a question first.")
    elif result.get("citations"):
        for i, c in enumerate(result["citations"], start=1):
            render_citation(i, c)
    elif result.get("status") == "abstain":
        st.info("No citation: the system abstained, so no claim was made.")
    else:
        st.error("No citation returned. This is an integration defect to investigate.")

    st.subheader("Source disagreements")
    conflicts = list((result or {}).get("conflicts", []))
    if conflicts:
        for conflict in conflicts:
            render_conflict(conflict)
    else:
        st.caption("No disagreement between sources was detected for the current answer. "
                   "A scan of the whole indexed corpus (python scripts/conflicts.py --scan) found none either.")
    if st.checkbox("Show the labelled synthetic conflict fixture (test data, not from the corpus)"):
        render_conflict(cf.synthetic_conflict_fixture())

    st.subheader("Source and version registry")
    render_registry()

with tab_reasoning:
    result = st.session_state.get("result")
    if not result:
        st.caption("Ask a question first.")
    else:
        render_trace(result)

with tab_about:
    st.markdown(
        "**Architecture.** Python; multilingual-e5-small embeddings with lexical filtering and semantic "
        "ranking; a knowledge graph built only from structured source records; seven explicit rules "
        "(R1-R7); the project LLM (openai/gpt-oss-120b via Groq) for the final grounded answer; Streamlit for this interface.\n\n"
        "**Limitations**\n"
        "- Documentary information only; never patient-specific advice.\n"
        "- A missing interaction is never evidence of safety.\n"
        "- The graph reasons only over direct documented pairs and exact (normalised) names; "
        "no fuzzy matching, aliases, accent folding or class-level inference.\n"
        "- Corpus: 40-drug list; ANSM Thesaurus (Sept 2023) and MIPH nomenclature (Aug 2026) are the "
        "structured sources; Pharm'Net and Med'Algerie are low-authority text excerpts.\n"
        "- Version data exists only where documented; other fields show as unavailable. "
        "A file hash identifies file bytes, not the publisher's official version.\n"
        "- No real conflict exists in the current corpus; the conflict display is tested with a labelled synthetic fixture.\n"
        "- Citations list the evidence supplied to the model. The app checks which chunk IDs the answer "
        "mentions and flags IDs that were not provided, but it does not verify each claim semantically.\n\n"
        "**Tests.** `python -m pytest -v` from the repository root (see README)."
    )
