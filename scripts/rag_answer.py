"""End-to-end RAG pipeline for Pharmeazor."""

import argparse
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

import semantic_search as ss
import build_context as bc
import knowledge_graph as kg
import reasoning_rules as rr
import citations as ct
import conflicts as cf
import source_registry as sr


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# The common LLM imposed by the teacher. Do not change.
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"


class RAGPipeline:
    def __init__(self, top_k=5):
        print("Loading embedding data...")
        self.vectors, self.metadata = ss.load_search_data()
        self.index = ss.build_index(self.metadata)

        print(f"Loaded {len(self.metadata)} chunks.")

        print(f"Loading embedding model: {ss.MODEL_NAME}")
        self.model = SentenceTransformer(ss.MODEL_NAME)

        if self.model.get_sentence_embedding_dimension() != ss.EXPECTED_DIMENSION:
            raise ValueError("Unexpected embedding model dimension.")

        self.top_k = top_k

        print("Loading knowledge graph...")
        self.graph = kg.KnowledgeGraph.from_jsonl(kg.DEFAULT_CORPUS)
        print(f"Knowledge graph loaded: {len(self.graph.nodes)} nodes, "
              f"{len(self.graph.edges)} edges.")

        # Week 5: source registry and chunks.jsonl index used to build/verify citations.
        self.registry = sr.load_registry()
        if self.registry is None:
            print("WARNING: data/source_registry.json not found; source versions will show as unavailable.",
                  file=sys.stderr)
        self.corpus_index = ct.load_corpus_index()

        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "GROQ_API_KEY not found. Check the .env file in project root."
            )

        print("RAG pipeline initialized successfully.")

    def retrieve(self, question, chunk_type=None):
        """Retrieve relevant source passages."""
        return ss.search(
            query=question,
            model=self.model,
            vectors=self.vectors,
            metadata=self.metadata,
            index=self.index,
            top_k=self.top_k,
            chunk_type=chunk_type,
        )

    def call_groq(self, messages):
        """Send prepared RAG messages to the required Groq model."""

        payload = {
            "model": GROQ_MODEL,
            "messages": messages,
            "temperature": 0,
            "max_completion_tokens": 2500,
            "reasoning_effort": "medium",
        }

        for attempt in range(1, 4):
            response = requests.post(
                GROQ_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=90,
            )

            if response.status_code == 429 and attempt < 3:
                print(f"Groq rate limit. Waiting 20 seconds ({attempt}/3)...")
                time.sleep(20)
                continue

            if response.status_code != 200:
                raise RuntimeError(
                    f"Groq API error {response.status_code}: "
                    f"{response.text[:500]}"
                )

            data = response.json()
            choice = data["choices"][0]

            return {
                "answer": choice["message"].get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "total_tokens": data.get("usage", {}).get("total_tokens"),
            }

        raise RuntimeError("Groq request failed after three attempts.")

    def answer(self, question, chunk_type=None):
        """Run retrieval, context construction and grounded generation."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        print("\n[1/3] Retrieving evidence...")
        search_output = self.retrieve(question, chunk_type)

        print("Search status:", search_output["status"])
        print("Retrieved groups:", len(search_output["results"]))

        print("\n[2/3] Building context...")
        prepared = bc.build_messages(question, search_output)

        graph_reasoning = rr.graph_reasoning_for_question(self.graph, question)
        graph_trace = rr.reasoning_trace(graph_reasoning)

        print("Evidence passages:", prepared["evidence_count"])
        print("Graph reasoning applicable:", graph_trace["applicable"])

        # Critical safety gate: never call the LLM without retrieved evidence.
        if prepared["status"] != "ok" or prepared["evidence_count"] == 0:
            return {
                "status": "abstain",
                "answer": (
                    "Les sources disponibles ne permettent pas de répondre "
                    "à cette question avec des éléments documentés suffisants."
                ),
                "chunk_ids": [],
                "warnings": prepared["warnings"],
                "total_tokens": 0,
                "finish_reason": "retrieval_abstention",
                "graph_trace": graph_trace,
                "citations": [],
                "sources": [],
                "conflicts": cf.conflict_records_from_trace(graph_trace, self.registry),
                "answer_references": {"referenced_ids": [], "unverified_references": []},
            }

        # Add deterministic graph findings alongside retrieved passages.
        # The retrieval evidence gate above remains mandatory.
        graph_context = rr.format_for_prompt(graph_reasoning)
        if graph_context:
            prepared["messages"][-1]["content"] += "\n\n" + graph_context
            prepared["messages"][0]["content"] += "\n\n" + rr.GRAPH_PROMPT_INSTRUCTION
            for chunk_id in graph_trace["chunk_ids"]:
                if chunk_id not in prepared["chunk_ids"]:
                    prepared["chunk_ids"].append(chunk_id)

        print("\n[3/3] Generating answer with Groq...")
        llm_result = self.call_groq(prepared["messages"])

        # Week 5: citations come from the chunk objects actually retrieved (and graph evidence),
        # never from the LLM text. The answer is then checked against them.
        citations = ct.build_citations(
            prepared["chunk_ids"], ct.collect_retrieved_chunks(search_output),
            graph_trace["evidence"], self.registry, self.corpus_index)
        refs = ct.check_answer_references(llm_result["answer"], citations, self.corpus_index)
        ct.mark_references(citations, refs["referenced_ids"])
        warnings = list(prepared["warnings"]) + ct.citation_warnings("ok", citations, refs)

        conflicts = cf.conflict_records_from_trace(graph_trace, self.registry)
        if conflicts:
            warnings.append("Sources disagree: the indexed records for this pair give differing "
                            "classifications. All are shown; none has been selected.")

        return {
            "status": "ok",
            "answer": llm_result["answer"],
            "chunk_ids": prepared["chunk_ids"],
            "warnings": warnings,
            "total_tokens": llm_result["total_tokens"],
            "finish_reason": llm_result["finish_reason"],
            "graph_trace": graph_trace,
            "citations": citations,
            "sources": _unique_documents(citations),
            "conflicts": conflicts,
            "answer_references": refs,
        }


def _unique_documents(citations):
    """Registry records of the documents the citations come from (each once)."""
    docs, seen = [], set()
    for c in citations:
        d = c.get("document")
        if d and d["document_id"] not in seen:
            seen.add(d["document_id"])
            docs.append(d)
    return docs


def display_result(result):
    print("\n" + "=" * 70)
    print("PHARMEAZOR RAG ANSWER")
    print("=" * 70)

    print("\nStatus:", result["status"])
    print("\nANSWER:\n")
    print(result["answer"])

    if result["chunk_ids"]:
        print("\nRETRIEVED SOURCE CHUNK IDS:")
        for chunk_id in result["chunk_ids"]:
            print("-", chunk_id)

    if result["warnings"]:
        print("\nRETRIEVAL WARNINGS:")
        for warning in result["warnings"]:
            print("-", warning)

    print("\nTokens used:", result["total_tokens"])
    print("Finish reason:", result["finish_reason"])
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Ask Pharmeazor using retrieval-augmented generation."
    )
    parser.add_argument("--query", type=str, help="Question to ask.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--type",
        choices=["interaction", "drug_record"],
        default=None,
        help="Optional chunk type filter.",
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    pipeline = RAGPipeline(top_k=args.top_k)

    if args.query:
        result = pipeline.answer(args.query, args.type)
        display_result(result)
        return

    print("\nPharmeazor RAG is ready.")
    print("Type 'exit' to quit.")

    while True:
        try:
            question = input("\nYour question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        if not question:
            continue

        try:
            result = pipeline.answer(question, args.type)
            display_result(result)
        except Exception as error:
            print(f"\nERROR: {error}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
