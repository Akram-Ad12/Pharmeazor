# Pharmeazor - Week 4: Reasoning over the knowledge graph

Files: `scripts/knowledge_graph.py`, `scripts/reasoning_rules.py`,
`scripts/test_knowledge_graph.py`, `scripts/test_reasoning_rules.py`.
Standard library only. No LLM, network, or `.env` access in any of them.

## Verification status (read first)

| Item | Status |
|---|---|
| Graph, rules, traversal, 34 unit tests, CLI (`--inspect/--stats/--demo`) | Implemented and passing on fixtures built from the schema in the Week 4 brief |
| Run against the real `data/chunks/chunks.jsonl` | **Not yet run** - run the commands below and record the real numbers |
| Integration into `scripts/rag_answer.py` | **Not applied** - the file was not available when this was written; see "RAG integration" |
| Existing `scripts/test_semantic_search.py` regression | **Not run** - not available |
| `CI` / `PE` level codes | **Not recognised by default** until observed in the corpus (see below) |

## Commands

```powershell
python -m compileall scripts
python -m unittest scripts.test_knowledge_graph
python -m unittest scripts.test_reasoning_rules
python scripts/test_semantic_search.py            # existing regression test
python scripts/knowledge_graph.py --inspect       # corpus schema, observed level codes, metadata keys
python scripts/knowledge_graph.py --stats         # nodes, edges, evidence, rejected, malformed
python scripts/knowledge_graph.py --demo          # offline multi-hop trace on a real record
git status --short --branch
git diff --check
```

**First thing to do after `--inspect`:** look at `interaction_level_codes`. If `CI` and/or `PE` appear with
their source labels, add them to `RECOGNIZED_LEVEL_CODES` in `knowledge_graph.py`. Until then they are kept as
*unsupported*: the raw label and code are preserved in the result and a warning is shown, but no
`CLASSIFIED_BY` edge is created. Also check `non_empty_metadata_keys_by_type.drug_record` for a manufacturer
field and set `MANUFACTURER_KEYS` accordingly (currently `("manufacturer",)`; the brief's sample has none).

## Data model actually implemented

Nodes (deterministic IDs): `product:<chunk_id>`, `substance:<canonical name>`,
`manufacturer:<key>`, `dosageform:<form>|<dosage>`, `registration:<number>`,
`interaction:<keyA>|<keyB>` (sorted pair), `level:<CODE>`.

Edges (stored direction only; each has `evidence_ids` = chunk IDs, never empty):

| Relation | From -> To | Source fields |
|---|---|---|
| `HAS_DCI` | product -> substance | `metadata.dci` |
| `MANUFACTURED_BY` | product -> manufacturer | only if a key in `MANUFACTURER_KEYS` is present |
| `HAS_USAGE` | product -> dosage form | `metadata.form`, `metadata.dosage` |
| `HAS_REGISTRATION` | product -> registration | `metadata.registration_no` |
| `INVOLVES` | interaction -> substance (x2) | `metadata.header`, `metadata.partner` |
| `CLASSIFIED_BY` | interaction -> level | `metadata.level_codes` (recognised codes only) |

Evidence is stored as records (chunk ID, source, page, authority level, source file, exact text), not as
nodes. `DOCUMENTED_BY` / `SUPPORTED_BY` are represented by the `evidence_ids` on every edge.

**Not implemented (no trustworthy structured data):** `MEMBER_OF` / Drug Class (`atc_indicative` is stored
only as a product attribute; `class_definition` chunks are counted but not turned into edges until their
metadata is inspected), Manufacturer country, registration dates, packaging. `text_window` chunks create no edges.

## Loading and validation

`KnowledgeGraph.from_jsonl` reads bytes line by line. Invalid UTF-8, invalid JSON, non-object lines and records
without a `chunk_id` are counted (`malformed_lines`) and skipped, never repaired. Duplicate `chunk_id`s are
ignored and counted. An interaction is accepted only with a non-empty `header` and `partner`,
`orphan_header` not true, and header != partner; every rejection is counted by reason and kept in
`graph.rejected`. Interaction endpoints are only the structured `header`/`partner`; prose is never parsed.

## Normalisation and its limits

Trim, collapse whitespace, `casefold()`. Display names are preserved. No accent folding, no fuzzy matching, no
aliases. So `PARACETAMOL` matches `paracetamol` but not `PARACÉTAMOL`. Combined DCIs (e.g. `A + B`) are one
substance and are not split. Brand names and substance names are never conflated. Open question to check on the
real data: whether `header`/`partner` sometimes name a *class* (see `header_members`); they are currently typed
as substances.

## Rules (`reasoning_rules.py`)

| ID | Behaviour |
|---|---|
| R1 | Two substances matching a valid structured pair -> documented interaction + evidence |
| R2 | Reports raw label, codes and level names exactly as in the source; unsupported codes flagged |
| R3 | Any hop without resolvable evidence -> `insufficient_data`, no conclusion |
| R4 | Incomplete/orphan records are excluded; queries mentioning their partner get a warning listing chunk IDs |
| R5 | No edge -> `not_found`: "not found in the available indexed evidence", explicitly not "no interaction"/"safe" |
| R6 | Every hop returned with relation, direction, evidence |
| R7 | Records for the same pair with different code sets -> `conflict`, all reported, none selected |

Outcome: `status` (`documented | not_found | insufficient_data | conflict`), `conclusion`, `rules_applied`,
`path`, `evidence`, `warnings`, `details`.

## Multi-hop traversal

`shortest_path(start, target, max_depth=4, relations=None, follow_inverse=False)` is a bounded BFS with a visited
set (no cycles). No inverse edges are ever created. With `follow_inverse=True`, a stored edge may be walked
backwards and the step is labelled `direction="reverse"` with the original relation name. Main demonstration:

```
product --HAS_DCI--> substance <--INVOLVES-- interaction --INVOLVES--> substance
                                            interaction --CLASSIFIED_BY--> level
```

`trace_product_interaction(graph, "BRAND", "other substance")` returns this chain with evidence per hop. Brands
mapping to several substances, or names that are both brand and substance, return `insufficient_data`.
Generic paths can pass through shared substances/manufacturers; only the interaction trace is clinically
meaningful, and it is limited to direct documented pairs.

## RAG integration (template - not applied)

Apply after inspecting `rag_answer.py`; keep the existing retrieval, abstention gate, Groq URL/model/retry untouched.

```python
# near imports
from knowledge_graph import KnowledgeGraph, DEFAULT_CORPUS
import reasoning_rules as rr

# once (lazy), with explicit failure handling
try:
    GRAPH = KnowledgeGraph.from_jsonl(DEFAULT_CORPUS)
    GRAPH_ERROR = None
except Exception as exc:                      # do not claim graph reasoning was done
    GRAPH, GRAPH_ERROR = None, str(exc)

# AFTER the existing gate has decided NOT to abstain and AFTER the context is built,
# BEFORE the existing Groq call:
graph_block, graph_trace = "", {"applicable": False, "notes": []}
if GRAPH is not None:
    reasoning = rr.graph_reasoning_for_question(GRAPH, question)
    graph_block = rr.format_for_prompt(reasoning)       # "" when not applicable
    graph_trace = rr.reasoning_trace(reasoning)         # rule IDs + chunk IDs for the result object
else:
    print(f"WARNING: graph reasoning unavailable ({GRAPH_ERROR}); RAG only.", file=sys.stderr)
if graph_block:
    context = context + "\n\n" + graph_block            # original passages/citations stay first
    system_prompt = system_prompt + "\n\n" + rr.GRAPH_PROMPT_INSTRUCTION
# include graph_trace in the returned result object / printed trace
```

Graph results never bypass the gate: this block runs only on the non-abstain branch. Reasoning runs only when
exactly two known, unambiguous entities are matched exactly in the question.

## Limitations and safety

- Documentary only: never patient-specific advice; absence of a record is never evidence of safety.
- Exact-name matching only; spelling variants, accents, aliases and combined products can yield `not_found`.
- Short names may match ordinary words (e.g. a substance named `FER`); reasoning needs exactly two matches.
- Only direct documented pairs are reasoned over; no interaction chains or class-level inference.
