"""
Semantic search over Pharmeazor's stored embeddings.

Pipeline: lexical relevance filter -> semantic ranking -> duplicate grouping.
Cosine similarity only ORDERS results. It never decides relevance.

Examples:
    python scripts/semantic_search.py
    python scripts/semantic_search.py --top-k 5
    python scripts/semantic_search.py --type interaction
    python scripts/semantic_search.py --type drug_record --top-k 5
    python scripts/semantic_search.py --query "PARACETAMOL + FLUCLOXACILLINE"
"""

import argparse
import difflib
import json
import re
import sys
import unicodedata
from itertools import permutations
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
EMBEDDINGS_DIR = ROOT / "data" / "embeddings"

VECTORS_FILE = EMBEDDINGS_DIR / "embeddings.npy"
METADATA_FILE = EMBEDDINGS_DIR / "chunks_metadata.jsonl"
MANIFEST_FILE = EMBEDDINGS_DIR / "manifest.json"

MODEL_NAME = "intfloat/multilingual-e5-small"
EXPECTED_DIMENSION = 384
DEFAULT_TOP_K = 3

# Generic words that are never drug names (French + English).
# Used ONLY for free-text questions, never for "A + B" pair queries.
STOPWORDS = {
    "quel", "quels", "quelle", "quelles", "quoi", "qui", "que", "qu",
    "avec", "le", "la", "les", "l", "un", "une", "des", "de", "du", "d",
    "et", "ou", "a", "au", "aux", "en", "dans", "sur", "pour", "par",
    "est", "sont", "il", "y", "ce", "cet", "cette", "ces", "se", "s",
    "si", "entre", "chez", "peut", "peuvent", "puis", "je", "tu", "on",
    "mon", "ma", "mes", "existe", "medicament", "medicaments",
    "traitement", "traitements", "risque", "risques", "effet", "effets",
    "donne", "donner", "moi", "dis", "liste", "lister", "connu",
    "connus", "connue", "connues", "bonjour", "salut", "comment", "va",
    "ca", "merci", "svp", "plait",
    "what", "which", "who", "with", "the", "of", "and", "or", "to", "in",
    "for", "is", "are", "does", "do", "can", "may", "between",
    "any", "there", "tell", "me", "about", "list", "drug", "drugs",
    "medicine", "medicines", "medication", "medications", "an", "it",
    "i", "my", "take", "taking", "known", "documented", "other",
    "others", "also", "t", "hello", "hi", "please",
}
GENERIC_PREFIXES = ("interag", "interact", "associ", "combin", "melang", "prend")
INTENT_WORDS = {"with", "avec", "together", "ensemble"}

KIND_RANK = {"pair": 0, "involves": 1, "multi": 2}


# --------------------------------------------------
# 2. Load and validate stored data (unchanged logic)
# --------------------------------------------------

def load_search_data():
    """Load vectors, metadata and manifest."""

    for path in (VECTORS_FILE, METADATA_FILE, MANIFEST_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    with MANIFEST_FILE.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    if manifest.get("status") != "complete":
        raise ValueError("Embedding generation is not marked complete.")

    if manifest.get("model") != MODEL_NAME:
        raise ValueError("Embedding model does not match the manifest.")

    vectors = np.load(VECTORS_FILE, allow_pickle=False)

    metadata = []

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid metadata JSON on line {line_number}: {error}"
                )

            if not isinstance(chunk, dict):
                raise ValueError(
                    f"Metadata line {line_number} is not an object."
                )

            metadata.append(chunk)

    if vectors.ndim != 2:
        raise ValueError("Embedding array must be two-dimensional.")

    if vectors.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSION} dimensions, "
            f"got {vectors.shape[1]}."
        )

    if vectors.shape[0] != len(metadata):
        raise ValueError(
            "Number of vectors does not match metadata records."
        )

    if vectors.shape[0] != manifest.get("chunk_count"):
        raise ValueError("Vector count does not match the manifest.")

    if not np.isfinite(vectors).all():
        raise ValueError("Embedding vectors contain invalid values.")

    ids = [chunk.get("chunk_id") for chunk in metadata]

    if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in ids):
        raise ValueError("Some metadata records have missing chunk IDs.")

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate chunk IDs found in metadata.")

    return vectors, metadata


# --------------------------------------------------
# 3. Text normalization
# --------------------------------------------------

def normalize(text):
    """Lowercase, strip accents, keep only a-z0-9 separated by spaces."""
    text = str(text).replace("œ", "oe").replace("Œ", "oe")
    text = text.replace("æ", "ae").replace("Æ", "ae")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return text.strip()


def tokenize(text):
    return normalize(text).split()


def strip_elisions(text):
    """l'interaction -> interaction, d'aspirine -> aspirine."""
    return re.sub(
        r"\b(?:qu|[ldmnstcj])['’]", " ", str(text), flags=re.IGNORECASE
    )


def content_tokens(text):
    """Tokens of a free-text question that could be part of a drug name."""
    result = []
    for token in tokenize(strip_elisions(text)):
        if token in STOPWORDS or token.startswith(GENERIC_PREFIXES):
            continue
        if token not in result:
            result.append(token)
    return result


# --------------------------------------------------
# 4. Index: lexical information computed once per chunk
# --------------------------------------------------

class SearchIndex(list):
    """A list of per-chunk entries, plus a vocabulary cache."""

    def __init__(self, *args):
        super().__init__(*args)
        self.vocab_cache = {}


def build_index(metadata):
    """Precompute, for every chunk, what we need for relevance and dedup.

    sides   : token sets of each side of an interaction title (split on '+')
    pair_ok : True only if the title has exactly two non-empty sides
    lex     : all tokens that count as "this chunk mentions X"
              - interaction: title tokens only (never body text)
              - other types: title + search_text (or text)
    body    : passage text with its own title removed (used for dedup)
    """
    index = SearchIndex()

    for chunk in metadata:
        chunk_type = chunk.get("chunk_type")
        title = chunk.get("title")
        title = title if isinstance(title, str) else ""

        if chunk_type == "interaction":
            raw_parts = title.split("+")
            parts = [frozenset(tokenize(p)) for p in raw_parts]
            sides = [p for p in parts if p]
            pair_ok = len(raw_parts) == 2 and len(sides) == 2

            lex = frozenset().union(*sides) if sides else frozenset()

            text_norm = normalize(chunk.get("text") or "")
            title_norm = normalize(title)
            if title_norm and title_norm in text_norm:
                text_norm = text_norm.replace(title_norm, " ", 1)
            body = tuple(text_norm.split())
        else:
            sides = []
            pair_ok = False
            extra = chunk.get("search_text") or chunk.get("text") or ""
            lex = frozenset(tokenize(title)) | frozenset(tokenize(extra))
            body = ()

        index.append({
            "sides": sides,
            "pair_ok": pair_ok,
            "lex": lex,
            "body": body,
        })

    return index


def get_vocabulary(index, metadata, chunk_type):
    """(frozenset, sorted list) of known words for a chunk type. Cached."""
    if chunk_type not in index.vocab_cache:
        words = set()
        for i, chunk in enumerate(metadata):
            if chunk_type is None or chunk.get("chunk_type") == chunk_type:
                words |= index[i]["lex"]
        index.vocab_cache[chunk_type] = (frozenset(words), sorted(words))
    return index.vocab_cache[chunk_type]


def suggest(token, word_list):
    """Close known words, as a HINT only. Never applied automatically."""
    if len(token) < 4:
        return []
    pool = [
        w for w in word_list
        if w[0] == token[0] and abs(len(w) - len(token)) <= 3
    ]
    return difflib.get_close_matches(token, pool, n=3, cutoff=0.8)


# --------------------------------------------------
# 5. Query parsing and lexical relevance
# --------------------------------------------------

def parse_query(query):
    """Two modes.

    'pair' : the query contains '+'. Each side is one drug/category term.
             No stopword removal (so 'VITAMINE C' stays 'vitamine c').
    'flat' : free text. Content words are the candidate drug terms.

    'canonical' is the text that gets embedded. In pair mode its sides are
    sorted, so 'A + B' and 'B + A' produce identical rankings.
    """
    query = query.strip()

    interaction_intent = "+" in query or any(
        (t.startswith(GENERIC_PREFIXES) or t in INTENT_WORDS)
        for t in tokenize(strip_elisions(query))
    )

    if "+" in query:
        groups = []
        kept = []
        for part in query.split("+"):
            tokens = list(dict.fromkeys(tokenize(part)))
            if tokens:
                groups.append(tokens)
                kept.append(part.strip())

        if len(groups) >= 2:
            flat = list(dict.fromkeys(t for g in groups for t in g))
            return {
                "mode": "pair",
                "groups": groups,
                "tokens": flat,
                "canonical": " + ".join(sorted(kept, key=normalize)),
                "interaction_intent": True,
            }

    return {
        "mode": "flat",
        "groups": None,
        "tokens": content_tokens(query),
        "canonical": query,
        "interaction_intent": interaction_intent,
    }


def lexical_match(entry, chunk_type, mode, groups, tokens):
    """Return 'pair', 'involves', 'multi' or None.

    pair     : two-substance interaction whose two sides contain the
               requested terms (one on each side)
    multi    : the title lists 3+ substances and contains the terms
    involves : the chunk mentions every requested term
    """
    if chunk_type == "interaction":
        sides = entry["sides"]

        if mode == "pair":
            first, second = frozenset(groups[0]), frozenset(groups[1])
            for i, j in permutations(range(len(sides)), 2):
                if first <= sides[i] and second <= sides[j]:
                    return "pair" if len(sides) == 2 else "multi"
            return None

        token_set = frozenset(tokens)
        if not token_set or not token_set <= entry["lex"]:
            return None
        if any(token_set <= side for side in sides):
            return "involves"
        return "pair" if len(sides) == 2 else "multi"

    # Pair queries are about interactions only.
    if mode == "pair":
        return None

    token_set = frozenset(tokens)
    if not token_set or not token_set <= entry["lex"]:
        return None
    return "involves"


# --------------------------------------------------
# 6. Duplicate detection
# --------------------------------------------------

def same_interaction(a, b):
    """Return a reason string if two interaction entries are provably the
    same interaction, otherwise None.

    Rule 1: same two sides, in either order.
    Rule 2: sides related by containment (e.g. 'ANTIVITAMINES K' inside
            'ANTIVITAMINES K ANTI-INFECTIEUX ET HEMOSTASE') AND the same
            passage text, ignoring words that occur in either title.
            Titles alone are never enough for rule 2.
    """
    if not (a["pair_ok"] and b["pair_ok"]):
        return None

    sa, sb = a["sides"], b["sides"]

    for p in ((0, 1), (1, 0)):
        if sa[0] == sb[p[0]] and sa[1] == sb[p[1]]:
            return "same pair"

    if a["body"] and b["body"]:
        drop = a["lex"] | b["lex"]
        core_a = tuple(t for t in a["body"] if t not in drop)
        core_b = tuple(t for t in b["body"] if t not in drop)

        if core_a and core_a == core_b:
            for p in ((0, 1), (1, 0)):
                if all(
                    sa[k] <= sb[p[k]] or sb[p[k]] <= sa[k]
                    for k in (0, 1)
                ):
                    return "related sides, same passage text"

    return None


# --------------------------------------------------
# 7. Search
# --------------------------------------------------

def _abstain(message, parsed, warnings=None):
    return {
        "status": "abstain",
        "message": message,
        "warnings": warnings or [],
        "results": [],
        "total_groups": 0,
        "parsed": parsed,
    }


def _hint_text(unknown, word_list):
    hints = []
    for token in unknown[:3]:
        close = suggest(token, word_list)
        if close:
            hints.append(f"{token} -> {', '.join(close)}")
    if not hints:
        return ""
    return " Did you mean: " + "; ".join(hints) + " (suggestion only)."


def search(
    query,
    model,
    vectors,
    metadata,
    index,
    top_k=3,
    chunk_type=None,
    dedup=True,
):
    """Relevance filter -> semantic ranking -> duplicate grouping."""

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    parsed = parse_query(query)
    mode, groups, tokens = parsed["mode"], parsed["groups"], parsed["tokens"]

    effective_type = chunk_type
    if effective_type is None and parsed["interaction_intent"]:
        effective_type = "interaction"
    parsed["searched_type"] = effective_type

    if mode == "pair" and effective_type != "interaction":
        return _abstain(
            "Pair queries (A + B) search interactions only. "
            "Use --type interaction or remove --type.",
            parsed,
        )

    if mode == "pair" and len(groups) > 2:
        return _abstain(
            "Only queries with one drug or one pair of drugs "
            "(A + B) are supported.",
            parsed,
        )

    candidates = [
        i for i, chunk in enumerate(metadata)
        if effective_type is None or chunk.get("chunk_type") == effective_type
    ]

    if not candidates:
        return _abstain("No chunks of the requested type.", parsed)

    if not tokens:
        return _abstain(
            "No drug name could be identified in the question.", parsed
        )

    vocabulary, word_list = get_vocabulary(index, metadata, effective_type)
    unknown = [t for t in tokens if t not in vocabulary]
    warnings = []

    if mode == "pair":
        if unknown:
            return _abstain(
                "Unrecognized term(s) in the pair: "
                + ", ".join(unknown)
                + ". They do not appear in the indexed data."
                + _hint_text(unknown, word_list),
                parsed,
            )
        match_tokens = tokens
    else:
        match_tokens = [t for t in tokens if t in vocabulary]
        if not match_tokens:
            return _abstain(
                "None of the terms were recognized in the indexed data: "
                + ", ".join(tokens) + "."
                + _hint_text(unknown, word_list),
                parsed,
            )
        if unknown and _hint_text(unknown, word_list):
            return _abstain(
                "Term(s) not found in the indexed data: "
                + ", ".join(unknown) + "."
                + _hint_text(unknown, word_list)
                + " Rephrase with the exact spelling to search.",
                parsed,
            )
        if unknown:
            warnings.append(
                "Could not verify term(s): " + ", ".join(unknown)
                + ". Results only reflect: " + ", ".join(match_tokens) + "."
                + _hint_text(unknown, word_list)
            )

    matches = []
    for i in candidates:
        kind = lexical_match(
            index[i], metadata[i].get("chunk_type"),
            mode, groups, match_tokens,
        )
        if kind:
            matches.append((i, kind))

    if not matches:
        # Fallback for long free-text clinical questions: if strict AND-matching
        # across all content tokens finds nothing, try matching known vocabulary
        # tokens (e.g., drug names) so multi-part questions like Q1 still retrieve
        # candidate passages instead of abstaining prematurely.
        if mode == "flat":
            known_only = [t for t in tokens if t in vocabulary]
            if known_only and known_only != match_tokens:
                fallback_matches = []
                for i in candidates:
                    kind = lexical_match(
                        index[i], metadata[i].get("chunk_type"),
                        mode, groups, known_only,
                    )
                    if kind:
                        fallback_matches.append((i, kind))
                if fallback_matches:
                    matches = fallback_matches
                    warnings.append(
                        "Long free-text query fallback applied using recognized "
                        "vocabulary terms: " + ", ".join(known_only) + "."
                    )

    if not matches:
        return _abstain(
            "No documented entry in the indexed data contains the "
            "requested term(s). This does not prove that no interaction "
            "exists, only that none is listed under these exact names in these sources. Interactions may be listed under a drug class instead. This is NOT a safety confirmation.",
            parsed,
            warnings,
        )

    # Semantic similarity is computed only now, to ORDER relevant chunks.
    query_vector = model.encode(
        "query: " + parsed["canonical"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    query_vector = np.asarray(query_vector, dtype=np.float32)

    if query_vector.shape != (EXPECTED_DIMENSION,):
        raise ValueError(
            f"Unexpected query vector shape: {query_vector.shape}"
        )

    similarities = vectors @ query_vector

    ranked = sorted(
        matches,
        key=lambda m: (
            KIND_RANK[m[1]],
            -float(similarities[m[0]]),
            metadata[m[0]].get("chunk_id", ""),
        ),
    )

    groups_out = []
    pair_groups = []  # only groups whose primary is a clean two-side title

    for i, kind in ranked:
        score = float(similarities[i])
        merged = False

        if dedup and index[i]["pair_ok"]:
            for group in pair_groups:
                primary_i = group["primary_index"]
                reason = same_interaction(index[primary_i], index[i])
                if reason:
                    group["members"].append({
                        "chunk": metadata[i],
                        "score": score,
                        "reason": reason,
                        "text_identical": (
                            index[primary_i]["body"] == index[i]["body"]
                        ),
                    })
                    merged = True
                    break

        if not merged:
            group = {
                "primary_index": i,
                "score": score,
                "match": kind,
                "chunk": metadata[i],
                "members": [],
            }
            groups_out.append(group)
            if index[i]["pair_ok"]:
                pair_groups.append(group)

    return {
        "status": "ok",
        "message": "",
        "warnings": warnings,
        "results": groups_out[:top_k],
        "total_groups": len(groups_out),
        "parsed": parsed,
    }


# --------------------------------------------------
# 8. Display
# --------------------------------------------------

MATCH_LABELS = {
    "pair": "exact pair match (requested terms found on both sides)",
    "involves": "involves the requested term(s)",
    "multi": "title lists 3+ substances and contains the requested terms",
}


def _page(chunk):
    page = chunk.get("page")
    if page is None and isinstance(chunk.get("metadata"), dict):
        page = chunk["metadata"].get("page")
    return page if page is not None else "N/A"


def display_output(output):
    print("\n" + "=" * 70)
    print("SEARCH RESULTS")
    print("(similarity only orders results; it is not a probability)")
    print("=" * 70)

    searched = output["parsed"].get("searched_type")
    if searched:
        print(f"Searching chunk type: {searched}")

    for warning in output["warnings"]:
        print(f"WARNING: {warning}")

    if output["status"] == "abstain":
        print(f"\nNO RESULT: {output['message']}")
        print("NOTE: No result is NOT a safety confirmation. Ask a pharmacist or doctor.")
        print("=" * 70)
        return

    results = output["results"]
    print(
        f"Distinct results found: {output['total_groups']} "
        f"(showing {len(results)})"
    )

    for rank, result in enumerate(results, start=1):
        chunk = result["chunk"]

        print(f"\nRESULT #{rank}")
        print("-" * 70)
        print(f"Relevance:  {MATCH_LABELS[result['match']]}")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Chunk ID:   {chunk.get('chunk_id', 'N/A')}")
        print(f"Source:     {chunk.get('source', 'N/A')}")
        print(f"Type:       {chunk.get('chunk_type', 'N/A')}")
        print(f"Title:      {chunk.get('title', 'N/A')}")
        print(f"Page:       {_page(chunk)}")

        for member in result["members"]:
            m = member["chunk"]
            print(
                f"Also documented: {m.get('chunk_id')} | {m.get('title')} | "
                f"source={m.get('source', 'N/A')} | page={_page(m)} | "
                f"similarity={member['score']:.4f} | "
                f"grouped because: {member['reason']} | "
                f"passage text identical: "
                f"{'yes' if member['text_identical'] else 'no'}"
            )

        print("\nOriginal evidence:")
        print(chunk.get("text", "No original text available."))

        # Never hide a grouped passage whose wording differs.
        for member in result["members"]:
            if not member["text_identical"]:
                m = member["chunk"]
                print(f"\nOriginal evidence of {m.get('chunk_id')} "
                      f"(wording differs):")
                print(m.get("text", "No original text available."))

    print("\n" + "=" * 70)


# --------------------------------------------------
# 9. Main application
# --------------------------------------------------

def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Search Pharmeazor (lexical relevance + semantic ranking)."
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K,
        help="Number of distinct results to display (default: 3).",
    )
    parser.add_argument(
        "--type", type=str, default=None,
        choices=["interaction", "drug_record"],
        help="Optional filter by chunk type.",
    )
    parser.add_argument(
        "--no-dedup", action="store_true",
        help="Disable duplicate grouping (to compare behaviour).",
    )
    parser.add_argument(
        "--query", type=str, default=None,
        help="Run one query and exit (otherwise interactive).",
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    print("Loading embedding data...")
    vectors, metadata = load_search_data()
    index = build_index(metadata)

    print(f"Loaded {len(metadata)} chunks.")
    print(f"Vector dimensions: {vectors.shape[1]}")

    if args.type:
        matching = sum(
            1 for c in metadata if c.get("chunk_type") == args.type
        )
        print(f"Chunk type filter: {args.type}")
        print(f"Matching chunks available: {matching}")

    print(f"Deduplication: {'off' if args.no_dedup else 'on'}")
    print(f"\nLoading model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    if getattr(model, "get_embedding_dimension", model.get_sentence_embedding_dimension)() != EXPECTED_DIMENSION:
        raise ValueError("Loaded model has an unexpected dimension.")

    def run(query):
        output = search(
            query=query, model=model, vectors=vectors, metadata=metadata,
            index=index, top_k=args.top_k, chunk_type=args.type,
            dedup=not args.no_dedup,
        )
        display_output(output)

    if args.query:
        run(args.query)
        return

    print("\nSearch is ready.")
    print("Enter a question in English or French.")
    print("Tip: 'DRUG A + DRUG B' checks one specific pair.")
    print("Type 'exit' to quit.")

    while True:
        print("\n" + "-" * 70)
        try:
            query = input("Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        if not query:
            print("Please enter a question.")
            continue

        run(query)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)