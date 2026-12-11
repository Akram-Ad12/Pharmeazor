"""Tests for scripts/semantic_search.py. Prints actual results."""

import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import semantic_search as ss  # noqa: E402

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append(bool(condition))
    print(f"[{'PASS' if condition else 'FAIL'}] {name}")
    if detail:
        print(f"        {detail}")


def ids_of(output):
    """All chunk IDs (primary + grouped) per displayed result."""
    return [
        {r["chunk"]["chunk_id"]}
        | {m["chunk"]["chunk_id"] for m in r["members"]}
        for r in output["results"]
    ]


def title_tokens(chunk):
    return set(ss.tokenize(chunk.get("title", "")))


# ---------------- Part A: synthetic unit tests ----------------

class FakeModel:
    def encode(self, text, normalize_embeddings=True, convert_to_numpy=True):
        v = np.ones(ss.EXPECTED_DIMENSION, dtype=np.float32)
        return v / np.linalg.norm(v)


def mk(chunk_id, title, text):
    return {"chunk_id": chunk_id, "chunk_type": "interaction",
            "title": title, "text": text, "source": "test"}


def run_fake(meta, query, top_k=10):
    rng = np.random.default_rng(0)
    vec = rng.normal(size=(len(meta), ss.EXPECTED_DIMENSION)).astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    return ss.search(query, FakeModel(), vec, meta, ss.build_index(meta),
                     top_k=top_k, chunk_type="interaction")


print("=== PART A: synthetic tests ===")

BODY1 = "Association deconseillee. Risque d'acidose."
meta = [
    mk("A1", "PARACETAMOL + FLUCLOXACILLINE", "PARACETAMOL + FLUCLOXACILLINE " + BODY1),
    mk("A2", "FLUCLOXACILLINE + PARACETAMOL", "FLUCLOXACILLINE + PARACETAMOL " + BODY1),
]
out = run_fake(meta, "paracetamol + flucloxacilline")
check("A1 reversed pair grouped into one result",
      len(out["results"]) == 1 and len(out["results"][0]["members"]) == 1,
      f"results={len(out['results'])}")

BODY2 = "Surveillance INR plus frequente."
meta = [
    mk("B1", "PARACETAMOL + ANTIVITAMINES K", "PARACETAMOL + ANTIVITAMINES K " + BODY2),
    mk("B2", "ANTIVITAMINES K ANTI-INFECTIEUX ET HEMOSTASE + PARACETAMOL",
       "ANTIVITAMINES K ANTI-INFECTIEUX ET HEMOSTASE + PARACETAMOL " + BODY2),
]
out = run_fake(meta, "PARACETAMOL + ANTIVITAMINES K")
check("A2 category-extended title + identical text grouped",
      len(out["results"]) == 1, f"results={len(out['results'])}")

meta = [
    mk("C1", "PARACETAMOL + ANTIVITAMINES K", "PARACETAMOL + ANTIVITAMINES K " + BODY2),
    mk("C2", "ANTIVITAMINES K ANTI-INFECTIEUX ET HEMOSTASE + PARACETAMOL",
       "ANTIVITAMINES K ANTI-INFECTIEUX ET HEMOSTASE + PARACETAMOL Texte different."),
]
out = run_fake(meta, "PARACETAMOL + ANTIVITAMINES K")
check("A3 related titles but DIFFERENT text are NOT merged",
      len(out["results"]) == 2, f"results={len(out['results'])}")

meta = [
    mk("D1", "PARACETAMOL + FLUCLOXACILLINE", "x " + BODY1),
    mk("D2", "PARACETAMOL + WARFARINE", "y Autre texte."),
]
out = run_fake(meta, "paracetamol")
check("A4 single drug: both interactions returned, not merged",
      len(out["results"]) == 2 and
      all(r["match"] == "involves" for r in out["results"]),
      f"results={len(out['results'])}")

out = run_fake(meta, "paracetamol + flucloxacilline")
check("A5 pair query excludes the other paracetamol interaction",
      [r["chunk"]["chunk_id"] for r in out["results"]] == ["D1"],
      str([r["chunk"]["chunk_id"] for r in out["results"]]))

out = run_fake(meta, "INTERACTION_INEXISTANTE_XYZ")
check("A6 nonexistent query abstains",
      out["status"] == "abstain", out["message"])

out = run_fake(meta, "paracetamol + xyz")
check("A7 pair with unknown term abstains",
      out["status"] == "abstain", out["message"])

out = run_fake(meta, "flucloxacilline + warfarine")
check("A8 two known drugs with no documented pair abstains",
      out["status"] == "abstain", out["message"])

# ---------------- Part B: real data ----------------

print("\n=== PART B: real data ===")
from sentence_transformers import SentenceTransformer  # noqa: E402

vectors, metadata = ss.load_search_data()
index = ss.build_index(metadata)
model = SentenceTransformer(ss.MODEL_NAME)


def real(query, top_k=5, ctype=None, dedup=True):
    return ss.search(query, model, vectors, metadata, index,
                     top_k=top_k, chunk_type=ctype, dedup=dedup)


def raw_top(query, k, ctype):
    """Old behaviour: raw cosine top-k, no filtering, no grouping."""
    qv = model.encode("query: " + query, normalize_embeddings=True,
                      convert_to_numpy=True)
    sims = vectors @ np.asarray(qv, dtype=np.float32)
    cand = [i for i, c in enumerate(metadata)
            if ctype is None or c.get("chunk_type") == ctype]
    cand.sort(key=lambda i: -sims[i])
    return [metadata[i] for i in cand[:k]]


PAIR_FLU = {"paracetamol", "flucloxacilline"}
PAIR_AVK = {"paracetamol", "antivitamines"}

o1 = real("PARACETAMOL + FLUCLOXACILLINE")
ids1 = ids_of(o1)
check("T1 PARACETAMOL + FLUCLOXACILLINE: correct interaction ranked first",
      o1["status"] == "ok" and
      bool(ids1[0] & {"ansm-p191-int-02295", "ansm-p99-int-01169"}),
      f"first result group: {ids1[0] if ids1 else None}")
check("T1b all displayed results contain both drugs in the title",
      all(PAIR_FLU <= title_tokens(r["chunk"]) for r in o1["results"]),
      str([r["chunk"]["title"] for r in o1["results"]]))

o2 = real("FLUCLOXACILLINE + PARACETAMOL")
check("T2 reversed query returns the same groups",
      ids_of(o2) == ids1, f"{ids_of(o2)} vs {ids1}")

o3 = real("PARACETAMOL + ANTIVITAMINES K")
ids3 = ids_of(o3)
check("T3 PARACETAMOL + ANTIVITAMINES K: correct interaction retrieved",
      o3["status"] == "ok" and
      any(g & {"ansm-p191-int-02294", "ansm-p32-int-00331"} for g in ids3),
      str(ids3))
check("T3b both vitamin K passages grouped into ONE result (Bug 1)",
      any({"ansm-p191-int-02294", "ansm-p32-int-00331"} <= g for g in ids3),
      str(ids3))

o4 = real("Quels médicaments interagissent avec le paracétamol ?",
          top_k=50, ctype="interaction")
all_ids4 = set().union(*ids_of(o4)) if o4["results"] else set()
check("T4 general question: every result has paracetamol in its title",
      o4["status"] == "ok" and
      all("paracetamol" in title_tokens(r["chunk"]) for r in o4["results"]))
check("T4b the four known paracetamol chunks are all covered",
      {"ansm-p32-int-00331", "ansm-p99-int-01169",
       "ansm-p191-int-02294", "ansm-p191-int-02295"} <= all_ids4,
      f"distinct results: {o4['total_groups']}")
primaries = [metadata[r["primary_index"]] if "primary_index" in r else None
             for r in o4["results"]]
dups = 0
for a in range(len(o4["results"])):
    for b in range(a + 1, len(o4["results"])):
        ia = index[metadata.index(o4["results"][a]["chunk"])]
        ib = index[metadata.index(o4["results"][b]["chunk"])]
        if ss.same_interaction(ia, ib):
            dups += 1
check("T4c no provable duplicates remain among displayed results",
      dups == 0, f"remaining duplicate pairs: {dups}")

o5 = real("INTERACTION_INEXISTANTE_XYZ", ctype="interaction")
check("T5 nonexistent query abstains and returns no results",
      o5["status"] == "abstain" and not o5["results"], o5["message"])

o6 = real("paracetamol", top_k=20, ctype="interaction")
check("T6 single drug is labelled 'involves', never 'exact pair'",
      o6["status"] == "ok" and
      all(r["match"] == "involves" for r in o6["results"]))
o6b = real("PARACETAMOL + PAROXETINE")
check("T6b undocumented pair never returns interactions lacking a drug",
      o6b["status"] == "abstain" or
      all({"paracetamol", "paroxetine"} <= title_tokens(r["chunk"])
          for r in o6b["results"]),
      o6b["message"] or str([r["chunk"]["title"] for r in o6b["results"]]))

# ---------------- Evaluation table ----------------

print("\n=== EVALUATION (top 5, --type interaction) ===")
cases = [
    ("PARACETAMOL + FLUCLOXACILLINE", PAIR_FLU),
    ("FLUCLOXACILLINE + PARACETAMOL", PAIR_FLU),
    ("PARACETAMOL + ANTIVITAMINES K", PAIR_AVK),
    ("Quels médicaments interagissent avec le paracétamol ?", {"paracetamol"}),
    ("INTERACTION_INEXISTANTE_XYZ", None),
]
print(f"{'query':58} {'OLD irrel':>9} {'NEW shown':>9} {'NEW irrel':>9}")
for q, expected in cases:
    old = raw_top(q, 5, "interaction")
    new = real(q, 5, "interaction")
    if expected is None:
        old_irr, new_irr = len(old), 0
    else:
        old_irr = sum(1 for c in old if not expected <= title_tokens(c))
        new_irr = sum(1 for r in new["results"]
                      if not expected <= title_tokens(r["chunk"]))
    print(f"{q[:56]:58} {old_irr:>9} {len(new['results']):>9} {new_irr:>9}")

print(f"\nSUMMARY: {sum(RESULTS)}/{len(RESULTS)} checks passed")
sys.exit(0 if all(RESULTS) else 1)
