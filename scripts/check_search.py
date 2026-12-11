"""
Readiness check for scripts/semantic_search.py (real data, read-only).

    python scripts/check_search.py                 # full check
    python scripts/check_search.py --samples 300   # bigger automatic sample
    python scripts/check_search.py --interactive   # inspect any query
"""

import argparse
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import semantic_search as ss  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

KNOWN = {
    "flu": {"ansm-p191-int-02295", "ansm-p99-int-01169"},
    "avk": {"ansm-p191-int-02294", "ansm-p32-int-00331"},
}

HARD = []   # (name, passed)
NOTES = []


def hard(name, ok, detail=""):
    HARD.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if detail and not ok:
        print(f"        {detail}")


def groups(output):
    return [
        {r["chunk"]["chunk_id"]} | {m["chunk"]["chunk_id"] for m in r["members"]}
        for r in output["results"]
    ]


def side_tokens_ok(chunk, query_groups):
    """Both requested terms really sit on different sides of the title."""
    sides = [set(ss.tokenize(p)) for p in chunk.get("title", "").split("+")]
    if len(sides) != 2:
        return False
    a, b = set(query_groups[0]), set(query_groups[1])
    return (a <= sides[0] and b <= sides[1]) or (a <= sides[1] and b <= sides[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    print("Loading data and model...")
    vectors, metadata = ss.load_search_data()
    index = ss.build_index(metadata)
    model = SentenceTransformer(ss.MODEL_NAME)

    def run(q, k=5, ctype="interaction", dedup=True):
        return ss.search(q, model, vectors, metadata, index,
                         top_k=k, chunk_type=ctype, dedup=dedup)

    if args.interactive:
        print("Interactive mode. Type 'exit' to quit.")
        while True:
            q = input("\nquery> ").strip()
            if q.lower() in ("exit", "quit"):
                return 0
            if not q:
                continue
            out = run(q, k=10)
            print("parsed:", out["parsed"])
            print("status:", out["status"], "|", out["message"])
            for w in out["warnings"]:
                print("warning:", w)
            print("distinct groups:", out["total_groups"])
            for n, r in enumerate(out["results"], 1):
                c = r["chunk"]
                print(f" #{n} {r['match']:8} {r['score']:.4f} "
                      f"{c['chunk_id']} | {c.get('title')}")
                for m in r["members"]:
                    print(f"      + grouped {m['chunk']['chunk_id']} "
                          f"({m['reason']}; text identical: {m['text_identical']})")

    # ---------- 1. Data ----------
    print("\n=== 1. DATA ===")
    inter = [i for i, c in enumerate(metadata) if c.get("chunk_type") == "interaction"]
    pair_ok = [i for i in inter if index[i]["pair_ok"]]
    print(f"chunks: {len(metadata)} | interactions: {len(inter)} | "
          f"with a clean 'A + B' title: {len(pair_ok)}")
    print(f"interactions NOT matchable as a pair (title shape): "
          f"{len(inter) - len(pair_ok)}")
    ids = {c["chunk_id"] for c in metadata}
    hard("the four known paracetamol chunks exist",
         set().union(*KNOWN.values()) <= ids)

    # ---------- 2. Known ground truth ----------
    print("\n=== 2. KNOWN GROUND TRUTH ===")
    o1 = run("PARACETAMOL + FLUCLOXACILLINE")
    g1 = groups(o1)
    hard("T1 paracetamol+flucloxacilline: correct group is first",
         o1["status"] == "ok" and g1 and g1[0] & KNOWN["flu"], str(g1))
    hard("T1b reversed pair grouped into one result",
         bool(g1) and KNOWN["flu"] <= g1[0], str(g1))

    o2 = run("FLUCLOXACILLINE + PARACETAMOL")
    hard("T2 reversed query gives identical groups", groups(o2) == g1,
         f"{groups(o2)} vs {g1}")

    o3 = run("PARACETAMOL + ANTIVITAMINES K")
    g3 = groups(o3)
    hard("T3 paracetamol+antivitamines K retrieved",
         any(g & KNOWN["avk"] for g in g3), str(g3))
    hard("T3b both vitamin K passages grouped into ONE result",
         any(KNOWN["avk"] <= g for g in g3), str(g3))

    o4 = run("Quels médicaments interagissent avec le paracétamol ?", k=100)
    all4 = set().union(*groups(o4)) if o4["results"] else set()
    hard("T4 general paracetamol question covers all four known chunks",
         o4["status"] == "ok" and (KNOWN["flu"] | KNOWN["avk"]) <= all4,
         f"found {sorted(all4)}")
    hard("T4b every paracetamol result mentions paracetamol",
         all("paracetamol" in ss.tokenize(r["chunk"].get("title", ""))
             for r in o4["results"]))

    # ---------- 3. Abstention ----------
    print("\n=== 3. ABSTENTION ===")
    for q in ["INTERACTION_INEXISTANTE_XYZ", "azertyqsdf",
              "PARACETAMOL + XYZZYQ", "blorptazine + flurbonex",
              "bonjour comment ça va"]:
        o = run(q)
        hard(f"abstains: {q!r}", o["status"] == "abstain" and not o["results"],
             f"returned {len(o['results'])} results")

    # ---------- 4. Automatic self-retrieval ----------
    print(f"\n=== 4. AUTOMATIC SAMPLE ({args.samples} real interaction titles) ===")
    rng = random.Random(args.seed)
    sample = rng.sample(pair_ok, min(args.samples, len(pair_ok)))
    fails = {"not_found": [], "irrelevant": [], "order": [], "dup": []}

    for n, i in enumerate(sample, 1):
        c = metadata[i]
        title = c["title"]
        a, b = title.split("+")
        rev = f"{b.strip()} + {a.strip()}"
        out = run(title, k=5)
        qg = ss.parse_query(title)["groups"]
        gs = groups(out)

        if out["status"] != "ok" or not any(c["chunk_id"] in g for g in gs):
            fails["not_found"].append((c["chunk_id"], title))
            continue
        if qg and not all(side_tokens_ok(r["chunk"], qg) for r in out["results"]):
            fails["irrelevant"].append((c["chunk_id"], title))
        if groups(run(rev, k=5)) != gs:
            fails["order"].append((c["chunk_id"], title))
        for x in range(len(out["results"])):
            for y in range(x + 1, len(out["results"])):
                ex = index[metadata.index(out["results"][x]["chunk"])]
                ey = index[metadata.index(out["results"][y]["chunk"])]
                if ss.same_interaction(ex, ey):
                    fails["dup"].append((c["chunk_id"], title))
        if n % 50 == 0:
            print(f"  ...{n}/{len(sample)}")

    labels = {
        "not_found": "own chunk found in top 5 when querying its exact title",
        "irrelevant": "all displayed results contain both requested terms",
        "order": "reversed query returns identical groups",
        "dup": "no provable duplicates left among displayed results",
    }
    for key, label in labels.items():
        hard(f"auto: {label}", not fails[key],
             f"{len(fails[key])}/{len(sample)} failed, e.g. {fails[key][:5]}")

    # ---------- Verdict ----------
    failed = [n for n, ok in HARD if not ok]
    print("\n" + "=" * 70)
    print(f"HARD CHECKS: {len(HARD) - len(failed)}/{len(HARD)} passed")
    if failed:
        print("VERDICT: NOT READY. Failed:")
        for n in failed:
            print("  -", n)
        print("=" * 70)
        return 1
    print("VERDICT: passes every check in this file.")
    print("This is NOT proof of medical reliability. Still untested: ")
    print("misspellings, brand names, English<->French drug synonyms,")
    print("interactions whose drug appears only in the body text, and")
    print("similarity ordering (no evaluation set yet).")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())