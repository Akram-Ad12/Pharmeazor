import json
import shutil
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

# Resolve project root whether build_index.py sits in data/chunks/, scripts/, or root
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = (
    SCRIPT_DIR.parent.parent
    if SCRIPT_DIR.name == "chunks" and SCRIPT_DIR.parent.name == "data"
    else (SCRIPT_DIR.parent if SCRIPT_DIR.name in {"data", "scripts"} else SCRIPT_DIR)
)

CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks" / "chunks.jsonl"
EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "embeddings"
LOOKUP_PATH = EMBEDDINGS_DIR / "chunks_lookup.json"

COLLECTION_NAME = "pharma_chunks"
MODEL_NAME = "BAAI/bge-m3"
ENCODE_BATCH_SIZE = 32  # lower to 16 or 8 if you hit out-of-memory errors
CHROMA_BATCH_SIZE = 500
TOP_LEVEL_META_KEYS = ("source", "authority_level", "chunk_type", "source_file")


def main() -> None:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Chunks file not found at: {CHUNKS_PATH}")

    # 1. Load valid chunks from .jsonl
    chunks = []
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {CHUNKS_PATH}: {exc}") from exc

            # Skip manifest/summary lines that don't have chunk_id
            if "chunk_id" not in record:
                continue
            chunks.append(record)

    if not chunks:
        raise ValueError(f"No chunk records with 'chunk_id' were found in {CHUNKS_PATH}.")

    print(f"Loaded {len(chunks)} chunks from {CHUNKS_PATH}")

    # 2. Prepare texts to embed (prefer enriched search_text, fallback to text)
    texts_to_embed = [
        (c.get("search_text") or c.get("text") or "").strip()
        for c in chunks
    ]

    # 3. Compute local embeddings with BGE-M3
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        texts_to_embed,
        batch_size=ENCODE_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # 4. Wipe old data/embeddings cleanly and create fresh Chroma store
    if EMBEDDINGS_DIR.exists():
        shutil.rmtree(EMBEDDINGS_DIR)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(EMBEDDINGS_DIR))
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Chroma metadata only accepts str, int, float, or bool values
    safe_metadatas = []
    ids = []
    documents = []
    seen_ids = set()

    for idx, c in enumerate(chunks):
        chunk_id = str(c["chunk_id"])
        if chunk_id in seen_ids:
            chunk_id = f"{chunk_id}__{idx}"
        seen_ids.add(chunk_id)
        ids.append(chunk_id)

        # Store original passage text for quoting/display
        documents.append(c.get("text") or c.get("search_text") or "")

        raw_meta = c.get("metadata")
        meta_dict = dict(raw_meta) if isinstance(raw_meta, dict) else {}

        for top_key in TOP_LEVEL_META_KEYS:
            if top_key in c and top_key not in meta_dict:
                meta_dict[top_key] = c[top_key]

        meta_dict["chunk_id"] = chunk_id

        clean_meta = {}
        for k, v in meta_dict.items():
            if isinstance(v, (str, int, float, bool)):
                clean_meta[k] = v
            elif v is not None:
                clean_meta[k] = str(v)
        safe_metadatas.append(clean_meta)

    for start in range(0, len(ids), CHROMA_BATCH_SIZE):
        end = start + CHROMA_BATCH_SIZE
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=documents[start:end],
            metadatas=safe_metadatas[start:end],
        )

    # 5. Save lookup file inside data/embeddings for BM25 & quick inspection
    with open(LOOKUP_PATH, "w", encoding="utf-8") as f:
        json.dump(
            [
                {
                    "id": ids[i],
                    "text": documents[i],
                    "search_text": texts_to_embed[i],
                    "metadata": safe_metadatas[i],
                }
                for i in range(len(chunks))
            ],
            f,
            ensure_ascii=False,
        )

    print(f"Done! Clean embeddings saved to: {EMBEDDINGS_DIR}")
    print(f"Lookup file saved to: {LOOKUP_PATH}")


if __name__ == "__main__":
    main()