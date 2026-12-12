import argparse
import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

load_dotenv()

ABSA_PATH = Path("data/processed/reviews_absa_llm.jsonl")
CLEAN_PATH = Path("data/interim/reviews_clean.jsonl")

DENSE_MODEL_NAME = "BAAI/bge-m3"
SPARSE_MODEL_NAME = "Qdrant/bm25"
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "heritage_reviews")


def split_into_sentence_chunks(text: str, max_words: int = 150) -> List[str]:
    """Keep short reviews intact; split reviews > ~200 tokens (~150 words) by sentences."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    # Split on English or Devanagari sentence boundaries (., !, ?, ।)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]
    chunks, current, current_len = [], [], 0

    for sent in sentences:
        s_len = len(sent.split())
        if current and current_len + s_len > max_words:
            chunks.append(" ".join(current))
            current = [sent]
            current_len = s_len
        else:
            current.append(sent)
            current_len += s_len

    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(records: List[Dict]) -> List[Dict]:
    chunks = []
    for rec in records:
        text = rec.get("text_clean") or rec.get("text_original", "")
        if not text.strip():
            continue

        aspects = rec.get("aspects") or {}
        mentioned = [k for k, v in aspects.items() if v != "not_mentioned"]
        positive = [k for k, v in aspects.items() if v == "positive"]
        negative = [k for k, v in aspects.items() if v == "negative"]

        date_str = rec.get("date")
        year = int(date_str[:4]) if date_str and len(date_str) >= 4 and date_str[:4].isdigit() else None

        pieces = split_into_sentence_chunks(text, max_words=150)
        for idx, chunk_text in enumerate(pieces):
            chunk_id = f"{rec['review_id']}_c{idx}"
            # Deterministic UUID so re-running upsert is idempotent
            point_uuid = str(uuid.UUID(hashlib.md5(chunk_id.encode("utf-8")).hexdigest()))
            chunks.append({
                "point_id": point_uuid,
                "chunk_id": chunk_id,
                "parent_review_id": rec["review_id"],
                "chunk_index": idx,
                "total_chunks": len(pieces),
                "site_id": rec["site_id"],
                "site_name": rec["site_name"],
                "text": chunk_text,
                "language": rec.get("language", "unknown"),
                "rating": rec.get("rating"),
                "date": date_str,
                "year": year,
                "season": rec.get("season", "unknown"),
                "source": rec.get("source", "serpapi_gmaps"),
                "aspects": aspects,
                "mentioned_aspects": mentioned,
                "positive_aspects": positive,
                "negative_aspects": negative,
            })
    return chunks


def recreate_collection(client: QdrantClient, collection_name: str, vector_size: int):
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        },
    )

    # Create payload indexes for fast metadata-filtered hybrid search
    for field, schema in [
        ("site_id", models.PayloadSchemaType.KEYWORD),
        ("season", models.PayloadSchemaType.KEYWORD),
        ("language", models.PayloadSchemaType.KEYWORD),
        ("mentioned_aspects", models.PayloadSchemaType.KEYWORD),
        ("year", models.PayloadSchemaType.INTEGER),
        ("rating", models.PayloadSchemaType.FLOAT),
    ]:
        try:
            client.create_payload_index(collection_name, field_name=field, field_schema=schema)
        except Exception:
            pass  # Local file-based Qdrant ignores explicit payload index creation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=None, help="Override input JSONL path")
    parser.add_argument("--collection", type=str, default=COLLECTION_NAME)
    parser.add_argument("--local", action="store_true", help="Use on-disk Qdrant (no Docker needed)")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    in_path = args.input or (ABSA_PATH if ABSA_PATH.exists() else CLEAN_PATH)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    print(f"[DATA] Loading reviews from {in_path}")
    records = [json.loads(line) for line in in_path.open("r", encoding="utf-8") if line.strip()]
    chunks = build_chunks(records)
    print(f"[CHUNK] {len(records)} reviews -> {len(chunks)} chunks")

    print(f"[MODEL] Loading dense model: {DENSE_MODEL_NAME}")
    dense_model = SentenceTransformer(DENSE_MODEL_NAME)
    dense_model.max_seq_length = 512
    vec_size = dense_model.get_embedding_dimension()

    print(f"[MODEL] Loading sparse BM25 model: {SPARSE_MODEL_NAME}")
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)

    if args.local:
        client = QdrantClient(path="qdrant_local_db")
        print("[QDRANT] Connected to local on-disk DB: qdrant_local_db")
    else:
        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        qdrant_key = os.getenv("QDRANT_API_KEY") or None
        client = QdrantClient(url=qdrant_url, api_key=qdrant_key)
        print(f"[QDRANT] Connected to {qdrant_url}")

    recreate_collection(client, args.collection, vector_size=vec_size)

    texts = [c["text"] for c in chunks]
    print("[EMBED] Encoding dense vectors...")
    dense_vecs = dense_model.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    print("[EMBED] Encoding BM25 sparse vectors...")
    sparse_vecs = list(sparse_model.embed(texts))

    print(f"[UPSERT] Uploading {len(chunks)} points to '{args.collection}'...")
    for start in range(0, len(chunks), 100):
        batch_chunks = chunks[start : start + 100]
        points = []
        for offset, ch in enumerate(batch_chunks):
            idx = start + offset
            sv = sparse_vecs[idx]
            points.append(
                models.PointStruct(
                    id=ch["point_id"],
                    vector={
                        "dense": dense_vecs[idx].tolist(),
                        "bm25": models.SparseVector(
                            indices=sv.indices.tolist(),
                            values=sv.values.tolist(),
                        ),
                    },
                    payload={k: v for k, v in ch.items() if k != "point_id"},
                )
            )
        client.upsert(collection_name=args.collection, points=points)

    print(f"[DONE] Indexed {len(chunks)} chunks into '{args.collection}'.")


if __name__ == "__main__":
    main()