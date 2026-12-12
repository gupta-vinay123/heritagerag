import json
from pathlib import Path
from qdrant_client import QdrantClient

COLLECTION = "heritage_reviews"
CLEAN_PATH = Path("data/interim/reviews_clean.jsonl")


def main():
    client = QdrantClient(url="http://localhost:6333")

    aspect_map = {}
    with open(CLEAN_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rid = row.get("review_id")
                aspects = row.get("aspects")
                if rid and aspects:
                    aspect_map[rid] = aspects

    print(f"[LOAD] Loaded aspects for {len(aspect_map)} reviews.")

    updated = 0
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            break

        for pt in points:
            rid = (pt.payload or {}).get("parent_review_id")
            if rid in aspect_map:
                aspects = aspect_map[rid]
                mentioned = [k for k, v in aspects.items() if v != "not_mentioned"]
                positive = [k for k, v in aspects.items() if v == "positive"]
                negative = [k for k, v in aspects.items() if v == "negative"]

                client.set_payload(
                    collection_name=COLLECTION,
                    payload={
                        "aspects": aspects,
                        "mentioned_aspects": mentioned,
                        "positive_aspects": positive,
                        "negative_aspects": negative,
                    },
                    points=[pt.id],
                )
                updated += 1

        if offset is None:
            break

    print(f"[DONE] Updated aspect payloads on {updated} Qdrant points.")


if __name__ == "__main__":
    main()