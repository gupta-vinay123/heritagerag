import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from groq import Groq

ASPECTS = [
    "crowd",
    "cleanliness_maintenance",
    "tickets_queue",
    "guides_scams",
    "accessibility",
    "photography",
    "value_for_money",
]
VALID_LABELS = {"not_mentioned", "positive", "negative", "neutral"}

SYSTEM_PROMPT = """You are an aspect-based sentiment labeler for Indian heritage site reviews (English, Hindi, or Hinglish).
Return ONLY a JSON object with exactly these 7 keys:
- crowd
- cleanliness_maintenance
- tickets_queue
- guides_scams
- accessibility
- photography
- value_for_money

Allowed values for each key: "not_mentioned", "positive", "negative", "neutral".
Use "not_mentioned" unless the review clearly talks about that aspect."""


def label_review(client: Groq, model: str, text: str) -> dict:
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                reasoning_effort="low",
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Review:\n{text[:1000]}"},
                ],
            )
            raw = json.loads(resp.choices[0].message.content)
            return {
                asp: raw.get(asp, "not_mentioned") if raw.get(asp) in VALID_LABELS else "not_mentioned"
                for asp in ASPECTS
            }
        except Exception as e:
            err = str(e)
            if "429" in err or "rate_limit" in err.lower():
                wait = 15 * (attempt + 1)
                print(f"  [RATE LIMIT] Sleeping {wait}s...")
                time.sleep(wait)
            else:
                print(f"  [WARN] Attempt {attempt + 1} failed: {e}")
                time.sleep(3)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/interim/reviews_clean.jsonl")
    parser.add_argument("--output", default="data/interim/reviews_absa_silver.jsonl")
    parser.add_argument("--per-site", type=int, default=60)
    parser.add_argument("--model", default="llama-3.3-70b-versatile")
    parser.add_argument("--delay", type=float, default=2.2, help="Seconds between calls to stay under Groq free RPM")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env")
    client = Groq(api_key=api_key)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load already-labeled review IDs so the script can resume safely
    done_ids = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line).get("review_id"))

    # Group clean reviews by site and sample evenly
    by_site = defaultdict(list)
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                by_site[row["site_id"]].append(row)

    rng = random.Random(42)
    sample = []
    for sid in sorted(by_site.keys()):
        rows = by_site[sid]
        rng.shuffle(rows)
        sample.extend(rows[: args.per_site])

    todo = [r for r in sample if r.get("review_id") not in done_ids]
    print(f"[TEACHER] Target: {len(sample)} reviews | Already done: {len(done_ids)} | Remaining: {len(todo)}")

    with open(out_path, "a", encoding="utf-8") as out_f:
        for i, row in enumerate(todo, start=1):
            text = row.get("text_clean") or row.get("text_original") or ""
            aspects = label_review(client, args.model, text)
            if aspects is None:
                print(f"  [SKIP] Review {row.get('review_id')} failed after retries.")
                continue
            row["aspects"] = aspects
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"[TEACHER] Labeled {len(done_ids) + i}/{len(sample)}")
            time.sleep(args.delay)

    print(f"[DONE] Silver labels saved to {out_path}")


if __name__ == "__main__":
    main()