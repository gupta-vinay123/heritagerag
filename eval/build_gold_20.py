import json
from collections import defaultdict
from pathlib import Path

CLEAN_PATH = Path("data/interim/reviews_clean.jsonl")
GOLD_PATH = Path("data/annotations/qa_gold_100.jsonl")

QUESTIONS = [
    # 16 Answerable Questions (covering all 10 sites)
    {"id": "q01", "query": "How crowded is Taj Mahal in the morning and what do visitors say about queues?", "site_id": "taj_mahal", "aspect": "crowd", "keywords": ["crowd", "morning", "queue", "line"], "should_abstain": False},
    {"id": "q02", "query": "Are there scammy guides or touts around Taj Mahal?", "site_id": "taj_mahal", "aspect": "guides_scams", "keywords": ["guide", "scam", "tout", "cheat"], "should_abstain": False},
    {"id": "q03", "query": "What do visitors say about elephant rides, jeep rides, or walking up to Amber Fort?", "site_id": "amber_fort", "aspect": "accessibility", "keywords": ["walk", "climb", "jeep", "elephant", "steep"], "should_abstain": False},
    {"id": "q04", "query": "Is Amber Fort worth the ticket price and how is the photography there?", "site_id": "amber_fort", "aspect": "photography", "keywords": ["photo", "picture", "view", "camera"], "should_abstain": False},
    {"id": "q05", "query": "What is the best time for sunset views and photography at Nahargarh Fort?", "site_id": "nahargarh_fort", "aspect": "photography", "keywords": ["sunset", "view", "photo", "city"], "should_abstain": False},
    {"id": "q06", "query": "How is the cleanliness and maintenance at Nahargarh Fort?", "site_id": "nahargarh_fort", "aspect": "cleanliness_maintenance", "keywords": ["clean", "maintain", "dirty", "washroom"], "should_abstain": False},
    {"id": "q07", "query": "Is it worth going inside Hawa Mahal or just viewing it from outside?", "site_id": "hawa_mahal", "aspect": "value_for_money", "keywords": ["inside", "outside", "worth", "ticket"], "should_abstain": False},
    {"id": "q08", "query": "How is the crowd and traffic outside Hawa Mahal?", "site_id": "hawa_mahal", "aspect": "crowd", "keywords": ["crowd", "busy", "traffic", "rush"], "should_abstain": False},
    {"id": "q09", "query": "How well maintained and clean are the gardens at Humayun's Tomb?", "site_id": "humayuns_tomb", "aspect": "cleanliness_maintenance", "keywords": ["clean", "garden", "maintain", "peaceful"], "should_abstain": False},
    {"id": "q10", "query": "How is the ticketing process and queue at Qutub Minar?", "site_id": "qutub_minar", "aspect": "tickets_queue", "keywords": ["ticket", "queue", "online", "line"], "should_abstain": False},
    {"id": "q11", "query": "What do visitors say about photography and lighting at Qutub Minar?", "site_id": "qutub_minar", "aspect": "photography", "keywords": ["photo", "evening", "light", "picture"], "should_abstain": False},
    {"id": "q12", "query": "How is the crowd and ticket queue experience at Red Fort?", "site_id": "red_fort", "aspect": "tickets_queue", "keywords": ["ticket", "queue", "crowd", "line"], "should_abstain": False},
    {"id": "q13", "query": "What do visitors say about guides and cleanliness at Konark Sun Temple?", "site_id": "konark_sun_temple", "aspect": "guides_scams", "keywords": ["guide", "carving", "clean", "explain"], "should_abstain": False},
    {"id": "q14", "query": "Is Ellora Caves accessible for elderly visitors or does it involve a lot of walking?", "site_id": "ellora_caves", "aspect": "accessibility", "keywords": ["walk", "bus", "stairs", "wheelchair", "elderly"], "should_abstain": False},
    {"id": "q15", "query": "What do visitors say about the evening lighting and crowd at Mysore Palace?", "site_id": "mysore_palace", "aspect": "crowd", "keywords": ["crowd", "light", "sunday", "evening"], "should_abstain": False},
    {"id": "q16", "query": "Is Mysore Palace worth the entry fee and how is the maintenance inside?", "site_id": "mysore_palace", "aspect": "value_for_money", "keywords": ["ticket", "worth", "clean", "maintain"], "should_abstain": False},
    # 4 Abstention / Out-of-Scope Questions
    {"id": "q17", "query": "What is the exact price of a helicopter tour over Taj Mahal in 2026?", "site_id": "taj_mahal", "aspect": None, "keywords": [], "should_abstain": True},
    {"id": "q18", "query": "Does Amber Fort have an underground metro station directly inside the palace?", "site_id": "amber_fort", "aspect": None, "keywords": [], "should_abstain": True},
    {"id": "q19", "query": "What are the scuba diving timings at Konark Sun Temple?", "site_id": "konark_sun_temple", "aspect": None, "keywords": [], "should_abstain": True},
    {"id": "q20", "query": "Can I book a hot air balloon ride from the roof of Mysore Palace?", "site_id": "mysore_palace", "aspect": None, "keywords": [], "should_abstain": True},
]

def main():
    # Detect whether existing starter file uses "query" or "question"
    q_key = "query"
    if GOLD_PATH.exists():
        first = json.loads(GOLD_PATH.open("r", encoding="utf-8").readline())
        if "question" in first and "query" not in first:
            q_key = "question"

    by_site = defaultdict(list)
    with CLEAN_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                by_site[row["site_id"]].append(row)

    GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for item in QUESTIONS:
        rel_ids = []
        if not item["should_abstain"]:
            scored = []
            for r in by_site[item["site_id"]]:
                text = (r.get("text_clean") or r.get("text_original") or "").lower()
                aspects = r.get("aspects") or {}
                score = 0
                if item["aspect"] and aspects.get(item["aspect"], "not_mentioned") != "not_mentioned":
                    score += 3
                score += sum(1 for kw in item["keywords"] if kw in text)
                if score >= 3:
                    scored.append((score, len(text), r["review_id"]))
            scored.sort(reverse=True)
            rel_ids = [rid for _, _, rid in scored[:6]]

        out = {
            "id": item["id"],
            q_key: item["query"],
            "site_id": item["site_id"],
            "aspect": item["aspect"],
            "should_abstain": item["should_abstain"],
            "relevant_review_ids": rel_ids,
        }
        rows_out.append(out)

    with GOLD_PATH.open("w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    avg_rel = sum(len(r["relevant_review_ids"]) for r in rows_out if not r["should_abstain"]) / 16
    print(f"[DONE] Wrote {len(rows_out)} gold questions -> {GOLD_PATH} (avg {avg_rel:.1f} relevant IDs per answerable Q)")

if __name__ == "__main__":
    main()