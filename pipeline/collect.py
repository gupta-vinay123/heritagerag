import argparse
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()

SERPAPI_URL = "https://serpapi.com/search.json"
API_KEY = os.getenv("SERPAPI_KEY")
HASH_SALT = os.getenv("HASH_SALT", "heritage_rag_salt")

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)
SITE_IDS_PATH = RAW_DIR / "site_ids.json"
OUT_PATH = RAW_DIR / "reviews_raw.jsonl"

# Locked 10 heritage sites with approximate lat/lng for accurate Google Maps lookup

SITES = [
    {"site_id": "amber_fort", "name": "Amber Fort", "query": "Amber Fort Jaipur", "ll": "@26.9855,75.8513,15z"},
    {"site_id": "nahargarh_fort", "name": "Nahargarh Fort", "query": "Nahargarh Fort Jaipur", "ll": "@26.9373,75.8155,15z"},
    {"site_id": "hawa_mahal", "name": "Hawa Mahal", "query": "Hawa Mahal Jaipur", "ll": "@26.9239,75.8267,15z"},
    {"site_id": "taj_mahal", "name": "Taj Mahal", "query": "Taj Mahal Agra", "ll": "@27.1751,78.0421,15z"},
    {"site_id": "humayuns_tomb", "name": "Humayun's Tomb", "query": "Humayun's Tomb New Delhi", "ll": "@28.5933,77.2507,15z"},
    {"site_id": "qutub_minar", "name": "Qutub Minar", "query": "Qutub Minar New Delhi", "ll": "@28.5245,77.1855,15z"},
    {"site_id": "red_fort", "name": "Red Fort", "query": "Red Fort New Delhi", "ll": "@28.6562,77.2410,15z"},
    {"site_id": "konark_sun_temple", "name": "Konark Sun Temple", "query": "Konark Sun Temple Odisha", "ll": "@19.8876,86.0945,15z"},
    {"site_id": "ellora_caves", "name": "Ellora Caves", "query": "Ellora Caves Maharashtra", "ll": "@20.0268,75.1771,15z"},
    {"site_id": "mysore_palace", "name": "Mysore Palace", "query": "Mysore Palace Mysuru", "ll": "@12.3052,76.6552,15z"},
]


class CallBudget:
    def __init__(self, max_calls: int):
        self.max_calls = max_calls
        self.used = 0

    def request(self, params: Dict) -> Dict:
        if self.used >= self.max_calls:
            raise RuntimeError(f"Reached safety cap of {self.max_calls} API calls.")
        params = {**params, "api_key": API_KEY}
        resp = requests.get(SERPAPI_URL, params=params, timeout=30)
        resp.raise_for_status()
        self.used += 1
        time.sleep(0.5)  # polite pacing
        return resp.json()


def hash_reviewer(raw_id: str) -> str:
    return hashlib.sha256(f"{HASH_SALT}:{raw_id}".encode("utf-8")).hexdigest()[:16]


def parse_date_and_season(iso_str: Optional[str]) -> Tuple[Optional[str], str]:
    if not iso_str:
        return None, "unknown"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        month = dt.month
        if month in (11, 12, 1, 2):
            season = "winter"
        elif month in (3, 4, 5, 6):
            season = "summer"
        else:
            season = "monsoon"
        return dt.strftime("%Y-%m-%d"), season
    except ValueError:
        return None, "unknown"


def load_site_ids() -> Dict[str, str]:
    if SITE_IDS_PATH.exists():
        return json.loads(SITE_IDS_PATH.read_text(encoding="utf-8"))
    return {}


def resolve_data_id(site, site_id_cache, budget):
    sid = site["site_id"]
    if sid in site_id_cache:
        return site_id_cache[sid]

    query = site.get("query") or f"{site['name']}, India"
    params = {
        "engine": "google_maps",
        "q": query,
        "type": "search",
        "api_key": API_KEY,
    }
    resp = requests.get("https://serpapi.com/search.json", params=params, timeout=30)
    data = resp.json()
    budget.used += 1

    if "error" in data:
        raise RuntimeError(f"SerpAPI error for {site['name']}: {data['error']}")

    # 1. Direct single-place match (typical for famous monuments)
    place = data.get("place_results") or {}
    if place.get("data_id"):
        site_id_cache[sid] = place["data_id"]
        return place["data_id"]

    # 2. Multiple matches -> pick the one with the most reviews (avoids gates/parking)
    local = [r for r in (data.get("local_results") or []) if r.get("data_id")]
    if local:
        best = max(local, key=lambda r: r.get("reviews") or 0)
        site_id_cache[sid] = best["data_id"]
        return best["data_id"]

    raise ValueError(f"Could not resolve data_id for {site['name']} | keys={list(data.keys())}")

def fetch_pass(
    site: Dict,
    data_id: str,
    hl: str,
    sort_by: str,
    target_count: int,
    seen_ids: set,
    budget: CallBudget,
) -> List[Dict]:
    collected = []
    next_token = None

    while len(collected) < target_count:
        params = {
            "engine": "google_maps_reviews",
            "data_id": data_id,
            "hl": hl,
            "sort_by": sort_by,
        }
        # SerpAPI allows `num` (up to 60) ONLY from page 2 onward with next_page_token
        if next_token:
            params["next_page_token"] = next_token
            params["num"] = 60  # 20 is reliable; bump to 40-60 if you want fewer calls

        data = budget.request(params)
        reviews = data.get("reviews", [])
        if not reviews:
            break

        for idx, r in enumerate(reviews):
            # Prefer original untranslated text if present so Hindi/Hinglish stays intact
            extracted = r.get("extracted_snippet") or {}
            text = (extracted.get("original") or r.get("snippet") or "").strip()
            if not text:
                continue

            g_id = r.get("review_id") or f"{site['site_id']}_{hl}_{sort_by}_{len(seen_ids)}_{idx}"
            if g_id in seen_ids:
                continue
            seen_ids.add(g_id)

            user = r.get("user") or {}
            raw_reviewer = str(user.get("contributor_id") or user.get("name") or "anon")
            iso_date, season = parse_date_and_season(r.get("iso_date") or r.get("iso_date_of_last_edit"))

            collected.append({
                "review_id": f"{site['site_id']}_{hashlib.md5(g_id.encode('utf-8')).hexdigest()[:12]}",
                "google_review_id": g_id,
                "site_id": site["site_id"],
                "site_name": site["name"],
                "source": "serpapi_gmaps",
                "query_hl": hl,
                "query_sort": sort_by,
                "text_original": text,
                "rating": r.get("rating"),
                "date": iso_date,
                "season": season,
                "reviewer_hash": hash_reviewer(raw_reviewer),
            })

        next_token = (data.get("serpapi_pagination") or {}).get("next_page_token")
        if not next_token:
            break

    return collected


def load_existing_ids() -> set:
    seen = set()
    if OUT_PATH.exists():
        with OUT_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    seen.add(rec.get("google_review_id"))
    return seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", type=str, default=None, help="Run for a single site_id (e.g., amber_fort)")
    parser.add_argument("--max-calls", type=int, default=25, help="Hard cap on SerpAPI calls for this run")
    parser.add_argument("--en-quality", type=int, default=200, help="Target EN/Hinglish reviews (qualityScore)")
    parser.add_argument("--en-newest", type=int, default=200, help="Target EN/Hinglish reviews (newestFirst)")
    parser.add_argument("--hi-newest", type=int, default=100, help="Target Hindi reviews (hl=hi)")
    args = parser.parse_args()

    if not API_KEY:
        raise EnvironmentError("SERPAPI_KEY missing in .env")

    if args.site:
        wanted = {x.strip() for x in args.site.split(",")}
        target_sites = [s for s in SITES if s["site_id"] in wanted]
    else:
        target_sites = SITES
    site_id_cache = load_site_ids()
    seen_ids = load_existing_ids()
    budget = CallBudget(max_calls=args.max_calls)

    with OUT_PATH.open("a", encoding="utf-8") as out_f:
        for site in target_sites:
            print(f"\n=== Collecting: {site['name']} ===")
            try:
                data_id = resolve_data_id(site, site_id_cache, budget)
                passes = [
                    ("en", "qualityScore", args.en_quality),
                    ("en", "newestFirst", args.en_newest),
                    ("hi", "newestFirst", args.hi_newest),
                ]
                site_total = 0
                for hl, sort_by, target in passes:
                    if target <= 0:
                        continue
                    rows = fetch_pass(site, data_id, hl, sort_by, target, seen_ids, budget)
                    for row in rows:
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_f.flush()
                    site_total += len(rows)
                    print(f"  -> {hl}/{sort_by}: +{len(rows)} reviews (API calls used: {budget.used}/{budget.max_calls})")
                print(f"Done {site['name']}: +{site_total} new unique reviews.")
            except RuntimeError as e:
                print(f"[STOPPED] {e}")
                break

    print(f"\nFinished. Total API calls this run: {budget.used}. Output: {OUT_PATH}")


if __name__ == "__main__":
    main()