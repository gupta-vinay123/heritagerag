import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import pandas as pd
from datasketch import MinHash, MinHashLSH
from langdetect import DetectorFactory, LangDetectException, detect
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DetectorFactory.seed = 42

RAW_PATH = Path("data/raw/reviews_raw.jsonl")
INTERIM_DIR = Path("data/interim")
ANNOT_DIR = Path("data/annotations")
RESULTS_DIR = Path("eval/results")
MODELS_DIR = Path("models")

for d in (INTERIM_DIR, ANNOT_DIR, RESULTS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

CLEAN_OUT_PATH = INTERIM_DIR / "reviews_clean.jsonl"
FUNNEL_OUT_PATH = RESULTS_DIR / "funnel_stats.json"
SPAM_SAMPLE_PATH = ANNOT_DIR / "spam_labels_300.csv"
SPAM_MODEL_PATH = MODELS_DIR / "spam_logreg.joblib"
SPAM_METRICS_PATH = RESULTS_DIR / "spam_metrics.json"

# Common Hinglish vocabulary for accurate hi-en detection (langdetect often misclassifies Hinglish)
HINGLISH_WORDS = {
    "bahut", "bohot", "accha", "achha", "acha", "badiya", "badhiya", "mast", "jagah",
    "kila", "qila", "mandir", "mahal", "ghoomne", "ghumne", "dekha", "dekhne", "hai",
    "hain", "nahi", "nhi", "zaroor", "jarur", "bheed", "bhid", "paisa", "paise",
    "khana", "pani", "garmi", "sardi", "sundar", "shandar", "shaandar", "behtareen",
    "ekdam", "bilkul", "lekin", "par", "aur", "mein", "me", "ka", "ki", "ke", "ko",
    "se", "tha", "thi", "the", "hota", "hoti", "chahiye", "jana", "jao", "aana",
    "subah", "shaam", "raat", "ticket", "guide", "scam", "safai", "gandagi", "achhi"
}

PROMO_PATTERNS = [
    r"(?:https?://|www\.)",
    r"(?:\+91[\-\s]?)?[6-9]\d{9}",                # Indian mobile numbers
    r"\b(?:whatsapp|wp|dm\s+me|call\s+me|contact\s+me|book\s+now|best\s+taxi|cab\s+service|tour\s+package)\b",
    r"\b(?:subscribe|youtube\s+channel|follow\s+me|insta(?:gram)?\s*@|promo\s+code|discount\s+code)\b",
]

OFF_TOPIC_ONLY_TERMS = {
    "hotel", "resort", "room", "rooms", "check-in", "checkin", "checkout", "breakfast",
    "buffet", "waiter", "restaurant", "cafe", "dhaba", "biryani", "thali", "pizza",
    "uber", "ola", "auto driver", "cab driver", "parking lot", "valet", "shopping mall",
    "emporium", "saree shop", "handicraft shop"
}

HERITAGE_ANCHOR_TERMS = {
    "fort", "palace", "mahal", "minar", "cave", "caves", "monument", "heritage",
    "architecture", "history", "historical", "museum", "unesco", "temple", "tomb",
    "dome", "marble", "carving", "carvings", "sculpture", "painting", "courtyard",
    "entry", "ticket", "queue", "crowd", "guide", "audio guide", "sunrise", "sunset",
    "view", "views", "kila", "qila", "mandir", "itihaas", "itihas", "dharohar",
    "किल", "महल", "गुफा", "मंदिर", "स्मारक", "इतिहास", "टिकट", "भीड़", "गाइड", "सुंदर"
}


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_shingles(text: str, k: int = 3) -> set:
    words = re.findall(r"[\w\u0900-\u097F]+", text.lower())
    if len(words) < k:
        return set(words)
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def stage1_deduplicate(records: List[Dict], jaccard_threshold: float = 0.85) -> List[Dict]:
    """Exact + per-site MinHash LSH near-duplicate removal."""
    kept = []
    seen_exact = set()
    lsh_by_site: Dict[str, MinHashLSH] = {}

    for idx, rec in enumerate(records):
        site_id = rec["site_id"]
        clean = rec["text_clean"]

        # Fix colliding truncated review_ids by hashing the full google_review_id
        full_gid = rec.get("google_review_id") or f"{clean}_{idx}"
        id_hash = hashlib.md5(full_gid.encode("utf-8")).hexdigest()[:12]
        rec["review_id"] = f"{site_id}_{id_hash}"

        norm_key = re.sub(r"[^\w\u0900-\u097F]", "", clean.lower())
        exact_hash = hashlib.md5(f"{site_id}:{norm_key}".encode("utf-8")).hexdigest()

        if exact_hash in seen_exact:
            continue
        seen_exact.add(exact_hash)

        if site_id not in lsh_by_site:
            lsh_by_site[site_id] = MinHashLSH(threshold=jaccard_threshold, num_perm=64)

        shingles = tokenize_shingles(clean, k=3)
        if len(shingles) >= 5:
            mh = MinHash(num_perm=64)
            for s in shingles:
                mh.update(s.encode("utf-8"))
            if lsh_by_site[site_id].query(mh):
                continue
            lsh_by_site[site_id].insert(f"{rec['review_id']}_{idx}", mh)

        kept.append(rec)
    return kept


def stage2_length_junk_filter(records: List[Dict], min_words: int = 5, min_chars: int = 25) -> List[Dict]:
    """Drop one-word, emoji-only, symbol-only, and ultra-short generic reviews."""
    kept = []
    for rec in records:
        text = rec["text_clean"]
        # Count meaningful letters/digits (Latin + Devanagari)
        alnum_chars = re.findall(r"[A-Za-z0-9\u0900-\u097F]", text)
        words = re.findall(r"[A-Za-z0-9\u0900-\u097F]+", text)

        if len(words) < min_words or len(alnum_chars) < min_chars:
            continue

        # Drop keyboard mash / excessive single-character repetition (e.g. "aaaaaaa", "niceeeeee")
        if re.search(r"(.)\1{6,}", text):
            continue

        kept.append(rec)
    return kept


def detect_language(text: str) -> str:
    """Classify into 'en', 'hi', 'hi-en' (Hinglish), or 'other'."""
    devanagari_chars = len(re.findall(r"[\u0900-\u097F]", text))
    latin_chars = len(re.findall(r"[A-Za-z]", text))
    total_alpha = devanagari_chars + latin_chars

    if total_alpha == 0:
        return "other"

    dev_ratio = devanagari_chars / total_alpha
    if dev_ratio >= 0.45:
        return "hi"
    if dev_ratio >= 0.10:
        return "hi-en"

    # Check Hinglish (Romanized Hindi)
    words = re.findall(r"[a-z]+", text.lower())
    if words:
        hinglish_hits = sum(1 for w in words if w in HINGLISH_WORDS)
        if hinglish_hits >= 3 and (hinglish_hits / len(words)) >= 0.15:
            return "hi-en"

    try:
        lang = detect(text)
    except LangDetectException:
        return "other"

    if lang == "en":
        return "en"
    if lang == "hi":
        return "hi"
    return "other"


def stage3_language_filter(records: List[Dict]) -> List[Dict]:
    kept = []
    for rec in records:
        lang = detect_language(rec["text_clean"])
        rec["language"] = lang
        if lang in ("en", "hi", "hi-en"):
            kept.append(rec)
    return kept


def rule_spam_score(text: str) -> float:
    score = 0.0
    lower = text.lower()
    for pat in PROMO_PATTERNS:
        if re.search(pat, lower):
            score += 0.55

    # Excessive ALL CAPS shouting (for English/Hinglish)
    letters = [c for c in text if c.isalpha() and ord(c) < 128]
    if len(letters) > 25 and (sum(1 for c in letters if c.isupper()) / len(letters)) > 0.75:
        score += 0.35

    # Low lexical diversity (copy-paste keyword stuffing)
    words = re.findall(r"[a-zA-Z\u0900-\u097F]+", lower)
    if len(words) >= 15 and (len(set(words)) / len(words)) < 0.35:
        score += 0.40

    return min(1.0, round(score, 3))


def train_spam_classifier(csv_path: Path) -> Pipeline:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["text_clean", "is_spam"])
    df["is_spam"] = df["is_spam"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text_clean"], df["is_spam"], test_size=0.2, random_state=42, stratify=df["is_spam"]
    )

    clf = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ("logreg", LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0)),
    ])
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    metrics = {
        "n_labeled": int(len(df)),
        "spam_ratio": round(float(df["is_spam"].mean()), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }
    SPAM_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(clf, SPAM_MODEL_PATH)
    print(f"[SPAM CLF] Trained on {len(df)} rows | F1={metrics['f1']} | P={metrics['precision']} | R={metrics['recall']}")
    return clf


def stage4_spam_filter(records: List[Dict], clf: Pipeline = None, threshold: float = 0.55) -> List[Dict]:
    kept = []
    texts = [r["text_clean"] for r in records]
    ml_probs = clf.predict_proba(texts)[:, 1] if (clf is not None and texts) else None

    for i, rec in enumerate(records):
        r_score = rule_spam_score(rec["text_clean"])
        if ml_probs is not None:
            # Blend rule certainty with Logistic Regression probability
            final_score = round(max(r_score, 0.4 * r_score + 0.6 * float(ml_probs[i])), 3)
        else:
            final_score = r_score

        rec["spam_score"] = final_score
        if final_score < threshold:
            kept.append(rec)
    return kept


def compute_relevance_score(text: str, site_name: str) -> float:
    """Detect off-topic reviews (only about nearby hotels/restaurants/cabs/parking)."""
    lower = text.lower()
    site_tokens = {w for w in re.findall(r"[a-z]+", site_name.lower()) if len(w) > 2}

    off_hits = sum(1 for term in OFF_TOPIC_ONLY_TERMS if term in lower)
    anchor_hits = sum(1 for term in HERITAGE_ANCHOR_TERMS if term in lower)
    site_hits = sum(1 for tok in site_tokens if tok in lower)

    # Strong heritage signal -> clearly on-topic
    if anchor_hits > 0 or site_hits > 0:
        return round(min(1.0, 0.75 + 0.05 * (anchor_hits + site_hits)), 3)

    # Multiple off-topic business mentions with zero monument/visit mentions -> off-topic
    if off_hits >= 2:
        return 0.15
    if off_hits == 1 and len(lower.split()) < 25:
        return 0.30

    return 0.65


def stage5_offtopic_filter(records: List[Dict], min_relevance: float = 0.40) -> List[Dict]:
    kept = []
    for rec in records:
        rel = compute_relevance_score(rec["text_clean"], rec["site_name"])
        rec["relevance_score"] = rel
        if rel >= min_relevance:
            kept.append(rec)
    return kept


def export_spam_sample(records: List[Dict], n_total: int = 300):
    """Export a 300-row stratified sample (suspicious + random) for manual labeling."""
    df = pd.DataFrame([{
        "review_id": r["review_id"],
        "site_id": r["site_id"],
        "language": r["language"],
        "rule_spam_score": rule_spam_score(r["text_clean"]),
        "text_clean": r["text_clean"],
        "is_spam": "",
    } for r in records])

    # Include up to 100 rule-flagged / borderline reviews so the training set has positive examples
    suspicious = df[df["rule_spam_score"] > 0].head(100)
    remaining_needed = min(n_total - len(suspicious), len(df) - len(suspicious))
    normal = df[~df["review_id"].isin(suspicious["review_id"])].sample(n=remaining_needed, random_state=42)

    sample = pd.concat([suspicious, normal]).sample(frac=1.0, random_state=42)
    sample.to_csv(SPAM_SAMPLE_PATH, index=False, encoding="utf-8-sig")
    print(f"[EXPORT] Saved {len(sample)} rows to {SPAM_SAMPLE_PATH} ({len(suspicious)} suspicious + {len(normal)} random).")
    print("         Fill the 'is_spam' column with 0 (clean) or 1 (spam/promo), then re-run with --train-spam-clf.")


def per_site_counts(records: List[Dict]) -> Dict[str, int]:
    return dict(sorted(Counter(r["site_id"] for r in records).items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-spam-sample", action="store_true", help="Export 300 reviews for spam annotation")
    parser.add_argument("--train-spam-clf", action="store_true", help="Train LogReg spam model from spam_labels_300.csv")
    args = parser.parse_args()

    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw data not found at {RAW_PATH}. Run pipeline/collect.py first.")

    raw_records = []
    with RAW_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                rec["text_clean"] = normalize_text(rec["text_original"])
                raw_records.append(rec)

    funnel = {"stages": []}

    def log_stage(name: str, recs: List[Dict]):
        funnel["stages"].append({
            "stage": name,
            "total": len(recs),
            "by_site": per_site_counts(recs),
        })
        print(f"[{name:24s}] Remaining: {len(recs):5d}")

    log_stage("0_raw_collected", raw_records)

    s1 = stage1_deduplicate(raw_records)
    log_stage("1_deduplicated", s1)

    s2 = stage2_length_junk_filter(s1)
    log_stage("2_length_junk_filtered", s2)

    s3 = stage3_language_filter(s2)
    log_stage("3_language_filtered", s3)

    if args.export_spam_sample:
        export_spam_sample(s3, n_total=300)

    spam_clf = None
    if args.train_spam_clf:
        if not SPAM_SAMPLE_PATH.exists():
            raise FileNotFoundError(f"Label file missing: {SPAM_SAMPLE_PATH}")
        spam_clf = train_spam_classifier(SPAM_SAMPLE_PATH)
    elif SPAM_MODEL_PATH.exists():
        spam_clf = joblib.load(SPAM_MODEL_PATH)
        print(f"[SPAM CLF] Loaded existing model from {SPAM_MODEL_PATH}")

    s4 = stage4_spam_filter(s3, clf=spam_clf)
    log_stage("4_spam_filtered", s4)

    s5 = stage5_offtopic_filter(s4)
    log_stage("5_offtopic_filtered", s5)

    # Save cleaned reviews
    with CLEAN_OUT_PATH.open("w", encoding="utf-8") as out_f:
        for rec in s5:
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Add language & season breakdown for UI analytics
    funnel["final_language_dist"] = dict(Counter(r["language"] for r in s5))
    funnel["final_season_dist"] = dict(Counter(r["season"] for r in s5))
    FUNNEL_OUT_PATH.write_text(json.dumps(funnel, indent=2), encoding="utf-8")

    print(f"\nSaved {len(s5)} clean reviews -> {CLEAN_OUT_PATH}")
    print(f"Saved funnel stats          -> {FUNNEL_OUT_PATH}")
    print("Per-site final counts:", per_site_counts(s5))


if __name__ == "__main__":
    main()