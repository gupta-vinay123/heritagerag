import json
import math
import re
from datetime import datetime
from typing import Dict, Generator, List, Optional, Tuple
import time
from backend import config
import requests
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

from backend import config

SITE_ALIASES = {
    "amber_fort": ["amber fort", "amer fort", "amber palace", "amer palace", "आमेर"],
    "nahargarh_fort": ["nahargarh", "नाहरगढ़"],
    "hawa_mahal": ["hawa mahal", "hawamahal", "हवा महल"],
    "taj_mahal": ["taj mahal", "tajmahal", "ताज महल", "ताजमहल"],
    "qutub_minar": ["qutub minar", "qutb minar", "कुतुब मीनार"],
    "red_fort": ["red fort", "lal qila", "lal quila", "लाल किला"],
    "ellora_caves": ["ellora", "एलोरा"],
    "mysore_palace": ["mysore palace", "mysuru palace", "मैसूर पैलेस"],
    "humayuns_tomb": ["humayun", "humayun's tomb", "humayuns tomb", "हुमायूँ", "हुमायूं"],
    "konark_sun_temple": ["konark", "sun temple", "konark temple", "कोणार्क", "सूर्य मंदिर"],
}

ASPECT_KEYWORDS = {
    "crowd": ["crowd", "crowded", "busy", "rush", "bheed", "bhid", "भीड़", "peaceful", "morning", "weekend"],
    "cleanliness_maintenance": ["clean", "dirty", "toilet", "washroom", "hygiene", "maintenance", "safai", "gandagi", "सफाई"],
    "tickets_queue": ["ticket", "queue", "line", "entry fee", "online booking", "counter", "wait", "टिकट", "लाइन"],
    "guides_scams": ["guide", "scam", "tout", "hawker", "cheat", "overcharge", "audio guide", "गाइड", "ठगी"],
    "accessibility": ["wheelchair", "elderly", "senior", "stairs", "climb", "walk", "golf cart", "ramp", "kids", "बुजुर्ग", "सीढ़ियां"],
    "photography": ["photo", "camera", "sunrise", "sunset", "view", "instagram", "light", "फोटो", "कैमरा"],
    "value_for_money": ["worth", "price", "expensive", "cheap", "money", "paisa", "cost", "मेhenga", "पैसा"],
}

SEASON_KEYWORDS = {
    "winter": ["winter", "november", "december", "january", "february", "sardi", "ठंड"],
    "summer": ["summer", "march", "april", "may", "june", "hot", "heat", "garmi", "गर्मी"],
    "monsoon": ["monsoon", "rain", "july", "august", "september", "october", "barish", "बारिश"],
}

HINGLISH_MARKERS = {"kya", "hai", "hain", "kaisa", "kaisi", "bheed", "kitna", "kab", "jaana", "jana", "accha", "nahi", "bhai", "chahiye"}

SYSTEM_PROMPT = """You are a grounded Heritage Review Intelligence Assistant.
Answer ONLY using the provided visitor reviews. Follow every rule strictly:
1. Cite review IDs inline like [R1], [R2] for EVERY factual claim.
2. Report consensus honestly (e.g., "3 reviews mention long queues [R1][R3][R5], while 1 visitor noted fast online entry [R2]").
3. If fewer than 2 provided reviews genuinely support an answer to the question, respond ONLY with:
   "Insufficient visitor review evidence to answer this reliably."
4. Never invent ticket prices, timings, or facilities not explicitly stated in the reviews.
5. Reply in the same language/style as the user's question (English, Hindi, or Hinglish).
"""

COMPARE_SYSTEM_PROMPT = """You are a grounded Heritage Review Intelligence Assistant comparing two heritage sites.
Use ONLY the provided visitor reviews for Site A and Site B.
1. Cite review IDs inline ([R1], [R2], ...) for EVERY claim.
2. Structure the comparison clearly (key differences, pros/cons, and practical recommendation).
3. Explicitly note if one site has insufficient review evidence on a specific aspect.
4. Reply in the same language as the user's question.
"""


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(x, 20.0), -20.0)))


def recency_score(date_str: Optional[str]) -> float:
    """Exponential decay in (0, 1] based on review age."""
    if not date_str:
        return 0.5
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
        age_days = max(0.0, (datetime.now() - dt).days)
        lam = math.log(2) / config.RECENCY_HALF_LIFE_DAYS
        return math.exp(-lam * age_days)
    except ValueError:
        return 0.5


def analyze_query(query: str) -> Dict:
    lower = query.lower()
    detected_sites = [
        sid for sid, aliases in SITE_ALIASES.items() if any(a in lower for a in aliases)
    ]
    detected_aspects = [
        asp for asp, kws in ASPECT_KEYWORDS.items() if any(k in lower for k in kws)
    ]
    detected_season = next(
        (s for s, kws in SEASON_KEYWORDS.items() if any(k in lower for k in kws)), None
    )

    if re.search(r"[\u0900-\u097F]", query):
        lang = "hi"
    elif len(set(re.findall(r"[a-z]+", lower)) & HINGLISH_MARKERS) >= 2:
        lang = "hi-en"
    else:
        lang = "en"

    return {
        "site_ids": detected_sites,
        "aspects": detected_aspects,
        "season": detected_season,
        "language": lang,
    }


def verify_citations(answer: str, num_sources: int) -> Dict:
    cited = sorted({int(m) for m in re.findall(r"\[R(\d+)\]", answer)})
    valid = [c for c in cited if 1 <= c <= num_sources]
    invalid = [c for c in cited if c < 1 or c > num_sources]
    return {
        "cited_ids": [f"R{c}" for c in valid],
        "invalid_ids": [f"R{c}" for c in invalid],
        "citation_valid": len(invalid) == 0,
        "has_citations": len(valid) > 0,
    }


class HeritageRAGEngine:
    def __init__(self, load_reranker: bool = True):
        print(f"[RAG] Connecting to Qdrant: {config.QDRANT_URL}")
        self.client = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)

        print(f"[RAG] Loading dense model: {config.DENSE_MODEL}")
        self.dense_model = SentenceTransformer(config.DENSE_MODEL)
        self.dense_model.max_seq_length = 512

        print(f"[RAG] Loading sparse BM25 model: {config.SPARSE_MODEL}")
        self.sparse_model = SparseTextEmbedding(model_name=config.SPARSE_MODEL)

        self.reranker = None
        if load_reranker:
            print(f"[RAG] Loading reranker: {config.RERANKER_MODEL}")
            self.reranker = CrossEncoder(config.RERANKER_MODEL, max_length=512)

    def _build_filter(
        self,
        site_id: Optional[str] = None,
        aspect: Optional[str] = None,
        season: Optional[str] = None,
        min_year: Optional[int] = None,
    ) -> Optional[models.Filter]:
        must = []
        if site_id:
            must.append(models.FieldCondition(key="site_id", match=models.MatchValue(value=site_id)))
        if aspect:
            must.append(models.FieldCondition(key="mentioned_aspects", match=models.MatchValue(value=aspect)))
        if season:
            must.append(models.FieldCondition(key="season", match=models.MatchValue(value=season)))
        if min_year:
            must.append(models.FieldCondition(key="year", range=models.Range(gte=min_year)))
        return models.Filter(must=must) if must else None

    def retrieve(
        self,
        query: str,
        site_id: Optional[str] = None,
        aspect: Optional[str] = None,
        season: Optional[str] = None,
        min_year: Optional[int] = None,
        mode: str = "full",  # "full" | "naive" | "hybrid_no_rerank"
    ) -> Tuple[List[Dict], Dict]:
        q_info = analyze_query(query)
        eff_site = site_id or (q_info["site_ids"][0] if len(q_info["site_ids"]) == 1 else None)
        eff_aspect = aspect or (q_info["aspects"][0] if len(q_info["aspects"]) == 1 else None)
        eff_season = season or q_info["season"]

        dense_vec = self.dense_model.encode(query, normalize_embeddings=True).tolist()

        # --- Mode: Naive Dense-Only (for A/B Toggle & Ablation Stage A/B) ---
        if mode == "naive":
            res = self.client.query_points(
                collection_name=config.QDRANT_COLLECTION,
                query=dense_vec,
                using="dense",
                limit=config.TOP_K_FINAL,
                with_payload=True,
            )
            docs = [
                {**pt.payload, "retrieval_score": round(float(pt.score), 4), "final_score": round(float(pt.score), 4)}
                for pt in res.points
            ]
            return docs, q_info

        # --- Mode: Metadata-Filtered Hybrid Search (Dense + BM25 via RRF) ---
        sparse_raw = next(self.sparse_model.embed([query]))
        sparse_vec = models.SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )

        q_filter = self._build_filter(site_id=eff_site, aspect=eff_aspect, season=eff_season, min_year=min_year)
        candidates = self._hybrid_query(dense_vec, sparse_vec, q_filter, limit=config.TOP_K_INITIAL)

        # Graceful fallback: if strict aspect/season filter yields < 5 docs, relax to site-only filter
        if len(candidates) < 5 and (eff_aspect or eff_season):
            relaxed_filter = self._build_filter(site_id=eff_site, min_year=min_year)
            candidates = self._hybrid_query(dense_vec, sparse_vec, relaxed_filter, limit=config.TOP_K_INITIAL)

        if not candidates:
            return [], q_info

        if mode == "hybrid_no_rerank" or self.reranker is None:
            docs = [
                {**pt.payload, "retrieval_score": round(float(pt.score), 4), "final_score": round(float(pt.score), 4)}
                for pt in candidates[: config.TOP_K_FINAL]
            ]
            return docs, q_info

        # --- Rerank Top 30 -> Sigmoid -> Additive Recency Decay -> Top 6 ---
        pairs = [(query, pt.payload["text"]) for pt in candidates]
        raw_logits = self.reranker.predict(pairs)

        scored = []
        for pt, logit in zip(candidates, raw_logits):
            rel = sigmoid(float(logit))
            rec = recency_score(pt.payload.get("date"))
            blended = (1.0 - config.RECENCY_WEIGHT) * rel + config.RECENCY_WEIGHT * rec
            scored.append({
                **pt.payload,
                "rerank_sigmoid": round(rel, 4),
                "recency_score": round(rec, 4),
                "final_score": round(blended, 4),
            })

        scored.sort(key=lambda x: x["final_score"], reverse=True)
        # Pre-generation abstention filter: drop chunks below relevance floor
        qualified = [d for d in scored[: config.TOP_K_FINAL] if d["rerank_sigmoid"] >= config.ABSTENTION_SCORE_THRESHOLD]
        return qualified, q_info

    def _hybrid_query(self, dense_vec, sparse_vec, q_filter, limit: int):
        res = self.client.query_points(
            collection_name=config.QDRANT_COLLECTION,
            prefetch=[
                models.Prefetch(query=dense_vec, using="dense", filter=q_filter, limit=limit),
                models.Prefetch(query=sparse_vec, using="bm25", filter=q_filter, limit=limit),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return res.points

    def _format_context(self, docs: List[Dict], start_index: int = 1) -> str:
        lines = []
        for i, d in enumerate(docs, start=start_index):
            meta = f"Site: {d.get('site_name')} | Date: {d.get('date') or 'unknown'} | Rating: {d.get('rating') or 'N/A'}/5"
            lines.append(f"[R{i}] ({meta})\n{d['text']}")
        return "\n\n".join(lines)

    def _call_llm_stream(self, system_prompt: str, user_prompt: str) -> Generator[str, None, None]:
        if config.LLM_PROVIDER == "ollama":
            resp = requests.post(
                f"{config.OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": config.OLLAMA_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": True,
                    "options": {"temperature": 0.1},
                },
                stream=True,
                timeout=120,
            )
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line:
                    chunk = json.loads(line.decode("utf-8"))
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
        else:
            payload = {
                "model": config.OPENAI_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "stream": True,
            }
            headers = {"Authorization": f"Bearer {config.OPENAI_API_KEY}"}

            resp = None
            for attempt in range(5):
                resp = requests.post(
                    f"{config.OPENAI_BASE_URL}/chat/completions",
                    headers=headers,
                    json=payload,
                    stream=True,
                    timeout=120,
                )
                if resp.status_code != 429:
                    break
                wait = int(float(resp.headers.get("retry-after", 10))) + 2
                # Stop retrying if Groq indicates a daily quota cap rather than a per-minute window
                if wait > 120:
                    break
                print(f"[RATE LIMIT] 429 hit — sleeping {wait}s (attempt {attempt + 1}/5)...")
                time.sleep(wait)

            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                decoded = line.decode("utf-8")
                if decoded.startswith("data: "):
                    data_str = decoded[6:].strip()
                    if data_str == "[DONE]":
                        break
                    choices = json.loads(data_str).get("choices") or []
                    delta = (choices[0].get("delta") or {}).get("content") if choices else None
                    if delta:
                        yield delta
    def ask(
        self,
        query: str,
        site_id: Optional[str] = None,
        aspect: Optional[str] = None,
        season: Optional[str] = None,
        min_year: Optional[int] = None,
        mode: str = "full",
    ) -> Dict:
        docs, q_info = self.retrieve(query, site_id, aspect, season, min_year, mode=mode)

        # Hard pre-generation abstention gate (only in full mode)
        if mode == "full" and len(docs) < config.MIN_SUPPORTING_REVIEWS:
            return {
                "answer": "Insufficient visitor review evidence to answer this reliably.",
                "abstained": True,
                "mode": mode,
                "query_analysis": q_info,
                "sources": docs,
                "citation_check": {"cited_ids": [], "invalid_ids": [], "citation_valid": True, "has_citations": False},
            }

        context = self._format_context(docs)
        user_prompt = f"Visitor Reviews:\n{context}\n\nQuestion: {query}\nAnswer with inline [R#] citations:"
        answer = "".join(self._call_llm_stream(SYSTEM_PROMPT, user_prompt)).strip()

        return {
            "answer": answer,
            "abstained": "insufficient visitor review evidence" in answer.lower(),
            "mode": mode,
            "query_analysis": q_info,
            "sources": [{**d, "ref_id": f"R{i+1}"} for i, d in enumerate(docs)],
            "citation_check": verify_citations(answer, len(docs)),
        }

    def compare(self, site_a: str, site_b: str, query: str) -> Dict:
        docs_a, _ = self.retrieve(query, site_id=site_a, mode="full")
        docs_b, _ = self.retrieve(query, site_id=site_b, mode="full")
        all_docs = docs_a[:4] + docs_b[:4]

        if len(all_docs) < 2:
            return {
                "answer": "Insufficient visitor review evidence to compare these two sites on this question.",
                "abstained": True,
                "sources": [],
                "citation_check": {"cited_ids": [], "invalid_ids": [], "citation_valid": True, "has_citations": False},
            }

        ctx_a = self._format_context(docs_a[:4], start_index=1)
        ctx_b = self._format_context(docs_b[:4], start_index=len(docs_a[:4]) + 1)
        user_prompt = (
            f"=== Site A ({site_a}) Reviews ===\n{ctx_a}\n\n"
            f"=== Site B ({site_b}) Reviews ===\n{ctx_b}\n\n"
            f"Comparison Question: {query}\nAnswer with inline [R#] citations:"
        )
        answer = "".join(self._call_llm_stream(COMPARE_SYSTEM_PROMPT, user_prompt)).strip()

        return {
            "answer": answer,
            "abstained": False,
            "sources": [{**d, "ref_id": f"R{i+1}"} for i, d in enumerate(all_docs)],
            "citation_check": verify_citations(answer, len(all_docs)),
        }