import json
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend import config
from backend.rag.engine import (
    COMPARE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    HeritageRAGEngine,
    verify_citations,
)

ABSA_PATH = Path("data/processed/reviews_absa_llm.jsonl")
CLEAN_PATH = Path("data/interim/reviews_clean.jsonl")
RESULTS_DIR = Path("eval/results")

ASPECTS = [
    "crowd",
    "cleanliness_maintenance",
    "tickets_queue",
    "guides_scams",
    "accessibility",
    "photography",
    "value_for_money",
]

# Global app state populated on startup
state: Dict[str, Any] = {
    "engine": None,
    "reviews_by_id": {},
    "reviews_by_site": defaultdict(list),
    "site_meta": {},
}


def load_review_store():
    path = ABSA_PATH if ABSA_PATH.exists() else CLEAN_PATH
    state["reviews_by_id"].clear()
    state["reviews_by_site"].clear()
    state["site_meta"].clear()

    if not path.exists():
        print(f"[API] Warning: No review file found at {path}")
        return

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = rec["review_id"]
            sid = rec["site_id"]
            state["reviews_by_id"][rid] = rec
            state["reviews_by_site"][sid].append(rec)
            state["site_meta"][sid] = rec.get("site_name", sid.replace("_", " ").title())

    print(f"[API] Loaded {len(state['reviews_by_id'])} reviews across {len(state['site_meta'])} sites from {path}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_review_store()
    state["engine"] = HeritageRAGEngine(load_reranker=True)
    yield


app = FastAPI(
    title="Heritage Review Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Request Schemas ----------

class AskRequest(BaseModel):
    query: str
    site_id: Optional[str] = None
    aspect: Optional[str] = None
    season: Optional[str] = None
    min_year: Optional[int] = None
    mode: str = "full"          # "full" | "naive" | "hybrid_no_rerank"
    stream: bool = True


class CompareRequest(BaseModel):
    site_a: str
    site_b: str
    query: str
    stream: bool = False


def sse_event(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ---------- 1. GET /sites ----------

@app.get("/sites")
def list_sites():
    sites = []
    for sid, name in sorted(state["site_meta"].items()):
        revs = state["reviews_by_site"][sid]
        ratings = [r["rating"] for r in revs if r.get("rating") is not None]
        langs = dict(Counter(r.get("language", "unknown") for r in revs))
        sites.append({
            "site_id": sid,
            "site_name": name,
            "review_count": len(revs),
            "avg_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
            "languages": langs,
        })
    return {"sites": sites}


# ---------- 2. GET /sites/{site_id}/analytics ----------

@app.get("/sites/{site_id}/analytics")
def site_analytics(site_id: str):
    if site_id not in state["reviews_by_site"]:
        raise HTTPException(status_code=404, detail=f"Site '{site_id}' not found")

    revs = state["reviews_by_site"][site_id]
    ratings = [r["rating"] for r in revs if r.get("rating") is not None]

    # Aspect scorecard (counts & positive ratio per aspect)
    aspect_scores = {}
    for asp in ASPECTS:
        counts = Counter((r.get("aspects") or {}).get(asp, "not_mentioned") for r in revs)
        pos, neg, neu = counts["positive"], counts["negative"], counts["neutral"]
        mentioned = pos + neg + neu
        aspect_scores[asp] = {
            "positive": pos,
            "negative": neg,
            "neutral": neu,
            "mentioned": mentioned,
            "positive_pct": round((pos / mentioned) * 100, 1) if mentioned else None,
        }

    # Monthly / quarterly rating & volume trend
    by_month: Dict[str, List[float]] = defaultdict(list)
    for r in revs:
        d = r.get("date")
        if d and len(d) >= 7:
            ym = d[:7]
            if r.get("rating") is not None:
                by_month[ym].append(float(r["rating"]))

    trend = [
        {
            "month": ym,
            "review_count": len(vals),
            "avg_rating": round(sum(vals) / len(vals), 2),
        }
        for ym, vals in sorted(by_month.items())[-18:]
    ]

    # Top practical warnings (lowest-rated or negative-aspect reviews)
    warning_aspects = {"guides_scams", "crowd", "tickets_queue", "accessibility", "cleanliness_maintenance"}
    warnings = []
    for r in revs:
        neg_asps = [a for a, v in (r.get("aspects") or {}).items() if v == "negative" and a in warning_aspects]
        is_low_rating = (r.get("rating") is not None and r["rating"] <= 3)
        if neg_asps or is_low_rating:
            warnings.append({
                "review_id": r["review_id"],
                "date": r.get("date"),
                "rating": r.get("rating"),
                "negative_aspects": neg_asps,
                "snippet": (r.get("text_clean") or r.get("text_original", ""))[:220],
            })
    # Sort most recent warnings first
    warnings.sort(key=lambda x: x.get("date") or "", reverse=True)

    return {
        "site_id": site_id,
        "site_name": state["site_meta"][site_id],
        "review_count": len(revs),
        "avg_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
        "season_distribution": dict(Counter(r.get("season", "unknown") for r in revs)),
        "language_distribution": dict(Counter(r.get("language", "unknown") for r in revs)),
        "aspect_scorecard": aspect_scores,
        "trend": trend,
        "warnings": warnings[:6],
    }


# ---------- 3. POST /ask (Streaming SSE or JSON) ----------

@app.post("/ask")
def ask_question(req: AskRequest):
    engine: HeritageRAGEngine = state["engine"]

    if not req.stream:
        return engine.ask(
            query=req.query,
            site_id=req.site_id,
            aspect=req.aspect,
            season=req.season,
            min_year=req.min_year,
            mode=req.mode,
        )

    def event_generator():
        docs, q_info = engine.retrieve(
            query=req.query,
            site_id=req.site_id,
            aspect=req.aspect,
            season=req.season,
            min_year=req.min_year,
            mode=req.mode,
        )
        numbered_sources = [{**d, "ref_id": f"R{i+1}"} for i, d in enumerate(docs)]

        yield sse_event("sources", {
            "mode": req.mode,
            "query_analysis": q_info,
            "sources": numbered_sources,
        })

        # Pre-generation abstention gate
        if req.mode == "full" and len(docs) < config.MIN_SUPPORTING_REVIEWS:
            msg = "Insufficient visitor review evidence to answer this reliably."
            yield sse_event("token", {"text": msg})
            yield sse_event("verification", {
                "abstained": True,
                "cited_ids": [],
                "invalid_ids": [],
                "citation_valid": True,
                "has_citations": False,
            })
            yield sse_event("done", {"status": "ok"})
            return

        context = engine._format_context(docs)
        user_prompt = f"Visitor Reviews:\n{context}\n\nQuestion: {req.query}\nAnswer with inline [R#] citations:"

        full_answer = []
        for token in engine._call_llm_stream(SYSTEM_PROMPT, user_prompt):
            full_answer.append(token)
            yield sse_event("token", {"text": token})

        answer_text = "".join(full_answer).strip()
        check = verify_citations(answer_text, len(docs))
        check["abstained"] = "insufficient visitor review evidence" in answer_text.lower()
        yield sse_event("verification", check)
        yield sse_event("done", {"status": "ok"})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ---------- 4. POST /compare ----------

@app.post("/compare")
def compare_sites(req: CompareRequest):
    engine: HeritageRAGEngine = state["engine"]
    if not req.stream:
        return engine.compare(req.site_a, req.site_b, req.query)

    def event_generator():
        docs_a, _ = engine.retrieve(req.query, site_id=req.site_a, mode="full")
        docs_b, _ = engine.retrieve(req.query, site_id=req.site_b, mode="full")
        all_docs = docs_a[:4] + docs_b[:4]
        numbered = [{**d, "ref_id": f"R{i+1}"} for i, d in enumerate(all_docs)]

        yield sse_event("sources", {"sources": numbered})

        if len(all_docs) < 2:
            msg = "Insufficient visitor review evidence to compare these two sites on this question."
            yield sse_event("token", {"text": msg})
            yield sse_event("verification", {"abstained": True, "cited_ids": [], "invalid_ids": [], "citation_valid": True})
            yield sse_event("done", {"status": "ok"})
            return

        ctx_a = engine._format_context(docs_a[:4], start_index=1)
        ctx_b = engine._format_context(docs_b[:4], start_index=len(docs_a[:4]) + 1)
        user_prompt = (
            f"=== Site A ({req.site_a}) Reviews ===\n{ctx_a}\n\n"
            f"=== Site B ({req.site_b}) Reviews ===\n{ctx_b}\n\n"
            f"Comparison Question: {req.query}\nAnswer with inline [R#] citations:"
        )

        full_answer = []
        for token in engine._call_llm_stream(COMPARE_SYSTEM_PROMPT, user_prompt):
            full_answer.append(token)
            yield sse_event("token", {"text": token})

        check = verify_citations("".join(full_answer).strip(), len(all_docs))
        check["abstained"] = False
        yield sse_event("verification", check)
        yield sse_event("done", {"status": "ok"})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ---------- 5. GET /reviews/{review_id} ----------

@app.get("/reviews/{review_id}")
def get_review(review_id: str):
    rec = state["reviews_by_id"].get(review_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Review '{review_id}' not found")
    return rec


# ---------- 6. GET /metrics (Feeds Screen 5: Pipeline & Results) ----------

@app.get("/metrics")
def get_metrics():
    def read_json(filename: str):
        p = RESULTS_DIR / filename
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    return {
        "funnel": read_json("funnel_stats.json"),
        "spam_classifier": read_json("spam_metrics.json"),
        "absa": read_json("absa_metrics.json"),
        "ablation": read_json("ablation_metrics.json"),
    }


@app.get("/health")
def health():
    return {"status": "ok", "llm_provider": config.LLM_PROVIDER, "reviews_loaded": len(state["reviews_by_id"])}