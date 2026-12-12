import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

from qdrant_client import models

from backend import config
from backend.rag.engine import HeritageRAGEngine, SYSTEM_PROMPT, verify_citations

GOLD_PATH = Path("data/annotations/qa_gold_100.jsonl")
OUT_PATH = Path("eval/results/ablation_metrics.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Starter template (5 Amber Fort examples covering all 4 locked categories + Hinglish)
STARTER_GOLD = [
    {
        "qid": "Q001",
        "category": "aspect_factual",
        "language": "en",
        "site_id": "amber_fort",
        "query": "How are the guides and crowd at Amber Fort?",
        "reference_answer": "Local guides are available at the entrance (around Rs 400 official to Rs 1000-1500 local), though some visitors prefer self-guiding. Crowds can be heavy during peak hours.",
        "relevant_review_ids": [],  # Fill with exact review_ids from data/interim/reviews_clean.jsonl
        "unanswerable": False,
    },
    {
        "qid": "Q002",
        "category": "aspect_factual",
        "language": "hi-en",
        "site_id": "amber_fort",
        "query": "Amber Fort mein entry ticket aur queue ka kya scene hai?",
        "reference_answer": "Visitors mention ticket counters and queues can get busy; arriving early helps avoid long lines.",
        "relevant_review_ids": [],
        "unanswerable": False,
    },
    {
        "qid": "Q003",
        "category": "time_sensitive",
        "language": "en",
        "site_id": "amber_fort",
        "query": "What is the best time of day or season to visit Amber Fort to avoid heat and crowds?",
        "reference_answer": "Early morning visits and cooler winter months are recommended to beat both heat and peak crowds.",
        "relevant_review_ids": [],
        "unanswerable": False,
    },
    {
        "qid": "Q004",
        "category": "unanswerable",
        "language": "en",
        "site_id": "amber_fort",
        "query": "What is the exact ASI drone photography permit fee and approval timeline for Amber Fort?",
        "reference_answer": "Insufficient visitor review evidence to answer this reliably.",
        "relevant_review_ids": [],
        "unanswerable": True,
    },
    {
        "qid": "Q005",
        "category": "unanswerable",
        "language": "hi-en",
        "site_id": "amber_fort",
        "query": "Kya Amber Fort ke andar free public Wi-Fi aur overnight camping ki facility milti hai?",
        "reference_answer": "Insufficient visitor review evidence to answer this reliably.",
        "relevant_review_ids": [],
        "unanswerable": True,
    },
]

JUDGE_PROMPT = """You are a strict RAG faithfulness evaluator.
Given the Context (visitor reviews) and an Answer, score how strictly every factual claim in the Answer is supported by the Context.
Return ONLY a JSON object: {"faithfulness": <float 0.0 to 1.0>, "relevancy": <float 0.0 to 1.0>}.
If the answer abstains ("Insufficient visitor review evidence..."), return {"faithfulness": 1.0, "relevancy": 1.0} if the context genuinely lacks the answer, else {"faithfulness": 1.0, "relevancy": 0.0}.
"""


def write_starter_gold():
    GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with GOLD_PATH.open("w", encoding="utf-8") as f:
        for row in STARTER_GOLD:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[INIT] Created starter gold set ({len(STARTER_GOLD)} rows) -> {GOLD_PATH}")


def retrieve_stage(engine: HeritageRAGEngine, stage: str, item: Dict, raw_collection: str) -> List[Dict]:
    query = item["query"]
    site_id = item.get("site_id")

    if stage == "A_naive_raw":
        dense_vec = engine.dense_model.encode(query, normalize_embeddings=True).tolist()
        res = engine.client.query_points(
            collection_name=raw_collection,
            query=dense_vec,
            using="dense",
            limit=config.TOP_K_FINAL,
            with_payload=True,
        )
        return [{**pt.payload, "final_score": round(float(pt.score), 4)} for pt in res.points]

    if stage == "B_naive_clean":
        docs, _ = engine.retrieve(query, mode="naive")
        return docs

    if stage == "C_hybrid_no_filter":
        dense_vec = engine.dense_model.encode(query, normalize_embeddings=True).tolist()
        sparse_raw = next(engine.sparse_model.embed([query]))
        sparse_vec = models.SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )
        pts = engine._hybrid_query(dense_vec, sparse_vec, q_filter=None, limit=config.TOP_K_FINAL)
        return [{**pt.payload, "final_score": round(float(pt.score), 4)} for pt in pts]

    if stage == "D_hybrid_filtered":
        docs, _ = engine.retrieve(query, site_id=site_id, mode="hybrid_no_rerank")
        return docs

    if stage == "E_full_reranked":
        docs, _ = engine.retrieve(query, site_id=site_id, mode="full")
        return docs

    raise ValueError(f"Unknown stage: {stage}")


def compute_ir_metrics(retrieved_docs: List[Dict], relevant_ids: List[str]):
    if not relevant_ids:
        return None, None
    rel_set = set(relevant_ids)
    retrieved_ids = [d.get("parent_review_id") or d.get("review_id") for d in retrieved_docs]

    hits = sum(1 for rid in set(retrieved_ids) if rid in rel_set)
    recall = hits / len(rel_set)

    mrr = 0.0
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in rel_set:
            mrr = 1.0 / rank
            break
    return recall, mrr


def judge_answer(engine: HeritageRAGEngine, query: str, context: str, answer: str) -> Dict[str, float]:
    user_msg = f"Question: {query}\n\nContext:\n{context}\n\nAnswer:\n{answer}\n\nReturn JSON:"
    try:
        raw = "".join(engine._call_llm_stream(JUDGE_PROMPT, user_msg))
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        parsed = json.loads(match.group(0) if match else raw)
        return {
            "faithfulness": float(parsed.get("faithfulness", 0.0)),
            "relevancy": float(parsed.get("relevancy", 0.0)),
        }
    except Exception:
        return {"faithfulness": 0.0, "relevancy": 0.0}


def evaluate_stage(
    engine: HeritageRAGEngine,
    stage: str,
    gold: List[Dict],
    raw_collection: str,
    use_judge: bool,
    sleep_sec: float,
) -> Dict:
    recalls, mrrs, lat_ms = [], [], []
    faith_scores, rel_scores = [], []
    cit_valid_hits, cit_total = 0, 0
    abst_correct, abst_total = 0, 0

    for item in gold:
        t0 = time.perf_counter()
        docs = retrieve_stage(engine, stage, item, raw_collection)

        # Full system applies pre-generation abstention gate; earlier stages do not
        if stage == "E_full_reranked" and len(docs) < config.MIN_SUPPORTING_REVIEWS:
            answer = "Insufficient visitor review evidence to answer this reliably."
            abstained = True
            cit_check = {"citation_valid": True, "has_citations": False}
        else:
            context = engine._format_context(docs)
            user_prompt = f"Visitor Reviews:\n{context}\n\nQuestion: {item['query']}\nAnswer with inline [R#] citations:"
            answer = "".join(engine._call_llm_stream(SYSTEM_PROMPT, user_prompt)).strip()
            abstained = "insufficient visitor review evidence" in answer.lower()
            cit_check = verify_citations(answer, len(docs))

        elapsed = (time.perf_counter() - t0) * 1000.0
        lat_ms.append(elapsed)

        # Retrieval metrics (when relevant_review_ids are annotated)
        r_at_k, mrr = compute_ir_metrics(docs, item.get("relevant_review_ids") or [])
        if r_at_k is not None:
            recalls.append(r_at_k)
            mrrs.append(mrr)

        # Abstention accuracy across all questions
        abst_total += 1
        if abstained == bool(item.get("unanswerable", False)):
            abst_correct += 1

        # Citation validity on non-abstained answers
        if not abstained:
            cit_total += 1
            if cit_check["citation_valid"] and cit_check["has_citations"]:
                cit_valid_hits += 1

        if use_judge:
            scores = judge_answer(engine, item["query"], engine._format_context(docs), answer)
            faith_scores.append(scores["faithfulness"])
            rel_scores.append(scores["relevancy"])

        if sleep_sec > 0:
            time.sleep(sleep_sec)

    return {
        "stage": stage,
        "n_questions": len(gold),
        "recall_at_6": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "mrr_at_6": round(sum(mrrs) / len(mrrs), 4) if mrrs else None,
        "citation_validity": round(cit_valid_hits / cit_total, 4) if cit_total else None,
        "abstention_accuracy": round(abst_correct / abst_total, 4) if abst_total else None,
        "faithfulness": round(sum(faith_scores) / len(faith_scores), 4) if faith_scores else None,
        "answer_relevancy": round(sum(rel_scores) / len(rel_scores), 4) if rel_scores else None,
        "avg_latency_ms": round(sum(lat_ms) / len(lat_ms), 1) if lat_ms else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-starter", action="store_true", help="Create 5-question starter gold file")
    parser.add_argument("--raw-collection", type=str, default="heritage_reviews_raw")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM-as-a-judge scoring (faster)")
    parser.add_argument("--sleep", type=float, default=2.2, help="Pause between LLM calls (Groq 30 RPM safe)")
    args = parser.parse_args()

    if args.init_starter or not GOLD_PATH.exists():
        write_starter_gold()
        if args.init_starter:
            return

    gold = [json.loads(l) for l in GOLD_PATH.open("r", encoding="utf-8") if l.strip()]
    engine = HeritageRAGEngine(load_reranker=True)

    stages = ["B_naive_clean", "C_hybrid_no_filter", "D_hybrid_filtered", "E_full_reranked"]
    if engine.client.collection_exists(args.raw_collection):
        stages.insert(0, "A_naive_raw")
    else:
        print(f"[INFO] Skipping A_naive_raw (collection '{args.raw_collection}' not indexed yet).")

    results = []
    for st in stages:
        print(f"\n=== Running Ablation Stage: {st} ({len(gold)} questions) ===")
        res = evaluate_stage(engine, st, gold, args.raw_collection, not args.no_judge, args.sleep)
        results.append(res)
        print(json.dumps(res, indent=2))

    payload = {
        "gold_set_size": len(gold),
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": config.OPENAI_MODEL if config.LLM_PROVIDER == "openai_compat" else config.OLLAMA_MODEL,
        "stages": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved ablation results -> {OUT_PATH}")


if __name__ == "__main__":
    main()