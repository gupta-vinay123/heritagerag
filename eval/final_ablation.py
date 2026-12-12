import json
from pathlib import Path
from backend import config
from backend.rag.engine import HeritageRAGEngine
from eval.run_ablation import GOLD_PATH, evaluate_stage

OUT_PATH = Path("eval/results/ablation_metrics.json")

DONE_STAGES = [
    {
        "stage": "B_naive_clean",
        "n_questions": 20,
        "recall_at_6": 0.1458,
        "mrr_at_6": 0.3396,
        "citation_validity": 0.7333,
        "abstention_accuracy": 0.75,
        "faithfulness": 0.92,
        "answer_relevancy": 0.9625,
        "avg_latency_ms": 6948.5,
    },
    {
        "stage": "C_hybrid_no_filter",
        "n_questions": 20,
        "recall_at_6": 0.1979,
        "mrr_at_6": 0.3427,
        "citation_validity": 0.8571,
        "abstention_accuracy": 0.7,
        "faithfulness": 0.9575,
        "answer_relevancy": 0.94,
        "avg_latency_ms": 8935.6,
    },
]


def main():
    gold = [json.loads(l) for l in GOLD_PATH.open("r", encoding="utf-8") if l.strip()]
    engine = HeritageRAGEngine()

    stages = list(DONE_STAGES)
    for st in ["D_hybrid_filtered", "E_full_reranked"]:
        print(f"\n=== Running Ablation Stage: {st} ({len(gold)} questions) ===")
        res = evaluate_stage(engine, st, gold, "heritage_reviews_raw", True, 5.0)
        print(json.dumps(res, indent=2))
        stages.append(res)

    payload = {
        "gold_set_size": len(gold),
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": config.LLM_MODEL,
        "stages": stages,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved complete 4-stage ablation -> {OUT_PATH}")


if __name__ == "__main__":
    main()