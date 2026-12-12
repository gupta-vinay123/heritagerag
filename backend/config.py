import os
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "heritage_reviews")

DENSE_MODEL = os.getenv("DENSE_MODEL", "BAAI/bge-m3")
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
# Swap to "BAAI/bge-reranker-base" if laptop RAM gets tight with both models loaded
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()  # "ollama" | "openai_compat"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "llama-3.1-8b-instant")

# Retrieval & Abstention thresholds
TOP_K_INITIAL = 30
TOP_K_FINAL = 6
ABSTENTION_SCORE_THRESHOLD = 0.35   # Sigmoid reranker score floor
MIN_SUPPORTING_REVIEWS = 2
RECENCY_WEIGHT = 0.15               # 85% reranker relevance + 15% recency
RECENCY_HALF_LIFE_DAYS = 365.0      # Score decays to 0.5 after 1 year