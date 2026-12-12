# Heritage RAG

Aspect-based sentiment and retrieval-augmented generation (ABSA + Hybrid RAG) for heritage site reviews and visitor insights.

## Structure

- `data/` — Raw, interim, processed datasets, and gold annotations
- `pipeline/` — Data collection, 5-stage filtering, ABSA labeling/training, and Qdrant indexing
- `backend/` — FastAPI server with SSE streaming, hybrid retrieval, reranking, recency decay, abstention, and citation checks
- `eval/` — Ablation benchmark (`A -> B -> C -> D -> E`) and metrics output
- `frontend/` — Vite + React + TypeScript + Tailwind + Recharts UI

## Quickstart

1. Copy `.env.example` to `.env` and adjust settings.
2. Start Qdrant:
   ```bash
   docker compose up -d
   ```
3. Install Python dependencies and start the backend:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn backend.main:app --reload
   ```
4. Start the frontend:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
