export const API_BASE =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

export interface SiteSummary {
  site_id: string;
  site_name: string;
  review_count: number;
  avg_rating: number | null;
  languages: Record<string, number>;
}

export interface AspectStat {
  positive: number;
  negative: number;
  neutral: number;
  mentioned: number;
  positive_pct: number | null;
}

export interface SiteAnalytics {
  site_id: string;
  site_name: string;
  review_count: number;
  avg_rating: number | null;
  season_distribution: Record<string, number>;
  language_distribution: Record<string, number>;
  aspect_scorecard: Record<string, AspectStat>;
  trend: { month: string; review_count: number; avg_rating: number }[];
  warnings: {
    review_id: string;
    date: string | null;
    rating: number | null;
    negative_aspects: string[];
    snippet: string;
  }[];
}

export interface SourceReview {
  ref_id: string;
  parent_review_id: string;
  site_id: string;
  site_name: string;
  text: string;
  date?: string | null;
  rating?: number | null;
  season?: string;
  language?: string;
  rerank_sigmoid?: number;
  final_score?: number;
  aspects?: Record<string, string>;
}

export interface CitationCheck {
  abstained?: boolean;
  cited_ids: string[];
  invalid_ids: string[];
  citation_valid: boolean;
  has_citations?: boolean;
}

export interface AskPayload {
  query: string;
  site_id?: string | null;
  aspect?: string | null;
  season?: string | null;
  min_year?: number | null;
  mode?: "full" | "naive" | "hybrid_no_rerank";
  stream?: boolean;
}

export interface MetricsResponse {
  funnel: {
    stages: { stage: string; total: number; by_site: Record<string, number> }[];
    final_language_dist?: Record<string, number>;
    final_season_dist?: Record<string, number>;
  } | null;
  spam_classifier: {
    n_labeled: number;
    precision: number;
    recall: number;
    f1: number;
  } | null;
  absa: Record<string, any> | null;
  ablation: {
    gold_set_size: number;
    llm_provider: string;
    llm_model: string;
    stages: {
      stage: string;
      n_questions: number;
      recall_at_6: number | null;
      mrr_at_6: number | null;
      citation_validity: number | null;
      abstention_accuracy: number | null;
      faithfulness: number | null;
      answer_relevancy: number | null;
      avg_latency_ms: number | null;
    }[];
  } | null;
}

export async function fetchSites(): Promise<SiteSummary[]> {
  const res = await fetch(`${API_BASE}/sites`);
  if (!res.ok) throw new Error("Failed to fetch sites");
  const data = await res.json();
  return data.sites;
}

export async function fetchSiteAnalytics(siteId: string): Promise<SiteAnalytics> {
  const res = await fetch(`${API_BASE}/sites/${siteId}/analytics`);
  if (!res.ok) throw new Error("Failed to fetch site analytics");
  return res.json();
}

export async function fetchReviewById(reviewId: string): Promise<any> {
  const res = await fetch(`${API_BASE}/reviews/${reviewId}`);
  if (!res.ok) throw new Error("Failed to fetch review");
  return res.json();
}

export async function fetchMetrics(): Promise<MetricsResponse> {
  const res = await fetch(`${API_BASE}/metrics`);
  if (!res.ok) throw new Error("Failed to fetch metrics");
  return res.json();
}

/**
 * Generic POST SSE consumer for both /ask and /compare.
 */
export async function streamSSE(
  endpoint: "/ask" | "/compare",
  body: Record<string, any>,
  handlers: {
    onSources?: (payload: { sources: SourceReview[]; query_analysis?: any; mode?: string }) => void;
    onToken?: (text: string) => void;
    onVerification?: (check: CitationCheck) => void;
    onDone?: () => void;
    onError?: (err: string) => void;
  }
) {
  try {
    const res = await fetch(`${API_BASE}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, stream: true }),
    });
    if (!res.ok || !res.body) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        let eventName = "message";
        let dataStr = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          if (line.startsWith("data:")) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        const parsed = JSON.parse(dataStr);

        if (eventName === "sources") handlers.onSources?.(parsed);
        else if (eventName === "token") handlers.onToken?.(parsed.text || "");
        else if (eventName === "verification") handlers.onVerification?.(parsed);
        else if (eventName === "done") handlers.onDone?.();
      }
    }
  } catch (e: any) {
    handlers.onError?.(e?.message || "Streaming error");
  }
}