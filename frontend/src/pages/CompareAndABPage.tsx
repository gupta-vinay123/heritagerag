import { useState } from "react";
import { Loader2, ArrowLeftRight, Split } from "lucide-react";
import {
  streamSSE,
  type CitationCheck,
  type SiteSummary,
  type SourceReview,
} from "../lib/api";
import {
  CitationText,
  ReviewDrawer,
  VerificationBadge,
} from "../components/CitationText";

export function ComparePage({ sites }: { sites: SiteSummary[] }) {
  const [siteA, setSiteA] = useState(sites[0]?.site_id || "");
  const [siteB, setSiteB] = useState(sites[1]?.site_id || sites[0]?.site_id || "");
  const [query, setQuery] = useState("Compare crowds, guides, and ease of walking for families.");
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState<SourceReview[]>([]);
  const [check, setCheck] = useState<CitationCheck | null>(null);
  const [loading, setLoading] = useState(false);
  const [activeSource, setActiveSource] = useState<SourceReview | null>(null);

  async function runCompare(e: React.FormEvent) {
    e.preventDefault();
    if (!siteA || !siteB || !query.trim() || loading) return;
    setLoading(true);
    setAnswer("");
    setSources([]);
    setCheck(null);

    await streamSSE(
      "/compare",
      { site_a: siteA, site_b: siteB, query },
      {
        onSources: ({ sources: s }) => setSources(s),
        onToken: (t) => setAnswer((prev) => prev + t),
        onVerification: (c) => setCheck(c),
        onDone: () => setLoading(false),
        onError: (err) => {
          setAnswer(`Error: ${err}`);
          setLoading(false);
        },
      }
    );
    setLoading(false);
  }

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-xl font-bold text-slate-900">Compare Two Heritage Sites</h2>
        <p className="text-sm text-slate-500">
          Runs separate per-site hybrid retrieval and synthesizes a grounded comparison.
        </p>
      </div>

      <form onSubmit={runCompare} className="rounded-2xl border bg-white p-5 shadow-sm space-y-4">
        <div className="grid gap-3 sm:grid-cols-2">
          <select
            value={siteA}
            onChange={(e) => setSiteA(e.target.value)}
            className="rounded-xl border px-3 py-2 text-sm"
          >
            {sites.map((s) => (
              <option key={s.site_id} value={s.site_id}>{s.site_name}</option>
            ))}
          </select>
          <select
            value={siteB}
            onChange={(e) => setSiteB(e.target.value)}
            className="rounded-xl border px-3 py-2 text-sm"
          >
            {sites.map((s) => (
              <option key={s.site_id} value={s.site_id}>{s.site_name}</option>
            ))}
          </select>
        </div>
        <div className="flex gap-2">
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="flex-1 rounded-xl border px-4 py-2 text-sm"
          />
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-xl bg-amber-600 px-4 py-2 text-sm font-semibold text-white hover:bg-amber-700 disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <ArrowLeftRight className="h-4 w-4" />}
            Compare
          </button>
        </div>
      </form>

      {(answer || loading) && (
        <div className="rounded-2xl border bg-white p-5 shadow-sm">
          <CitationText text={answer || "Retrieving reviews..."} sources={sources} onSelectSource={setActiveSource} />
          {check && (
            <div className="mt-4 border-t pt-3">
              <VerificationBadge
                abstained={check.abstained}
                citationValid={check.citation_valid}
                citedCount={check.cited_ids.length}
              />
            </div>
          )}
        </div>
      )}

      <ReviewDrawer source={activeSource} onClose={() => setActiveSource(null)} />
    </div>
  );
}

interface ABState {
  answer: string;
  sources: SourceReview[];
  check: CitationCheck | null;
  latencyMs: number | null;
  loading: boolean;
}

const emptyAB = (): ABState => ({
  answer: "",
  sources: [],
  check: null,
  latencyMs: null,
  loading: false,
});

export function ABComparePage() {
  const [query, setQuery] = useState("What is the exact ASI drone photography permit fee at Amber Fort?");
  const [naive, setNaive] = useState<ABState>(emptyAB);
  const [full, setFull] = useState<ABState>(emptyAB);
  const [activeSource, setActiveSource] = useState<SourceReview | null>(null);

  async function runOne(mode: "naive" | "full", setter: React.Dispatch<React.SetStateAction<ABState>>) {
    const t0 = performance.now();
    setter({ ...emptyAB(), loading: true });
    await streamSSE(
      "/ask",
      { query, mode },
      {
        onSources: ({ sources }) => setter((p) => ({ ...p, sources })),
        onToken: (tok) => setter((p) => ({ ...p, answer: p.answer + tok })),
        onVerification: (check) => setter((p) => ({ ...p, check })),
        onDone: () =>
          setter((p) => ({ ...p, loading: false, latencyMs: Math.round(performance.now() - t0) })),
        onError: (err) => setter((p) => ({ ...p, answer: `Error: ${err}`, loading: false })),
      }
    );
  }

  function handleRun(e: React.FormEvent) {
    e.preventDefault();
    if (!query.trim()) return;
    runOne("naive", setNaive);
    runOne("full", setFull);
  }

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-xl font-bold text-slate-900">A/B Live Demo: Naive RAG vs. Full System</h2>
        <p className="text-sm text-slate-500">
          Run the exact same question side-by-side to compare Dense-Only Naive RAG against Hybrid + Metadata Filter + Reranker + Abstention Gate.
        </p>
      </div>

      <form onSubmit={handleRun} className="flex gap-2 rounded-2xl border bg-white p-4 shadow-sm">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          className="flex-1 rounded-xl border px-4 py-2 text-sm"
        />
        <button
          type="submit"
          disabled={naive.loading || full.loading}
          className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
        >
          <Split className="h-4 w-4" /> Run A/B
        </button>
      </form>

      <div className="grid gap-5 lg:grid-cols-2">
        {[
          { title: "Baseline A: Naive Dense RAG", state: naive, accent: "border-slate-300" },
          { title: "Full System E: Hybrid + Reranker + Abstention", state: full, accent: "border-amber-400" },
        ].map(({ title, state, accent }) => (
          <div key={title} className={`rounded-2xl border-2 ${accent} bg-white p-5 shadow-sm`}>
            <div className="flex items-center justify-between border-b pb-3">
              <h3 className="text-sm font-bold text-slate-900">{title}</h3>
              {state.latencyMs != null && (
                <span className="text-xs text-slate-500">{state.latencyMs} ms</span>
              )}
            </div>
            <div className="mt-4 min-h-32 text-sm">
              {state.loading && !state.answer ? (
                <p className="text-slate-400">Running retrieval & generation...</p>
              ) : (
                <CitationText
                  text={state.answer || "Submit a query above."}
                  sources={state.sources}
                  onSelectSource={setActiveSource}
                />
              )}
            </div>
            {state.check && (
              <div className="mt-4 border-t pt-3">
                <VerificationBadge
                  abstained={state.check.abstained}
                  citationValid={state.check.citation_valid}
                  citedCount={state.check.cited_ids.length}
                />
              </div>
            )}
          </div>
        ))}
      </div>

      <ReviewDrawer source={activeSource} onClose={() => setActiveSource(null)} />
    </div>
  );
}