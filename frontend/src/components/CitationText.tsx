import { useQuery } from "@tanstack/react-query";
import { X, Star, Calendar, ShieldCheck, AlertTriangle } from "lucide-react";
import { fetchReviewById, type SourceReview } from "../lib/api";

export function CitationText({
  text,
  sources,
  onSelectSource,
}: {
  text: string;
  sources: SourceReview[];
  onSelectSource: (src: SourceReview) => void;
}) {
  const sourceMap = new Map(sources.map((s) => [s.ref_id, s]));
  const parts = text.split(/(\[R\d+\])/g);

  return (
    <div className="whitespace-pre-wrap leading-relaxed text-slate-800">
      {parts.map((part, idx) => {
        const match = part.match(/^\[(R\d+)\]$/);
        if (match) {
          const refId = match[1];
          const src = sourceMap.get(refId);
          return (
            <button
              key={idx}
              type="button"
              disabled={!src}
              onClick={() => src && onSelectSource(src)}
              className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 text-xs font-semibold transition ${
                src
                  ? "bg-amber-100 text-amber-900 hover:bg-amber-200 cursor-pointer"
                  : "bg-red-100 text-red-700 cursor-not-allowed"
              }`}
              title={src ? `${src.site_name} (${src.date || "date N/A"})` : "Unverified citation"}
            >
              {refId}
            </button>
          );
        }
        return <span key={idx}>{part}</span>;
      })}
    </div>
  );
}

export function ReviewDrawer({
  source,
  onClose,
}: {
  source: SourceReview | null;
  onClose: () => void;
}) {
  const { data: fullReview, isLoading } = useQuery({
    queryKey: ["review", source?.parent_review_id],
    queryFn: () => fetchReviewById(source!.parent_review_id),
    enabled: Boolean(source?.parent_review_id),
  });

  if (!source) return null;
  const aspects: Record<string, string> = fullReview?.aspects || source.aspects || {};

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/40">
      <div className="flex h-full w-full max-w-md flex-col bg-white p-6 shadow-2xl overflow-y-auto">
        <div className="flex items-start justify-between border-b pb-4">
          <div>
            <span className="rounded bg-amber-100 px-2 py-0.5 text-xs font-bold text-amber-900">
              {source.ref_id}
            </span>
            <h3 className="mt-1 text-lg font-bold text-slate-900">{source.site_name}</h3>
            <p className="text-xs text-slate-500">ID: {source.parent_review_id}</p>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-4 flex flex-wrap gap-3 text-xs text-slate-600">
          {source.rating != null && (
            <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-1 font-medium">
              <Star className="h-3.5 w-3.5 fill-amber-400 text-amber-400" />
              {source.rating} / 5
            </span>
          )}
          <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-1">
            <Calendar className="h-3.5 w-3.5" />
            {source.date || "Date N/A"} ({source.season || "unknown"})
          </span>
          {source.rerank_sigmoid != null && (
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-1 text-emerald-700 font-medium">
              <ShieldCheck className="h-3.5 w-3.5" />
              Relevance: {(source.rerank_sigmoid * 100).toFixed(0)}%
            </span>
          )}
        </div>

        <div className="mt-5">
          <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Retrieved Passage
          </h4>
          <p className="mt-2 rounded-lg bg-amber-50/70 p-3 text-sm leading-relaxed text-slate-800 border border-amber-100">
            {source.text}
          </p>
        </div>

        <div className="mt-5">
          <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Full Original Review
          </h4>
          {isLoading ? (
            <p className="mt-2 text-sm text-slate-400">Loading full review...</p>
          ) : (
            <p className="mt-2 rounded-lg bg-slate-50 p-3 text-sm leading-relaxed text-slate-700">
              {fullReview?.text_original || source.text}
            </p>
          )}
        </div>

        {Object.keys(aspects).length > 0 && (
          <div className="mt-5">
            <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              ABSA Labels
            </h4>
            <div className="mt-2 flex flex-wrap gap-2">
              {Object.entries(aspects)
                .filter(([, v]) => v !== "not_mentioned")
                .map(([k, v]) => (
                  <span
                    key={k}
                    className={`rounded-full px-2.5 py-1 text-xs font-medium ${
                      v === "positive"
                        ? "bg-emerald-100 text-emerald-800"
                        : v === "negative"
                        ? "bg-rose-100 text-rose-800"
                        : "bg-slate-100 text-slate-700"
                    }`}
                  >
                    {k.replace(/_/g, " ")}: {v}
                  </span>
                ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export function VerificationBadge({
  abstained,
  citationValid,
  citedCount,
}: {
  abstained?: boolean;
  citationValid?: boolean;
  citedCount: number;
}) {
  if (abstained) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-medium text-amber-800">
        <AlertTriangle className="h-3.5 w-3.5" /> Abstained (Insufficient Evidence)
      </span>
    );
  }
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ${
        citationValid
          ? "bg-emerald-100 text-emerald-800"
          : "bg-rose-100 text-rose-800"
      }`}
    >
      <ShieldCheck className="h-3.5 w-3.5" />
      {citationValid ? `Verified (${citedCount} citations)` : "Invalid citation detected"}
    </span>
  );
}