import { useQuery } from "@tanstack/react-query";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import { Star, AlertTriangle, ArrowLeft, MessageSquare } from "lucide-react";
import { fetchSiteAnalytics, type SiteSummary } from "../lib/api";
import { ChatPage } from "./ChatPage";

export function ExplorePage({
  sites,
  onSelectSite,
}: {
  sites: SiteSummary[];
  onSelectSite: (siteId: string) => void;
}) {
  return (
    <div>
      <h2 className="text-xl font-bold text-slate-900">Explore Heritage Sites</h2>
      <p className="text-sm text-slate-500">
        Select a monument to inspect aspect scorecards, rating trends, and visitor warnings.
      </p>

      <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {sites.map((site) => (
          <button
            key={site.site_id}
            onClick={() => onSelectSite(site.site_id)}
            className="rounded-2xl border bg-white p-5 text-left shadow-sm transition hover:border-amber-400 hover:shadow-md"
          >
            <div className="flex items-start justify-between">
              <h3 className="text-base font-bold text-slate-900">{site.site_name}</h3>
              {site.avg_rating != null && (
                <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-bold text-amber-800">
                  <Star className="h-3.5 w-3.5 fill-amber-400 text-amber-400" />
                  {site.avg_rating}
                </span>
              )}
            </div>
            <p className="mt-2 text-xs text-slate-500">
              {site.review_count} verified clean reviews
            </p>
            <div className="mt-3 flex flex-wrap gap-1.5">
              {Object.entries(site.languages).map(([lang, count]) => (
                <span
                  key={lang}
                  className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600"
                >
                  {lang}: {count}
                </span>
              ))}
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}

export function SiteDetailPage({
  siteId,
  sites,
  onBack,
}: {
  siteId: string;
  sites: SiteSummary[];
  onBack: () => void;
}) {
  const { data, isLoading, error } = useQuery({
    queryKey: ["site-analytics", siteId],
    queryFn: () => fetchSiteAnalytics(siteId),
  });

  if (isLoading) return <p className="text-sm text-slate-500">Loading analytics...</p>;
  if (error || !data) return <p className="text-sm text-rose-600">Failed to load site analytics.</p>;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <button
            onClick={onBack}
            className="rounded-lg border bg-white p-2 hover:bg-slate-50"
          >
            <ArrowLeft className="h-4 w-4" />
          </button>
          <div>
            <h2 className="text-2xl font-bold text-slate-900">{data.site_name}</h2>
            <p className="text-xs text-slate-500">
              {data.review_count} clean reviews · Avg rating {data.avg_rating ?? "N/A"} / 5
            </p>
          </div>
        </div>
      </div>

      {/* Aspect Scorecard */}
      <div className="rounded-2xl border bg-white p-5 shadow-sm">
        <h3 className="text-sm font-bold text-slate-800">Aspect-Based Sentiment Scorecard</h3>
        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {Object.entries(data.aspect_scorecard).map(([asp, st]) => (
            <div key={asp} className="rounded-xl border bg-slate-50 p-3">
              <div className="text-xs font-semibold capitalize text-slate-700">
                {asp.replace(/_/g, " ")}
              </div>
              <div className="mt-1 text-xl font-bold text-slate-900">
                {st.positive_pct != null ? `${st.positive_pct}%` : "—"}
                <span className="ml-1 text-xs font-normal text-slate-500">positive</span>
              </div>
              <div className="mt-1 text-[11px] text-slate-500">
                +{st.positive} / -{st.negative} / ~{st.neutral} ({st.mentioned} mentions)
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Trend Chart + Warnings */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border bg-white p-5 shadow-sm">
          <h3 className="text-sm font-bold text-slate-800">Rating Trend Over Time</h3>
          <div className="mt-4 h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.trend}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="month" tick={{ fontSize: 11 }} />
                <YAxis domain={[1, 5]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Line
                  type="monotone"
                  dataKey="avg_rating"
                  stroke="#d97706"
                  strokeWidth={2.5}
                  dot={{ r: 3 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border bg-white p-5 shadow-sm">
          <h3 className="flex items-center gap-1.5 text-sm font-bold text-slate-800">
            <AlertTriangle className="h-4 w-4 text-rose-500" /> Recent Practical Warnings
          </h3>
          <div className="mt-3 space-y-2.5 max-h-60 overflow-y-auto">
            {data.warnings.length === 0 ? (
              <p className="text-xs text-slate-400">No negative warnings logged yet.</p>
            ) : (
              data.warnings.map((w) => (
                <div key={w.review_id} className="rounded-xl border border-rose-100 bg-rose-50/50 p-3">
                  <div className="flex justify-between text-[11px] text-slate-500">
                    <span>{w.date || "Recent"}</span>
                    <span>Rating: {w.rating ?? "N/A"}/5</span>
                  </div>
                  <p className="mt-1 text-xs text-slate-700">{w.snippet}...</p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Embedded Site Chat */}
      <div>
        <h3 className="mb-2 flex items-center gap-1.5 text-sm font-bold text-slate-800">
          <MessageSquare className="h-4 w-4 text-amber-600" /> Ask About {data.site_name}
        </h3>
        <ChatPage sites={sites} initialSiteId={siteId} />
      </div>
    </div>
  );
}