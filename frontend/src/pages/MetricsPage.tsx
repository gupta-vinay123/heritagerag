import { useQuery } from "@tanstack/react-query";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from "recharts";
import { fetchMetrics } from "../lib/api";

export function MetricsPage() {
  const { data, isLoading, error } = useQuery({
    queryKey: ["metrics"],
    queryFn: fetchMetrics,
  });

  if (isLoading) return <p className="text-sm text-slate-500">Loading pipeline metrics...</p>;
  if (error || !data) return <p className="text-sm text-rose-600">Failed to load /metrics.</p>;

  const funnelData =
    data.funnel?.stages.map((s) => ({
      stage: s.stage.replace(/^\d+_/, "").replace(/_/g, " "),
      remaining: s.total,
    })) || [];

  const ablationRows = data.ablation?.stages || [];

  const absa = data.absa as Record<string, any> | null | undefined;
  const absaChartData = absa?.per_aspect
    ? Object.entries(absa.per_aspect).map(([aspect, scores]: [string, any]) => ({
        aspect: aspect.replace(/_/g, " "),
        macro_f1: scores.macro_f1,
        cohen_kappa: scores.cohen_kappa,
      }))
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-slate-900">Pipeline & Evaluation Results</h2>
        <p className="text-sm text-slate-500">
          Loaded directly from your verified experiment outputs in <code>eval/results/</code>.
        </p>
      </div>

      {/* Data Filtering Funnel */}
      <div className="rounded-2xl border bg-white p-5 shadow-sm">
        <h3 className="text-sm font-bold text-slate-800">5-Stage Data Filtering Funnel</h3>
        <div className="mt-4 h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={funnelData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="stage" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Bar dataKey="remaining" fill="#d97706" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* RAG Ablation Table + Chart */}
      <div className="rounded-2xl border bg-white p-5 shadow-sm">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-bold text-slate-800">RAG Ablation Study</h3>
          {data.ablation && (
            <span className="text-xs text-slate-500">
              Gold set: {data.ablation.gold_set_size} Qs · Model: {data.ablation.llm_model}
            </span>
          )}
        </div>

        {ablationRows.length === 0 ? (
          <p className="mt-3 text-xs text-slate-400">Run eval/run_ablation.py to populate results.</p>
        ) : (
          <>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b bg-slate-50 text-slate-600">
                  <tr>
                    <th className="p-2.5">Stage</th>
                    <th className="p-2.5">Recall@6</th>
                    <th className="p-2.5">MRR@6</th>
                    <th className="p-2.5">Citation Validity</th>
                    <th className="p-2.5">Abstention Acc.</th>
                    <th className="p-2.5">Faithfulness</th>
                    <th className="p-2.5">Avg Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {ablationRows.map((row) => (
                    <tr key={row.stage} className="hover:bg-slate-50">
                      <td className="p-2.5 font-semibold text-slate-800">{row.stage}</td>
                      <td className="p-2.5">{row.recall_at_6 ?? "—"}</td>
                      <td className="p-2.5">{row.mrr_at_6 ?? "—"}</td>
                      <td className="p-2.5">{row.citation_validity ?? "—"}</td>
                      <td className="p-2.5">{row.abstention_accuracy ?? "—"}</td>
                      <td className="p-2.5">{row.faithfulness ?? "—"}</td>
                      <td className="p-2.5">
                        {row.avg_latency_ms != null ? `${row.avg_latency_ms} ms` : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-6 h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ablationRows}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="stage" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="citation_validity" name="Citation Validity" fill="#0ea5e9" />
                  <Bar dataKey="abstention_accuracy" name="Abstention Acc." fill="#10b981" />
                  <Bar dataKey="faithfulness" name="Faithfulness" fill="#f59e0b" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </>
        )}
      </div>

      {/* Full-Width ABSA Validation Card */}
      <div className="rounded-2xl border bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-slate-800">
            ABSA Student Model Validation (Macro-F1 & Cohen&apos;s Kappa)
          </h3>
          {absa && (
            <span className="text-xs text-slate-500">
              Model: {absa.base_model ?? "xlm-roberta-base"} · Train: {absa.n_train ?? "—"} · Eval:{" "}
              {absa.n_eval ?? "—"}
            </span>
          )}
        </div>

        {!absa ? (
          <p className="mt-2 text-xs text-slate-400">
            Pending: run pipeline/absa/eval_absa.py to populate ABSA validation metrics.
          </p>
        ) : (
          <>
            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-xl bg-slate-50 p-3 text-center">
                <div className="text-xs text-slate-500">Overall Macro-F1</div>
                <div className="text-lg font-bold text-slate-900">
                  {absa.overall_macro_f1 ?? "—"}
                </div>
              </div>
              <div className="rounded-xl bg-slate-50 p-3 text-center">
                <div className="text-xs text-slate-500">Overall Cohen&apos;s Kappa</div>
                <div className="text-lg font-bold text-emerald-700">
                  {absa.overall_cohen_kappa ?? "—"}
                </div>
              </div>
              <div className="rounded-xl bg-slate-50 p-3 text-center">
                <div className="text-xs text-slate-500">Holdout Reviews</div>
                <div className="text-lg font-bold text-slate-900">{absa.n_eval ?? "—"}</div>
              </div>
              <div className="rounded-xl bg-slate-50 p-3 text-center">
                <div className="text-xs text-slate-500">Aspects Tracked</div>
                <div className="text-lg font-bold text-slate-900">{absaChartData.length}</div>
              </div>
            </div>

            {absaChartData.length > 0 && (
              <div className="mt-6 h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={absaChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="aspect" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="macro_f1" name="Macro-F1" fill="#6366f1" radius={[4, 4, 0, 0]} />
                    <Bar
                      dataKey="cohen_kappa"
                      name="Cohen's Kappa"
                      fill="#10b981"
                      radius={[4, 4, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}