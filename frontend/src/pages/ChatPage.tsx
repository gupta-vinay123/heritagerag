import { useState } from "react";
import { Send, Loader2, Filter } from "lucide-react";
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

interface Message {
  role: "user" | "assistant";
  text: string;
  sources?: SourceReview[];
  verification?: CitationCheck;
}

const ASPECTS = [
  "",
  "crowd",
  "cleanliness_maintenance",
  "tickets_queue",
  "guides_scams",
  "accessibility",
  "photography",
  "value_for_money",
];

export function ChatPage({
  sites,
  initialSiteId = "",
}: {
  sites: SiteSummary[];
  initialSiteId?: string;
}) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [siteId, setSiteId] = useState(initialSiteId);
  const [aspect, setAspect] = useState("");
  const [season, setSeason] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [activeSource, setActiveSource] = useState<SourceReview | null>(null);

  async function handleSend(e?: React.FormEvent) {
    e?.preventDefault();
    const q = input.trim();
    if (!q || streaming) return;

    setInput("");
    setStreaming(true);
    setMessages((prev) => [
      ...prev,
      { role: "user", text: q },
      { role: "assistant", text: "", sources: [] },
    ]);

    await streamSSE(
      "/ask",
      {
        query: q,
        site_id: siteId || null,
        aspect: aspect || null,
        season: season || null,
        mode: "full",
      },
      {
        onSources: ({ sources }) => {
          setMessages((prev) => {
            const copy = [...prev];
            copy[copy.length - 1] = { ...copy[copy.length - 1], sources };
            return copy;
          });
        },
        onToken: (token) => {
          setMessages((prev) => {
            const copy = [...prev];
            const last = copy[copy.length - 1];
            copy[copy.length - 1] = { ...last, text: last.text + token };
            return copy;
          });
        },
        onVerification: (verification) => {
          setMessages((prev) => {
            const copy = [...prev];
            copy[copy.length - 1] = { ...copy[copy.length - 1], verification };
            return copy;
          });
        },
        onError: (err) => {
          setMessages((prev) => {
            const copy = [...prev];
            copy[copy.length - 1] = {
              ...copy[copy.length - 1],
              text: `Error: ${err}`,
            };
            return copy;
          });
        },
        onDone: () => setStreaming(false),
      }
    );
    setStreaming(false);
  }

  return (
    <div className="flex h-[calc(100vh-7rem)] flex-col rounded-2xl border bg-white shadow-sm">
      {/* Filter bar */}
      <div className="flex flex-wrap items-center gap-3 border-b bg-slate-50 px-4 py-3 rounded-t-2xl">
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-600">
          <Filter className="h-3.5 w-3.5" /> Filters:
        </span>
        <select
          value={siteId}
          onChange={(e) => setSiteId(e.target.value)}
          className="rounded-lg border bg-white px-2.5 py-1.5 text-xs"
        >
          <option value="">Auto-detect site</option>
          {sites.map((s) => (
            <option key={s.site_id} value={s.site_id}>
              {s.site_name}
            </option>
          ))}
        </select>
        <select
          value={aspect}
          onChange={(e) => setAspect(e.target.value)}
          className="rounded-lg border bg-white px-2.5 py-1.5 text-xs"
        >
          <option value="">Auto-detect aspect</option>
          {ASPECTS.filter(Boolean).map((a) => (
            <option key={a} value={a}>
              {a.replace(/_/g, " ")}
            </option>
          ))}
        </select>
        <select
          value={season}
          onChange={(e) => setSeason(e.target.value)}
          className="rounded-lg border bg-white px-2.5 py-1.5 text-xs"
        >
          <option value="">All seasons</option>
          <option value="winter">Winter</option>
          <option value="summer">Summer</option>
          <option value="monsoon">Monsoon</option>
        </select>
      </div>

      {/* Messages */}
      <div className="flex-1 space-y-4 overflow-y-auto p-5">
        {messages.length === 0 && (
          <div className="mx-auto mt-12 max-w-lg text-center">
            <h2 className="text-lg font-bold text-slate-800">
              Ask real visitor questions (English, Hindi, or Hinglish)
            </h2>
            <p className="mt-1 text-sm text-slate-500">
              Every claim is grounded in retrieved reviews with clickable [R#] citations.
            </p>
            <div className="mt-4 flex flex-wrap justify-center gap-2">
              {[
                "How are the guides and crowd at Amber Fort?",
                "Amber Fort mein ticket aur queue ka kya scene hai?",
                "What is the ASI drone permit fee at Amber Fort?",
              ].map((sample) => (
                <button
                  key={sample}
                  onClick={() => setInput(sample)}
                  className="rounded-full border bg-slate-50 px-3 py-1.5 text-xs text-slate-700 hover:bg-amber-50 hover:border-amber-200"
                >
                  {sample}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((m, i) => (
          <div
            key={i}
            className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
          >
            <div
              className={`max-w-2xl rounded-2xl px-4 py-3 text-sm ${
                m.role === "user"
                  ? "bg-slate-900 text-white"
                  : "border bg-slate-50 text-slate-800"
              }`}
            >
              {m.role === "user" ? (
                m.text
              ) : (
                <>
                  <CitationText
                    text={m.text || (streaming ? "Searching reviews..." : "")}
                    sources={m.sources || []}
                    onSelectSource={setActiveSource}
                  />
                  {m.verification && (
                    <div className="mt-3 flex flex-wrap items-center gap-2 border-t pt-2">
                      <VerificationBadge
                        abstained={m.verification.abstained}
                        citationValid={m.verification.citation_valid}
                        citedCount={m.verification.cited_ids.length}
                      />
                      {(m.sources || []).map((s) => (
                        <button
                          key={s.ref_id}
                          onClick={() => setActiveSource(s)}
                          className="rounded border bg-white px-2 py-0.5 text-xs text-slate-600 hover:bg-amber-50"
                        >
                          {s.ref_id} · {s.date || "N/A"}
                        </button>
                      ))}
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Input */}
      <form onSubmit={handleSend} className="flex gap-2 border-t p-3">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about crowds, guides, tickets, accessibility..."
          className="flex-1 rounded-xl border px-4 py-2.5 text-sm focus:border-amber-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={streaming || !input.trim()}
          className="inline-flex items-center gap-1.5 rounded-xl bg-amber-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-amber-700 disabled:opacity-50"
        >
          {streaming ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
          Ask
        </button>
      </form>

      <ReviewDrawer source={activeSource} onClose={() => setActiveSource(null)} />
    </div>
  );
}