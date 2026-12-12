import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  MessageSquare,
  Compass,
  ArrowLeftRight,
  BarChart3,
  Split,
  Landmark,
} from "lucide-react";
import { fetchSites } from "./lib/api";
import { ChatPage } from "./pages/ChatPage";
import { ExplorePage, SiteDetailPage } from "./pages/ExploreAndSitePage";
import { ComparePage, ABComparePage } from "./pages/CompareAndABPage";
import { MetricsPage } from "./pages/MetricsPage";

type Tab = "chat" | "explore" | "site" | "compare" | "metrics" | "ab";

export default function App() {
  const [tab, setTab] = useState<Tab>("chat");
  const [selectedSite, setSelectedSite] = useState<string>("");

  const { data: sites = [] } = useQuery({
    queryKey: ["sites"],
    queryFn: fetchSites,
  });

  const navItems: { id: Tab; label: string; icon: any }[] = [
    { id: "chat", label: "Chat", icon: MessageSquare },
    { id: "explore", label: "Explore", icon: Compass },
    { id: "compare", label: "Compare", icon: ArrowLeftRight },
    { id: "ab", label: "A/B Demo", icon: Split },
    { id: "metrics", label: "Pipeline & Results", icon: BarChart3 },
  ];

  return (
    <div className="min-h-screen bg-slate-100 text-slate-900">
      <header className="sticky top-0 z-30 border-b bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3">
          <div className="flex items-center gap-2">
            <Landmark className="h-6 w-6 text-amber-600" />
            <span className="font-bold tracking-tight">Heritage Review Intelligence</span>
          </div>
          <nav className="flex flex-wrap gap-1">
            {navItems.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  tab === id || (tab === "site" && id === "explore")
                    ? "bg-amber-100 text-amber-900"
                    : "text-slate-600 hover:bg-slate-100"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl p-4 sm:p-6">
        {tab === "chat" && <ChatPage sites={sites} />}
        {tab === "explore" && (
          <ExplorePage
            sites={sites}
            onSelectSite={(id) => {
              setSelectedSite(id);
              setTab("site");
            }}
          />
        )}
        {tab === "site" && selectedSite && (
          <SiteDetailPage
            siteId={selectedSite}
            sites={sites}
            onBack={() => setTab("explore")}
          />
        )}
        {tab === "compare" && <ComparePage sites={sites} />}
        {tab === "ab" && <ABComparePage />}
        {tab === "metrics" && <MetricsPage />}
      </main>
    </div>
  );
}