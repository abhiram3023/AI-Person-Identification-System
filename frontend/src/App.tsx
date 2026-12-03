import { useEffect, useState } from "react";
import { api, Health } from "./api";
import { Icon, useToast } from "./components";
import { HubEvent, useEvents, useRoute } from "./hooks";
import Activity from "./pages/Activity";
import Approvals from "./pages/Approvals";
import Kiosk from "./pages/Kiosk";
import Overview from "./pages/Overview";
import People from "./pages/People";
import PersonDetail from "./pages/PersonDetail";
import Search from "./pages/Search";
import Unknowns from "./pages/Unknowns";
import VideoDetail from "./pages/VideoDetail";
import Videos from "./pages/Videos";

const NAV = [
  { key: "overview", label: "Overview", icon: "home" },
  { key: "kiosk", label: "Front desk", icon: "desk" },
  { key: "approvals", label: "Approvals", icon: "check" },
  { section: "Identity" },
  { key: "people", label: "People", icon: "people" },
  { key: "unknowns", label: "Unknown faces", icon: "unknown" },
  { section: "Footage" },
  { key: "videos", label: "Videos", icon: "video" },
  { key: "search", label: "Ask the footage", icon: "search" },
  { section: "Records" },
  { key: "activity", label: "Activity & audit", icon: "list" },
] as const;

export default function App() {
  const { parts, query } = useRoute();
  const page = parts[0] || "overview";
  const toast = useToast();
  const [health, setHealth] = useState<Health | null>(null);
  const [pending, setPending] = useState(0);
  const [tick, setTick] = useState(0); // bumps on live events so pages can refresh

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
    api.visits("pending").then((v) => setPending(v.length)).catch(() => undefined);
  }, [tick]);

  const connected = useEvents((e: HubEvent) => {
    if (e.type === "visit.pending" || e.type === "sighting" || e.type === "visit.decided" || e.type === "visit.checked_in" || e.type === "host.notified" || e.type === "guest.issued" || e.type === "visit.checked_out") {
      toast(String(e.message ?? (e.type === "sighting" ? `${e.name} at the front desk` : e.type)));
    }
    if (e.type === "video.progress" && e.status === "done") toast(`Video indexed: ${e.appearances} appearances found`);
    if (e.type === "liveness.failed") toast(`Liveness check failed: ${e.reason}`);
    setTick((t) => t + 1);
  });

  let body;
  switch (page) {
    case "kiosk": body = <Kiosk health={health} />; break;
    case "approvals": body = <Approvals tick={tick} />; break;
    case "people": body = parts[1] ? <PersonDetail id={Number(parts[1])} tick={tick} /> : <People tick={tick} />; break;
    case "unknowns": body = <Unknowns tick={tick} />; break;
    case "videos": body = parts[1] ? <VideoDetail id={Number(parts[1])} startAt={Number(query.get("t") || 0)} tick={tick} /> : <Videos tick={tick} health={health} />; break;
    case "search": body = <Search health={health} />; break;
    case "activity": body = <Activity tick={tick} />; break;
    default: body = <Overview tick={tick} health={health} />;
  }

  return (
    <div className="shell">
      <nav className="sidebar" aria-label="Main">
        <div className="brand">
          <div className="brand-mark"><Icon name="shield" size={18} /></div>
          <div>
            <div className="brand-name">Person ID</div>
            <div className="brand-sub">AI front desk & footage search</div>
          </div>
        </div>
        {NAV.map((n, i) =>
          "section" in n ? (
            <div key={i} className="nav-section">{n.section}</div>
          ) : (
            <a key={n.key} href={`#/${n.key}`} className={`nav-item${page === n.key ? " active" : ""}`}>
              <Icon name={n.icon} />
              <span className="label">{n.label}</span>
              {n.key === "approvals" && pending > 0 && <span className="nav-badge">{pending}</span>}
            </a>
          ),
        )}
        <div className="sidebar-foot">
          <div className="row"><span className="dot" style={{ background: connected ? "var(--good)" : "var(--bad)" }} />{connected ? "Live updates on" : "Reconnecting..."}</div>
          {health && (
            <>
              <div className="row"><span className="dot" style={{ background: health.face_engine ? "var(--good)" : "var(--bad)" }} />Face engine {health.face_engine ? "ready" : "missing models"}</div>
              <div className="row"><span className="dot" style={{ background: health.llm?.provider ? "var(--good)" : "var(--text-3)" }} />{health.llm?.provider ? `${health.llm.label} agent on` : "Offline agent mode"}</div>
            </>
          )}
        </div>
      </nav>
      <main className="main">{body}</main>
    </div>
  );
}
