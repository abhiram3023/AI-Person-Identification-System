import { api, fmtWhen, Health } from "../api";
import { Avatar, Empty, HourChart, StatusPill } from "../components";
import { useLoad } from "../hooks";

export default function Overview({ tick, health }: { tick: number; health: Health | null }) {
  const { data: a } = useLoad(() => api.analytics(7), [tick]);
  const { data: sightings } = useLoad(() => api.sightings(8), [tick]);

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Overview</h1>
          <p>Last 7 days at the front desk and across indexed footage.</p>
        </div>
        <div className="row">
          <a className="btn" href="#/search">Ask the footage</a>
          <a className="btn btn-primary" href="#/kiosk">Open front desk</a>
        </div>
      </div>

      {health && !health.face_engine && (
        <div className="notice notice-bad">Face models are missing on the server. Run <span className="mono">python backend/scripts/download_models.py</span> and restart.</div>
      )}

      <div className="grid cols-4">
        <Stat label="Front-desk sightings" value={a?.sightings} sub={a ? `${a.known} known, ${a.unknown} unknown` : ""} />
        <Stat label="Registered people" value={a?.members} sub={a ? `${a.guests} active guest pass${a.guests === 1 ? "" : "es"}` : ""} />
        <Stat label="Indexed videos" value={a?.videos} sub={a ? `${a.appearances} appearances found` : ""} />
        <Stat label="Waiting for approval" value={a?.pending_visits} sub={a ? `${a.unknown_clusters} unknown face groups` : ""} href={a?.pending_visits ? "#/approvals" : undefined} />
      </div>

      <div className="grid cols-2" style={{ gridTemplateColumns: "minmax(0,1.5fr) minmax(0,1fr)" }}>
        <section className="card">
          <div className="card-head"><h2>Sightings by hour of day</h2><span className="faint small">local time</span></div>
          <div className="card-pad">{a ? <HourChart data={a.by_hour} /> : null}</div>
        </section>
        <section className="card">
          <div className="card-head"><h2>Most frequent visitors</h2></div>
          {a && a.top_visitors.length ? (
            <div className="list">
              {a.top_visitors.map((p) => (
                <a key={p.id} className="list-item" href={`#/people/${p.id}`} style={{ color: "inherit" }}>
                  <Avatar name={p.name} />
                  <strong>{p.name}</strong>
                  <span className="spacer" />
                  <span className="muted">{p.visits} visit{p.visits === 1 ? "" : "s"}</span>
                </a>
              ))}
            </div>
          ) : (
            <Empty icon="people" title="No visits yet">Recognised people show up here.</Empty>
          )}
        </section>
      </div>

      <section className="card">
        <div className="card-head"><h2>Latest at the front desk</h2><a href="#/activity" className="small">View all</a></div>
        {sightings && sightings.length ? (
          <div className="list">
            {sightings.map((s) => (
              <div key={s.id} className="list-item">
                <Avatar path={s.snapshot_path} name={s.person_name ?? "?"} />
                <div>
                  <strong>{s.person_name ?? "Unknown visitor"}</strong>
                  <div className="small faint">{fmtWhen(s.ts)}{s.similarity != null && ` · match ${(s.similarity * 100).toFixed(0)}%`}</div>
                </div>
                <span className="spacer" />
                <StatusPill status={s.liveness} />
              </div>
            ))}
          </div>
        ) : (
          <Empty icon="desk" title="Nobody has visited yet">Open the front desk and step in front of the camera.</Empty>
        )}
      </section>
    </div>
  );
}

function Stat({ label, value, sub, href }: { label: string; value?: number; sub: string; href?: string }) {
  const inner = (
    <>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value ?? "–"}</div>
      <div className="stat-sub">{sub}</div>
    </>
  );
  return href ? <a className="card stat" href={href} style={{ color: "inherit" }}>{inner}</a> : <div className="card stat">{inner}</div>;
}
