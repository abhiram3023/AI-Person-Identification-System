import { useState } from "react";
import { api, fmtWhen } from "../api";
import { Avatar, Empty, Icon, StatusPill, useToast } from "../components";
import { useLoad } from "../hooks";

export default function Activity({ tick }: { tick: number }) {
  const [tab, setTab] = useState<"sightings" | "audit">("sightings");
  const { data: sightings } = useLoad(() => api.sightings(300), [tick]);
  const { data: audit } = useLoad(() => api.audit(), [tick]);
  const { data: health } = useLoad(() => api.health(), []);
  const toast = useToast();

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Activity & audit</h1>
          <p>Every identification and every change to identity data is recorded. Snapshots older than {health?.retention_days ?? "–"} days and expired guest passes are deleted automatically.</p>
        </div>
        <div className="row">
          <button className="btn" onClick={async () => { const r = await api.runRetention(); toast(`Retention: ${r.snapshots_removed} old records, ${r.guests_expired} expired guests removed`); }}><Icon name="shield" />Run retention now</button>
          <a className="btn" href="/api/sightings/export.csv"><Icon name="download" />Export CSV</a>
        </div>
      </div>

      <div className="row">
        <button className={`btn btn-sm ${tab === "sightings" ? "btn-primary" : ""}`} onClick={() => setTab("sightings")}>Front-desk log</button>
        <button className={`btn btn-sm ${tab === "audit" ? "btn-primary" : ""}`} onClick={() => setTab("audit")}>Audit trail</button>
      </div>

      <section className="card">
        {tab === "sightings" ? (
          sightings && sightings.length ? (
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Person</th><th>Match</th><th>Liveness</th><th>Source</th><th>Time</th></tr></thead>
                <tbody>
                  {sightings.map((s) => (
                    <tr key={s.id}>
                      <td><div className="row"><Avatar path={s.snapshot_path} name={s.person_name ?? "?"} />{s.person_id ? <a href={`#/people/${s.person_id}`}>{s.person_name}</a> : <span className="muted">Unknown</span>}</div></td>
                      <td>{s.similarity != null ? `${(s.similarity * 100).toFixed(0)}%` : "–"}</td>
                      <td><StatusPill status={s.liveness} /></td>
                      <td className="muted">{s.source}</td>
                      <td className="muted">{new Date(s.ts).toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty icon="list" title="No sightings yet" />
          )
        ) : audit && audit.length ? (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>When</th><th>Actor</th><th>Action</th><th>Details</th></tr></thead>
              <tbody>
                {audit.map((e) => (
                  <tr key={e.id}>
                    <td className="muted" title={e.ts}>{fmtWhen(e.ts)}</td>
                    <td><span className="pill">{e.actor}</span></td>
                    <td className="mono">{e.action}</td>
                    <td className="mono faint" style={{ maxWidth: 460, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{e.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty icon="list" title="Audit trail is empty" />
        )}
      </section>
    </div>
  );
}
