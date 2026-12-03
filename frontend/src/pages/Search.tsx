import { useState } from "react";
import { api, AskResult, fmtTime, fmtWhen, Health, media } from "../api";
import { Avatar, Empty, Icon, StatusPill, useToast } from "../components";
import { go } from "../hooks";

const EXAMPLES = [
  "When did Alice visit?",
  "When did Alice check out?",
  "Why did Alice visit?",
  "When did Alice appear?",
  "When were Alice and Bob together?",
  "Show me unknown people",
  "Who was wearing a red jacket?",
  "Who was carrying a laptop near the door?",
];

export default function Search({ health }: { health: Health | null }) {
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<AskResult | null>(null);
  const toast = useToast();

  const ask = async (question: string) => {
    if (!question.trim()) return;
    setQ(question);
    setBusy(true);
    try {
      setRes(await api.ask(question));
    } catch (e) {
      toast((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Ask the footage</h1>
          <p>Ask in plain English about front-desk visits and uploaded footage. {health?.llm?.provider ? `${health.llm.label} turns the question into a search plan; the database answers it.` : "Keyword mode - add a free GROQ_API_KEY for full natural-language understanding."}</p>
        </div>
      </div>

      <form className="row" onSubmit={(e) => { e.preventDefault(); ask(q); }}>
        <input className="input" style={{ height: 44, fontSize: 15 }} value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. When were Alice and Bob in the lobby together?" autoFocus />
        <button className="btn btn-primary" style={{ height: 44 }} disabled={busy}><Icon name="search" />{busy ? "Searching..." : "Ask"}</button>
      </form>
      <div className="row wrap">
        {EXAMPLES.map((e) => <button key={e} className="btn btn-sm" onClick={() => ask(e)}>{e}</button>)}
      </div>

      {res && (
        <>
          <section className="card card-pad grid">
            <strong style={{ fontSize: 15 }}>{res.answer}</strong>
            <div className="row wrap small">
              <span className="faint">Search plan ({res.planner === "keywords" ? "keywords" : res.planner}):</span>
              {res.plan.event && res.plan.event !== "any" && <span className="pill pill-accent">{{ check_out: "check-outs", check_in: "check-ins", purpose: "reason for visit" }[res.plan.event]}</span>}
              {res.plan.people.map((p) => <span key={p} className="pill pill-accent">person: {p}</span>)}
              {res.plan.together && <span className="pill pill-accent">together in the same scene</span>}
              {res.plan.unknown_only && <span className="pill pill-accent">unknown people only</span>}
              {res.plan.text && <span className="pill pill-accent">looks like: {res.plan.text}</span>}
              {res.plan.start_s != null && <span className="pill pill-accent">after {fmtTime(res.plan.start_s)}</span>}
              {res.plan.end_s != null && <span className="pill pill-accent">before {fmtTime(res.plan.end_s)}</span>}
            </div>
            {res.plan.explanation && <span className="small muted">{res.plan.explanation}</span>}
            {res.unresolved_names.length > 0 && <div className="notice">Not registered: {res.unresolved_names.join(", ")}</div>}
          </section>

          {res.plan.event === "purpose" && (res.reasons ?? []).length > 0 && (
            <section className="card">
              <div className="card-head"><h2>Reason for visit</h2></div>
              <div className="list">
                {res.reasons!.map((r) => (
                  <div key={r.id} className="list-item">
                    <div className="grid" style={{ gap: 2 }}>
                      <strong style={{ fontSize: 15 }}>“{r.purpose}”</strong>
                      <span className="small muted">
                        <a href={`#/people/${r.person_id}`}>{r.person_name}</a>
                        {r.host_name && <> · to see {r.host_name}</>} · {new Date(r.decided_at ?? r.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}
                      </span>
                    </div>
                    <span className="spacer" />
                    <StatusPill status={r.status} />
                  </div>
                ))}
              </div>
            </section>
          )}

          {res.desk_events.length > 0 && res.plan.event !== "any" && (
            <section className="card">
              <div className="card-head"><h2>Check-ins and check-outs</h2></div>
              <div className="table-wrap">
                <table className="table">
                  <thead><tr><th>Person</th><th>Checked in</th><th>Checked out</th><th>Host</th></tr></thead>
                  <tbody>
                    {res.desk_events.map((e) => (
                      <tr key={e.id}>
                        <td><a href={`#/people/${e.person_id}`}>{e.person_name}</a></td>
                        <td>{new Date(e.checked_in_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}</td>
                        <td>{e.checked_out_at ? new Date(e.checked_out_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : <span className="pill pill-warn">still here</span>}</td>
                        <td className="muted">{e.host_name ?? "–"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {res.desk_visits.length > 0 && (
            <section className="card">
              <div className="card-head"><h2>At the front desk</h2><span className="faint small">{res.desk_visits.length} visit{res.desk_visits.length === 1 ? "" : "s"}</span></div>
              <div className="list">
                {res.desk_visits.map((s) => (
                  <div key={s.id} className="list-item">
                    <Avatar path={s.snapshot_path} name={s.person_name ?? "?"} />
                    <div>
                      {s.person_id ? <a href={`#/people/${s.person_id}`}><strong>{s.person_name}</strong></a> : <strong>Unknown visitor</strong>}
                      <div className="small faint">{new Date(s.ts).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })} · {fmtWhen(s.ts)}{s.similarity != null && ` · match ${(s.similarity * 100).toFixed(0)}%`}</div>
                    </div>
                    <span className="spacer" />
                    <StatusPill status={s.liveness} />
                  </div>
                ))}
              </div>
            </section>
          )}

          {res.results.length ? (
            <>
            {res.desk_visits.length > 0 && <h2 style={{ marginTop: 4 }}>In footage</h2>}
            <div className="result-grid">
              {res.results.map((a) => (
                <div key={a.id} className="card result" onClick={() => go(`videos/${a.video_id}?t=${a.start_s}`)}>
                  <img src={media(a.frame_path)} alt="" />
                  <div className="result-body">
                    <strong>{a.person_name ?? `Unknown #${a.cluster_id}`}</strong>
                    <span className="small muted">{a.video_name} · {fmtTime(a.start_s)}-{fmtTime(a.end_s)}</span>
                    {a.description && <span className="small faint">{a.description}</span>}
                  </div>
                </div>
              ))}
            </div>
            </>
          ) : res.desk_visits.length ? null : (
            <section className="card"><Empty icon="search" title="No matching visits or appearances" /></section>
          )}
        </>
      )}
    </div>
  );
}
