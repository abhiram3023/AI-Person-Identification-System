import { useState } from "react";
import { api, AskResult, fmtTime, Health, media } from "../api";
import { Empty, Icon, useToast } from "../components";
import { go } from "../hooks";

const EXAMPLES = [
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
          <p>Ask in plain English. {health?.claude ? "Claude turns the question into a search plan; the database answers it." : "Keyword mode - add a Claude API key for full natural-language understanding."}</p>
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
              <span className="faint">Search plan ({res.planner === "claude" ? "Claude" : "keywords"}):</span>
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

          {res.results.length ? (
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
          ) : (
            <section className="card"><Empty icon="search" title="No matching appearances" /></section>
          )}
        </>
      )}
    </div>
  );
}
