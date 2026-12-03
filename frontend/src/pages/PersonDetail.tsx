import { useEffect, useRef, useState } from "react";
import { api, EnrollResult, fmtTime, fmtWhen, media } from "../api";
import { Avatar, Empty, Icon, Modal, StatusPill, useToast } from "../components";
import { go, useCamera, useLoad, useRoute } from "../hooks";

export default function PersonDetail({ id, tick }: { id: number; tick: number }) {
  const { query } = useRoute();
  const { data: p, error, reload } = useLoad(() => api.person(id), [id, tick]);
  const [enrolling, setEnrolling] = useState(query.get("enroll") === "1");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const toast = useToast();

  if (error) return <div className="page"><div className="notice notice-bad">{error}</div></div>;
  if (!p) return <div className="page" />;

  return (
    <div className="page">
      <a href="#/people" className="small">← All people</a>
      <div className="page-head">
        <div className="row">
          <Avatar path={p.thumb_path} name={p.name} large />
          <div>
            <h1>{p.name}</h1>
            <p>
              {p.role === "guest" ? `Guest pass valid until ${new Date(p.expires_at!).toLocaleString()}` : "Member"}
              {p.notes && ` · ${p.notes}`} · registered {fmtWhen(p.created_at)}
            </p>
          </div>
        </div>
        <div className="row">
          <button className="btn" onClick={() => setEnrolling((x) => !x)}><Icon name="camera" />{enrolling ? "Close capture" : "Capture face samples"}</button>
          <button className="btn btn-danger" onClick={() => setConfirmDelete(true)}><Icon name="trash" />Forget this person</button>
        </div>
      </div>

      {enrolling && <Enroll personId={id} onChange={reload} />}

      <div className="grid cols-3">
        <section className="card card-pad grid" style={{ alignContent: "start" }}>
          <h2>Face coverage</h2>
          {Object.entries(p.targets).map(([pose, target]) => {
            const have = p.poses[pose] ?? 0;
            return (
              <div key={pose} className="pose-row">
                <span className="muted">{pose}</span>
                <div className="progress"><div style={{ width: `${Math.min(100, (have / target) * 100)}%`, background: have >= target ? "var(--good)" : undefined }} /></div>
                <span className="small">{have}/{target}</span>
              </div>
            );
          })}
          <div className="row wrap" style={{ gap: 6 }}>
            {p.samples.map((s) => (
              <img key={s.id} src={media(s.thumb_path)} alt={`${s.pose} sample`} title={`${s.pose}, quality ${s.quality.toFixed(2)}`} style={{ width: 48, height: 48, borderRadius: 6, objectFit: "cover" }} />
            ))}
          </div>
        </section>

        <section className="card">
          <div className="card-head">
            <h2>What the receptionist remembers</h2>
            {p.memories.length > 0 && (
              <button className="btn btn-sm" onClick={async () => { await api.clearMemories(id); reload(); toast("Memories cleared"); }}>Clear</button>
            )}
          </div>
          {p.memories.length ? (
            <div className="list">{p.memories.map((m, i) => <div key={i} className="list-item small">{m.text}<span className="spacer" /><span className="faint">{fmtWhen(m.created_at)}</span></div>)}</div>
          ) : (
            <Empty icon="sparkle" title="Nothing yet">Facts the visitor shares with the agent appear here.</Empty>
          )}
        </section>

        <section className="card">
          <div className="card-head"><h2>Front-desk visits</h2></div>
          {p.sightings.length ? (
            <div className="list">
              {p.sightings.slice(0, 8).map((s) => (
                <div key={s.id} className="list-item small">
                  {fmtWhen(s.ts)}<span className="spacer" />
                  {s.similarity != null && <span className="faint">{(s.similarity * 100).toFixed(0)}%</span>}
                  <StatusPill status={s.liveness} />
                </div>
              ))}
            </div>
          ) : (
            <Empty icon="desk" title="Not seen at the desk yet" />
          )}
        </section>
      </div>

      <section className="card">
        <div className="card-head"><h2>Appearances in footage</h2><span className="faint small">{p.appearances.length} found</span></div>
        {p.appearances.length ? (
          <div className="card-pad result-grid">
            {p.appearances.map((a) => (
              <div key={a.id} className="card result" onClick={() => go(`videos/${a.video_id}?t=${a.start_s}`)}>
                <img src={media(a.frame_path)} alt="" />
                <div className="result-body">
                  <strong className="small">{a.video_name}</strong>
                  <span className="small muted">{fmtTime(a.start_s)} - {fmtTime(a.end_s)}</span>
                  {a.description && <span className="small faint">{a.description}</span>}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <Empty icon="video" title="No appearances yet">Upload footage on the Videos page; past footage is re-labelled automatically after enrollment.</Empty>
        )}
      </section>

      {confirmDelete && (
        <Modal title={`Forget ${p.name}?`} onClose={() => setConfirmDelete(false)}>
          <p className="muted">This permanently deletes their face samples, front-desk history, remembered facts and every video appearance linked to them. It cannot be undone.</p>
          <div className="row">
            <span className="spacer" />
            <button className="btn" onClick={() => setConfirmDelete(false)}>Cancel</button>
            <button className="btn btn-primary" style={{ background: "var(--bad)", borderColor: "var(--bad)" }} onClick={async () => { await api.deletePerson(id); toast(`${p.name} was deleted`); go("people"); }}>Delete permanently</button>
          </div>
        </Modal>
      )}
    </div>
  );
}

/** Guided capture: grabs a frame every ~0.8 s; the server keeps only good, diverse samples. */
function Enroll({ personId, onChange }: { personId: number; onChange: () => void }) {
  const [active, setActive] = useState(false);
  const { videoRef, error, ready, capture } = useCamera(active);
  const [last, setLast] = useState<EnrollResult | null>(null);
  const busy = useRef(false);
  const toast = useToast();

  useEffect(() => {
    if (!active || !ready) return;
    const t = window.setInterval(async () => {
      if (busy.current) return;
      busy.current = true;
      try {
        const blob = await capture(960, 0.9);
        if (!blob) return;
        const r = await api.addSample(personId, blob);
        setLast(r);
        if (r.accepted) onChange();
        if (r.complete) {
          setActive(false);
          toast(r.backfilled_appearances ? `Enrollment complete - labelled ${r.backfilled_appearances} past video appearances` : "Enrollment complete");
        }
      } catch (e) {
        toast((e as Error).message);
      } finally {
        busy.current = false;
      }
    }, 800);
    return () => window.clearInterval(t);
  }, [active, ready, capture, personId, onChange, toast]);

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>Guided face capture</h2>
          <p>Look at the camera, then slowly turn a little left and right. Blurry, dark or duplicate frames are skipped automatically.</p>
        </div>
        <button className={`btn ${active ? "" : "btn-primary"}`} onClick={() => setActive((a) => !a)}>{active ? "Pause" : "Start capture"}</button>
      </div>
      <div className="card-pad grid cols-2" style={{ alignItems: "start" }}>
        <div className="camera">
          <video ref={videoRef} playsInline muted />
          {!active && <div className="camera-msg">Camera off</div>}
          {active && error && <div className="camera-msg">{error}</div>}
          {active && last && <div className="prompt-banner">{last.accepted || last.message === "No face found" ? last.hint : last.message}</div>}
        </div>
        <div className="grid" style={{ alignContent: "start" }}>
          {last ? (
            <>
              <div className={`notice ${last.accepted ? "notice-info" : ""}`}>{last.message}</div>
              {last.warnings.map((w) => <div key={w} className="notice notice-bad">{w}</div>)}
              {last.quality && (
                <div className="grid cols-2 small">
                  <Metric label="Sharpness" value={last.quality.blur.toFixed(0)} />
                  <Metric label="Brightness" value={last.quality.brightness.toFixed(0)} />
                  <Metric label="Face size" value={`${last.quality.face_px}px`} />
                  <Metric label="Head angle" value={`${last.quality.pose} (${last.quality.yaw.toFixed(2)})`} />
                </div>
              )}
            </>
          ) : (
            <p className="muted">Aim for 3 frontal, 2 left and 2 right samples.</p>
          )}
        </div>
      </div>
    </section>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="card" style={{ padding: "8px 12px", boxShadow: "none" }}>
      <div className="faint">{label}</div>
      <strong>{value}</strong>
    </div>
  );
}
