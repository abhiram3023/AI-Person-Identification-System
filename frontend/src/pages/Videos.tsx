import { useRef, useState } from "react";
import { api, fmtTime, fmtWhen, Health } from "../api";
import { Empty, Icon, StatusPill, useToast } from "../components";
import { go, useLoad } from "../hooks";

export default function Videos({ tick, health }: { tick: number; health: Health | null }) {
  const { data: videos, reload } = useLoad(() => api.videos(), [tick]);
  const [over, setOver] = useState(false);
  const [describe, setDescribe] = useState(false);
  const [upload, setUpload] = useState<{ name: string; p: number } | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const toast = useToast();

  const send = async (files: FileList | null) => {
    if (!files?.length) return;
    for (const f of Array.from(files)) {
      setUpload({ name: f.name, p: 0 });
      try {
        await api.uploadVideo(f, describe, (p) => setUpload({ name: f.name, p }));
        toast(`${f.name} uploaded - indexing started`);
      } catch (e) {
        toast((e as Error).message);
      }
    }
    setUpload(null);
    reload();
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Videos</h1>
          <p>Upload recordings (CCTV, meetings, events). Every face is tracked, identified or grouped, and placed on a timeline.</p>
        </div>
      </div>

      <div
        className={`dropzone${over ? " over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); send(e.dataTransfer.files); }}
      >
        <Icon name="upload" size={26} />
        {upload ? (
          <div style={{ width: 320 }} className="grid">
            <span>Uploading {upload.name}...</span>
            <div className="progress"><div style={{ width: `${upload.p * 100}%` }} /></div>
          </div>
        ) : (
          <>
            <strong>Drop video files here</strong>
            <span className="small">MP4, MOV, AVI, MKV or WebM</span>
            <button className="btn" onClick={() => fileRef.current?.click()}>Choose files</button>
          </>
        )}
        <label className="check" title={health?.claude ? "" : "Needs a Claude API key"}>
          <input type="checkbox" checked={describe} disabled={!health?.claude} onChange={(e) => setDescribe(e.target.checked)} />
          <span>Describe each person's clothing, objects and actions with Claude so you can search by appearance {health?.claude ? "(uses API credits)" : "(needs a Claude API key)"}</span>
        </label>
        <input ref={fileRef} type="file" accept="video/*" multiple hidden onChange={(e) => send(e.target.files)} />
      </div>

      <section className="card">
        {videos && videos.length ? (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Video</th><th>Status</th><th>Length</th><th>Appearances</th><th>Uploaded</th><th /></tr></thead>
              <tbody>
                {videos.map((v) => (
                  <tr key={v.id}>
                    <td>
                      <a href={`#/videos/${v.id}`}><strong>{v.filename}</strong></a>
                      {v.describe_scenes ? <span className="pill pill-accent" style={{ marginLeft: 8 }}>scene search</span> : null}
                      {v.error && <div className="small" style={{ color: "var(--bad)" }}>{v.error}</div>}
                    </td>
                    <td style={{ minWidth: 150 }}>
                      {v.status === "processing" ? (
                        <div className="grid" style={{ gap: 4 }}>
                          <span className="small muted">Indexing {(v.progress * 100).toFixed(0)}%</span>
                          <div className="progress"><div style={{ width: `${v.progress * 100}%` }} /></div>
                        </div>
                      ) : (
                        <StatusPill status={v.status} />
                      )}
                    </td>
                    <td className="muted">{v.duration_s ? fmtTime(v.duration_s) : "–"}</td>
                    <td>{v.appearance_count ?? 0}{v.known_people ? <span className="faint small"> · {v.known_people} known</span> : null}</td>
                    <td className="muted">{fmtWhen(v.created_at)}</td>
                    <td style={{ textAlign: "right" }}>
                      <div className="row" style={{ justifyContent: "flex-end" }}>
                        <button className="btn btn-sm" onClick={() => go(`videos/${v.id}`)}>Open</button>
                        <button className="btn btn-sm" title="Re-run indexing (e.g. after registering more people)" onClick={async () => { await api.reindex(v.id); reload(); }}><Icon name="refresh" /></button>
                        <button className="btn btn-sm btn-danger" title="Delete video and its index" onClick={async () => { if (confirm(`Delete ${v.filename} and its index?`)) { await api.deleteVideo(v.id); reload(); } }}><Icon name="trash" /></button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty icon="video" title="No videos yet">Upload a clip to build a searchable “who was where, when” timeline.</Empty>
        )}
      </section>
    </div>
  );
}
