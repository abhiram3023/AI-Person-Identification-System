import { useEffect, useMemo, useRef, useState } from "react";
import { Appearance, api, fmtTime, media } from "../api";
import { Avatar, Empty, seriesColor, StatusPill, useTip } from "../components";
import { useLoad } from "../hooks";

type LaneT = { key: string; label: string; personId: number | null; clusterId: number | null; thumb: string | null; items: Appearance[] };

export default function VideoDetail({ id, startAt, tick }: { id: number; startAt: number; tick: number }) {
  const { data: v } = useLoad(() => api.video(id), [id, tick]);
  const playerRef = useRef<HTMLVideoElement>(null);
  const [now, setNow] = useState(0);
  const [selected, setSelected] = useState<Appearance | null>(null);
  const [unplayable, setUnplayable] = useState(false);
  const tip = useTip();

  useEffect(() => {
    const p = playerRef.current;
    if (p && startAt) {
      const seek = () => { p.currentTime = startAt; };
      if (p.readyState >= 1) seek();
      else p.addEventListener("loadedmetadata", seek, { once: true });
    }
  }, [startAt, v?.id]);

  const lanes = useMemo<LaneT[]>(() => {
    const map = new Map<string, LaneT>();
    for (const a of v?.appearances ?? []) {
      const key = a.person_id != null ? `p${a.person_id}` : `c${a.cluster_id}`;
      if (!map.has(key)) map.set(key, { key, label: a.person_name ?? `Unknown #${a.cluster_id}`, personId: a.person_id, clusterId: a.cluster_id, thumb: a.thumb_path, items: [] });
      map.get(key)!.items.push(a);
    }
    // known people first, then unknown groups by screen time
    return [...map.values()].sort((x, y) => Number(x.personId == null) - Number(y.personId == null) || total(y) - total(x));
  }, [v]);

  if (!v) return <div className="page" />;
  const duration = v.duration_s || Math.max(1, ...(v.appearances ?? []).map((a) => a.end_s));

  const seek = (a: Appearance) => {
    setSelected(a);
    const p = playerRef.current;
    if (p) {
      p.currentTime = a.start_s;
      p.play().catch(() => undefined);
    }
  };

  return (
    <div className="page">
      <a href="#/videos" className="small">← All videos</a>
      <div className="page-head">
        <div>
          <h1>{v.filename}</h1>
          <p>{fmtTime(duration)} · {v.width}×{v.height} · {v.appearances?.length ?? 0} appearances of {lanes.length} people</p>
        </div>
        <StatusPill status={v.status} />
      </div>

      <div className="grid cols-2" style={{ gridTemplateColumns: "minmax(0,1.6fr) minmax(0,1fr)", alignItems: "start" }}>
        <div className="card" style={{ overflow: "hidden" }}>
          <video ref={playerRef} src={`/api/videos/${id}/file`} controls style={{ width: "100%", display: "block", background: "#000" }} onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)} onError={() => setUnplayable(true)} />
          {unplayable && (
            <div className="notice" style={{ borderRadius: 0 }}>
              Your browser can't play this file's video codec (common with older .avi/.mp4v files). The index and timeline are still complete; convert the file to H.264 MP4 to watch it here.
            </div>
          )}
        </div>
        <section className="card">
          <div className="card-head"><h2>{selected ? "Selected appearance" : "Who is on screen now"}</h2></div>
          <div className="card-pad grid">
            {(selected ? [selected] : (v.appearances ?? []).filter((a) => a.start_s - 0.5 <= now && now <= a.end_s + 0.5)).map((a) => (
              <div key={a.id} className="row" style={{ alignItems: "flex-start" }}>
                <Avatar path={a.thumb_path} name={a.person_name ?? "?"} />
                <div className="grid" style={{ gap: 2 }}>
                  <strong>{a.person_name ?? `Unknown #${a.cluster_id}`}</strong>
                  <span className="small muted">{fmtTime(a.start_s)} - {fmtTime(a.end_s)}{a.similarity != null && ` · match ${(a.similarity * 100).toFixed(0)}%`}</span>
                  {a.description && <span className="small faint">{a.description}</span>}
                  {a.person_id == null && <a className="small" href="#/unknowns">Name this person →</a>}
                </div>
              </div>
            ))}
            {!selected && !(v.appearances ?? []).some((a) => a.start_s - 0.5 <= now && now <= a.end_s + 0.5) && <p className="faint small">Nobody identified at {fmtTime(now)}.</p>}
            {selected && <button className="btn btn-sm" onClick={() => setSelected(null)}>Show live</button>}
          </div>
        </section>
      </div>

      <section className="card">
        <div className="card-head">
          <div>
            <h2>Timeline</h2>
            <p>One row per person. Click a segment to jump there.</p>
          </div>
        </div>
        {lanes.length ? (
          <div className="card-pad timeline">
            <div className="lane">
              <span />
              <div className="row small faint" style={{ justifyContent: "space-between" }}>
                {[0, 0.25, 0.5, 0.75, 1].map((f) => <span key={f}>{fmtTime(duration * f)}</span>)}
              </div>
            </div>
            {lanes.map((l) => (
              <div key={l.key} className="lane">
                <div className="lane-label">
                  <Avatar path={l.thumb} name={l.label} />
                  {l.personId != null ? <a href={`#/people/${l.personId}`}><span>{l.label}</span></a> : <span className="muted">{l.label}</span>}
                </div>
                <div className="lane-track">
                  {l.items.map((a) => (
                    <div
                      key={a.id}
                      className="seg"
                      style={{ left: `${(a.start_s / duration) * 100}%`, width: `${(Math.max(a.end_s - a.start_s, 0.3) / duration) * 100}%`, background: seriesColor(l.personId) }}
                      onClick={() => seek(a)}
                      onMouseMove={(e) => tip.show(e.clientX, e.clientY, `${l.label} · ${fmtTime(a.start_s)}-${fmtTime(a.end_s)}`)}
                      onMouseLeave={tip.hide}
                    />
                  ))}
                  <div className="playhead" style={{ left: `${(now / duration) * 100}%` }} />
                </div>
              </div>
            ))}
            {tip.node}
          </div>
        ) : (
          <Empty icon="video" title={v.status === "done" ? "No faces found in this video" : "Indexing in progress..."} />
        )}
      </section>

      {v.appearances && v.appearances.length > 0 && (
        <section className="card">
          <div className="card-head"><h2>All appearances</h2></div>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Person</th><th>From</th><th>To</th><th>Match</th><th>Description</th></tr></thead>
              <tbody>
                {v.appearances.map((a) => (
                  <tr key={a.id} style={{ cursor: "pointer" }} onClick={() => seek(a)}>
                    <td><div className="row"><img src={media(a.thumb_path)} alt="" style={{ width: 32, height: 32, borderRadius: 6, objectFit: "cover" }} />{a.person_name ?? `Unknown #${a.cluster_id}`}</div></td>
                    <td className="mono">{fmtTime(a.start_s)}</td>
                    <td className="mono">{fmtTime(a.end_s)}</td>
                    <td>{a.similarity != null ? `${(a.similarity * 100).toFixed(0)}%` : "–"}</td>
                    <td className="small muted">{a.description || "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

const total = (l: LaneT) => l.items.reduce((s, a) => s + (a.end_s - a.start_s), 0);
