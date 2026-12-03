import { useState } from "react";
import { api, Cluster, fmtWhen, media } from "../api";
import { Empty, Modal, useToast } from "../components";
import { go, useLoad } from "../hooks";

export default function Unknowns({ tick }: { tick: number }) {
  const { data: clusters, reload } = useLoad(() => api.clusters(), [tick]);
  const [naming, setNaming] = useState<Cluster | null>(null);

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Unknown faces</h1>
          <p>Faces from footage that match nobody registered, grouped automatically by similarity. Name a group once and every past appearance is labelled.</p>
        </div>
      </div>
      {clusters && clusters.length ? (
        <div className="result-grid">
          {clusters.map((c) => (
            <div key={c.id} className="card" style={{ overflow: "hidden" }}>
              <img src={media(c.thumb_path)} alt="" style={{ width: "100%", aspectRatio: "1", objectFit: "cover", background: "var(--surface-2)" }} />
              <div className="result-body">
                <strong>Unknown #{c.id}</strong>
                <span className="small muted">{c.count} appearance{c.count === 1 ? "" : "s"} in {c.videos} video{c.videos === 1 ? "" : "s"}</span>
                <span className="small faint">last seen {fmtWhen(c.last_seen)}</span>
                <div className="row" style={{ marginTop: 6 }}>
                  <button className="btn btn-sm" onClick={() => go(`search`)}>Find</button>
                  <button className="btn btn-sm btn-primary" onClick={() => setNaming(c)}>Name this person</button>
                </div>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <section className="card"><Empty icon="unknown" title="No unknown faces">Unknown people found in uploaded videos will be grouped here.</Empty></section>
      )}
      {naming && <NameCluster cluster={naming} onClose={() => setNaming(null)} onDone={(id) => { setNaming(null); reload(); go(`people/${id}`); }} />}
    </div>
  );
}

function NameCluster({ cluster, onClose, onDone }: { cluster: Cluster; onClose: () => void; onDone: (personId: number) => void }) {
  const [name, setName] = useState("");
  const [consent, setConsent] = useState(false);
  const toast = useToast();
  return (
    <Modal title={`Name unknown #${cluster.id}`} onClose={onClose}>
      <img src={media(cluster.thumb_path)} alt="" style={{ width: 96, height: 96, borderRadius: 10, objectFit: "cover" }} />
      <form
        className="grid"
        onSubmit={async (e) => {
          e.preventDefault();
          try {
            const p = await api.promote(cluster.id, name, consent);
            toast(`${p.name} registered from ${cluster.count} appearances`);
            onDone(p.id);
          } catch (err) {
            toast((err as Error).message);
          }
        }}
      >
        <label className="field">Name<input className="input" value={name} onChange={(e) => setName(e.target.value)} autoFocus required /></label>
        <label className="check"><input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} /><span>I have this person's consent to register their face.</span></label>
        <div className="row"><span className="spacer" /><button type="button" className="btn" onClick={onClose}>Cancel</button><button className="btn btn-primary" disabled={!name.trim() || !consent}>Register</button></div>
      </form>
    </Modal>
  );
}
