import { useState } from "react";
import { api, fmtWhen } from "../api";
import { Avatar, Empty, Icon, Modal, useToast } from "../components";
import { go, useLoad } from "../hooks";

export default function People({ tick }: { tick: number }) {
  const { data: people, reload } = useLoad(() => api.people(), [tick]);
  const [adding, setAdding] = useState(false);
  const [filter, setFilter] = useState("");
  const shown = (people ?? []).filter((p) => p.name.toLowerCase().includes(filter.toLowerCase()));

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>People</h1>
          <p>Registered staff and active guest passes. Every face is stored only with recorded consent.</p>
        </div>
        <div className="row">
          <input className="input" placeholder="Filter by name" value={filter} onChange={(e) => setFilter(e.target.value)} style={{ width: 200 }} />
          <button className="btn btn-primary" onClick={() => setAdding(true)}>Register person</button>
        </div>
      </div>

      <section className="card">
        {shown.length ? (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr><th>Name</th><th>Type</th><th>Face samples</th><th>Last seen</th><th /></tr>
              </thead>
              <tbody>
                {shown.map((p) => (
                  <tr key={p.id} style={{ cursor: "pointer" }} onClick={() => go(`people/${p.id}`)}>
                    <td>
                      <div className="row">
                        <Avatar path={p.thumb_path} name={p.name} />
                        <div>
                          <strong>{p.name}</strong>
                          {p.notes && <div className="small faint">{p.notes}</div>}
                        </div>
                      </div>
                    </td>
                    <td>
                      {p.role === "guest" ? <span className="pill pill-warn">guest · until {new Date(p.expires_at!).toLocaleString(undefined, { dateStyle: "short", timeStyle: "short" })}</span> : <span className="pill">member</span>}
                    </td>
                    <td>{p.sample_count < 3 ? <span className="pill pill-bad">{p.sample_count} - needs more</span> : p.sample_count}</td>
                    <td className="muted">{fmtWhen(p.last_seen)}</td>
                    <td style={{ textAlign: "right" }}><Icon name="list" size={16} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty icon="people" title={people?.length ? "No match" : "No one registered yet"}>Register a person, then capture their face from a few angles.</Empty>
        )}
      </section>

      {adding && (
        <AddPerson
          onClose={() => setAdding(false)}
          onCreated={(id) => {
            setAdding(false);
            reload();
            go(`people/${id}?enroll=1`);
          }}
        />
      )}
    </div>
  );
}

function AddPerson({ onClose, onCreated }: { onClose: () => void; onCreated: (id: number) => void }) {
  const [name, setName] = useState("");
  const [notes, setNotes] = useState("");
  const [consent, setConsent] = useState(false);
  const [busy, setBusy] = useState(false);
  const toast = useToast();
  return (
    <Modal title="Register a person" onClose={onClose}>
      <form
        className="grid"
        onSubmit={async (e) => {
          e.preventDefault();
          setBusy(true);
          try {
            const p = await api.createPerson(name, notes, consent);
            onCreated(p.id);
          } catch (err) {
            toast((err as Error).message);
          } finally {
            setBusy(false);
          }
        }}
      >
        <label className="field">Full name<input className="input" value={name} onChange={(e) => setName(e.target.value)} required autoFocus /></label>
        <label className="field">Team or note (optional)<input className="input" value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="e.g. Engineering, room 4B" /></label>
        <label className="check">
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
          <span>This person agreed to have their face stored for identification. They can ask for it to be deleted at any time.</span>
        </label>
        <div className="row">
          <span className="spacer" />
          <button type="button" className="btn" onClick={onClose}>Cancel</button>
          <button className="btn btn-primary" disabled={!name.trim() || !consent || busy}>Continue to face capture</button>
        </div>
      </form>
    </Modal>
  );
}
