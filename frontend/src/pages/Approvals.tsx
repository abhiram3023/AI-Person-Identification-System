import { api, fmtWhen } from "../api";
import { Avatar, Empty, StatusPill, useToast } from "../components";
import { useLoad } from "../hooks";

export default function Approvals({ tick }: { tick: number }) {
  const { data: pending, reload } = useLoad(() => api.visits("pending"), [tick]);
  const { data: all, reload: reloadAll } = useLoad(() => api.visits(), [tick]);
  const toast = useToast();

  const decide = async (id: number, approve: boolean) => {
    try {
      await api.decide(id, approve);
      toast(approve ? "Approved - the receptionist will issue a guest pass" : "Visit denied");
      reload();
      reloadAll();
    } catch (e) {
      toast((e as Error).message);
    }
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Approvals</h1>
          <p>Hosts approve or deny visitors the receptionist could not recognise. Approval is always a human decision.</p>
        </div>
      </div>

      <section className="card">
        <div className="card-head"><h2>Waiting now</h2></div>
        {pending && pending.length ? (
          <div className="list">
            {pending.map((v) => (
              <div key={v.id} className="list-item">
                <Avatar path={v.snapshot_path} name={v.visitor_name} large />
                <div className="grid" style={{ gap: 2 }}>
                  <strong style={{ fontSize: 15 }}>{v.visitor_name}</strong>
                  <span className="muted">wants to see <strong>{v.host_name}</strong>{v.purpose && ` · “${v.purpose}”`}</span>
                  <span className="small faint">{fmtWhen(v.created_at)}</span>
                </div>
                <span className="spacer" />
                <button className="btn btn-danger" onClick={() => decide(v.id, false)}>Deny</button>
                <button className="btn btn-good" onClick={() => decide(v.id, true)}>Approve</button>
              </div>
            ))}
          </div>
        ) : (
          <Empty icon="check" title="No one is waiting" />
        )}
      </section>

      <section className="card">
        <div className="card-head"><h2>Recent visits</h2></div>
        {all && all.length ? (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Visitor</th><th>Host</th><th>Purpose</th><th>Status</th><th>When</th></tr></thead>
              <tbody>
                {all.map((v) => (
                  <tr key={v.id}>
                    <td><div className="row"><Avatar path={v.snapshot_path} name={v.visitor_name} />{v.visitor_name}</div></td>
                    <td>{v.host_name ?? "–"}</td>
                    <td className="muted">{v.purpose || "–"}</td>
                    <td><StatusPill status={v.status} /></td>
                    <td className="muted">{fmtWhen(v.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty icon="desk" title="No visits yet" />
        )}
      </section>
    </div>
  );
}
