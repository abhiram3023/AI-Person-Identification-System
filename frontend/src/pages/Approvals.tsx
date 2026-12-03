import { api, fmtWhen, Visit } from "../api";
import { Avatar, Empty, StatusPill, useToast } from "../components";
import { useLoad } from "../hooks";

export default function Approvals({ tick }: { tick: number }) {
  const { data: pending, reload } = useLoad(() => api.visits("pending"), [tick]);
  const { data: all, reload: reloadAll } = useLoad(() => api.visits(), [tick]);
  const toast = useToast();

  const refresh = () => {
    reload();
    reloadAll();
  };

  const decide = async (v: Visit, approve: boolean) => {
    try {
      const r = await api.decide(v.id, approve);
      if (!approve) toast(`${v.visitor_name}'s visit was denied - their captured face data was deleted`);
      else if (r.guest_pass) toast(`Approved - ${v.visitor_name} now has a ${Math.round(r.guest_pass.hours ?? 0)}h guest pass and will be recognised at the front desk`);
      else toast(`Approved, but no guest pass: ${r.guest_pass_error}`);
      refresh();
    } catch (e) {
      toast((e as Error).message);
    }
  };

  const issue = async (v: Visit) => {
    try {
      const p = await api.issuePass(v.id);
      toast(`${v.visitor_name} now has a guest pass until ${new Date(p.valid_until!).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`);
      refresh();
    } catch (e) {
      toast((e as Error).message);
    }
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Approvals</h1>
          <p>Hosts approve or deny visitors the receptionist could not recognise. Approving issues a guest pass right away, so the visitor is recognised next time even if they already left the desk.</p>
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
                <button className="btn btn-danger" onClick={() => decide(v, false)}>Deny</button>
                <button className="btn btn-good" onClick={() => decide(v, true)}>Approve</button>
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
              <thead><tr><th>Visitor</th><th>Host</th><th>Purpose</th><th>Status</th><th>Guest pass</th><th>When</th><th>Left</th></tr></thead>
              <tbody>
                {all.map((v) => (
                  <tr key={v.id}>
                    <td><div className="row"><Avatar path={v.snapshot_path} name={v.visitor_name} />{v.visitor_name}</div></td>
                    <td>{v.host_name ?? "–"}</td>
                    <td className="muted">{v.purpose || "–"}</td>
                    <td><StatusPill status={v.status} /></td>
                    <td>
                      {v.person_id ? (
                        <a href={`#/people/${v.person_id}`}>View</a>
                      ) : v.status === "approved" ? (
                        <button className="btn btn-sm btn-primary" onClick={() => issue(v)}>Issue guest pass</button>
                      ) : (
                        <span className="faint">–</span>
                      )}
                    </td>
                    <td className="muted">{fmtWhen(v.created_at)}</td>
                    <td className="muted">{v.checked_out_at ? fmtWhen(v.checked_out_at) : "–"}</td>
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
