import { createContext, ReactNode, useCallback, useContext, useState } from "react";
import { media } from "./api";

/* ------------------------------------------------------------------ icons (inline, no deps) */
const paths: Record<string, string> = {
  home: "M3 10.5 12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z",
  desk: "M4 5h16v10H4zM8 19h8M12 15v4",
  people: "M16 19v-1a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v1M9 10a3 3 0 1 0 0-6 3 3 0 0 0 0 6M22 19v-1a4 4 0 0 0-3-3.87M16 4.13a3 3 0 0 1 0 5.75",
  video: "M3 6h12v12H3zM15 10l6-3v10l-6-3",
  search: "M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14M21 21l-4.35-4.35",
  unknown: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18M9.1 9a3 3 0 0 1 5.8 1c0 2-3 2.5-3 4M12 17h.01",
  check: "M9 12l2 2 4-4M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18",
  list: "M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01",
  mic: "M12 15a3 3 0 0 0 3-3V6a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3M19 11a7 7 0 0 1-14 0M12 18v3",
  send: "M22 2 11 13M22 2l-7 20-4-9-9-4z",
  upload: "M12 16V4M7 9l5-5 5 5M4 20h16",
  trash: "M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6",
  camera: "M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2zM12 17a4 4 0 1 0 0-8 4 4 0 0 0 0 8",
  shield: "M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10",
  sparkle: "M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z",
  speaker: "M11 5 6 9H2v6h4l5 4zM15.5 8.5a5 5 0 0 1 0 7M19 5a10 10 0 0 1 0 14",
  refresh: "M21 12a9 9 0 1 1-3-6.7L21 8M21 3v5h-5",
  download: "M12 4v12M7 11l5 5 5-5M4 20h16",
};

export function Icon({ name, size }: { name: keyof typeof paths | string; size?: number }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" style={size ? { width: size, height: size } : undefined} aria-hidden>
      <path d={paths[name] ?? ""} />
    </svg>
  );
}

/* ------------------------------------------------------------------ toasts */
const ToastCtx = createContext<(msg: string) => void>(() => undefined);
export const useToast = () => useContext(ToastCtx);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<{ id: number; msg: string }[]>([]);
  const push = useCallback((msg: string) => {
    const id = Date.now() + Math.random();
    setItems((xs) => [...xs.slice(-3), { id, msg }]);
    window.setTimeout(() => setItems((xs) => xs.filter((x) => x.id !== id)), 4500);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="toasts" role="status">
        {items.map((t) => (
          <div key={t.id} className="toast">{t.msg}</div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}

/* ------------------------------------------------------------------ small pieces */
export function Avatar({ path, name, large }: { path?: string | null; name?: string | null; large?: boolean }) {
  const cls = `avatar${large ? " avatar-lg" : ""}`;
  if (path) return <img className={cls} src={media(path)} alt={name ?? ""} />;
  return <div className={cls}>{(name ?? "?").slice(0, 1).toUpperCase()}</div>;
}

export function Empty({ icon, title, children }: { icon: string; title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <Icon name={icon} />
      <strong>{title}</strong>
      {children && <div className="small">{children}</div>}
    </div>
  );
}

export function Modal({ title, children, onClose }: { title: string; children: ReactNode; onClose: () => void }) {
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-label={title}>
        <h2>{title}</h2>
        {children}
      </div>
    </div>
  );
}

export function StatusPill({ status }: { status: string }) {
  const cls: Record<string, string> = {
    passed: "pill-good", approved: "pill-good", checked_in: "pill-good", done: "pill-good",
    pending: "pill-warn", queued: "pill-warn", processing: "pill-accent", not_checked: "",
    failed: "pill-bad", denied: "pill-bad",
  };
  const label: Record<string, string> = { checked_in: "checked in", not_checked: "no liveness" };
  return <span className={`pill ${cls[status] ?? ""}`}>{label[status] ?? status}</span>;
}

/* ------------------------------------------------------------------ chart tooltip */
export function useTip() {
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null);
  const node = tip ? <div className="chart-tip" style={{ left: tip.x, top: tip.y }}>{tip.text}</div> : null;
  return { show: (x: number, y: number, text: string) => setTip({ x, y, text }), hide: () => setTip(null), node };
}

/** Sightings per hour of day: one series, one hue (magnitude), hover for exact values. */
export function HourChart({ data }: { data: number[] }) {
  const tip = useTip();
  const W = 720, H = 180, padL = 30, padB = 22, padT = 8;
  const max = Math.max(1, ...data);
  const ticks = niceTicks(max);
  const top = ticks[ticks.length - 1];
  const bw = (W - padL) / 24;
  const y = (v: number) => padT + (H - padT - padB) * (1 - v / top);
  return (
    <div>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Sightings by hour of day">
        {ticks.map((t) => (
          <g key={t}>
            <line className="grid-line" x1={padL} x2={W} y1={y(t)} y2={y(t)} />
            <text className="axis" x={padL - 6} y={y(t) + 4} textAnchor="end">{t}</text>
          </g>
        ))}
        {data.map((v, h) => {
          const x = padL + h * bw + 2;
          const w = bw - 4;
          const hh = H - padB - y(v);
          return (
            <g key={h}>
              {v > 0 && <path d={roundedTop(x, y(v), w, hh, Math.min(4, hh))} fill="var(--series-1)" />}
              <rect
                x={padL + h * bw} y={padT} width={bw} height={H - padT - padB} fill="transparent"
                onMouseMove={(e) => tip.show(e.clientX, e.clientY, `${String(h).padStart(2, "0")}:00 - ${v} sighting${v === 1 ? "" : "s"}`)}
                onMouseLeave={tip.hide}
              />
              {h % 3 === 0 && <text className="axis" x={x + w / 2} y={H - 6} textAnchor="middle">{String(h).padStart(2, "0")}</text>}
            </g>
          );
        })}
      </svg>
      {tip.node}
    </div>
  );
}

function roundedTop(x: number, y: number, w: number, h: number, r: number) {
  if (h <= 0) return "";
  return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
}

function niceTicks(max: number): number[] {
  const step = max <= 5 ? 1 : max <= 10 ? 2 : Math.pow(10, Math.floor(Math.log10(max))) * (max / Math.pow(10, Math.floor(Math.log10(max))) > 5 ? 2 : 1);
  const out = [];
  for (let v = 0; v <= max + step - 1e-9; v += step) out.push(Math.round(v));
  return out.length < 2 ? [0, 1] : out;
}

/** Colour follows the entity (person id), never its position in the list. */
export function seriesColor(personId: number | null): string {
  if (personId == null) return "var(--series-unknown)";
  return `var(--series-${((personId - 1) % 8) + 1})`;
}
