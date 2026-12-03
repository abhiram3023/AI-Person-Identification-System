import { useCallback, useEffect, useRef, useState } from "react";
import { Health } from "../api";
import { Icon } from "../components";
import { useCamera } from "../hooks";

type Face = { track_id: number; bbox: [number, number, number, number]; label: string; similarity: number; focus: boolean };
type Line = { who: "agent" | "user" | "event"; text: string };

// Web Speech API (Chrome, Edge, Safari). Firefox falls back to typing.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const SpeechRecognitionImpl: any = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

const FRAME_INTERVAL_MS = 125; // at most ~8 frames/second

export default function Kiosk({ health }: { health: Health | null }) {
  const [running, setRunning] = useState(false);
  const [liveness, setLiveness] = useState(true);
  const [speak, setSpeak] = useState(true);
  const [handsFree, setHandsFree] = useState(!!SpeechRecognitionImpl);
  const { videoRef, error: camError, ready, capture } = useCamera(running);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const [state, setState] = useState<{ state: string; instruction: string; progress?: number }>({ state: "idle", instruction: "" });
  const [lines, setLines] = useState<Line[]>([]);
  const [thinking, setThinking] = useState(false);
  const [listening, setListening] = useState(false);
  const [mode, setMode] = useState<string>("");
  const [input, setInput] = useState("");
  const [wsError, setWsError] = useState<string | null>(null);
  const logRef = useRef<HTMLDivElement>(null);
  const convoRef = useRef(false);
  const handsFreeRef = useRef(handsFree);
  handsFreeRef.current = handsFree;

  const add = (l: Line) => setLines((xs) => [...xs.slice(-60), l]);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight, behavior: "smooth" });
  }, [lines, thinking]);

  /* ---------------- speech ---------------- */
  const listen = useCallback(() => {
    if (!SpeechRecognitionImpl || listening) return;
    const rec = new SpeechRecognitionImpl();
    rec.lang = navigator.language || "en-US";
    rec.interimResults = false;
    rec.maxAlternatives = 1;
    rec.onresult = (e: { results: { 0: { transcript: string } }[] }) => {
      const text = e.results[0][0].transcript;
      if (text.trim()) sendText(text);
    };
    rec.onend = () => setListening(false);
    rec.onerror = () => setListening(false);
    setListening(true);
    rec.start();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [listening]);

  const say = useCallback(
    (text: string) => {
      if (!speak || !("speechSynthesis" in window)) {
        if (handsFreeRef.current && convoRef.current) window.setTimeout(listen, 300);
        return;
      }
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.rate = 1.02;
      u.onend = () => {
        if (handsFreeRef.current && convoRef.current) listen();
      };
      window.speechSynthesis.speak(u);
    },
    [speak, listen],
  );
  const sayRef = useRef(say);
  sayRef.current = say;

  /* ---------------- overlay ---------------- */
  const draw = useCallback((faces: Face[], fw: number, fh: number) => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    const W = video.clientWidth, H = video.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    const g = canvas.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    // Match the video's object-fit: cover, then mirror horizontally like the preview.
    const scale = Math.max(W / fw, H / fh);
    const ox = (W - fw * scale) / 2, oy = (H - fh * scale) / 2;
    for (const f of faces) {
      const [x, y, w, h] = f.bbox;
      const bx = W - (ox + (x + w) * scale), by = oy + y * scale, bw = w * scale, bh = h * scale;
      const known = f.label !== "Unknown" && f.label !== "...";
      const color = known ? "#4ade80" : f.label === "..." ? "#e5e7eb" : "#fbbf24";
      g.lineWidth = f.focus ? 3 : 2;
      g.strokeStyle = color;
      g.beginPath();
      g.roundRect(bx, by, bw, bh, 10);
      g.stroke();
      const label = f.label === "..." ? "Identifying..." : known ? `${f.label} · ${(f.similarity * 100).toFixed(0)}%` : "Unknown";
      g.font = "600 13px -apple-system, Segoe UI, sans-serif";
      const tw = g.measureText(label).width + 14;
      g.fillStyle = color;
      g.beginPath();
      g.roundRect(bx, by - 26, tw, 22, 6);
      g.fill();
      g.fillStyle = "#111";
      g.fillText(label, bx + 7, by - 10);
    }
  }, [videoRef]);

  /* ---------------- websocket + frame loop ---------------- */
  useEffect(() => {
    if (!running || !ready) return;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    let ws: WebSocket;
    let stopped = false;
    let lastSent = 0;
    let timer: number | undefined;
    let retryTimer: number | undefined;
    let retryDelay = 1000;

    const sendFrame = async () => {
      if (stopped || ws.readyState !== WebSocket.OPEN) return;
      const blob = await capture(640, 0.75);
      if (!blob || stopped || ws.readyState !== WebSocket.OPEN) return;
      lastSent = performance.now();
      ws.send(await blob.arrayBuffer());
    };

    // Connect, and keep reconnecting (1 s, 2 s, 4 s ... max 8 s) if the server restarts or stops.
    const connect = () => {
      ws = new WebSocket(`${proto}://${location.host}/ws/kiosk?liveness=${liveness ? 1 : 0}`);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;
      ws.onopen = () => {
        retryDelay = 1000;
        setWsError(null);
        sendFrame();
      };
      ws.onclose = () => {
        if (stopped) return;
        window.clearTimeout(timer);
        convoRef.current = false;
        setThinking(false);
        setState({ state: "offline", instruction: "" });
        draw([], 1, 1);
        setWsError("Can't reach the server. Make sure `python run.py` is still running - reconnecting automatically...");
        retryTimer = window.setTimeout(connect, retryDelay);
        retryDelay = Math.min(retryDelay * 2, 8000);
      };
      ws.onmessage = onMessage;
    };

    const onMessage = (m: MessageEvent) => {
      const msg = JSON.parse(m.data);
      switch (msg.type) {
        case "faces":
          draw(msg.faces, msg.width, msg.height);
          // Flow control: next frame only after the server answered this one.
          timer = window.setTimeout(sendFrame, Math.max(0, FRAME_INTERVAL_MS - (performance.now() - lastSent)));
          break;
        case "state":
          setState(msg);
          if (msg.state === "idle") {
            convoRef.current = false;
            if (msg.instruction && msg.instruction !== "Please look at the camera") add({ who: "event", text: msg.instruction });
          }
          break;
        case "identified":
          convoRef.current = true;
          add({ who: "event", text: msg.person ? `Recognised ${msg.person.name} (${msg.person.role}) · ${(msg.similarity * 100).toFixed(0)}% match` : "New visitor - not in the gallery" });
          break;
        case "agent_mode":
          setMode(msg.mode === "ClaudeReceptionist" ? "Claude" : "Offline script");
          break;
        case "agent_thinking":
          setThinking(true);
          break;
        case "agent":
          setThinking(false);
          add({ who: "agent", text: msg.text });
          sayRef.current(msg.text);
          break;
        case "error":
          setWsError(msg.message);
          break;
      }
    };
    connect();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      window.clearTimeout(retryTimer);
      ws.close();
      wsRef.current = null;
    };
  }, [running, ready, liveness, capture, draw]);

  useEffect(() => () => window.speechSynthesis?.cancel(), []);

  const sendText = (text: string) => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || !text.trim()) return;
    add({ who: "user", text });
    ws.send(JSON.stringify({ type: "say", text }));
  };

  const reset = () => {
    wsRef.current?.send(JSON.stringify({ type: "reset" }));
    setLines([]);
    window.speechSynthesis?.cancel();
  };

  const steps = 3;
  const done = Math.round((state.progress ?? 0) * steps);

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Front desk</h1>
          <p>The AI receptionist recognises visitors, checks they are a real person, and handles check-in and host approval.</p>
        </div>
        <div className="row wrap">
          <label className="check"><input type="checkbox" checked={liveness} onChange={(e) => setLiveness(e.target.checked)} />Liveness check</label>
          <label className="check"><input type="checkbox" checked={speak} onChange={(e) => setSpeak(e.target.checked)} />Speak replies</label>
          {SpeechRecognitionImpl && <label className="check"><input type="checkbox" checked={handsFree} onChange={(e) => setHandsFree(e.target.checked)} />Hands-free</label>}
          {running ? (
            <>
              <button className="btn" onClick={reset}><Icon name="refresh" />Next visitor</button>
              <button className="btn" onClick={() => setRunning(false)}>Stop</button>
            </>
          ) : (
            <button className="btn btn-primary" onClick={() => setRunning(true)} disabled={health?.face_engine === false}><Icon name="camera" />Start front desk</button>
          )}
        </div>
      </div>

      {wsError && <div className="notice notice-bad">{wsError}</div>}

      <div className="kiosk-layout">
        <div className="camera card">
          <video ref={videoRef} playsInline muted />
          <canvas ref={canvasRef} />
          {!running && <div className="camera-msg">Press “Start front desk” to turn on the camera.</div>}
          {running && camError && <div className="camera-msg">{camError}</div>}
          {running && !camError && state.instruction && (
            <div className="prompt-banner" aria-live="polite">
              {state.state === "liveness" && (
                <div className="prompt-steps">{Array.from({ length: steps }, (_, i) => <span key={i} className={i < done ? "on" : ""} />)}</div>
              )}
              {state.instruction}
            </div>
          )}
        </div>

        <section className="card chat">
          <div className="card-head">
            <div>
              <h2>Receptionist</h2>
              <p>{mode ? `Agent: ${mode}` : health?.claude ? `Powered by ${health.claude_model}` : "Offline mode (no Claude API key)"}</p>
            </div>
            <span className={`pill ${state.state === "conversation" ? "pill-good" : state.state === "liveness" ? "pill-warn" : ""}`}>{state.state}</span>
          </div>
          <div className="chat-log" ref={logRef}>
            {lines.length === 0 && <p className="faint small" style={{ textAlign: "center", marginTop: 40 }}>Conversation appears here once someone steps up to the camera.</p>}
            {lines.map((l, i) => (
              <div key={i} className={`bubble bubble-${l.who}`}>{l.text}</div>
            ))}
            {thinking && <div className="bubble bubble-agent typing" aria-label="thinking"><span /><span /><span /></div>}
          </div>
          <form
            className="chat-input"
            onSubmit={(e) => {
              e.preventDefault();
              sendText(input);
              setInput("");
            }}
          >
            {SpeechRecognitionImpl && (
              <button type="button" className={`btn mic${listening ? " live" : ""}`} onClick={listen} title="Speak" disabled={state.state !== "conversation"}>
                <Icon name="mic" />
              </button>
            )}
            <input className="input" value={input} onChange={(e) => setInput(e.target.value)} placeholder={state.state === "conversation" ? "Type a reply as the visitor..." : "Waiting for a visitor"} disabled={state.state !== "conversation"} />
            <button className="btn btn-primary" disabled={state.state !== "conversation" || !input.trim()}><Icon name="send" /></button>
          </form>
        </section>
      </div>

      <section className="card card-pad small muted">
        <strong style={{ color: "var(--text)" }}>How it works:</strong> frames go to the server over a WebSocket; YuNet finds faces, SFace turns each face into a 128-number fingerprint, a tracker follows faces across frames and votes on identity, and a randomised head-turn challenge rejects photos and screens. Then the receptionist agent takes over, using tools like <span className="mono">find_host</span>, <span className="mono">request_host_approval</span> and <span className="mono">issue_guest_pass</span>, each of which checks its own permissions in code.
      </section>
    </div>
  );
}
