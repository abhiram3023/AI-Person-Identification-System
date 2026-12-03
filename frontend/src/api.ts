// Typed access to the FastAPI backend.

export interface Health {
  face_engine: boolean;
  claude: boolean;
  claude_model: string | null;
  llm: { provider: string | null; label: string | null; model: string | null };
  people: number;
  face_samples: number;
  match_threshold: number;
  retention_days: number;
}

export interface Person {
  id: number;
  name: string;
  role: "member" | "guest";
  notes: string;
  host_id: number | null;
  expires_at: string | null;
  consent_at: string;
  created_at: string;
  sample_count: number;
  thumb_path: string | null;
  last_seen: string | null;
}

export interface Sighting {
  id: number;
  person_id: number | null;
  person_name: string | null;
  person_role: string | null;
  source: string;
  similarity: number | null;
  liveness: string;
  snapshot_path: string | null;
  ts: string;
}

export interface Visit {
  id: number;
  person_id: number | null;
  visitor_name: string;
  host_id: number | null;
  host_name: string | null;
  purpose: string;
  status: "pending" | "approved" | "denied" | "checked_in";
  checked_out_at?: string | null;
  snapshot_path: string | null;
  created_at: string;
  decided_at: string | null;
}

export interface GuestPass {
  guest_person_id: number;
  name: string;
  valid_until: string | null;
  hours: number | null;
  already_issued?: boolean;
}

export interface Appearance {
  id: number;
  video_id: number;
  person_id: number | null;
  cluster_id: number | null;
  start_s: number;
  end_s: number;
  similarity: number | null;
  thumb_path: string | null;
  frame_path: string | null;
  description: string;
  video_name: string;
  person_name: string | null;
}

export interface PersonDetail extends Person {
  poses: Record<string, number>;
  targets: Record<string, number>;
  samples: { id: number; pose: string; quality: number; thumb_path: string | null; created_at: string }[];
  memories: { text: string; created_at: string }[];
  visits: { created_at: string; purpose: string; status: string; host_name: string | null }[];
  sightings: Sighting[];
  appearances: Appearance[];
}

export interface Video {
  id: number;
  filename: string;
  status: "queued" | "processing" | "done" | "failed";
  progress: number;
  duration_s: number | null;
  fps: number | null;
  width: number | null;
  height: number | null;
  describe_scenes: number;
  error: string | null;
  created_at: string;
  finished_at: string | null;
  appearance_count?: number;
  known_people?: number;
  appearances?: Appearance[];
}

export interface Cluster {
  id: number;
  count: number;
  thumb_path: string | null;
  first_seen: string;
  last_seen: string;
  videos: number;
}

export interface Analytics {
  days: number;
  sightings: number;
  known: number;
  unknown: number;
  by_hour: number[];
  by_day: { date: string; count: number }[];
  top_visitors: { id: number; name: string; visits: number }[];
  members: number;
  guests: number;
  videos: number;
  appearances: number;
  unknown_clusters: number;
  pending_visits: number;
}

export interface EnrollResult {
  accepted: boolean;
  message: string;
  hint: string;
  quality: { blur: number; brightness: number; face_px: number; yaw: number; pose: string; score: number } | null;
  poses: Record<string, number>;
  complete: boolean;
  next_pose: string | null;
  warnings: string[];
  backfilled_appearances?: number;
}

export interface AskResult {
  question: string;
  planner: "claude" | "keywords";
  plan: { people: string[]; unknown_only: boolean; together: boolean; text: string; start_s: number | null; end_s: number | null; event?: "any" | "check_in" | "check_out" | "purpose"; explanation: string };
  unresolved_names: string[];
  answer: string;
  results: Appearance[];
  desk_visits: Sighting[];
  reasons?: { id: number; person_id: number; person_name: string; purpose: string; status: string; created_at: string; decided_at: string | null; host_name: string | null }[];
  desk_events: { id: number; person_id: number; person_name: string; checked_in_at: string; checked_out_at: string | null; purpose: string; host_name: string | null }[];
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<Health>("/api/health"),
  analytics: (days = 7) => request<Analytics>(`/api/analytics?days=${days}`),
  people: () => request<Person[]>("/api/people"),
  person: (id: number) => request<PersonDetail>(`/api/people/${id}`),
  createPerson: (name: string, notes: string, consent: boolean) => request<Person>("/api/people", json("POST", { name, notes, consent })),
  deletePerson: (id: number) => request<{ deleted: boolean }>(`/api/people/${id}`, { method: "DELETE" }),
  clearMemories: (id: number) => request(`/api/people/${id}/memories`, { method: "DELETE" }),
  addSample: (id: number, blob: Blob) => {
    const fd = new FormData();
    fd.append("image", blob, "frame.jpg");
    return request<EnrollResult>(`/api/people/${id}/samples`, { method: "POST", body: fd });
  },
  sightings: (limit = 200) => request<Sighting[]>(`/api/sightings?limit=${limit}`),
  audit: () => request<{ id: number; ts: string; actor: string; action: string; detail: string }[]>("/api/audit"),
  visits: (status?: string) => request<Visit[]>(`/api/visits${status ? `?status=${status}` : ""}`),
  decide: (id: number, approve: boolean) =>
    request<Visit & { guest_pass: GuestPass | null; guest_pass_error: string | null }>(`/api/visits/${id}/decision`, json("POST", { approve })),
  issuePass: (id: number) => request<GuestPass>(`/api/visits/${id}/issue-pass`, { method: "POST" }),
  videos: () => request<Video[]>("/api/videos"),
  video: (id: number) => request<Video>(`/api/videos/${id}`),
  uploadVideo: (file: File, describe: boolean, onProgress?: (p: number) => void) =>
    new Promise<Video>((resolve, reject) => {
      // XHR instead of fetch so large uploads can report progress.
      const xhr = new XMLHttpRequest();
      const fd = new FormData();
      fd.append("file", file);
      fd.append("describe_scenes", String(describe));
      xhr.open("POST", "/api/videos");
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
      xhr.onload = () => {
        const body = JSON.parse(xhr.responseText || "{}");
        if (xhr.status >= 200 && xhr.status < 300) resolve(body);
        else reject(new Error(body.detail || xhr.statusText));
      };
      xhr.onerror = () => reject(new Error("Upload failed"));
      xhr.send(fd);
    }),
  reindex: (id: number) => request(`/api/videos/${id}/reindex`, { method: "POST" }),
  deleteVideo: (id: number) => request(`/api/videos/${id}`, { method: "DELETE" }),
  clusters: () => request<Cluster[]>("/api/clusters"),
  promote: (id: number, name: string, consent: boolean) => request<Person>(`/api/clusters/${id}/promote`, json("POST", { name, consent, notes: "" })),
  ask: (question: string) => request<AskResult>("/api/search/ask", json("POST", { question })),
  runRetention: () => request<{ snapshots_removed: number; guests_expired: number }>("/api/privacy/retention/run", { method: "POST" }),
};

export const media = (path: string | null | undefined) => (path ? `/media/${path}` : "");

export function fmtTime(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

export function fmtWhen(iso: string | null): string {
  if (!iso) return "never";
  const d = new Date(iso);
  const diff = (Date.now() - d.getTime()) / 1000;
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)} min ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} h ago`;
  return d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}
