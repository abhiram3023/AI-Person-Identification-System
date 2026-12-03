"""End-to-end check of the running app with real faces from Kaggle (LFW).

Everything goes through the public HTTP API, exactly like the dashboard:
  1. register N people and upload 5 of their photos each (enrollment + quality gates)
  2. build a "footage" video from OTHER photos of those people, plus strangers who were never
     registered, plus scenes where two registered people appear together
  3. upload the video, wait for indexing, and score the result against the ground truth:
       - known-person identification rate      (right name on the right scene)
       - stranger rejection rate                (strangers must stay "unknown")
       - wrong-identity count                   (the dangerous error)
       - unknown clustering                     (each stranger's scenes grouped together)
       - natural-language search                ("When were A and B together?")

    python run.py                                        # in one terminal
    python backend/scripts/kaggle_demo.py                # in another
    python backend/scripts/kaggle_demo.py --cleanup      # remove the test people and video
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_data import lfw_images_dir, lfw_root  # noqa: E402

TAG = "Kaggle LFW test data"
VIDEO_PREFIX = "kaggle_lfw_footage"
W, H, FPS = 960, 540, 10


# ------------------------------------------------------------------ tiny HTTP client (stdlib only)
class Api:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def _req(self, method: str, path: str, body: bytes | None = None, ctype: str | None = None):
        req = urllib.request.Request(self.base + path, data=body, method=method)
        if ctype:
            req.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{method} {path} -> {e.code}: {e.read().decode()[:200]}") from None

    def get(self, path: str):
        return self._req("GET", path)

    def post_json(self, path: str, data: dict):
        return self._req("POST", path, json.dumps(data).encode(), "application/json")

    def delete(self, path: str):
        return self._req("DELETE", path)

    def post_file(self, path: str, field: str, filename: str, content: bytes, ctype: str, extra: dict | None = None):
        boundary = uuid.uuid4().hex
        parts = []
        for k, v in (extra or {}).items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\nContent-Type: {ctype}\r\n\r\n'.encode() + content + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        return self._req("POST", path, b"".join(parts), f"multipart/form-data; boundary={boundary}")


# ------------------------------------------------------------------ dataset selection
def pick_people(images: Path, n_known: int, n_strangers: int, seed: int):
    people = {p.name: sorted(p.glob("*.jpg")) for p in images.iterdir() if p.is_dir()}
    rng = random.Random(seed)
    known_pool = sorted(n for n, f in people.items() if len(f) >= 15)
    known = rng.sample(known_pool, n_known)
    stranger_pool = sorted(n for n, f in people.items() if 6 <= len(f) < 15 and n not in known)
    strangers = rng.sample(stranger_pool, n_strangers)
    return {n: people[n] for n in known}, {n: people[n] for n in strangers}


def pretty(name: str) -> str:
    return name.replace("_", " ")


# ------------------------------------------------------------------ video synthesis
def open_writer(path_stem: Path) -> tuple[cv2.VideoWriter, Path]:
    """H.264 MP4 plays in every browser; fall back to WebM/VP8, then MPEG-4 Part 2."""
    for ext, fcc in (("mp4", "avc1"), ("webm", "VP80"), ("mp4", "mp4v")):
        p = path_stem.with_suffix(f".{ext}")
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*fcc), FPS, (W, H))
        if vw.isOpened():
            return vw, p
    raise SystemExit("OpenCV could not open any video writer")


def paste(canvas: np.ndarray, img: np.ndarray, cx: int, cy: int, scale: float) -> None:
    im = cv2.resize(img, None, fx=scale, fy=scale)
    h, w = im.shape[:2]
    x0, y0 = max(0, cx - w // 2), max(0, cy - h // 2)
    x1, y1 = min(W, x0 + w), min(H, y0 + h)
    canvas[y0:y1, x0:x1] = im[: y1 - y0, : x1 - x0]


def build_video(out_stem: Path, scenes: list[list[Path]], seconds: float = 2.5, gap: float = 0.6):
    """Each scene shows 1 or 2 photos (drifting slowly, like a person walking) then a short gap."""
    vw, path = open_writer(out_stem)
    t = 0.0
    timeline = []
    bg = np.full((H, W, 3), (48, 52, 58), np.uint8)
    for scene in scenes:
        imgs = [cv2.imread(str(p)) for p in scene]
        n = int(seconds * FPS)
        for i in range(n):
            c = bg.copy()
            drift = int(i * 1.5)
            if len(imgs) == 1:
                paste(c, imgs[0], W // 2 - 40 + drift, H // 2, 1.7)
            else:
                paste(c, imgs[0], W // 4 + drift, H // 2, 1.45)
                paste(c, imgs[1], 3 * W // 4 - drift, H // 2, 1.45)
            vw.write(c)
        timeline.append((round(t, 2), round(t + seconds, 2)))
        t += seconds
        for _ in range(int(gap * FPS)):
            vw.write(bg)
        t += gap
    vw.release()
    return path, timeline


# ------------------------------------------------------------------ main flow
def cleanup(api: Api) -> None:
    people = [p for p in api.get("/api/people") if p["notes"] == TAG]
    for p in people:
        api.delete(f"/api/people/{p['id']}")
    vids = [v for v in api.get("/api/videos") if v["filename"].startswith(VIDEO_PREFIX)]
    for v in vids:
        api.delete(f"/api/videos/{v['id']}")
    print(f"Removed {len(people)} test people and {len(vids)} test videos.")


def overlaps(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--people", type=int, default=8, help="registered people")
    ap.add_argument("--strangers", type=int, default=4, help="people who are never registered")
    ap.add_argument("--enroll-photos", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cleanup", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("eval_reports"))
    args = ap.parse_args()

    api = Api(args.server)
    try:
        health = api.get("/api/health")
    except Exception as e:
        raise SystemExit(f"Server not reachable at {args.server} ({e}). Start it with `python run.py` first.")
    if args.cleanup:
        cleanup(api)
        return
    if not health["face_engine"]:
        raise SystemExit("The server has no face models loaded.")
    if any(p["notes"] == TAG for p in api.get("/api/people")):
        print("Previous test data found - removing it first.")
        cleanup(api)

    t_start = time.time()
    root = lfw_root()
    known, strangers = pick_people(lfw_images_dir(root), args.people, args.strangers, args.seed)
    rng = random.Random(args.seed)

    # 1. Enrollment through the API -------------------------------------------------------------
    print(f"\n1) Registering {len(known)} people from Kaggle LFW ({args.enroll_photos} photos each)")
    ids: dict[str, int] = {}
    held_out: dict[str, list[Path]] = {}
    enroll_log = {}
    for name, files in known.items():
        person = api.post_json("/api/people", {"name": pretty(name), "notes": TAG, "consent": True})
        ids[name] = person["id"]
        accepted, rejected, used = 0, [], 0
        for f in files:
            if accepted >= args.enroll_photos:
                break
            used += 1
            r = api.post_file(f"/api/people/{person['id']}/samples", "image", f.name, f.read_bytes(), "image/jpeg")
            if r["accepted"]:
                accepted += 1
            else:
                rejected.append(r["message"])
        held_out[name] = files[used:]  # never seen during enrollment
        enroll_log[pretty(name)] = {"accepted": accepted, "rejected": rejected}
        print(f"   {pretty(name):28s} {accepted} accepted, {len(rejected)} rejected" + (f" ({rejected[0]})" if rejected else ""))

    # 2. Footage with ground truth --------------------------------------------------------------
    scenes: list[list[Path]] = []
    truth: list[list[str]] = []
    for name in known:
        for f in rng.sample(held_out[name], 2):
            scenes.append([f]); truth.append([name])
    for name, files in strangers.items():
        for f in rng.sample(files, 2):
            scenes.append([f]); truth.append([f"?{name}"])
    names = list(known)
    pairs = [tuple(rng.sample(names, 2)) for _ in range(3)]
    for a, b in pairs:
        scenes.append([rng.choice(held_out[a]), rng.choice(held_out[b])]); truth.append([a, b])
    order = list(range(len(scenes)))
    rng.shuffle(order)
    scenes = [scenes[i] for i in order]
    truth = [truth[i] for i in order]

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{VIDEO_PREFIX}_{time.strftime('%Y%m%d-%H%M%S')}"
    video_path, timeline = build_video(stem, scenes)
    print(f"\n2) Built test footage: {video_path.name}, {len(scenes)} scenes, {timeline[-1][1]:.0f}s "
          f"({sum(len(t) for t in truth if not t[0].startswith('?'))} registered faces, {2 * len(strangers)} stranger scenes, {len(pairs)} two-person scenes)")

    # 3. Upload + indexing ------------------------------------------------------------------------
    ctype = "video/webm" if video_path.suffix == ".webm" else "video/mp4"
    video = api.post_file("/api/videos", "file", video_path.name, video_path.read_bytes(), ctype, {"describe_scenes": "false"})
    print(f"\n3) Uploaded as video #{video['id']} - indexing", end="", flush=True)
    while True:
        v = api.get(f"/api/videos/{video['id']}")
        if v["status"] in ("done", "failed"):
            break
        print(".", end="", flush=True)
        time.sleep(1)
    print(f" {v['status']}")
    if v["status"] != "done":
        raise SystemExit(f"Indexing failed: {v['error']}")
    apps = v["appearances"]
    id_to_name = {i: n for n, i in ids.items()}

    # 4. Score -------------------------------------------------------------------------------------
    known_total = known_hit = wrong = missed = 0
    stranger_total = stranger_ok = 0
    stranger_clusters: dict[str, list[int | None]] = {}
    timing_err = []
    details = []
    for (t0, t1), people_in_scene in zip(timeline, truth):
        seen = [a for a in apps if overlaps(a["start_s"], a["end_s"], t0, t1) > 0.5 * (t1 - t0)]
        labels = [id_to_name.get(a["person_id"], f"other#{a['person_id']}") if a["person_id"] else None for a in seen]
        expected_known = [p for p in people_in_scene if not p.startswith("?")]
        wrong_here = [lab for lab in labels if lab is not None and lab not in expected_known]
        wrong += len(wrong_here)
        for p in people_in_scene:
            if p.startswith("?"):
                stranger_total += 1
                unknown_apps = [a for a in seen if a["person_id"] is None]
                ok = bool(unknown_apps) and not wrong_here
                stranger_ok += ok
                stranger_clusters.setdefault(p[1:], []).append(unknown_apps[0]["cluster_id"] if unknown_apps else None)
            else:
                known_total += 1
                hit = [a for a in seen if a["person_id"] == ids[p]]
                if hit:
                    known_hit += 1
                    timing_err += [abs(hit[0]["start_s"] - t0), abs(hit[0]["end_s"] - t1)]
                elif not seen:
                    missed += 1
        details.append({"time": f"{t0:.1f}-{t1:.1f}", "truth": [pretty(p.lstrip("?")) + (" (stranger)" if p.startswith("?") else "") for p in people_in_scene], "found": [pretty(lab) if lab else "unknown" for lab in labels]})

    consistent = sum(1 for cl in stranger_clusters.values() if cl[0] is not None and len(set(cl)) == 1)
    distinct = len({cl[0] for cl in stranger_clusters.values() if cl[0] is not None})

    # 5. Natural-language search ------------------------------------------------------------------
    a, b = pairs[0]
    q = f"When were {pretty(a)} and {pretty(b)} together?"
    ans = api.post_json("/api/search/ask", {"question": q})
    pair_windows = [tw for tw, tr in zip(timeline, truth) if set(tr) == {a, b}]
    search_ok = bool(ans["results"]) and all(any(overlaps(r["start_s"], r["end_s"], *w) > 0 for w in pair_windows) for r in ans["results"])
    q2 = f"When did {pretty(a)} appear?"
    ans2 = api.post_json("/api/search/ask", {"question": q2})

    report = {
        "dataset": "LFW (Kaggle jessicali9530/lfw-dataset)",
        "server": args.server,
        "video_id": v["id"],
        "video_file": str(video_path),
        "enrollment": enroll_log,
        "known_identification_rate": round(known_hit / known_total, 3),
        "known_faces": known_total,
        "missed_faces": missed,
        "wrong_identity_labels": wrong,
        "stranger_rejection_rate": round(stranger_ok / stranger_total, 3),
        "stranger_scenes": stranger_total,
        "strangers_grouped_consistently": f"{consistent}/{len(stranger_clusters)}",
        "distinct_stranger_clusters": distinct,
        "mean_timing_error_s": round(float(np.mean(timing_err)), 2) if timing_err else None,
        "search": {"question": q, "answer": ans["answer"], "planner": ans["planner"], "correct": search_ok, "question_2": q2, "answer_2": ans2["answer"]},
        "scenes": details,
        "seconds": round(time.time() - t_start, 1),
    }
    out = args.out / f"kaggle-demo-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2))

    print("\n4) Results")
    print(f"   Registered people identified : {known_hit}/{known_total}  ({report['known_identification_rate']:.0%})")
    print(f"   Missed (no face track)       : {missed}")
    print(f"   Wrong identity given         : {wrong}")
    print(f"   Strangers kept 'unknown'     : {stranger_ok}/{stranger_total}  ({report['stranger_rejection_rate']:.0%})")
    print(f"   Stranger scenes grouped      : {report['strangers_grouped_consistently']} strangers matched across their 2 scenes, {distinct} distinct groups")
    print(f"   Timeline accuracy            : ±{report['mean_timing_error_s']}s")
    print(f"   Search '{q}' -> {'correct' if search_ok else 'WRONG'}: {ans['answer']}")
    print(f"   Search '{q2}' -> {ans2['answer']}")
    print(f"\n   Full report: {out}")
    print(f"   Open {args.server}/#/videos/{v['id']} to see the timeline.  Remove test data: python backend/scripts/kaggle_demo.py --cleanup")


if __name__ == "__main__":
    main()
