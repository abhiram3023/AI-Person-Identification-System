# AI Person Identification System — v2

An AI front desk and video-search platform built on face recognition. Runs on **Windows, macOS (Intel and Apple Silicon) and Linux**.

The 2023 version could register a face, train an LBPH model and recognise people from a webcam, and it only ran on Windows. v2 uses recognition as the starting point for two products:

1. **AI front-desk receptionist.** A kiosk recognises visitors and asks them to turn their head to prove they are a live person, not a photo. Claude then handles the conversation. Returning people are greeted by name, using context from earlier visits. For unknown visitors, the receptionist asks who they are here to see, sends the host an approval request, and issues a guest pass that expires automatically.
2. **Footage search.** Upload recordings and every face is tracked, identified or grouped. You get a timeline of *who appeared when*, and you can ask questions in plain English: *"When were Alice and Bob together?"* or *"Who was carrying a laptop?"*

The original 2023 code is kept in [`legacy/`](legacy/) for comparison.

---

## Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser (any OS)"]
        K[Kiosk page<br/>webcam + speech]
        D[Dashboard<br/>React + TypeScript]
    end
    subgraph Server["FastAPI server (Python)"]
        WS[/ws/kiosk/]
        EV[/ws/events/]
        API[REST API]
        subgraph Vision["Vision pipeline"]
            DET[YuNet<br/>face detector] --> ALN[Align 112x112] --> EMB[SFace<br/>128-d embedding]
            EMB --> TRK[Tracker +<br/>identity voting]
            TRK --> LIV[Head-turn<br/>liveness]
            EMB --> GAL[(Gallery<br/>vector index)]
        end
        AG[Receptionist agent<br/>Claude + tools]
        IDX[Video indexer<br/>background worker]
        CL[Unknown-face<br/>clustering]
        SR[Search planner<br/>Claude structured output]
    end
    DB[(SQLite + FTS5)]
    K -- JPEG frames --> WS --> Vision
    LIV --> AG
    AG -- tool calls --> DB
    D --> API --> IDX --> Vision
    IDX --> CL --> DB
    API --> SR --> DB
    DB -. live events .-> EV -.-> D
```

| Layer | What it does | Why it's built this way |
|---|---|---|
| **Detection** — YuNet (ONNX) | Finds faces plus 5 landmarks | Fast on CPU, handles angles and lighting much better than Haar cascades |
| **Recognition** — SFace (ONNX) | Turns each aligned face into a 128-number embedding; same person = high cosine similarity | **Open-set recognition**: adding a person means storing vectors, with no retraining (LBPH had to retrain) |
| **Tracking + voting** | Links faces across frames (IoU + embedding similarity); each frame votes on identity | No flickering labels and no duplicate log entries; decisions use several frames |
| **Liveness** | Random head-turn challenge (left/right order), with identity checked throughout | A photo or screen can't turn; a pre-recorded video doesn't know the random order |
| **Quality gates** | Rejects blurry, dark, tiny and duplicate samples at enrollment; asks for 3 angles | Gallery quality drives accuracy more than the model does |
| **Clustering** | Unknown faces grouped online, then merged offline | "Unknown #4 appeared 6 times this week"; name them once and past footage is re-labelled |
| **Agent** — Claude + 7 tools | Conversation, host lookup, approval requests, guest passes, memory | Every tool checks its own permissions in code; the model can never approve a visit itself |
| **Search** — Claude structured output → SQL/FTS5 | Question → typed `QueryPlan` → database query | Explainable (the plan is shown) and injection-safe (the model never writes SQL) |
| **Privacy** | Consent before enrollment, retention purge, guest expiry, "forget me", audit log | Biometric data is sensitive (GDPR / EU AI Act) |

Everything Claude-powered has an **offline fallback** (scripted receptionist, keyword search), so the whole system runs without an API key.

---

## Run it

### 1. Prerequisites (one time)

| | Windows | macOS |
|---|---|---|
| Python 3.10–3.13 | [python.org](https://www.python.org/downloads/) installer (tick *Add to PATH*) | [python.org](https://www.python.org/downloads/) installer, or `brew install python@3.12` |
| Node.js 18+ (to build the dashboard) | [nodejs.org](https://nodejs.org) | [nodejs.org](https://nodejs.org) or `brew install node` |
| A webcam and Chrome, Edge, Safari or Firefox | ✓ | ✓ (allow camera access for your browser in *System Settings → Privacy & Security → Camera*) |

### 2. Install

```bash
git clone https://github.com/abhiram3023/AI-Person-Identification-System.git
cd AI-Person-Identification-System
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

```bash
pip install -r backend/requirements.txt
```

### 3. Start

```bash
python run.py
```

The first run downloads the two face models (~39 MB, from OpenCV's official model zoo) and builds the dashboard. It then opens http://localhost:8000.

### 4. Optional: turn on the AI receptionist (free)

Without a key the receptionist runs a fixed offline script. For real conversation and natural-language search, add any one provider:

| Provider | Cost | Key |
|---|---|---|
| **Groq** (recommended) | free tier: 8,000 tokens/min and 1,000 requests/day (measured Dec 2026), about 5 replies a minute | [console.groq.com](https://console.groq.com) → API Keys. Default model `openai/gpt-oss-120b`; Groq retires models, so set `LLM_MODEL` if it disappears |
| Google Gemini | free tier | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| OpenRouter | free models | [openrouter.ai/keys](https://openrouter.ai/keys) |
| Ollama | free, runs offline on your laptop | no key: install [ollama.com](https://ollama.com), `ollama pull llama3.1`, set `LLM_PROVIDER=ollama` |
| Claude | paid | `ANTHROPIC_API_KEY`; also writes the video scene descriptions |

Copy `backend/.env.example` to `backend/.env`, paste the key (for example `GROQ_API_KEY=gsk_...`) and restart. The sidebar then shows **Groq agent on**. The same tools and permission checks apply whichever model is used, so a model can never approve a visit or issue a pass by itself.

---

## Try it

1. **People → Register person**: tick consent, then follow the guided capture (look straight, then turn a little left and right).
2. **Front desk → Start**: step away, then come back. Turn your head when asked. The receptionist greets you by name.
3. Ask a friend who isn't registered to try it. The receptionist asks who they're visiting. Approve the request in **Approvals** and they receive a guest pass.
4. **Videos**: upload a clip with you in it. Open it to see the per-person timeline; click a segment to jump there.
5. **Ask the footage**: *"When did <your name> appear?"*
6. **Unknown faces**: name a group and its appearances in older footage are labelled.

---

## Measured results (Kaggle LFW dataset)

### 1. Face verification: the official LFW benchmark

LFW (Labeled Faces in the Wild, [Kaggle `jessicali9530/lfw-dataset`](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset)) has 6,000 official photo pairs. Each pair is checked as "same person or not", using the standard 10-fold protocol so the numbers can be compared with published results.

| | v2 — SFace | 2023 — LBPH |
|---|---|---|
| 10-fold accuracy | **99.42% ± 0.35%** | 65.88% ± 1.63% |
| ROC AUC | **0.999** | 0.707 |
| Equal error rate | **0.77%** | 34.87% |
| Genuine matches accepted when only 1% of strangers get through | **99.3%** | 16.3% |
| Photos with no face detected | 0 / 7,701 | (same crops) |

FAR = 1% is reached at a similarity of 0.29 and FAR = 0.1% at 0.34. The app uses **0.40**, which keeps false accepts below 0.1%; for a front door, a wrong match is worse than asking someone to look at the camera again.

```bash
pip install -r backend/requirements-dev.txt
python backend/scripts/evaluate.py --lfw                  # downloads LFW from Kaggle (~112 MB, no account needed)
python backend/scripts/evaluate.py path/to/faces          # or your own photos, one folder per person
```

`--compare-lbph` adds the 2023 baseline. It needs `opencv-contrib-python`, which conflicts with `opencv-python`, so run it from a separate virtual environment.

### 2. The whole app, tested through its API

`backend/scripts/kaggle_demo.py` tests a running server exactly as the dashboard uses it:
1. It registers 8 LFW people with 5 uploaded photos each, so enrollment quality gates apply.
2. It builds an 83-second test video from *different* photos of them: 4 never-registered strangers (2 scenes each) and 3 scenes with two people together.
3. It uploads the video and scores the timeline against the ground truth.

| Check | Result |
|---|---|
| Registered faces identified | 21 / 22 (96%) |
| Wrong identity given | **0** |
| Strangers kept "unknown" | 8 / 8 |
| Each stranger's scenes grouped together | 4 / 4 |
| Timeline accuracy | ±0.24 s |
| "When were Fidel Castro and Bill Simon together?" | correct |

The first run of this test found a real tracker bug. When a face vanished and someone new appeared in the same spot, the new person inherited the old identity, which gave 2 wrong identities and 2 strangers labelled as a registered person. Re-acquiring a track after a gap now needs strong evidence (similarity ≥ 0.45), and a regression test covers it.

```bash
python run.py                                   # terminal 1
python backend/scripts/kaggle_demo.py           # terminal 2
python backend/scripts/kaggle_demo.py --cleanup # remove the test people and video
```

## Tests

```bash
cd backend
python -m pytest
```

There are 24 tests covering the tracker (including scene-cut regressions), liveness, gallery, clustering, enrollment rules, right-to-be-forgotten deletion, the search planner, the scripted receptionist and the Claude tool loop (mocked), and the REST API.

---

## Project layout

```
backend/
  app/
    vision/      engine.py (YuNet+SFace) · tracker.py · liveness.py · quality.py · gallery.py
    services/    kiosk.py · agent.py · video_index.py · clustering.py · search.py · people.py · llm.py
    routes/      api.py (REST) · ws.py (WebSockets)
    db.py        SQLite schema, FTS5 search index, audit log
  scripts/       download_models.py · evaluate.py
  tests/
frontend/        React + TypeScript dashboard (Vite)
legacy/          The 2023 Tkinter + LBPH version
run.py           Cross-platform launcher
```

## Configuration

Every setting is an environment variable; see [`backend/.env.example`](backend/.env.example). The main ones are `MATCH_THRESHOLD`, `CLUSTER_THRESHOLD`, `VIDEO_SAMPLE_FPS`, `RETENTION_DAYS`, `CLAUDE_MODEL`, `CLAUDE_EFFORT` and `NOTIFY_WEBHOOK_URL` (Slack/Discord).

## Notes and limits

- The browser camera only works on `http://localhost` or over HTTPS. To use a tablet as the kiosk, put the server behind HTTPS (for example, a reverse proxy).
- The head-turn challenge stops photos and simple screen replays. It is not certified anti-spoofing; a passive anti-spoofing model would be the next step.
- Videos are decoded by OpenCV's bundled FFmpeg. Browsers can only play common codecs (H.264 MP4, WebM). Other files are still indexed, but the in-page player can't show them.
- Face recognition accuracy varies with lighting, camera quality and demographics. Measure it on your own data with `evaluate.py` before relying on it.
