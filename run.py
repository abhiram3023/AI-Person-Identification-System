"""One command to start everything, on Windows, macOS or Linux.

    python run.py                 # download models if needed, build the dashboard if needed, start
    python run.py --port 9000
    python run.py --no-browser
    python run.py --rebuild-ui    # force a fresh `npm run build`

Prerequisites: Python 3.10+ with `pip install -r backend/requirements.txt`,
and Node.js 18+ only if the dashboard has not been built yet.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"


def check_python() -> None:
    if sys.version_info < (3, 10):
        sys.exit(f"Python 3.10+ is required (you have {sys.version.split()[0]}).")
    missing = []
    for mod in ("cv2", "fastapi", "uvicorn", "numpy", "anthropic", "python_multipart"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        sys.exit(
            f"Missing Python packages: {', '.join(missing)}\n"
            f"Install them with:  {Path(sys.executable).name} -m pip install -r backend/requirements.txt"
        )


def ensure_models() -> None:
    sys.path.insert(0, str(BACKEND))
    from scripts.download_models import main as download  # noqa: E402

    download()


def ensure_ui(rebuild: bool) -> None:
    dist = FRONTEND / "dist" / "index.html"
    if dist.is_file() and not rebuild:
        return
    npm = shutil.which("npm") or shutil.which("npm.cmd")  # npm.cmd on Windows
    if not npm:
        print("! Node.js/npm not found - the API will run, but the dashboard is not built.\n"
              "  Install Node.js 18+ from https://nodejs.org and run this again.")
        return
    print("Building the dashboard (first run only)...")
    if not (FRONTEND / "node_modules").is_dir():
        subprocess.run([npm, "install", "--no-fund", "--no-audit"], cwd=FRONTEND, check=True)
    subprocess.run([npm, "run", "build"], cwd=FRONTEND, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 to allow other devices (camera needs https there)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--rebuild-ui", action="store_true")
    args = ap.parse_args()

    check_python()
    ensure_models()
    ensure_ui(args.rebuild_ui)

    os.environ.setdefault("PUBLIC_BASE_URL", f"http://localhost:{args.port}")
    os.chdir(BACKEND)
    sys.path.insert(0, str(BACKEND))
    url = f"http://localhost:{args.port}"
    if not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(2.0), webbrowser.open(url)), daemon=True).start()
    print(f"\n  Dashboard:  {url}\n  API docs:   {url}/docs\n")

    import uvicorn

    # Open dashboard WebSockets would otherwise keep Ctrl-C waiting forever.
    uvicorn.run("app.main:app", host=args.host, port=args.port, log_level="info", timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
