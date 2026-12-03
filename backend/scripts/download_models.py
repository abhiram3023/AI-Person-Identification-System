"""Download the two face models from OpenCV's official model zoo (about 39 MB in total).

    python backend/scripts/download_models.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DETECTOR_URL, RECOGNIZER_URL, settings  # noqa: E402

MIN_BYTES = {settings.detector_file: 200_000, settings.recognizer_file: 30_000_000}


def fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size >= MIN_BYTES[dest.name]:
        print(f"  ok      {dest.name}")
        return
    print(f"  fetch   {dest.name} ...", flush=True)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    if tmp.stat().st_size < MIN_BYTES[dest.name]:
        tmp.unlink()
        raise SystemExit(f"Download of {dest.name} looks wrong (too small). Check your network and retry.")
    tmp.replace(dest)
    print(f"  saved   {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    print(f"Models folder: {settings.models_dir}")
    fetch(DETECTOR_URL, settings.detector_path)
    fetch(RECOGNIZER_URL, settings.recognizer_path)
    print("Done.")


if __name__ == "__main__":
    main()
