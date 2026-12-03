"""Fetch the LFW face dataset from Kaggle (jessicali9530/lfw-dataset, ~112 MB).

Public datasets download without a Kaggle account. If Kaggle ever asks for credentials,
create an API token at kaggle.com -> Settings -> API and save it as ~/.kaggle/kaggle.json
(Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json).

    pip install kagglehub
    python backend/scripts/kaggle_data.py        # prints the local folder
"""

from __future__ import annotations

from pathlib import Path

LFW_DATASET = "jessicali9530/lfw-dataset"


def lfw_root() -> Path:
    """Download (cached after the first time) and return the folder containing pairs.csv."""
    try:
        import kagglehub
    except ImportError as e:
        raise SystemExit("kagglehub is not installed: pip install kagglehub") from e
    return Path(kagglehub.dataset_download(LFW_DATASET))


def lfw_images_dir(root: Path) -> Path:
    """Folder with one sub-folder per person (the Kaggle archive nests it twice)."""
    for cand in (root / "lfw-deepfunneled" / "lfw-deepfunneled", root / "lfw-deepfunneled", root / "lfw"):
        if cand.is_dir() and any(p.is_dir() for p in cand.iterdir()):
            return cand
    raise SystemExit(f"Could not find the LFW image folders under {root}")


def lfw_image(images: Path, name: str, num: int | str) -> Path:
    return images / name / f"{name}_{int(num):04d}.jpg"


def lfw_pairs(root: Path) -> list[tuple[Path, Path, bool, int]]:
    """Official LFW protocol: 6000 pairs in 10 folds of 300 genuine + 300 impostor.

    pairs.csv rows are either `name,n1,n2` (same person) or `name1,n1,name2,n2` (different).
    Returns (image_a, image_b, same_person, fold).
    """
    images = lfw_images_dir(root)
    rows = []
    for line in (root / "pairs.csv").read_text().splitlines()[1:]:
        parts = [p for p in line.strip().split(",") if p != ""]
        if len(parts) == 3:
            rows.append((lfw_image(images, parts[0], parts[1]), lfw_image(images, parts[0], parts[2]), True))
        elif len(parts) == 4:
            rows.append((lfw_image(images, parts[0], parts[1]), lfw_image(images, parts[2], parts[3]), False))
    return [(a, b, same, i // 600) for i, (a, b, same) in enumerate(rows)]


if __name__ == "__main__":
    r = lfw_root()
    print(r)
    print(f"images: {lfw_images_dir(r)}  pairs: {len(lfw_pairs(r))}")
