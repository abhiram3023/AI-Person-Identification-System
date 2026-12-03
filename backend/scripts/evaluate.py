"""Measure recognition accuracy and choose the match threshold from data.

Two modes:

  1. Official LFW benchmark (dataset fetched from Kaggle automatically):
         python backend/scripts/evaluate.py --lfw
     6000 labelled pairs, 10-fold protocol: the threshold is chosen on 9 folds and accuracy
     measured on the 10th, so the number is comparable with published results.

  2. Your own photos, one folder per person:
         python backend/scripts/evaluate.py my_faces/
     Every same-person pair is genuine, a sample of different-person pairs is impostor.

Add --compare-lbph to score the 2023 method (LBPH) on the same pairs. That needs the
cv2.face module from opencv-contrib-python, so run it from a separate environment.

Reported: ROC AUC, equal error rate, TAR @ FAR=1% / 0.1% (share of genuine pairs accepted when
only 1% / 0.1% of impostors get through), the threshold for FAR=1% (-> MATCH_THRESHOLD),
and in LFW mode the 10-fold verification accuracy. Results: eval_reports/<time>.json (+ roc.png).
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import settings  # noqa: E402
from app.vision.engine import FaceEngine  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FaceCache:
    """Embeds each image once. Images where no face is found are remembered as failures."""

    def __init__(self, engine: FaceEngine):
        self.engine = engine
        self.emb: dict[Path, np.ndarray | None] = {}
        self.gray: dict[Path, np.ndarray] = {}

    def get(self, path: Path) -> np.ndarray | None:
        if path not in self.emb:
            img = cv2.imread(str(path))
            obs = self.engine.analyze(img) if img is not None else []
            if obs:
                # LFW-style photos are centred on the subject: take the face closest to the centre.
                h, w = img.shape[:2]
                best = min(obs, key=lambda o: (o.face.bbox[0] + o.face.bbox[2] / 2 - w / 2) ** 2 + (o.face.bbox[1] + o.face.bbox[3] / 2 - h / 2) ** 2)
                self.emb[path] = best.embedding
                self.gray[path] = cv2.cvtColor(best.aligned, cv2.COLOR_BGR2GRAY)
            else:
                self.emb[path] = None
        return self.emb[path]

    @property
    def failures(self) -> int:
        return sum(1 for v in self.emb.values() if v is None)


def folder_pairs(root: Path, max_impostor: int, seed: int = 0) -> list[tuple[Path, Path, bool, int]]:
    files = [(p.name, f) for p in sorted(root.iterdir()) if p.is_dir() for f in sorted(p.iterdir()) if f.suffix.lower() in IMG_EXT]
    genuine, impostor = [], []
    for (la, fa), (lb, fb) in itertools.combinations(files, 2):
        (genuine if la == lb else impostor).append((fa, fb, la == lb, 0))
    random.Random(seed).shuffle(impostor)
    return genuine + impostor[:max_impostor]


def roc(scores: np.ndarray, same: np.ndarray) -> dict:
    """Higher score = more likely the same person."""
    thresholds = np.unique(scores)[::-1]
    gen, imp = scores[same], scores[~same]
    tar = np.array([(gen >= t).mean() for t in thresholds])
    far = np.array([(imp >= t).mean() for t in thresholds])
    frr = 1 - tar
    k = int(np.argmin(np.abs(far - frr)))
    auc = float(np.trapezoid(np.concatenate([[0], tar, [1]]), np.concatenate([[0], far, [1]])))

    def at_far(target: float) -> tuple[float, float]:
        ok = np.where(far <= target)[0]
        if len(ok) == 0:
            return 0.0, float("nan")
        i = ok[-1]
        return float(tar[i]), float(thresholds[i])

    t1, th1 = at_far(0.01)
    t01, th01 = at_far(0.001)
    return {
        "auc": round(auc, 4),
        "eer": round(float((far[k] + frr[k]) / 2), 4),
        "eer_threshold": round(float(thresholds[k]), 4),
        "tar_at_far_1pct": round(t1, 4),
        "threshold_at_far_1pct": round(th1, 4),
        "tar_at_far_0.1pct": round(t01, 4),
        "threshold_at_far_0.1pct": round(th01, 4),
        "_curve": (far.tolist(), tar.tolist()),
    }


def tenfold_accuracy(scores: np.ndarray, same: np.ndarray, folds: np.ndarray) -> dict:
    """LFW protocol: best threshold on 9 folds, accuracy on the held-out fold."""
    accs, ths = [], []
    cands = np.unique(scores)
    for f in range(int(folds.max()) + 1):
        train, test = folds != f, folds == f
        acc_train = [((scores[train] >= t) == same[train]).mean() for t in cands]
        t = cands[int(np.argmax(acc_train))]
        ths.append(float(t))
        accs.append(float(((scores[test] >= t) == same[test]).mean()))
    return {"accuracy_mean": round(float(np.mean(accs)), 4), "accuracy_std": round(float(np.std(accs)), 4), "threshold_mean": round(float(np.mean(ths)), 4)}


def lbph_score(a: np.ndarray, b: np.ndarray) -> float:
    """LBPH (the 2023 method): chi-square distance between LBP histograms, negated so higher = more similar."""
    r = cv2.face.LBPHFaceRecognizer_create()
    r.train([cv2.resize(a, (200, 200))], np.array([0]))
    _, dist = r.predict(cv2.resize(b, (200, 200)))
    return -float(dist)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, nargs="?", help="folder with one sub-folder per person")
    ap.add_argument("--lfw", action="store_true", help="official LFW pairs (downloaded from Kaggle)")
    ap.add_argument("--max-impostor", type=int, default=20000)
    ap.add_argument("--compare-lbph", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("eval_reports"))
    args = ap.parse_args()
    if not args.lfw and not args.dataset:
        ap.error("give a dataset folder or --lfw")

    engine = FaceEngine(settings.detector_path, settings.recognizer_path, settings.detection_score)
    t0 = time.time()
    if args.lfw:
        from kaggle_data import lfw_pairs, lfw_root

        root = lfw_root()
        pairs = lfw_pairs(root)
        name = f"LFW official pairs (Kaggle {root.parent.parent.name})"
    else:
        pairs = folder_pairs(args.dataset, args.max_impostor)
        name = str(args.dataset)

    cache = FaceCache(engine)
    print(f"Embedding faces for {len(pairs)} pairs...", flush=True)
    for i, (a, b, _, _) in enumerate(pairs):
        cache.get(a)
        cache.get(b)
        if i and i % 1000 == 0:
            print(f"  {i}/{len(pairs)} pairs ({time.time() - t0:.0f}s)", flush=True)

    same = np.array([p[2] for p in pairs])
    folds = np.array([p[3] for p in pairs])
    # A pair where a face could not be detected counts as "not the same person" (score -1),
    # so detection failures hurt the result instead of being silently dropped.
    sface = np.array([float(cache.emb[a] @ cache.emb[b]) if cache.emb[a] is not None and cache.emb[b] is not None else -1.0 for a, b, _, _ in pairs])
    report: dict = {
        "dataset": name,
        "pairs": len(pairs),
        "genuine_pairs": int(same.sum()),
        "impostor_pairs": int((~same).sum()),
        "images": len(cache.emb),
        "images_without_detected_face": cache.failures,
        "embedding_seconds": round(time.time() - t0, 1),
        "sface": roc(sface, same),
        "current_match_threshold": settings.match_threshold,
    }
    if args.lfw:
        report["sface"]["lfw_10fold"] = tenfold_accuracy(sface, same, folds)
    if args.compare_lbph:
        if not hasattr(cv2, "face"):
            print("cv2.face missing: install opencv-contrib-python in a separate environment for the LBPH baseline.")
        else:
            lb = np.array([lbph_score(cache.gray[a], cache.gray[b]) if a in cache.gray and b in cache.gray else -1e9 for a, b, _, _ in pairs])
            report["lbph"] = roc(lb, same)
            if args.lfw:
                report["lbph"]["lfw_10fold"] = tenfold_accuracy(lb, same, folds)
    report["seconds"] = round(time.time() - t0, 1)

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    curves = {k: report[k].pop("_curve") for k in ("sface", "lbph") if k in report}
    (args.out / f"{stamp}.json").write_text(json.dumps(report, indent=2))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        colors = {"sface": "#257de0", "lbph": "#f47230"}
        labels = {"sface": "SFace (v2)", "lbph": "LBPH (2023)"}
        for k, (far, tar) in curves.items():
            ax.plot(far, tar, color=colors[k], linewidth=2, label=f"{labels[k]}  AUC {report[k]['auc']}")
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("False accept rate (log scale)")
        ax.set_ylabel("True accept rate")
        ax.set_title(name, fontsize=10)
        ax.legend(loc="lower right", frameon=False)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(args.out / f"{stamp}-roc.png", dpi=150)
    except ImportError:
        pass

    s = report["sface"]
    print(json.dumps(report, indent=2))
    print(f"\nSFace: AUC {s['auc']}, EER {s['eer']:.2%}, TAR@FAR=1% {s['tar_at_far_1pct']:.2%}")
    if "lfw_10fold" in s:
        print(f"LFW 10-fold accuracy: {s['lfw_10fold']['accuracy_mean']:.2%} ± {s['lfw_10fold']['accuracy_std']:.2%}")
    if "lbph" in report:
        print(f"LBPH:  AUC {report['lbph']['auc']}, EER {report['lbph']['eer']:.2%}, TAR@FAR=1% {report['lbph']['tar_at_far_1pct']:.2%}")
    print(f"Suggested MATCH_THRESHOLD (FAR=1%): {s['threshold_at_far_1pct']:.3f}  (current {settings.match_threshold})")
    print(f"Report: {args.out / (stamp + '.json')}")


if __name__ == "__main__":
    main()
