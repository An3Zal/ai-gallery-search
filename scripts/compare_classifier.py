"""
분류 모델 성능 비교: 설명 문장(DESC) 반영 비율 ALPHA 별 정확도·Macro F1

파일 이름이 카테고리 이름으로 시작하는 사진만 씁니다 (예: 맛집3.jpg → 정답 맛집).
저장된 데이터는 바꾸지 않고, OpenAI 도 호출하지 않습니다 (PC 에서 SigLIP 만 실행).

    python scripts/compare_classifier.py C:\\Users\\EZ\\Pictures
    python scripts/compare_classifier.py 폴더 --alphas 0 0.3 0.5 --detail
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from system.data_manager import classifier, config, preprocess  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic"}


def label_of(path: Path) -> str | None:
    """파일 이름 앞부분이 카테고리 이름이면 정답으로 사용"""
    for category in config.CATEGORIES:
        if path.stem.startswith(category):
            return category
    return None


def collect(folders: list[Path]) -> list[tuple[Path, str]]:
    """하위 폴더까지 정답 있는 사진을 모으고, 같은 사진(같은 해시)은 한 번만 씀"""
    seen: set[str] = set()
    items = []
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            label = label_of(path)
            if not label or path.suffix.lower() not in IMAGE_EXTS:
                continue
            digest = preprocess.file_hash(path.read_bytes())
            if digest not in seen:
                seen.add(digest)
                items.append((path, label))
    return items


def macro_f1(pairs: list[tuple[str, str]]) -> float:
    """정답이 있는 카테고리 기준 Macro F1 (미분류 예측은 오답)"""
    scores = []
    for category in sorted({answer for answer, _ in pairs}):
        tp = sum(1 for a, p in pairs if a == category and p == category)
        fp = sum(1 for a, p in pairs if a != category and p == category)
        fn = sum(1 for a, p in pairs if a == category and p != category)
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)


def main() -> None:
    # 윈도우 콘솔(cp949)에서 한글·기호가 깨지거나 오류 나지 않게
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="ALPHA 별 분류 성능 비교")
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.3, 0.5, 0.7])
    parser.add_argument("--detail", action="store_true", help="사진별 결과 출력")
    args = parser.parse_args()

    items = collect(args.folders)
    if not items:
        sys.exit("정답 있는 사진이 없습니다 (파일 이름이 카테고리 이름으로 시작해야 함)")
    print(f"사진 {len(items)}장: {dict(Counter(label for _, label in items))}")
    threshold = classifier._load_bundle().get("threshold", config.CONFIDENCE_THRESHOLD)

    results: dict[float, list[tuple[str, float]]] = {alpha: [] for alpha in args.alphas}
    for path, _ in items:
        img = preprocess.normalize(preprocess.load_image(path.read_bytes()))
        for alpha in args.alphas:
            r = classifier._predict_with_model(img, "", alpha=alpha)
            category = r["category"] if r["confidence"] >= threshold else config.UNCLASSIFIED
            results[alpha].append((category, r["confidence"]))

    print(f"\n미분류 기준값 {threshold}")
    print(f"{'ALPHA':>6} {'정확도':>8} {'Macro F1':>9} {'미분류':>6}   카테고리별 정답 수")
    for alpha in args.alphas:
        pairs = [(label, pred) for (_, label), (pred, _) in zip(items, results[alpha])]
        correct = sum(a == p for a, p in pairs)
        unclassified = sum(p == config.UNCLASSIFIED for _, p in pairs)
        per = {c: f"{sum(a == p == c for a, p in pairs)}/{sum(a == c for a, _ in pairs)}"
               for c in config.CATEGORIES if any(a == c for a, _ in pairs)}
        print(f"{alpha:>6} {correct / len(pairs):>8.1%} {macro_f1(pairs):>9.3f} {unclassified:>6}   {per}")

    if args.detail:
        print("\n사진별 결과 (틀린 것은 ✗)")
        for i, (path, label) in enumerate(items):
            cells = []
            for alpha in args.alphas:
                pred, conf = results[alpha][i]
                cells.append(f"{'' if pred == label else '✗'}{pred} {conf:.2f}")
            print(f"{path.name:<28} 정답 {label:<4} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
