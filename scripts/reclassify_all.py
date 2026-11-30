"""
카테고리나 분류 모델이 바뀌었을 때 전체 사진을 다시 분류합니다.
Vision 결과는 저장된 것을 쓰므로 API 비용이 들지 않습니다.
사용자가 화면에서 직접 고친 카테고리는 바꾸지 않습니다.

    python scripts/reclassify_all.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from system.data_manager.api import apply_classification, classify_photo, list_photos  # noqa: E402



def main() -> None:
    counts: Counter[str] = Counter()
    skipped = 0
    for photo in list_photos():
        result = classify_photo(photo["photo_id"])
        if apply_classification(photo["photo_id"], result):
            counts[result["category"]] += 1
        else:
            skipped += 1
    print("재분류 완료:", dict(counts), f"/ 직접 수정이라 건너뜀: {skipped}장")


if __name__ == "__main__":
    main()
