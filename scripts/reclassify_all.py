"""
카테고리나 분류 모델이 바뀌었을 때 전체 사진을 다시 분류합니다.
Vision 결과는 저장된 것을 쓰므로 API 비용이 들지 않습니다.

    python scripts/reclassify_all.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from system.data_manager.api import classify_photo, list_photos, update_category  # noqa: E402



def main() -> None:
    counts: Counter[str] = Counter()
    for photo in list_photos():
        result = classify_photo(photo["photo_id"])
        update_category(photo["photo_id"], result)
        counts[result["category"]] += 1
    print("재분류 완료:", dict(counts))


if __name__ == "__main__":
    main()
