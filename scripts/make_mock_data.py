"""
Mock Data 생성: 카테고리별 가짜 사진을 만들어 실제 파이프라인으로 등록합니다.
화면·검색 담당자가 진짜 모델 없이 개발을 시작할 때 사용하세요.

    python scripts/make_mock_data.py            # 카테고리당 4장 (기본)
    python scripts/make_mock_data.py --per 6 --reset
"""
import argparse
import io
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw  # noqa: E402

from system.data_manager import config, register_photo  # noqa: E402

# 키는 영어 라벨 (한국어 이름이 바뀌어도 그대로 동작)
COLORS = {"food": (244, 162, 97), "travel": (42, 157, 143), "information": (138, 145, 160),
          "fashion": (231, 111, 140), "coupon": (233, 196, 106), "people": (120, 144, 230),
          "animal": (150, 110, 80), "unclassified": (180, 180, 180)}


def fake_image(category: str, n: int) -> bytes:
    """카테고리 색 배경 + 번호가 있는 가짜 사진 (해시가 겹치지 않게 노이즈 추가)."""
    w, h = random.choice([(1080, 1920), (1600, 1200), (1200, 1200)])
    img = Image.new("RGB", (w, h), COLORS[config.CATEGORY_LABEL[category]])
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, w - 40, h - 40], outline=(255, 255, 255), width=12)
    d.text((80, 80), f"MOCK {category} #{n}", fill=(255, 255, 255))
    for _ in range(40):
        x, y = random.randrange(w), random.randrange(h)
        d.ellipse([x, y, x + 30, y + 30], fill=tuple(random.randrange(256) for _ in range(3)))
    buf = io.BytesIO()
    img.save(buf, format="PNG" if w == 1080 else "JPEG")
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=4, help="카테고리당 사진 수")
    ap.add_argument("--reset", action="store_true", help="기존 data/recall/ 삭제 후 생성 (모델 팀 data/images 등은 그대로)")
    args = ap.parse_args()

    if not config.USE_MOCK_VISION:
        sys.exit("config.USE_MOCK_VISION=True 일 때만 실행하세요 (API 비용 방지).")
    if args.reset and config.DATA_DIR.exists():
        shutil.rmtree(config.DATA_DIR)

    random.seed(42)
    count = 0
    for cat in config.ALL_CATEGORIES:
        n_photos = 2 if cat == config.UNCLASSIFIED else args.per
        for i in range(1, n_photos + 1):
            data = fake_image(cat, i)
            name = f"Screenshot_{cat}_{i}.png" if data[:4] == b"\x89PNG" else f"IMG_{cat}_{i}.jpg"
            res = register_photo(_Named(data, name), mock_hint=cat)
            r = res["record"]
            photo_id, category = r["photo_id"], r["category"]
            confidence, summary = r["confidence"], r["summary"]
            print(f"{photo_id}  {category:<4} ({confidence:.2f})  {summary}")
            count += 1
    print(f"\n{count}장 등록 완료 → {config.DATA_DIR}")


class _Named(io.BytesIO):
    def __init__(self, data: bytes, name: str) -> None:
        super().__init__(data)
        self.name = name


if __name__ == "__main__":
    main()
