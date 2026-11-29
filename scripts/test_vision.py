"""
OpenAI Vision 단건 테스트: 사진 1장을 실제 API 로 분석해 결과·시간·토큰을 출력합니다.
등록(저장)은 하지 않습니다. config.USE_MOCK_VISION 값과 상관없이 실제로 호출하니 비용이 듭니다.
개인정보가 담긴 사진은 쓰지 마세요 (외부 API 로 전송됨).

    python scripts/test_vision.py 사진.jpg [사진2.png ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from system.data_manager import analyzer, config, preprocess  # noqa: E402


def analyze_file(path: Path) -> None:
    """실제 등록과 같은 전처리(회전 보정 → RGB → 긴 변 1024px → JPEG) 후 분석합니다."""
    jpeg = preprocess.to_jpeg_bytes(preprocess.normalize(preprocess.load_image(path.read_bytes())))
    start = time.perf_counter()
    result, usage = analyzer.analyze_image_with_usage(jpeg)
    elapsed = time.perf_counter() - start
    print(f"=== {path.name} (model={config.VISION_MODEL}, detail={config.VISION_IMAGE_DETAIL})")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"걸린 시간: {elapsed:.2f}초")
    print(f"토큰: {json.dumps(usage)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenAI Vision 단건 테스트 (저장 안 함)")
    parser.add_argument("images", nargs="+", type=Path, help="분석할 이미지 경로")
    args = parser.parse_args()
    failed = 0
    for path in args.images:
        try:
            analyze_file(path)
        except (OSError, ValueError, RuntimeError) as e:
            failed += 1
            print(f"[error] {path}: {e}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
