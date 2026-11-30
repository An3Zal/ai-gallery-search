"""
폴더 안 사진을 한 번에 등록하고 등록 시간·토큰·예상 비용을 측정합니다.

    python scripts/bulk_register.py dataset/test_100            # config 대로 (기본 Mock)
    python scripts/bulk_register.py dataset/test_100 --real     # 실제 Vision 호출 (비용 발생, 시작 전 확인)
    python scripts/bulk_register.py dataset/test_100 --real --limit 10 --yes

- 하위 폴더까지 config.SUPPORTED_EXTENSIONS 사진을 모두 찾습니다.
- 이미 등록된 사진(같은 해시)은 다시 분석하지 않고 "중복"으로 셉니다 (비용 없음).
- 실제로 등록된 결과는 data/recall/ 에 저장됩니다. make_mock_data.py --reset 을 돌리면 함께 지워지니 주의하세요.
- ⚠️ 같은 사진을 Mock 모드로 먼저 등록했다면 --real 에서도 "중복"으로 건너뛰어 Mock 결과가 남습니다.
  실제 측정 전에는 python scripts/make_mock_data.py --reset 으로 data/recall/ 을 비우고 시작하세요.
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from system.data_manager import PhotoError, analyzer, config, register_photo  # noqa: E402

# ponytail: 가격은 직접 적은 값. OpenAI 가격·환율이 바뀌면 여기만 고치세요 (USD / 100만 토큰).
PRICE_INPUT_PER_1M = 0.40
PRICE_OUTPUT_PER_1M = 1.60
USD_TO_KRW = 1400
EST_SECONDS_PER_PHOTO = config.EST_SECONDS_PER_PHOTO
EST_KRW_PER_PHOTO = config.EST_KRW_PER_PHOTO

# 실제 호출 시 토큰 사용량을 모으기 위해 analyzer 함수를 감쌉니다 (라이브러리 코드는 그대로).
usage_log: list[dict[str, int]] = []
_original_analyze = analyzer.analyze_image_with_usage


def _analyze_and_log(jpeg_bytes: bytes) -> tuple[dict, dict[str, int]]:
    result, usage = _original_analyze(jpeg_bytes)
    usage_log.append(usage)
    return result, usage


analyzer.analyze_image_with_usage = _analyze_and_log


def find_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS)


def cost_krw(input_tokens: int, output_tokens: int) -> float:
    usd = input_tokens / 1e6 * PRICE_INPUT_PER_1M + output_tokens / 1e6 * PRICE_OUTPUT_PER_1M
    return usd * USD_TO_KRW


def confirm_real_run(count: int) -> bool:
    minutes = count * EST_SECONDS_PER_PHOTO / 60
    print(f"실제 Vision 호출: 최대 {count}장, 예상 약 {minutes:.1f}분 · 약 {count * EST_KRW_PER_PHOTO:.0f}원")
    print(f"(모델 {config.VISION_MODEL}, 이미 등록된 사진은 비용 없음)")
    return input("진행할까요? (y/N): ").strip().lower() == "y"


def main() -> int:
    parser = argparse.ArgumentParser(description="사진 일괄 등록 + 시간·비용 측정")
    parser.add_argument("folder", type=Path, help="사진 폴더")
    parser.add_argument("--real", action="store_true", help="config 와 상관없이 실제 Vision 호출")
    parser.add_argument("--limit", type=int, help="앞에서부터 N장만")
    parser.add_argument("--yes", action="store_true", help="실제 호출 확인 질문 생략")
    args = parser.parse_args()

    if not args.folder.is_dir():
        print(f"폴더가 없습니다: {args.folder}", file=sys.stderr)
        return 1
    images = find_images(args.folder)[:args.limit]
    if not images:
        print(f"사진이 없습니다: {args.folder}", file=sys.stderr)
        return 1

    if args.real:
        config.USE_MOCK_VISION = False
    if not config.USE_MOCK_VISION and not args.yes and not confirm_real_run(len(images)):
        print("취소했습니다.")
        return 0

    mode = "Mock" if config.USE_MOCK_VISION else f"실제 ({config.VISION_MODEL})"
    print(f"\n{len(images)}장 등록 시작 · Vision: {mode}\n")
    status_count: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    analyzed_seconds: list[float] = []
    failures: list[str] = []
    started = time.perf_counter()

    for i, path in enumerate(images, 1):
        t0 = time.perf_counter()
        try:
            res = register_photo(path)
        except PhotoError as e:
            status_count["실패"] += 1
            failures.append(f"{path.name}: {e}")
            print(f"[{i}/{len(images)}] 실패  {path.name}  {e}")
            continue
        elapsed = time.perf_counter() - t0
        record = res["record"]
        if res["is_duplicate"]:
            status_count["중복"] += 1
            state = "중복"
        else:
            status_count["등록"] += 1
            categories[record["category"]] += 1
            analyzed_seconds.append(elapsed)
            state = "등록"
        summary = record["summary"]
        category = record["category"]
        print(f"[{i}/{len(images)}] {state}  {elapsed:5.2f}초  {category:<4} {summary}  ({path.name})")

    total_seconds = time.perf_counter() - started
    input_tokens = sum(u.get("input_tokens", 0) for u in usage_log)
    output_tokens = sum(u.get("output_tokens", 0) for u in usage_log)

    print("\n=== 결과 ===")
    print(f"전체 {len(images)}장 · 등록 {status_count['등록']} · 중복 {status_count['중복']} · 실패 {status_count['실패']}")
    print(f"총 시간 {total_seconds:.1f}초", end="")
    if analyzed_seconds:
        avg = sum(analyzed_seconds) / len(analyzed_seconds)
        print(f" · 새 사진 1장 평균 {avg:.2f}초 (최대 {max(analyzed_seconds):.2f}초)", end="")
    print()
    print("카테고리:", dict(categories))
    if usage_log:
        krw = cost_krw(input_tokens, output_tokens)
        print(f"토큰 입력 {input_tokens:,} · 출력 {output_tokens:,} · Vision 호출 {len(usage_log)}회")
        print(f"예상 비용 약 {krw:.1f}원 (1장 평균 {krw / len(usage_log):.2f}원, 단가 {PRICE_INPUT_PER_1M}/{PRICE_OUTPUT_PER_1M} USD·1M, 환율 {USD_TO_KRW})")
    if failures:
        print("\n실패 목록:")
        for line in failures:
            print(" -", line)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
