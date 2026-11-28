"""
Re:Call 공통 설정 파일

카테고리, 경로, 기준값은 모두 여기에만 적습니다.
다른 코드(화면, 검색, 모델 연동)는 값을 직접 쓰지 말고 이 파일에서 불러 쓰세요.

    from system.data_manager.config import CATEGORIES
"""
from pathlib import Path

# ── 카테고리 ──────────────────────────────────────────────
# 데이터수집/전처리 팀 확정안 (2026-11-28)
# 바뀌면 이 목록만 고치고 scripts/reclassify_all.py 를 실행하세요.
CATEGORIES = ["음식", "여행", "정보", "패션"]

# 모델 신뢰도가 기준보다 낮을 때 붙이는 값 (셀카, 반려동물, 풍경 등)
UNCLASSIFIED = "미분류"

# 화면 탭 등에서 쓸 전체 선택지
ALL_CATEGORIES = CATEGORIES + [UNCLASSIFIED]

# 이 값보다 신뢰도가 낮으면 미분류 처리 (모델 팀과 최종 협의 필요)
CONFIDENCE_THRESHOLD = 0.5

# ── 경로 ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"        # 전처리된 원본 사진 (photo_id.jpg)
METADATA_DIR = DATA_DIR / "metadata"   # 사진별 정보 (photo_id.json)
INDEX_PATH = DATA_DIR / "index.json"   # 전체 사진 요약 목록 (빠른 조회용)

MODEL_DIR = PROJECT_ROOT / "models"    # 모델 팀이 전달한 .pkl / .pt 파일 위치

# ── 전처리 ───────────────────────────────────────────────
MAX_IMAGE_SIDE = 1024                  # 긴 변 기준 리사이즈 (Vision 비용 절감)
SAVE_FORMAT = "JPEG"
SAVE_QUALITY = 90
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic"}

# ── 개발 모드 ─────────────────────────────────────────────
# True 이면 OpenAI Vision / 분류 모델 / Vector Store 대신 가짜(Mock) 결과를 씁니다.
# 실제 연동이 끝나면 False 로 바꾸세요.
USE_MOCK_VISION = True
USE_MOCK_CLASSIFIER = True
USE_MOCK_VECTOR_STORE = True

SCHEMA_VERSION = "1.0"
