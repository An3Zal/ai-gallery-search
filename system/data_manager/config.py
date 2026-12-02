"""
Re:Call 공통 설정 파일

카테고리, 경로, 기준값은 모두 여기에만 적습니다.
다른 코드(화면, 검색, 모델 연동)는 값을 직접 쓰지 말고 이 파일에서 불러 쓰세요.

    from system.data_manager.config import CATEGORIES
"""
from datetime import timedelta, timezone
from pathlib import Path

# ── 카테고리 ──────────────────────────────────────────────
# 데이터수집/전처리 팀 기준 (labeling.py 라벨 + 노션 "진행 방향" 한국어 이름). 이름은 항상 그 팀 기준을 따릅니다.
# 리스트 순서 = 정수 라벨 (fashion=0 ... animal=6). 모델 출력 번호와 같으니 순서를 바꾸지 마세요.
# 바뀌면 이 두 값만 고치고 scripts/reclassify_all.py --sync 를 실행하세요.
# 12-02: 인물(people=5)·동물(animal=6) 추가 (labeling.py, 모델 팀 7개 카테고리 모델)
LABEL_NAMES = ["fashion", "food", "travel", "information", "coupon", "people", "animal"]
CATEGORY_DISPLAY = {"fashion": "패션", "food": "맛집", "travel": "여행",
                    "information": "정보", "coupon": "쿠폰", "people": "인물", "animal": "동물"}

# 저장·화면에 쓰는 한국어 카테고리 (라벨 순서와 같음)
CATEGORIES = [CATEGORY_DISPLAY[name] for name in LABEL_NAMES]

# 모델 신뢰도가 기준보다 낮을 때 붙이는 값 (어느 카테고리인지 확신이 없는 사진)
UNCLASSIFIED = "미분류"
UNCLASSIFIED_LABEL = "unclassified"    # 모델 팀 코드의 미분류 이름

# 한국어 값 → 영어 라벨. 코드 안(Mock 데이터 등)에서는 한국어 대신 영어 라벨을 키로 씁니다
CATEGORY_LABEL = {**{display: label for label, display in CATEGORY_DISPLAY.items()}, UNCLASSIFIED: UNCLASSIFIED_LABEL}

# 화면 탭 등에서 쓸 전체 선택지
ALL_CATEGORIES = CATEGORIES + [UNCLASSIFIED]

# 이 값보다 신뢰도가 낮으면 미분류 처리. Mock 분류기용 (실제 모델은 모델 파일의 threshold, 현재 0.6)
CONFIDENCE_THRESHOLD = 0.5

# ── 경로 ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 모델 팀 학습 코드가 data/images/<카테고리>/, data/test_images/ 를 쓰므로 겹치지 않게 data/recall/ 아래에 저장
DATA_DIR = PROJECT_ROOT / "data" / "recall"
IMAGE_DIR = DATA_DIR / "images"        # 전처리된 원본 사진 (photo_id.jpg)
METADATA_DIR = DATA_DIR / "metadata"   # 사진별 정보 (photo_id.json)
INDEX_PATH = DATA_DIR / "index.json"   # 전체 사진 요약 목록 (빠른 조회용)

MODEL_DIR = PROJECT_ROOT / "models"    # 모델 팀이 전달한 파일 위치
CLASSIFIER_MODEL_PATH = MODEL_DIR / "photo_siglip.joblib"   # Train_vit_siglip.py 결과

# ── 전처리 ───────────────────────────────────────────────
MAX_IMAGE_SIDE = 1024                  # 긴 변 기준 리사이즈 (Vision 비용 절감)
SAVE_FORMAT = "JPEG"
SAVE_QUALITY = 90
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}  # HEIC 는 pillow-heif 필요

# ── 폴더 등록 (화면에서 경로 입력) ────────────────────────
FOLDER_REGISTER_LIMIT = None           # 한 번에 등록할 최대 장수. None 이면 폴더 전체
EST_SECONDS_PER_PHOTO = 4.0            # 실제 Vision 1장 평균 (2026-11-29 테스트). 예상 시간 안내용
EST_KRW_PER_PHOTO = 1.0                # 실제 Vision 1장 평균 비용(원). 예상 비용 안내용

# ── OpenAI Vision ────────────────────────────────────────
# API 키는 프로젝트 최상위 .env 의 OPENAI_API_KEY 에서 읽습니다 (코드에 쓰지 마세요).
VISION_MODEL = "gpt-4.1-mini"
VISION_IMAGE_DETAIL = "auto"           # "low" 로 바꾸면 비용↓, 작은 글자 OCR 정확도↓
VISION_TEMPERATURE = 0.0               # 0 이면 같은 사진에 매번 비슷한 결과 (지어내기 감소)
VISION_MAX_RETRIES = 2                # 429·네트워크·5xx 오류 시 SDK 자동 재시도 횟수
VISION_TIMEOUT = 60.0                  # 요청 1건 제한 시간(초)

# ── 개발 모드 ─────────────────────────────────────────────
# True 이면 OpenAI Vision / 분류 모델 / Vector Store 대신 가짜(Mock) 결과를 씁니다.
# 실제 연동이 끝나면 False 로 바꾸세요.
USE_MOCK_VISION = True
USE_MOCK_CLASSIFIER = True
USE_MOCK_VECTOR_STORE = True

# ── 촬영 위치 주소 변환 (geocode.py) ─────────────────────────
# True 이면 등록 때 GPS 좌표를 OpenStreetMap 으로 보내 한국어 주소로 바꿉니다 (사진은 안 보냄).
# 기본은 False (외부 전송 없음). 웹 화면의 AI 모드에서 켭니다. 팀 결정 (2026-12-01)
USE_REVERSE_GEOCODE = False
GEOCODE_URL = "https://nominatim.openstreetmap.org/reverse"
GEOCODE_USER_AGENT = "ReCall-gallery-search/1.0 (education project)"
GEOCODE_ZOOM = 14                      # 14 = 동·읍 수준 (높을수록 도로명까지)
GEOCODE_MIN_INTERVAL = 1.1             # Nominatim 규칙: 1초에 1번 이하
GEOCODE_TIMEOUT = 10.0

SCHEMA_VERSION = "1.3"                 # 1.1: is_manual_category / 1.2: source_path / 1.3: location.name·country (2026-12-01)

# 시간대 없는 날짜(EXIF 촬영일, 등록일)를 유닉스 시간으로 바꿀 때 기준 (한국 시간)
LOCAL_TZ = timezone(timedelta(hours=9))
