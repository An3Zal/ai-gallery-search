"""
분류 모델 연동

지금은 USE_MOCK_CLASSIFIER=True 라서 키워드 규칙으로 가짜 분류를 합니다.
모델 팀이 .pkl(TF-IDF+로지스틱 회귀) 를 주면 _predict_with_model() 을 완성하세요.

반환 형식: {"category": str, "confidence": float}
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from . import config

# Mock 규칙: 텍스트에 포함된 단어 수로 점수 계산
_MOCK_RULES = {
    "음식": ["케이크", "라멘", "메뉴판", "디저트", "카페", "맛집", "음식", "식당", "한식", "커피"],
    "여행": ["여행", "바다", "해변", "호텔", "숙소", "관광", "야경", "항공", "제주", "오사카"],
    "정보": ["강의", "공부", "레시피", "일정", "슬라이드", "문서", "블로그", "요리법"],
    "쿠폰": ["기프티콘", "바코드", "쿠폰", "교환권", "유효기간", "할인권"],
    "패션": ["코트", "옷", "신발", "운동화", "스니커즈", "코디", "패션", "니트", "청바지", "가방"],
}


def classify_text(text: str) -> dict[str, Any]:
    if config.USE_MOCK_CLASSIFIER:
        result = _mock_predict(text)
    else:
        result = _predict_with_model(text)
    if result["confidence"] < config.CONFIDENCE_THRESHOLD:
        result["category"] = config.UNCLASSIFIED
    return result


def _mock_predict(text: str) -> dict[str, Any]:
    scores = {c: sum(text.count(w) for w in _MOCK_RULES.get(c, [])) for c in config.CATEGORIES}
    total = sum(scores.values())
    if total == 0:
        return {"category": config.UNCLASSIFIED, "confidence": 0.0}
    best = max(scores, key=scores.get)
    # 화면 테스트용으로 0.55~0.98 사이에서 텍스트마다 고정된 값을 만듦
    share = scores[best] / total
    jitter = (sum(map(ord, text)) % 30) / 100
    return {"category": best, "confidence": round(min(0.98, 0.55 + 0.15 * share + jitter), 3)}


@lru_cache(maxsize=1)
def _load_model() -> Any:
    """TODO: 모델 팀에게 받은 파일명으로 수정."""
    import joblib
    return joblib.load(config.MODEL_DIR / "tfidf_logreg.pkl")


def to_category(label: int | str) -> str:
    """모델 출력 라벨(정수 0~4 또는 영어 이름 "coupon" 등)을 한국어 카테고리로 바꿉니다."""
    if isinstance(label, str) and label in config.CATEGORIES:
        return label
    if isinstance(label, str) and not label.isdigit():
        if label not in config.CATEGORY_DISPLAY:
            raise ValueError(f"알 수 없는 라벨: {label}")
        return config.CATEGORY_DISPLAY[label]
    index = int(label)  # numpy 정수, "4" 같은 문자열 숫자 포함
    if not 0 <= index < len(config.LABEL_NAMES):
        raise ValueError(f"알 수 없는 라벨 번호: {index}")
    return config.CATEGORY_DISPLAY[config.LABEL_NAMES[index]]


def _predict_with_model(text: str) -> dict[str, Any]:
    """TODO: 모델 팀 predict() 규격에 맞춰 수정. 라벨은 model.classes_ 를 to_category() 로 변환."""
    model = _load_model()
    proba = model.predict_proba([text])[0]
    idx = int(proba.argmax())
    return {"category": to_category(model.classes_[idx]), "confidence": round(float(proba[idx]), 3)}
