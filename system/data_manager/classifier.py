"""
분류 모델 연동 (모델학습/평가 팀: SigLIP 2 NaFlex 이미지 특징 + 로지스틱 회귀)

USE_MOCK_CLASSIFIER=True 이면 Vision 텍스트의 키워드 규칙으로 가짜 분류를 합니다.
False 이면 models/photo_siglip.joblib 로 사진을 분류합니다 (torch, transformers 필요).

    사진 → SigLIP 2 이미지 특징(768차원, L2 정규화) → (use_ocr 이면 TF-IDF 글자 특징) → 로지스틱 회귀

전처리·특징 추출은 main 의 Train_vit_siglip.py 와 같게 맞춥니다. 모델 팀 코드가 바뀌면 여기를 맞추세요.

반환 형식: {"category": str, "confidence": float}
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from PIL import Image

from . import config, schema

# Mock 규칙: 텍스트에 포함된 단어 수로 점수 계산. 키는 영어 라벨 (한국어 이름이 바뀌어도 그대로 동작)
_MOCK_RULES = {
    "food": ["케이크", "라멘", "메뉴판", "디저트", "카페", "맛집", "음식", "식당", "한식", "커피"],
    "travel": ["여행", "바다", "해변", "호텔", "숙소", "관광", "야경", "항공", "제주", "오사카"],
    "information": ["강의", "공부", "레시피", "일정", "슬라이드", "문서", "블로그", "요리법"],
    "coupon": ["기프티콘", "바코드", "쿠폰", "교환권", "유효기간", "할인권"],
    "fashion": ["코트", "옷", "신발", "운동화", "스니커즈", "코디", "패션", "니트", "청바지", "가방"],
}

# 모델 파일에 꼭 있어야 하는 값 (Train_vit_siglip.py 의 joblib.dump 기준)
_BUNDLE_KEYS = ("clf", "tfidf", "categories", "model_name", "max_patches", "use_ocr")


def classify(img: Image.Image, record: dict[str, Any]) -> dict[str, Any]:
    """
    사진 1장을 분류합니다.
    img: 전처리된 RGB 이미지 (등록 때 저장한 이미지와 같은 것)
    record: PhotoRecord. Mock 은 Vision 텍스트를, 실제 모델은 use_ocr 일 때 ocr_text 를 씁니다.
    """
    if config.USE_MOCK_CLASSIFIER:
        result = _mock_predict(schema.classification_text(record))
        threshold = config.CONFIDENCE_THRESHOLD
    else:
        result = _predict_with_model(img, record.get("ocr_text", ""))
        threshold = _load_bundle().get("threshold", config.CONFIDENCE_THRESHOLD)
    if result["confidence"] < threshold:
        result["category"] = config.UNCLASSIFIED
    return result


def _mock_predict(text: str) -> dict[str, Any]:
    scores = {label: sum(text.count(w) for w in _MOCK_RULES.get(label, [])) for label in config.LABEL_NAMES}
    total = sum(scores.values())
    if total == 0:
        return {"category": config.UNCLASSIFIED, "confidence": 0.0}
    best = max(scores, key=scores.get)
    # 화면 테스트용으로 0.55~0.98 사이에서 텍스트마다 고정된 값을 만듦
    share = scores[best] / total
    jitter = (sum(map(ord, text)) % 30) / 100
    return {"category": to_category(best), "confidence": round(min(0.98, 0.55 + 0.15 * share + jitter), 3)}


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, Any]:
    """모델 팀 joblib 파일을 읽고, 카테고리 순서가 config 와 같은지 확인합니다."""
    import joblib

    path = config.CLASSIFIER_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(f"분류 모델 파일이 없습니다: {path}")
    bundle = joblib.load(path)
    missing = [k for k in _BUNDLE_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"분류 모델 파일에 값이 없습니다: {missing}")
    categories = list(bundle["categories"])
    if categories != config.LABEL_NAMES:
        raise ValueError(f"모델 카테고리 순서 {categories} 가 config.LABEL_NAMES {config.LABEL_NAMES} 와 다릅니다. "
                         "config 를 모델에 맞춘 뒤 다시 실행하세요.")
    return bundle


@lru_cache(maxsize=1)
def _load_siglip(model_name: str) -> tuple[Any, Any]:
    """SigLIP 2 모델은 처음 한 번만 불러옵니다 (첫 실행 때 허깅페이스에서 내려받음)."""
    from transformers import AutoImageProcessor, AutoModel

    return AutoModel.from_pretrained(model_name).eval(), AutoImageProcessor.from_pretrained(model_name)


def _image_features(img: Image.Image, model_name: str, max_patches: int) -> Any:
    """학습 코드 get_features() 와 같은 방식: 비율 유지 → 이미지 특징 → L2 정규화. 반환 shape (1, 768)."""
    import torch

    model, processor = _load_siglip(model_name)
    inputs = processor(images=[img], return_tensors="pt", max_num_patches=max_patches)
    with torch.no_grad():
        out = model.get_image_features(**inputs)
    # transformers 버전에 따라 결과가 텐서 또는 객체로 나옴
    feats = out if isinstance(out, torch.Tensor) else out.pooler_output
    return torch.nn.functional.normalize(feats, dim=-1).numpy()


def _predict_with_model(img: Image.Image, ocr_text: str) -> dict[str, Any]:
    import numpy as np

    bundle = _load_bundle()
    x = _image_features(img, bundle["model_name"], bundle["max_patches"])
    if bundle["use_ocr"] and bundle["tfidf"] is not None:
        # 학습은 easyocr 글자, 여기는 Vision 의 ocr_text 를 씀 (글자 인식 결과가 조금 다를 수 있음)
        x = np.hstack([x, bundle["tfidf"].transform([ocr_text]).toarray()])
    clf = bundle["clf"]
    proba = clf.predict_proba(x)[0]
    idx = int(proba.argmax())
    label = bundle["categories"][int(clf.classes_[idx])]
    return {"category": to_category(label), "confidence": round(float(proba[idx]), 3)}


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
