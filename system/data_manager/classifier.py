"""
분류 모델 연동 (모델학습/평가 팀: SigLIP 2 NaFlex 이미지 특징 + 로지스틱 회귀)

USE_MOCK_CLASSIFIER=True 이면 Vision 텍스트의 키워드 규칙으로 가짜 분류를 합니다.
False 이면 models/photo_siglip.joblib 로 사진을 분류합니다 (torch, transformers 필요).

    사진 → SigLIP 2 이미지 특징(768차원, L2 정규화) → (use_ocr 이면 TF-IDF 글자 특징) → 로지스틱 회귀
         └→ 카테고리 설명 문장(DESC)과의 유사도 → 두 확률을 DESC_ALPHA 비율로 섞음 (12-01 모델 팀 추가)
    멀티 뷰 (12-02, 모델 파일 multi_view=True): 세로로 긴 사진(세로/가로 ≥ tall_ratio)은
         [전체, 위 절반, 아래 절반] 3개 특징을 이어 붙임(2304차원), 일반 사진은 전체 특징을 3번 복사

전처리·특징 추출은 모델 팀 브랜치 "feature/model-siglip2&&TResNet-L" 의 SigLIP/Train_vit_siglip.py,
DESC 보정·멀티 뷰는 같은 브랜치의 SigLIP/Predictor_siglip.py 와 같게 맞춥니다 (main 에는 모델 코드 없음).
모델 팀 코드가 바뀌면 여기를 맞추세요. (문장 처리에 sentencepiece 필요)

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
    "people": ["셀카", "인물", "단체사진", "친구", "가족", "사람", "얼굴"],
    "animal": ["강아지", "고양이", "반려동물", "동물", "새", "동물원"],
}

# 카테고리 설명 문장 (모델 팀 브랜치 SigLIP/Predictor_siglip.py 의 DESC 그대로, 키는 영어 라벨)
# 학습 데이터에 부족한 장면(옷가게, 경기 티켓, 시간표 등)을 SigLIP 의 사진↔문장 지식으로 보완 (추가 학습 없음)
# 모델 파일에 "desc", "alpha" 가 들어 있으면 그 값을 우선 사용
DESC = {
    "coupon": [
        "a mobile coupon or gift card with a barcode",
        "a mobile ticket for a concert or a sports game",
        "a paper receipt with prices and a total",
        "a screenshot of a gift voucher in a messaging app",
        "a mobile exchange voucher with a round 'purchase confirmed' stamp",
        "카카오톡 선물하기 교환권 화면",
    ],
    "fashion": [
        "a full-body photo focusing on a stylish outfit",
        "a clothing store with clothes on hangers and shelves",
        "a shop displaying caps, shoes, and bags",
        "a screenshot of an online clothing store with many outfit photos",
        "a close-up photo of a jacket, dress, or sneakers",
        "a mirror selfie showing today's outfit",
    ],
    "food": [
        "a photo of food on a plate",
        "a photo of a meal at a restaurant",
        "a photo of a cafe drink and dessert",
        "a screenshot of a restaurant menu with dish names and prices",
        "a screenshot of a restaurant review with food photos and star ratings",
        "a photo of Korean side dishes on a table",
    ],
    "information": [
        "a screenshot of a timetable with many rows of departure times",
        "a monthly calendar table with weekdays at the top and a short list of text in each date box",
        "a photo of a document, a textbook page, or handwritten study notes",
        "a screenshot of a news article or a web page",
        "a slide or a chart with text and numbers",
        "a screenshot of a notice or an announcement with long text",
    ],
    "travel": [
        "a travel photo of scenery or a landmark",
        "a photo of a beach, mountains, or a city view",
        "a photo of a hotel room with a bed",
        "a screenshot of a hotel booking app with room photos and check-in dates",
        "a phone screen of an accommodation booking page with star ratings, reviews, dates, and a price",
        "a photo of a famous tourist attraction",
    ],
    "people": [
        "a selfie of a person's face",
        "a close-up portrait photo of a person",
        "a group photo of friends smiling together",
        "a family photo with parents and children",
        "a candid photo of people talking or laughing",
        "a portrait of a person outdoors with a blurred background",
    ],
    "animal": [
        "a photo of a pet dog or cat",
        "a close-up photo of a cute puppy or kitten",
        "a photo of a wild animal in nature",
        "a photo of birds or fish in a zoo or an aquarium",
        "a photo of a pet sleeping at home",
        "a photo of a farm animal such as a cow or a horse",
    ],
}
# 설명 문장 반영 비율 (0 = 학습 분류기만, 1 = 설명 문장만). 모델 팀 Predictor_siglip.py 의 ALPHA
DESC_ALPHA = 0.5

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


@lru_cache(maxsize=1)
def _desc_vectors(model_name: str) -> tuple[Any, float, float]:
    """카테고리마다 설명 문장 벡터 평균 (LABEL_NAMES 순서) + SigLIP 점수 크기·보정값. 처음 한 번만 계산."""
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    model, _ = _load_siglip(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    desc = _load_bundle().get("desc") or DESC
    vectors = []
    for label in config.LABEL_NAMES:
        texts = [f"This is {sentence}." for sentence in desc[label]]
        inputs = tokenizer(texts, padding="max_length", max_length=64, return_tensors="pt")
        with torch.no_grad():
            out = model.get_text_features(**inputs)
        feats = out if isinstance(out, torch.Tensor) else out.pooler_output
        mean = torch.nn.functional.normalize(feats, dim=-1).mean(dim=0)
        vectors.append(torch.nn.functional.normalize(mean, dim=-1).numpy())
    return np.stack(vectors), model.logit_scale.exp().item(), model.logit_bias.item()


def _desc_proba(image_feats: Any, model_name: str) -> Any:
    """사진 특징과 설명 문장의 유사도 → 카테고리별 확률 (LABEL_NAMES 순서).
    멀티 뷰(2304차원)면 보기 3개를 768차원씩 나눠 각각 계산한 뒤 평균 (모델 팀 desc_proba() 와 같음)."""
    import numpy as np

    vectors, scale, bias = _desc_vectors(model_name)
    n, dim = image_feats.shape
    views = image_feats.reshape(n * (dim // 768), 768)
    logits = (views @ vectors.T) * scale + bias
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    p = e / e.sum(axis=1, keepdims=True)
    return p.reshape(n, dim // 768, -1).mean(axis=1)


def _fuse(p_clf: Any, p_desc: Any, alpha: float) -> Any:
    """두 확률을 로그 공간에서 섞음 (기하평균). 모델 팀 fuse() 와 같은 계산."""
    import numpy as np

    eps = 1e-6
    logp = (1 - alpha) * np.log(p_clf + eps) + alpha * np.log(p_desc + eps)
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def _make_views(img: Image.Image, multi_view: bool, tall_ratio: float) -> list[Image.Image]:
    """모델 팀 make_views() 와 같음: 세로로 긴 사진은 [전체, 위 절반, 아래 절반], 아니면 [전체]"""
    w, h = img.size
    if not multi_view or h / w < tall_ratio:
        return [img]
    return [img, img.crop((0, 0, w, h // 2)), img.crop((0, h // 2, w, h))]


def _image_features(img: Image.Image, model_name: str, max_patches: int,
                    multi_view: bool = False, tall_ratio: float = 1.5) -> Any:
    """학습 코드와 같은 방식: 비율 유지 → 이미지 특징 → L2 정규화.
    반환 shape: (1, 768), 멀티 뷰면 (1, 2304) (일반 사진은 같은 특징 3번 복사)."""
    import numpy as np
    import torch

    model, processor = _load_siglip(model_name)
    views = _make_views(img, multi_view, tall_ratio)
    inputs = processor(images=views, return_tensors="pt", max_num_patches=max_patches)
    with torch.no_grad():
        out = model.get_image_features(**inputs)
    # transformers 버전에 따라 결과가 텐서 또는 객체로 나옴
    feats = out if isinstance(out, torch.Tensor) else out.pooler_output
    feats = torch.nn.functional.normalize(feats, dim=-1).numpy()   # (보기 수, 768)
    if not multi_view:
        return feats[:1]
    if len(feats) == 1:
        feats = np.repeat(feats, 3, axis=0)
    return feats.reshape(1, -1)


def _predict_with_model(img: Image.Image, ocr_text: str, alpha: float | None = None) -> dict[str, Any]:
    """alpha: 설명 문장 반영 비율. None 이면 모델 파일 값 → DESC_ALPHA 순서로 사용 (0 이면 예전 방식)."""
    import numpy as np

    bundle = _load_bundle()
    image_feats = _image_features(img, bundle["model_name"], bundle["max_patches"],
                                  bundle.get("multi_view", False), bundle.get("tall_ratio", 1.5))
    x = image_feats
    if bundle["use_ocr"] and bundle["tfidf"] is not None:
        # 학습은 easyocr 글자, 여기는 Vision 의 ocr_text 를 씀 (글자 인식 결과가 조금 다를 수 있음)
        x = np.hstack([x, bundle["tfidf"].transform([ocr_text]).toarray()])
    clf = bundle["clf"]
    # predict_proba 열 순서(clf.classes_)를 LABEL_NAMES 순서로 맞춤 (설명 문장 확률과 섞기 위해)
    proba = np.zeros((1, len(config.LABEL_NAMES)))
    proba[:, [int(c) for c in clf.classes_]] = clf.predict_proba(x)
    if alpha is None:
        alpha = bundle.get("alpha", DESC_ALPHA)
    if alpha > 0:
        proba = _fuse(proba, _desc_proba(image_feats, bundle["model_name"]), alpha)
    idx = int(proba[0].argmax())
    return {"category": to_category(idx), "confidence": round(float(proba[0][idx]), 3)}


def to_category(label: int | str) -> str:
    """모델 출력 라벨(정수 0~6 또는 영어 이름 "coupon" 등)을 한국어 카테고리로 바꿉니다."""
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
