"""
이미지 분석 (OpenAI Vision)

지금은 USE_MOCK_VISION=True 라서 가짜 결과를 돌려줍니다.
실제 연동 시 _analyze_with_openai() 를 완성하고 config 값을 False 로 바꾸세요.

반환 형식 (실제/가짜 동일):
    {"description": str, "keywords": list[str], "ocr_text": str, "summary": str}
"""
from __future__ import annotations

import base64
import json
import random
from typing import Any

from . import config

VISION_PROMPT = """너는 사용자의 갤러리 사진을 나중에 다시 찾기 쉽게 정리하는 도우미야.
사진을 보고 아래 JSON 형식으로만 답해.
- description: 사용자가 나중에 떠올릴 만한 구체적인 단어(음식 이름, 장소, 상품 종류, 색상 등)를 넣은 1~2문장
- keywords: 검색에 쓸 핵심 단어 5~10개 (한국어 우선)
- ocr_text: 사진 속 글자를 그대로. 없으면 빈 문자열
- summary: 화면에 보여줄 20자 이내 한 줄 요약
"""
# ⚠️ 모델 팀 학습용 텍스트도 반드시 이 프롬프트로 만든 결과를 써야 합니다.

REQUIRED_KEYS = ("description", "keywords", "ocr_text", "summary")


def analyze_image(jpeg_bytes: bytes, hint: str | None = None) -> dict[str, Any]:
    """hint: Mock 모드에서 원하는 카테고리 결과를 강제로 만들 때 사용 (테스트용)."""
    if config.USE_MOCK_VISION:
        return _mock_analysis(hint)
    return _analyze_with_openai(jpeg_bytes)


def _normalize(result: dict[str, Any]) -> dict[str, Any]:
    out = {
        "description": str(result.get("description", "")).strip(),
        "keywords": [str(k).strip() for k in result.get("keywords", []) if str(k).strip()],
        "ocr_text": str(result.get("ocr_text", "") or "").strip(),
        "summary": str(result.get("summary", "")).strip(),
    }
    if not out["summary"]:
        out["summary"] = out["description"][:20]
    return out


def _analyze_with_openai(jpeg_bytes: bytes) -> dict[str, Any]:
    """TODO: 실제 연동. openai 패키지와 OPENAI_API_KEY(.env) 필요."""
    from openai import OpenAI  # 실제 모드에서만 import

    client = OpenAI()
    b64 = base64.b64encode(jpeg_bytes).decode()
    resp = client.responses.create(
        model="gpt-4.1-mini",  # 팀에서 사용할 모델로 변경
        input=[{
            "role": "user",
            "content": [
                {"type": "input_text", "text": VISION_PROMPT},
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"},
            ],
        }],
        text={"format": {"type": "json_object"}},
    )
    try:
        return _normalize(json.loads(resp.output_text))
    except (json.JSONDecodeError, AttributeError) as e:
        raise RuntimeError(f"Vision 응답을 JSON으로 읽지 못했습니다: {e}") from e


# ── Mock ────────────────────────────────────────────────
MOCK_SAMPLES: dict[str, list[dict[str, Any]]] = {
    "음식": [
        {"description": "흰 접시에 놓인 딸기 생크림 케이크 한 조각, 카페 디저트", "keywords": ["딸기", "케이크", "생크림", "디저트", "카페"], "ocr_text": "", "summary": "딸기 생크림 케이크"},
        {"description": "돈코츠 라멘 위에 차슈와 반숙 계란이 올라가 있음", "keywords": ["라멘", "차슈", "계란", "일식", "맛집"], "ocr_text": "", "summary": "돈코츠 라멘"},
        {"description": "식당 메뉴판 사진, 김치찌개와 제육볶음 가격이 적혀 있음", "keywords": ["메뉴판", "김치찌개", "제육볶음", "한식", "가격"], "ocr_text": "김치찌개 9,000 제육볶음 10,000", "summary": "한식당 메뉴판"},
    ],
    "여행": [
        {"description": "푸른 바다와 하얀 모래사장이 보이는 제주 해변 풍경", "keywords": ["제주", "바다", "해변", "여행", "풍경"], "ocr_text": "", "summary": "제주 해변"},
        {"description": "오사카 도톤보리 거리의 글리코 간판과 야경", "keywords": ["오사카", "도톤보리", "야경", "일본", "여행"], "ocr_text": "GLICO", "summary": "오사카 도톤보리 야경"},
        {"description": "호텔 예약 확인 화면 캡처, 체크인 날짜와 객실 정보", "keywords": ["호텔", "예약", "체크인", "숙소", "여행"], "ocr_text": "체크인 12월 20일 디럭스 더블", "summary": "호텔 예약 확인"},
    ],
    "정보": [
        {"description": "머신러닝 강의 슬라이드, 로지스틱 회귀 수식과 그래프", "keywords": ["머신러닝", "강의", "로지스틱 회귀", "공부", "슬라이드"], "ocr_text": "Logistic Regression sigmoid", "summary": "로지스틱 회귀 강의"},
        {"description": "김치볶음밥 레시피가 단계별로 적힌 블로그 캡처", "keywords": ["레시피", "김치볶음밥", "요리법", "블로그"], "ocr_text": "1. 김치를 잘게 썬다 2. 팬에 기름을 두른다", "summary": "김치볶음밥 레시피"},
        {"description": "카페 기프티콘 바코드 화면, 아메리카노 교환권", "keywords": ["기프티콘", "바코드", "쿠폰", "아메리카노"], "ocr_text": "아메리카노 T 유효기간 2026.12.31", "summary": "아메리카노 기프티콘"},
    ],
    "패션": [
        {"description": "온라인 쇼핑몰 상품 캡처, 베이지색 울 코트와 가격", "keywords": ["코트", "베이지", "울", "겨울옷", "쇼핑"], "ocr_text": "울 블렌드 롱코트 129,000원", "summary": "베이지 울 코트"},
        {"description": "흰색 스니커즈를 신은 발 사진, 운동화 착용샷", "keywords": ["스니커즈", "운동화", "흰색", "신발"], "ocr_text": "", "summary": "흰 스니커즈"},
        {"description": "거울 앞 데일리룩 사진, 청바지와 니트 코디", "keywords": ["코디", "데일리룩", "청바지", "니트", "패션"], "ocr_text": "", "summary": "청바지 니트 코디"},
    ],
    "미분류": [
        {"description": "소파 위에서 자고 있는 갈색 강아지", "keywords": ["강아지", "반려동물", "소파"], "ocr_text": "", "summary": "자는 강아지"},
    ],
}


_mock_counter: dict[str, int] = {}


def _mock_analysis(hint: str | None) -> dict[str, Any]:
    """hint 가 있으면 그 카테고리 샘플을 순서대로 돌려가며, 없으면 무작위로 돌려줍니다."""
    pool = MOCK_SAMPLES.get(hint) if hint else None
    if not pool:
        return _normalize(random.choice([s for v in MOCK_SAMPLES.values() for s in v]))
    i = _mock_counter.get(hint, 0)
    _mock_counter[hint] = i + 1
    return _normalize(pool[i % len(pool)])
