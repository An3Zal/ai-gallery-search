"""
이미지 분석 (OpenAI Vision)

config.USE_MOCK_VISION=True 이면 가짜 결과, False 이면 OpenAI Responses API 로 분석합니다.
API 키는 프로젝트 최상위 .env 의 OPENAI_API_KEY 에서 읽습니다.

반환 형식 (실제/가짜 동일):
    {"description": str, "keywords": list[str], "ocr_text": str, "summary": str}
실패 시: RuntimeError (api.register_photo 가 PhotoError 로 바꿔서 화면에 보여 줌)
"""
from __future__ import annotations

import base64
import json
import os
import random
from typing import Any

from . import config

VISION_PROMPT = """너는 사용자의 갤러리 사진을 나중에 검색으로 다시 찾을 수 있게 정리하는 도우미야.
사용자는 "제주에서 먹은 딸기 케이크", "호텔 예약 캡처"처럼 기억나는 단어로 검색해.
그 단어들이 description 과 keywords 에 들어가야 검색에 걸려.

- description: 1~2문장. 사진에 보이는 구체적인 것을 이름으로 쓴다.
  음식·메뉴 이름, 상호·브랜드, 장소·지명, 상품 종류, 색상·재질,
  화면 종류(영수증, 예약 확인, 강의 슬라이드, 쿠폰 바코드 등).
  "음식", "물건", "사진"처럼 막연한 말 대신 "돈코츠 라멘", "베이지 울 코트"처럼 쓴다.
  쇼핑몰·앱·SNS 화면이면 서비스 이름이 화면에 글자로 보일 때만 함께 쓴다 (예: "네이버 스토어 상품 화면").
  글자로 보이지 않는 쇼핑몰·앱 이름은 짐작해서 쓰지 않는다.
- keywords: 검색어로 쓸 단어 6~12개 (12개를 넘기지 않는다). 한국어 우선. 중복하지 않는다.
  - 사진의 주제(음식, 장소, 상품, 행사 등)에 대한 단어만 쓴다.
  - 영어 브랜드·상호는 영어 표기와 한글 발음을 둘 다 넣는다 (예: "ZAVANAS", "자바나스").
  - 구체적인 이름 뒤에 넓은 분류어 2~4개를 꼭 넣는다. 사용자는 "디저트 쿠폰", "일본 음식"처럼 넓게도 검색한다.
    - 음식·음료: "음식" 또는 "음료"와 종류 (한식, 일식, 양식, 중식, 디저트, 커피, 해산물, 분식 등)
      (예: 아이스크림 → "디저트", 규카츠 → "일식", 아메리카노 → "커피", "음료")
    - 쿠폰·기프티콘·교환권: "쿠폰", "기프티콘"과 무엇에 쓰는지 (예: 아이스크림 교환권 → "디저트", "아이스크림")
    - 옷·신발·가방: "패션"과 종류 (상의, 하의, 아우터, 신발, 가방 등)
    - 풍경·관광지·숙소·교통: "여행"과 종류 (관광지, 숙소, 교통 등)
    - 강의·공지·일정·문서 캡처: "정보"와 종류 (공부, 공지, 일정, 안내 등)
    - 사람이 주인공인 사진: "인물"과 종류 (셀카, 단체사진, 가족, 친구 등). 이름은 쓰지 않는다
    - 동물이 주인공인 사진: "동물"과 종류 (강아지, 고양이, 반려동물, 야생동물 등)
- ocr_text: 사진의 내용에 해당하는 글자를 보이는 그대로 옮긴다. 줄바꿈은 공백으로. 글자가 없으면 빈 문자열.
  스크린샷이면 아래 글자는 빼고 옮긴다.
  - 휴대폰 상단바: 시각, 배터리, 신호, 와이파이
  - 앱 공통 버튼·메뉴: "구매하기", "선물하기", "좋아요", "댓글 추가", "팔로우", "알림받기", "쿠폰 받기" 같은 것
- summary: 갤러리 화면에 보여줄 한 줄 요약. 공백 포함 20자를 넘기지 않는다.

규칙
- 유명한 랜드마크·관광지·건축물은 알아볼 수 있으면 정확한 이름을 쓴다 (예: "일본 성"이 아니라 "오사카성").
- 보이지 않는 것은 추측하지 않는다. 인물 이름, 글자로 보이지 않는 작은 가게 이름은 쓰지 않는다.
- "~아님", "~없음" 같은 부정 표현은 쓰지 않는다. 보이는 것만 쓴다.
- 화면의 버튼·배너·광고 문구는 사진의 주제가 아니다. description 과 keywords 에 넣지 않는다.
  (단, 쿠폰·기프티콘 자체가 주제인 사진이면 "쿠폰", "기프티콘"을 쓴다)
- 사진의 주제 분류(카테고리)는 별도 모델이 정한다. 너는 분류하지 말고 보이는 내용만 설명한다.
"""
# ⚠️ 이 프롬프트를 바꾸면 이미 등록된 사진의 분석 결과는 그대로 남습니다 (같은 사진은 다시 분석하지 않음).
#    이미 등록된 사진에 적용하려면 python scripts/reanalyze.py --sync (비용 발생). 12-01: 넓은 분류어 규칙 추가

REQUIRED_KEYS = ("description", "keywords", "ocr_text", "summary")

# Structured Outputs(strict) 스키마: 4개 필드가 항상 나오도록 강제
VISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "ocr_text": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": list(REQUIRED_KEYS),
    "additionalProperties": False,
}


def analyze_image(jpeg_bytes: bytes, hint: str | None = None) -> dict[str, Any]:
    """hint: Mock 모드에서 원하는 카테고리 결과를 강제로 만들 때 사용 (테스트용)."""
    if config.USE_MOCK_VISION:
        return _mock_analysis(hint)
    return analyze_image_with_usage(jpeg_bytes)[0]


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


def _load_api_key() -> str:
    """.env 에서 키를 읽습니다. 키 값은 절대 출력하지 않습니다."""
    from dotenv import load_dotenv

    load_dotenv(config.PROJECT_ROOT / ".env")
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY 가 없습니다. 프로젝트 최상위 .env 파일에 키를 넣어 주세요.")
    return key


def analyze_image_with_usage(jpeg_bytes: bytes) -> tuple[dict[str, Any], dict[str, int]]:
    """
    OpenAI Vision 으로 실제 분석합니다 (config 플래그와 무관하게 항상 API 호출).
    반환: (분석 결과, {"input_tokens", "output_tokens", "total_tokens"})
    """
    import openai  # 실제 모드에서만 import (Mock 모드는 openai 미설치여도 동작)

    # 429·연결 오류·타임아웃·5xx 는 SDK 가 지수 백오프로 자동 재시도합니다.
    client = openai.OpenAI(api_key=_load_api_key(),
                           max_retries=config.VISION_MAX_RETRIES,
                           timeout=config.VISION_TIMEOUT)
    b64 = base64.b64encode(jpeg_bytes).decode()
    try:
        resp = client.responses.create(
            model=config.VISION_MODEL,
            temperature=config.VISION_TEMPERATURE,
            input=[{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": VISION_PROMPT},
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}",
                     "detail": config.VISION_IMAGE_DETAIL},
                ],
            }],
            text={"format": {"type": "json_schema", "name": "photo_analysis",
                             "schema": VISION_SCHEMA, "strict": True}},
        )
    except openai.AuthenticationError as e:
        # 서버 메시지에 키 일부가 들어갈 수 있어 메시지를 붙이지 않음
        raise RuntimeError("OpenAI API 키가 올바르지 않습니다. .env 의 OPENAI_API_KEY 를 확인해 주세요.") from e
    except openai.RateLimitError as e:
        raise RuntimeError("OpenAI 요청 한도를 넘었습니다(429). 잠시 후 다시 시도해 주세요.") from e
    except (openai.APIConnectionError, openai.APITimeoutError) as e:
        raise RuntimeError("OpenAI 서버에 연결하지 못했습니다. 네트워크를 확인해 주세요.") from e
    except openai.APIStatusError as e:
        raise RuntimeError(f"OpenAI 요청이 실패했습니다 (HTTP {e.status_code}): {e.message}") from e

    if resp.status == "incomplete":
        reason = resp.incomplete_details.reason if resp.incomplete_details else "unknown"
        raise RuntimeError(f"Vision 응답이 중간에 끊겼습니다: {reason}")
    text = resp.output_text
    if not text:
        refusals = [c.refusal for o in resp.output if o.type == "message"
                    for c in o.content if c.type == "refusal"]
        reason = refusals[0] if refusals else "빈 응답"
        raise RuntimeError(f"Vision 이 분석을 거부했습니다: {reason}")
    try:
        result = _normalize(json.loads(text))
    except (json.JSONDecodeError, AttributeError, TypeError) as e:
        raise RuntimeError(f"Vision 응답을 JSON으로 읽지 못했습니다: {e}") from e

    u = resp.usage
    usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "total_tokens": u.total_tokens} if u else {}
    return result, usage


# ── Mock ────────────────────────────────────────────────
# 키는 영어 라벨 (config.LABEL_NAMES + UNCLASSIFIED_LABEL). 한국어 이름이 바뀌어도 그대로 동작
MOCK_SAMPLES: dict[str, list[dict[str, Any]]] = {
    "food": [
        {"description": "흰 접시에 놓인 딸기 생크림 케이크 한 조각, 카페 디저트", "keywords": ["딸기", "케이크", "생크림", "디저트", "카페"], "ocr_text": "", "summary": "딸기 생크림 케이크"},
        {"description": "돈코츠 라멘 위에 차슈와 반숙 계란이 올라가 있음", "keywords": ["라멘", "차슈", "계란", "일식", "맛집"], "ocr_text": "", "summary": "돈코츠 라멘"},
        {"description": "식당 메뉴판 사진, 김치찌개와 제육볶음 가격이 적혀 있음", "keywords": ["메뉴판", "김치찌개", "제육볶음", "한식", "가격"], "ocr_text": "김치찌개 9,000 제육볶음 10,000", "summary": "한식당 메뉴판"},
    ],
    "travel": [
        {"description": "푸른 바다와 하얀 모래사장이 보이는 제주 해변 풍경", "keywords": ["제주", "바다", "해변", "여행", "풍경"], "ocr_text": "", "summary": "제주 해변"},
        {"description": "오사카 도톤보리 거리의 글리코 간판과 야경", "keywords": ["오사카", "도톤보리", "야경", "일본", "여행"], "ocr_text": "GLICO", "summary": "오사카 도톤보리 야경"},
        {"description": "호텔 예약 확인 화면 캡처, 체크인 날짜와 객실 정보", "keywords": ["호텔", "예약", "체크인", "숙소", "여행"], "ocr_text": "체크인 12월 20일 디럭스 더블", "summary": "호텔 예약 확인"},
    ],
    "information": [
        {"description": "머신러닝 강의 슬라이드, 로지스틱 회귀 수식과 그래프", "keywords": ["머신러닝", "강의", "로지스틱 회귀", "공부", "슬라이드"], "ocr_text": "Logistic Regression sigmoid", "summary": "로지스틱 회귀 강의"},
        {"description": "김치볶음밥 레시피가 단계별로 적힌 블로그 캡처", "keywords": ["레시피", "김치볶음밥", "요리법", "블로그"], "ocr_text": "1. 김치를 잘게 썬다 2. 팬에 기름을 두른다", "summary": "김치볶음밥 레시피"},
        {"description": "다음 주 팀 프로젝트 회의 일정이 적힌 캘린더 캡처", "keywords": ["일정", "캘린더", "회의", "프로젝트", "공부"], "ocr_text": "12월 3일 14:00 팀 회의", "summary": "팀 회의 일정"},
    ],
    "coupon": [
        {"description": "카페 기프티콘 바코드 화면, 아메리카노 교환권", "keywords": ["기프티콘", "바코드", "쿠폰", "아메리카노"], "ocr_text": "아메리카노 T 유효기간 2026.12.31", "summary": "아메리카노 기프티콘"},
        {"description": "편의점 5천원 금액권 기프티콘, 바코드와 유효기간", "keywords": ["기프티콘", "편의점", "금액권", "바코드", "유효기간"], "ocr_text": "GS25 5,000원 교환권 유효기간 2027.01.15", "summary": "편의점 5천원 금액권"},
        {"description": "치킨 프랜차이즈 할인 쿠폰 화면, 3천원 할인", "keywords": ["쿠폰", "할인권", "치킨", "할인"], "ocr_text": "3,000원 할인 쿠폰", "summary": "치킨 3천원 할인 쿠폰"},
    ],
    "fashion": [
        {"description": "온라인 쇼핑몰 상품 캡처, 베이지색 울 코트와 가격", "keywords": ["코트", "베이지", "울", "겨울옷", "쇼핑"], "ocr_text": "울 블렌드 롱코트 129,000원", "summary": "베이지 울 코트"},
        {"description": "흰색 스니커즈를 신은 발 사진, 운동화 착용샷", "keywords": ["스니커즈", "운동화", "흰색", "신발"], "ocr_text": "", "summary": "흰 스니커즈"},
        {"description": "거울 앞 데일리룩 사진, 청바지와 니트 코디", "keywords": ["코디", "데일리룩", "청바지", "니트", "패션"], "ocr_text": "", "summary": "청바지 니트 코디"},
    ],
    "people": [
        {"description": "카페 창가에서 찍은 셀카, 미소 짓는 얼굴", "keywords": ["셀카", "인물", "얼굴", "카페"], "ocr_text": "", "summary": "카페 셀카"},
        {"description": "공원에서 친구 네 명이 함께 찍은 단체사진", "keywords": ["단체사진", "친구", "인물", "공원"], "ocr_text": "", "summary": "친구들 단체사진"},
    ],
    "animal": [
        {"description": "소파 위에서 자고 있는 갈색 강아지", "keywords": ["강아지", "반려동물", "동물", "소파"], "ocr_text": "", "summary": "자는 강아지"},
        {"description": "창가에 앉아 밖을 보는 회색 고양이", "keywords": ["고양이", "반려동물", "동물", "창가"], "ocr_text": "", "summary": "창가의 고양이"},
    ],
    "unclassified": [
        {"description": "흐린 날 창밖으로 보이는 빗방울 맺힌 유리창", "keywords": ["창문", "빗방울", "비"], "ocr_text": "", "summary": "비 오는 창문"},
    ],
}


_mock_counter: dict[str, int] = {}


def _mock_analysis(hint: str | None) -> dict[str, Any]:
    """hint(한국어 카테고리 또는 영어 라벨)가 있으면 그 샘플을 순서대로 돌려가며, 없으면 무작위로 돌려줍니다."""
    pool = MOCK_SAMPLES.get(config.CATEGORY_LABEL.get(hint, hint)) if hint else None
    if not pool:
        return _normalize(random.choice([s for v in MOCK_SAMPLES.values() for s in v]))
    i = _mock_counter.get(hint, 0)
    _mock_counter[hint] = i + 1
    return _normalize(pool[i % len(pool)])
