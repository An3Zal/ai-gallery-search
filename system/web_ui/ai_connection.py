
"""OpenAI Vision 및 AI 검색 백엔드 연결."""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from openai import OpenAI

from system import data_manager
from system.data_manager import config

from system.search import (
    configure_search,
    configure_photo_tools,
    ask_chatbot,
    search_photos,
)


def load_environment():
    """프로젝트 루트의 환경변수를 불러온다."""

    load_dotenv(config.PROJECT_ROOT / ".env")


def is_ai_configured() -> bool:
    """AI 검색에 필요한 설정이 있는지 확인한다."""

    load_environment()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    store_id = os.getenv("VECTOR_STORE_ID", "").strip()

    return bool(api_key and store_id)


def lookup_photo_detail(photo_id: str) -> dict:
    """등록된 사진의 상세 정보를 반환한다.
    챗봇(외부 API)에 넘기는 값이라 내 PC 경로가 빠진 get_photo_detail()을 쓴다."""

    return data_manager.get_photo_detail(photo_id)


def lookup_photo_category(photo_id: str) -> dict:
    """기존에 저장된 실제 분류 결과를 반환한다."""

    photo = data_manager.get_photo(photo_id)

    if not photo:
        return {}

    return {
        "photo_id": photo["photo_id"],
        "category": photo.get("category"),
        "confidence": photo.get("confidence"),
    }


@lru_cache(maxsize=1)
def initialize_ai():
    """OpenAI와 검색 백엔드를 연결한다."""

    load_environment()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    store_id = os.getenv("VECTOR_STORE_ID", "").strip()

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY 설정을 확인해 주세요."
        )

    if not store_id:
        raise RuntimeError(
            "VECTOR_STORE_ID 설정을 확인해 주세요."
        )

    client = OpenAI(
        api_key=api_key,
        timeout=60.0,
        max_retries=2,
    )

    configure_search(
        api_client=client,
        store_id=store_id,
        model="gpt-4.1-mini",
        score_threshold=0.3,
        max_results=10,
        max_tool_rounds=5,
    )

    configure_photo_tools(
        get_photo_detail=lookup_photo_detail,
        classify_photo=lookup_photo_category,
    )

    return client


def search_with_ai(
    message: str,
    history: list[dict] | None = None,
    category: str | None = None,
) -> dict:
    """AI 챗봇을 이용해 관련 사진을 검색한다."""

    message = message.strip()

    if not message:
        return {
            "answer": "검색어를 입력해 주세요.",
            "photo_ids": [],
        }

    initialize_ai()

    query = message

    if category and category in config.CATEGORIES:
        query = (
            f"카테고리 조건: {category}\n"
            f"검색 요청: {message}"
        )

    response = ask_chatbot(
        query,
        history or [],
    )

    verified_ids = []

    for photo_id in response.get("photo_ids", []):

        photo = data_manager.get_photo(photo_id)

        if not photo:
            continue

        if category and category in config.CATEGORIES:
            if photo.get("category") != category:
                continue

        if photo_id not in verified_ids:
            verified_ids.append(photo_id)

    return {
        "answer": response.get("answer", ""),
        "photo_ids": verified_ids,
    }


def search_by_keyword(
    query: str,
    category: str | None = None,
) -> list[dict]:
    """Vector Store에서 관련 사진을 검색한다."""

    initialize_ai()

    category = (
        category
        if category in config.CATEGORIES
        else None
    )

    results = search_photos(
        query=query.strip(),
        category=category,
    )

    photos = []

    for result in results:

        photo = data_manager.get_photo(
            result["photo_id"]
        )

        if photo:
            photos.append({
                **photo,
                "search_score": result.get("score"),
            })

    return photos
