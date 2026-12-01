from datetime import datetime, timedelta

from . import settings
from .settings import KST


def to_timestamp(date_str: str | None) -> int | None:

    if not date_str:
        return None

    date = datetime.fromisoformat(date_str)

    if date.tzinfo is None:
        date = date.replace(tzinfo=KST)

    return int(date.timestamp())


def build_filters(
    category: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None
) -> dict | None:

    filters = []

    if category:

        if category not in settings.CATEGORIES:
            raise ValueError(
                "지원하지 않는 카테고리입니다."
            )

        filters.append({
            "type": "eq",
            "key": "category",
            "value": category
        })

    if date_from or date_to:
        filters.append({
            "type": "eq",
            "key": "has_taken_at",
            "value": True
        })

    if date_from:
        filters.append({
            "type": "gte",
            "key": "taken_ts",
            "value": to_timestamp(date_from)
        })

    if date_to:

        next_date = (
            datetime.fromisoformat(date_to)
            + timedelta(days=1)
        )

        filters.append({
            "type": "lt",
            "key": "taken_ts",
            "value": to_timestamp(next_date.isoformat())
        })

    if not filters:
        return None

    if len(filters) == 1:
        return filters[0]

    return {
        "type": "and",
        "filters": filters
    }


def extract_summary(text: str) -> str:

    for line in text.splitlines():

        line = line.strip()

        if line.startswith("요약:"):
            return line.split(":", 1)[1].strip()

    return ""


def search_photos(
    query: str,
    category: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None
) -> list[dict]:

    if not query.strip():
        return []

    client, vector_store_id = settings.get_connection()

    if date_from and date_to:
        if to_timestamp(date_from) > to_timestamp(date_to):
            raise ValueError(
                "검색 날짜 범위를 확인해주세요."
            )

    filters = build_filters(
        category=category,
        date_from=date_from,
        date_to=date_to
    )

    search_options = {
        "vector_store_id": vector_store_id,
        "query": query,
        "max_num_results": settings.MAX_RESULTS,
        "ranking_options": {
            "score_threshold": settings.SCORE_THRESHOLD
        }
    }

    if filters:
        search_options["filters"] = filters

    results = client.vector_stores.search(
        **search_options
    )

    search_results = {}

    for result in results.data:

        attributes = result.attributes or {}

        photo_id = attributes.get("photo_id")

        if not photo_id:
            continue

        text = "\n".join(
            content.text
            for content in result.content
        )

        summary = extract_summary(text)

        if (
            photo_id not in search_results
            or result.score > search_results[photo_id]["score"]
        ):

            if not summary and photo_id in search_results:
                summary = search_results[photo_id]["summary"]

            search_results[photo_id] = {
                "photo_id": photo_id,
                "summary": summary,
                "score": result.score
            }

        elif not search_results[photo_id]["summary"] and summary:
            search_results[photo_id]["summary"] = summary

    return sorted(
        search_results.values(),
        key=lambda x: x["score"],
        reverse=True
    )