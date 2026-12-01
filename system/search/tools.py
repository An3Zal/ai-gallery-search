from .settings import CATEGORIES
from .search import search_photos
from system.data_manager import PhotoError


SEARCH_PHOTOS_TOOL = {
    "type": "function",
    "name": "search_photos",
    "description": "사용자의 갤러리에서 관련 사진을 검색한다.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "사진 검색에 사용할 자연어 검색어"
            },
            "category": {
                "type": ["string", "null"],
                "enum": CATEGORIES + [None],
                "description": "명확한 카테고리 조건이 없으면 null"
            },
            "date_from": {
                "type": ["string", "null"],
                "description": "촬영 시작일 YYYY-MM-DD"
            },
            "date_to": {
                "type": ["string", "null"],
                "description": "촬영 종료일 YYYY-MM-DD"
            }
        },
        "required": [
            "query",
            "category",
            "date_from",
            "date_to"
        ],
        "additionalProperties": False
    },
    "strict": True
}


GET_PHOTO_DETAIL_TOOL = {
    "type": "function",
    "name": "get_photo_detail",
    "description": "사진의 촬영일, 장소, 설명, OCR 등 상세 정보를 조회한다.",
    "parameters": {
        "type": "object",
        "properties": {
            "photo_id": {
                "type": "string",
                "description": "조회할 사진의 12자리 고유 ID"
            }
        },
        "required": ["photo_id"],
        "additionalProperties": False
    },
    "strict": True
}


CLASSIFY_PHOTO_TOOL = {
    "type": "function",
    "name": "classify_photo",
    "description": "사진의 기존 카테고리와 분류 신뢰도를 확인한다.",
    "parameters": {
        "type": "object",
        "properties": {
            "photo_id": {
                "type": "string",
                "description": "분류 정보를 확인할 사진 ID"
            }
        },
        "required": ["photo_id"],
        "additionalProperties": False
    },
    "strict": True
}


TOOLS = [
    SEARCH_PHOTOS_TOOL,
    GET_PHOTO_DETAIL_TOOL,
    CLASSIFY_PHOTO_TOOL
]


_detail_lookup = None
_classify_lookup = None


def configure_photo_tools(
    get_photo_detail,
    classify_photo
) -> None:

    global _detail_lookup
    global _classify_lookup

    _detail_lookup = get_photo_detail
    _classify_lookup = classify_photo


DETAIL_FIELDS = (
    "photo_id",
    "category",
    "confidence",
    "summary",
    "description",
    "keywords",
    "ocr_text",
    "taken_at",
    "location",
    "is_screenshot"
)


def get_photo_detail(photo_id: str) -> dict:

    if _detail_lookup is None:
        raise RuntimeError(
            "사진 상세 조회 기능이 연결되지 않았습니다."
        )

    try:
        photo = _detail_lookup(photo_id)

    except PhotoError:
        return {}

    if not photo:
        return {}

    if photo.get("photo_id") != photo_id:
        raise RuntimeError("사진 ID가 일치하지 않습니다.")

    return {
        key: photo[key]
        for key in DETAIL_FIELDS
        if key in photo
    }


def classify_photo(photo_id: str) -> dict:

    # 사진 분류 함수 연결 여부 확인
    if _classify_lookup is None:
        raise RuntimeError(
            "사진 분류 기능이 연결되지 않았습니다."
        )

    # 사진 조회 및 PhotoError 예외 처리
    try:
        photo = _classify_lookup(photo_id)
    except PhotoError:
        return {}

    # 사진 정보가 없는 경우
    if not photo:
        return {}

    # 사진 ID 일치 여부 확인
    if photo.get("photo_id") != photo_id:
        raise RuntimeError("사진 ID가 일치하지 않습니다.")

    # 사진 분류 결과 반환
    return {
        "photo_id": photo["photo_id"],
        "category": photo.get("category"),
        "confidence": photo.get("confidence")
    }


def execute_tool(name: str, arguments: dict):

    if name == "search_photos":

        results = search_photos(**arguments)

        verified_results = []

        for result in results:

            detail = get_photo_detail(
                result["photo_id"]
            )

            if not detail:
                continue

            result["detail"] = detail

            if not result["summary"]:
                result["summary"] = detail.get("summary", "")

            verified_results.append(result)

        return verified_results

    elif name == "get_photo_detail":
        return get_photo_detail(**arguments)

    elif name == "classify_photo":
        return classify_photo(**arguments)

    else:
        raise ValueError(
            f"지원하지 않는 함수: {name}"
        )