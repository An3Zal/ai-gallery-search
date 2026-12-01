from typing import Any

from . import settings
def add_to_vector_store(record: dict) -> str:

    client, vector_store_id = settings.get_connection()

    photo_id = record["photo_id"]
    text = record["text"]
    attributes = record["attributes"]

    if len(photo_id) != 12:
        raise ValueError("사진 ID는 12자리여야 합니다.")

    if attributes["photo_id"] != photo_id:
        raise ValueError("사진 ID가 일치하지 않습니다.")

    if not text.strip():
        raise ValueError("검색용 문서가 비어 있습니다.")

    uploaded_file = client.files.create(
        file=(
            f"{photo_id}.txt",
            text.encode("utf-8"),
            "text/plain"
        ),
        purpose="user_data"
    )

    try:
        indexed_file = client.vector_stores.files.create_and_poll(
            vector_store_id=vector_store_id,
            file_id=uploaded_file.id,
            attributes=attributes
        )

        if indexed_file.status != "completed":
            raise RuntimeError(
                f"문서 색인화 실패: {photo_id}, "
                f"file_id={uploaded_file.id}"
            )

    except Exception:
        # 색인 실패 시 업로드한 TXT가 남지 않도록 정리 (정리 실패는 무시하고 원래 오류를 전달)
        _discard_uploaded_file(client, vector_store_id, uploaded_file.id)
        raise

    return uploaded_file.id

def _discard_uploaded_file(client: Any, vector_store_id: str, file_id: str) -> None:

    # Vector Store에 붙었을 수도 있으므로 먼저 떼어 낸다
    try:
        client.vector_stores.files.delete(
            vector_store_id=vector_store_id,
            file_id=file_id
        )
    except Exception:
        pass

    try:
        client.files.delete(file_id)
    except Exception:
        pass

def remove_from_vector_store(file_id: str) -> None:

    client, vector_store_id = settings.get_connection()

    result = client.vector_stores.files.delete(
        vector_store_id=vector_store_id,
        file_id=file_id
    )

    if not result.deleted:
        raise RuntimeError(
            "검색용 문서 삭제에 실패했습니다."
        )

    # 3. OpenAI Files에 저장된 TXT 파일 자체 삭제
    file_result = client.files.delete(file_id)

    if not file_result.deleted:
        raise RuntimeError(
            "검색용 TXT 파일 삭제에 실패했습니다."
        )

def update_vector_store_attributes(
    file_id: str,
    attributes: dict
) -> None:

    client, vector_store_id = settings.get_connection()

    current_file = client.vector_stores.files.retrieve(
        vector_store_id=vector_store_id,
        file_id=file_id
    )

    current_attributes = current_file.attributes or {}

    if "photo_id" in attributes:
        if attributes["photo_id"] != current_attributes.get("photo_id"):
            raise ValueError(
                "photo_id는 변경할 수 없습니다."
            )

    for key in ("category", "taken_ts", "has_taken_at"):

        if key in attributes:
            if attributes[key] != current_attributes.get(key):
                raise ValueError(
                    "TXT 문서도 함께 갱신해주세요."
                )

    updated_attributes = {
        **current_attributes,
        **attributes
    }

    client.vector_stores.files.update(
        vector_store_id=vector_store_id,
        file_id=file_id,
        attributes=updated_attributes
    )

def update_vector_store(
    file_id: str,
    record: dict
) -> str:

    client, vector_store_id = settings.get_connection()

    old_file = client.vector_stores.files.retrieve(
        vector_store_id=vector_store_id,
        file_id=file_id
    )

    if (old_file.attributes or {}).get("photo_id") != record["photo_id"]:
        raise ValueError(
            "갱신 대상 사진 ID가 일치하지 않습니다."
        )

    new_file_id = add_to_vector_store(record)

    try:
        remove_from_vector_store(file_id)

    except Exception as e:
        raise RuntimeError(
            f"기존 문서 삭제 실패. "
            f"기존 파일 ID: {file_id}, "
            f"새 파일 ID: {new_file_id}"
        ) from e
    return new_file_id