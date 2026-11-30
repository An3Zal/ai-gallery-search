"""로컬 사진 갤러리와 카테고리·기간 조회 화면."""
from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from system.data_manager import config
from system.web_ui import services

UI_DIR = Path(__file__).resolve().parent
PAGE_SIZE = 20


@st.cache_data(show_spinner=False, max_entries=300)
def make_thumbnail(file_path: str, modified_ns: int) -> Image.Image:
    """같은 경로의 이미지가 바뀌면 수정 시각을 기준으로 다시 생성한다."""
    with Image.open(file_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((640, 640), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (640, 640), "#F1F4F8")
        canvas.paste(image, ((640 - image.width) // 2, (640 - image.height) // 2))
        return canvas


def show_thumbnail(photo: dict) -> None:
    try:
        path = Path(photo["abs_image_path"])
        st.image(make_thumbnail(str(path), path.stat().st_mtime_ns), width="stretch")
    except (OSError, ValueError, KeyError):
        st.image(Image.new("RGB", (640, 640), "#EDF1F5"), width="stretch")
        st.caption("이미지 파일을 찾을 수 없습니다.")


def close_detail() -> None:
    st.session_state.selected_photo_id = None


@st.dialog("사진 상세 정보", width="large", on_dismiss=close_detail)
def render_photo_detail(photo_id: str) -> None:
    try:
        photo = services.get_photo(photo_id)
        if photo is None:
            st.info("이미 삭제되었거나 찾을 수 없는 사진입니다.")
            return
        try:
            st.image(photo["abs_image_path"], width="stretch")
        except Exception:
            st.warning("저장된 이미지를 불러올 수 없습니다.")
        st.caption("앱에 저장된 전처리 이미지입니다. 로컬 등록은 설명·키워드·OCR을 생성하지 않습니다.")
        st.divider()
        left, right = st.columns(2)
        with left:
            st.write("**파일명**", photo["file_name"])
            st.write("**촬영일**", photo.get("taken_at") or "정보 없음")
            st.write("**등록일**", photo["registered_at"])
            st.write("**카테고리**", photo["category"])
        with right:
            location = photo.get("location")
            st.write("**촬영 위치**", f"위도 {location['lat']}, 경도 {location['lon']}" if location else "정보 없음")
            st.write("**키워드**", ", ".join(photo.get("keywords", [])) or "정보 없음")
            st.write("**분류 신뢰도**", f"{photo['confidence']:.0%}")
            st.write("**수동 수정**", "예" if photo.get("is_manual_category") else "아니오")
        st.write("**요약**", photo.get("summary") or "정보 없음")
        st.write("**사진 설명**", photo.get("description") or "정보 없음")
        with st.expander("이미지 속 텍스트"):
            st.write(photo.get("ocr_text") or "추출된 텍스트가 없습니다.")
        with st.form(f"edit_category_{photo_id}"):
            category = st.selectbox("카테고리 수정", config.ALL_CATEGORIES, index=config.ALL_CATEGORIES.index(photo["category"]), key=f"edit_category_choice_{photo_id}")
            saved = st.form_submit_button("카테고리 저장")
        if saved:
            services.update_category(photo_id, category)
            close_detail()
            st.session_state.flash_message = "카테고리를 수정했습니다. 수동 수정한 분류는 일괄 재분류에서 보호됩니다."
            st.rerun()
        with st.expander("사진 삭제"):
            st.caption("앱의 이미지 복사본과 정보를 삭제합니다. 사용자 원본은 유지되며 외부 검색 서비스는 호출하지 않습니다.")
            confirmed = st.checkbox("이 사진을 앱에서 삭제합니다", key=f"confirm_delete_{photo_id}")
            if st.button("삭제하기", key=f"delete_{photo_id}", disabled=not confirmed):
                deleted = services.delete_photo(photo_id)
                st.session_state.search_photo_ids = [item for item in st.session_state.search_photo_ids if item != photo_id]
                st.session_state.selected_photo_id = None
                st.session_state.flash_message = "사진을 삭제했습니다." if deleted else "이미 삭제된 사진입니다."
                st.rerun()
    except Exception as error:
        st.error(services.format_error(error))


def render_gallery(photos: list[dict], key: str) -> None:
    if not photos:
        st.html('<div class="empty-state">표시할 사진이 없습니다.<br>사진을 등록하거나 다른 조건을 선택해 주세요.</div>')
        return
    page_count = max(1, (len(photos) + PAGE_SIZE - 1) // PAGE_SIZE)
    page_key = f"{key}_page"
    page = min(max(st.session_state.get(page_key, 1), 1), page_count)
    st.session_state[page_key] = page
    start = (page - 1) * PAGE_SIZE
    st.caption(f"{len(photos):,}장 중 {start + 1}–{min(start + PAGE_SIZE, len(photos))}장")
    with st.container(key=f"results_panel_{key}"):
        page_photos = photos[start:start + PAGE_SIZE]
        for row_start in range(0, len(page_photos), 4):
            columns = st.columns(4, gap="medium")
            for column, photo in zip(columns, page_photos[row_start:row_start + 4]):
                with column, st.container(key=f"photo_card_{key}_{photo['photo_id']}"):
                    show_thumbnail(photo)
                    st.html(f'<div class="photo-category">{escape(photo["category"])}</div><div class="photo-summary">{escape(photo.get("summary") or photo["file_name"])}</div><div class="photo-filename">{escape(photo["file_name"])}</div>')
                    st.caption(f"분류 신뢰도 {photo['confidence']:.1%}")
                    if st.button("사진 보기", key=f"detail_{key}_{photo['photo_id']}", width="stretch"):
                        st.session_state.selected_photo_id = photo["photo_id"]
    if page_count > 1:
        previous, info, following = st.columns([1, 3, 1])
        with previous:
            if st.button("이전", disabled=page == 1, key=f"prev_{key}"):
                st.session_state[page_key] = page - 1
                st.rerun()
        with info:
            st.write(f"{page} / {page_count} 페이지")
        with following:
            if st.button("다음", disabled=page == page_count, key=f"next_{key}"):
                st.session_state[page_key] = page + 1
                st.rerun()



def render_app():
    # 상단 헤더
    title, back = st.columns(
        [8, 2],
        vertical_alignment="center"
    )

    with title:
        st.html("""
            <div class="brand-name">Gallery AI</div>
            <div class="brand-description">
                지능형 이미지 검색 서비스
            </div>
        """)

    with back:
        if st.button(
            "대시보드로 이동",
            width="stretch",
            key="back_dashboard"
        ):
            st.switch_page(str(UI_DIR / "dashboard.py"))

    st.divider()

    # 알림 메시지
    if st.session_state.get("flash_message"):
        st.success(st.session_state.pop("flash_message"))

    # 검색 화면 제목
    st.html("""
        <h1 class="search-heading">
            어떤 사진을 찾으시나요?
        </h1>
        <p class="search-description">
            기억나는 장소나 상황을 입력하면
            관련 사진을 찾아드립니다.
        </p>
    """)

    # 세션 상태 초기화
    defaults = {
        "search_history": [],
        "search_photo_ids": [],
        "search_answer": "",
        "has_searched": False,
        "search_page": 1,
        "gallery_page": 1,
        "selected_photo_id": None,
        "browse_category": "전체",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # 미분류는 검색 카테고리에서 제외
    categories = ["전체", *config.CATEGORIES]

    # AI 검색창
    with st.form("ai_search_form"):
        category_col, query_col, button_col = st.columns(
            [2, 8, 2],
            vertical_alignment="bottom"
        )

        with category_col:
            category = st.selectbox(
                "카테고리",
                categories,
                label_visibility="collapsed",
                key="ai_search_category"
            )

        with query_col:
            query = st.text_input(
                "사진 검색",
                placeholder="제주도에서 찍은 카페 사진",
                label_visibility="collapsed",
                key="ai_search_query"
            )

        with button_col:
            submitted = st.form_submit_button(
                "🔍 검색",
                type="primary",
                width="stretch"
            )

    # 검색 실행
    if submitted:
        selected_category = (
            None if category == "전체" else category
        )

        st.session_state.browse_category = category
        st.session_state.search_page = 1
        st.session_state.gallery_page = 1
        st.session_state.search_photo_ids = []
        st.session_state.search_answer = ""
        st.session_state.has_searched = False

        if query.strip():
            try:
                with st.spinner(
                    "관련 사진을 검색하고 있습니다..."
                ):
                    if services.is_ai_configured():
                        # 실제 AI 챗봇 검색
                        result = services.ask_chatbot(
                            message=query,
                            history=st.session_state.search_history,
                            category=selected_category
                        )

                        answer = result.get("answer", "")
                        photo_ids = result.get("photo_ids", [])

                        st.session_state.search_history.extend([
                            {
                                "role": "user",
                                "content": query
                            },
                            {
                                "role": "assistant",
                                "content": answer,
                                "photo_ids": photo_ids
                            }
                        ])

                        # 최근 대화만 유지
                        st.session_state.search_history = (
                            st.session_state.search_history[-10:]
                        )

                    else:
                        # API 설정 전에는 로컬 키워드 검색
                        candidates = services.list_photos(
                            category=selected_category
                        )

                        photo_ids = []
                        search_text = query.strip().casefold()

                        for item in candidates:
                            photo = services.get_photo(
                                item["photo_id"]
                            )

                            if not photo:
                                continue

                            searchable = " ".join([
                                str(photo.get("file_name") or ""),
                                str(photo.get("category") or ""),
                                str(photo.get("summary") or ""),
                                str(photo.get("description") or ""),
                                str(photo.get("ocr_text") or ""),
                                " ".join(
                                    photo.get("keywords") or []
                                )
                            ]).casefold()

                            if search_text in searchable:
                                photo_ids.append(
                                    photo["photo_id"]
                                )

                        answer = (
                            f"로컬 키워드 검색 결과 "
                            f"{len(photo_ids)}장의 사진을 찾았습니다."
                        )

                    st.session_state.search_answer = answer
                    st.session_state.search_photo_ids = photo_ids
                    st.session_state.has_searched = True

            except Exception as error:
                st.error(services.format_error(error))

    # AI 연결 상태
    if services.is_ai_configured():
        st.caption("AI 자연어 검색 모드 · API 설정 감지됨")
    else:
        st.caption(
            "로컬 키워드 검색 모드 · "
            "AI 자연어 검색은 API 설정 후 사용할 수 있습니다."
        )

    # 검색 결과 출력
    if st.session_state.has_searched:
        result_col, reset_col = st.columns(
            [8, 2],
            vertical_alignment="center"
        )

        with result_col:
            st.subheader("검색 결과")

        with reset_col:
            if st.button(
                "전체 사진 보기",
                width="stretch",
                key="reset_search"
            ):
                st.session_state.has_searched = False
                st.session_state.search_answer = ""
                st.session_state.search_photo_ids = []
                st.session_state.search_history = []
                st.session_state.browse_category = "전체"
                st.session_state.gallery_page = 1
                st.rerun()

        if st.session_state.search_answer:
            st.info(st.session_state.search_answer)

        photos = services.resolve_photos(
            st.session_state.search_photo_ids
        )

        render_gallery(photos, "search")

    # 기본 사진 갤러리
    else:
        st.subheader("사진 둘러보기")

        st.caption(
            "검색어를 입력하여 원하는 사진을 찾아보세요."
        )

        with st.expander("기간 및 카테고리 필터"):
            with st.form("gallery_filter_form"):
                col1, col2, col3, col4 = st.columns(
                    [3, 3, 3, 2],
                    vertical_alignment="bottom"
                )

                with col1:
                    current_category = (
                        st.session_state.browse_category
                    )

                    category_index = (
                        categories.index(current_category)
                        if current_category in categories
                        else 0
                    )

                    gallery_category = st.selectbox(
                        "카테고리",
                        categories,
                        index=category_index,
                        key="browse_category_filter"
                    )

                with col2:
                    date_from = st.date_input(
                        "시작일",
                        value=st.session_state.get(
                            "browse_date_from"
                        )
                    )

                with col3:
                    date_to = st.date_input(
                        "종료일",
                        value=st.session_state.get(
                            "browse_date_to"
                        )
                    )

                with col4:
                    apply_filter = st.form_submit_button(
                        "적용",
                        width="stretch"
                    )

            if apply_filter:
                st.session_state.browse_category = (
                    gallery_category
                )
                st.session_state.browse_date_from = date_from
                st.session_state.browse_date_to = date_to
                st.session_state.gallery_page = 1

        try:
            active_category = (
                st.session_state.browse_category
            )

            photos = services.list_photos(
                category=(
                    None
                    if active_category == "전체"
                    else active_category
                ),
                date_from=st.session_state.get(
                    "browse_date_from"
                ),
                date_to=st.session_state.get(
                    "browse_date_to"
                )
            )

            render_gallery(photos, "gallery")

        except Exception as error:
            st.error(services.format_error(error))

    # 기존 사진 상세 정보 기능 유지
    if st.session_state.selected_photo_id:
        render_photo_detail(
            st.session_state.selected_photo_id
        )


if __name__ == "__main__":
    render_app()
