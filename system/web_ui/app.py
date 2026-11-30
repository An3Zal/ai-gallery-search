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


def render_app() -> None:
    header, back = st.columns([8, 2], vertical_alignment="center")
    with header:
        st.html('<div class="brand-name">Gallery AI</div><div class="brand-description">로컬 사진 분류 · 갤러리</div>')
    with back:
        if st.button("대시보드 · 폴더 등록", width="stretch"):
            close_detail()
            st.switch_page(str(UI_DIR / "dashboard.py"))
    st.divider()
    if st.session_state.flash_message:
        st.success(st.session_state.pop("flash_message"))
    st.html('<h1 class="search-heading">어떤 사진을 찾으시나요?</h1><p class="search-description">분류된 사진을 카테고리와 기간으로 찾아보세요.</p>')
    st.caption("새 등록은 실제 joblib 분류 결과입니다. 외부 API와 자연어 검색은 사용하지 않습니다. 기존 Mock 기록은 그대로 유지됩니다.")

    st.subheader("사진 둘러보기")
    st.caption("등록된 사진을 카테고리와 날짜로 둘러보세요. 촬영일이 없는 사진은 등록일로 필터링합니다.")
    filters = st.session_state.get("gallery_filters", {"category": "전체 보기", "date_from": None, "date_to": None})
    choices = ["전체 보기", *config.CATEGORIES]
    with st.form("gallery_filters_form"):
        category_col, start_col, end_col, filter_col = st.columns([2, 2, 2, 1], vertical_alignment="bottom")
        with category_col:
            category = st.selectbox("카테고리", choices, index=choices.index(filters["category"]), key="gallery_category")
        with start_col:
            date_from = st.date_input("시작일", value=filters["date_from"], key="gallery_date_from")
        with end_col:
            date_to = st.date_input("종료일", value=filters["date_to"], key="gallery_date_to")
        with filter_col:
            filter_submitted = st.form_submit_button("적용", width="stretch")
    if filter_submitted:
        st.session_state.gallery_page = 1
        filters = {"category": category, "date_from": date_from, "date_to": date_to}
        st.session_state.gallery_filters = filters
    try:
        photos = services.list_photos(None if filters["category"] == "전체 보기" else filters["category"], filters["date_from"], filters["date_to"])
        render_gallery(photos, "gallery")
    except Exception as error:
        st.error(services.format_error(error))
    if st.session_state.selected_photo_id:
        render_photo_detail(st.session_state.selected_photo_id)


if __name__ == "__main__":
    render_app()
