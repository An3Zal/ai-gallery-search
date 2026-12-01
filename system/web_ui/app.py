"""로컬 사진 갤러리와 카테고리·기간 조회 화면."""
from __future__ import annotations

from html import escape
import hashlib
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
    st.session_state.selected_raw_path = None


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
        if not photo.get("summary"):
            st.caption("앱에 저장된 전처리 이미지입니다. 로컬 모드로 등록해 설명·키워드·OCR이 없습니다.")
        st.divider()
        left, right = st.columns(2)
        with left:
            st.write("**파일명**", photo["file_name"])
            st.write("**촬영일**", photo.get("taken_at") or "정보 없음")
            st.write("**등록일**", photo["registered_at"])
            st.write("**카테고리**", photo["category"])
        with right:
            location = photo.get("location")
            if not location:
                place = "정보 없음"
            elif location.get("name"):
                place = location["name"]
            else:   # 주소 변환 전·실패한 사진은 좌표로
                place = f"위도 {location['lat']}, 경도 {location['lon']}"
            st.write("**촬영 위치**", place)
            st.write("**키워드**", ", ".join(photo.get("keywords", [])) or "정보 없음")
            st.write("**분류 신뢰도**", f"{photo['confidence']:.0%}")
            st.write("**수동 수정**", "예" if photo.get("is_manual_category") else "아니오")
        st.write("**원본 사진 경로**")
        st.code(photo.get("source_path") or "정보 없음", language=None)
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
            st.caption("앱의 이미지 복사본과 정보, 검색용 데이터를 삭제합니다. 사용자 원본 사진은 그대로 남습니다.")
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
    size = st.selectbox("페이지당 표시 장수", [20, 50, 100],
                        key=f"page_size_{key}",
                        on_change=lambda: st.session_state.update({f"{key}_page": 1}))
    page_count = max(1, (len(photos) + size - 1) // size)
    page_key = f"{key}_page"
    page = min(max(st.session_state.get(page_key, 1), 1), page_count)
    st.session_state[page_key] = page
    start = (page - 1) * size
    st.caption(f"{len(photos):,}장 중 {start + 1}–{min(start + size, len(photos))}장")
    with st.container(key=f"results_panel_{key}"):
        page_photos = photos[start:start + size]
        for row_start in range(0, len(page_photos), 4):
            columns = st.columns(4, gap="medium")
            for column, photo in zip(columns, page_photos[row_start:row_start + 4]):
                with column, st.container(key=f"photo_card_{key}_{photo['photo_id']}"):
                    show_thumbnail(photo)
                    st.html(f'<div class="photo-category">{escape(photo["category"])}</div><div class="photo-summary">{escape(photo.get("summary") or photo["file_name"])}</div><div class="photo-filename">{escape(photo["file_name"])}</div>')
                    if photo.get("pending"):
                        st.caption("미등록 · 분석 대기")
                    elif photo.get("is_manual_category"):
                        st.caption("직접 수정한 분류")
                    else:
                        st.caption(f"신뢰도 {photo['confidence']:.0%}")
                    if st.button("사진 보기", key=f"detail_{key}_{photo['photo_id']}", width="stretch"):
                        close_detail()
                        if photo.get("pending"):
                            st.session_state.selected_raw_path = photo["source_path"]
                        else:
                            st.session_state.selected_photo_id = photo["photo_id"]
    st.caption(f"{page} / {page_count} 페이지")
    if page_count > 1:
        first = max(1, min(page - 2, page_count - 4))
        numbers = list(range(first, min(first + 5, page_count + 1)))
        targets = [("«", 1, page == 1), ("‹", page - 1, page == 1)]
        targets += [(str(n), n, False) for n in numbers]
        targets += [("›", page + 1, page == page_count), ("»", page_count, page == page_count)]
        with st.container(horizontal=True, horizontal_alignment="center", gap="small", key=f"pager_{key}"):
            for i, (label, target, disabled) in enumerate(targets):
                if st.button(label, key=f"nav_{key}_{i}", disabled=disabled, width="content",
                             type="primary" if label == str(page) else "secondary"):
                    st.session_state[page_key] = target
                    st.rerun()


def path_key(value):
    if not value:
        return None
    try:
        return Path(value).resolve()
    except (OSError, ValueError, RuntimeError):
        return None


def folder_photos():
    """현재 선택한 폴더의 원본과 등록 정보를 경로로 매핑한다."""
    folder = st.session_state.get("photo_path", "")
    originals = services.list_folder_images(folder) if folder else []
    originals += services.list_selected_images(st.session_state.get("selected_image_paths", []))
    originals = list({path_key(p["source_path"]): p for p in originals}.values())
    registered = {
        path_key(p.get("source_path")): p
        for p in services.list_photos()
        if p.get("source_path")
    }
    result = []
    for original in originals:
        record = registered.get(path_key(original["source_path"]))
        if record:
            result.append({**record, **original, "pending": False})
        else:
            result.append({**original,
                "photo_id": "raw_" + hashlib.sha256(original["source_path"].encode()).hexdigest(),
                "category": "분석 대기", "summary": "", "pending": True})
    return result


def reset_selection_view():
    close_detail()
    st.session_state.update(gallery_page=1, search_page=1, has_searched=False,
                            search_photo_ids=[], search_answer="", search_history=[], browse_category="전체")
    for key in ("browse_date_from", "browse_date_to", "browse_category_pills", "ai_search_query"):
        st.session_state.pop(key, None)


@st.dialog("원본 사진 상세 정보", width="large", on_dismiss=close_detail)
def render_raw_detail(photo):
    show_thumbnail(photo)
    st.write("**파일명**", photo["file_name"])
    st.write("**원본 사진 경로**")
    st.code(photo["source_path"], language=None)
    st.write("**파일 크기**", f"{photo['file_size']:,} bytes")
    st.info("아직 등록되지 않은 사진입니다. 파일명 검색은 가능하며, 내용 검색에는 별도 분석이 필요합니다. 폴더 단위 등록은 대시보드에서 할 수 있습니다.")


def render_app():
    # 폴더를 아직 고르지 않았으면 (새로고침 포함) 갤러리 대신 대시보드로 돌려보냄
    if not st.session_state.get("photo_path"):
        st.session_state.folder_error = "먼저 사진 폴더를 선택해 주세요."
        st.switch_page(str(UI_DIR / "dashboard.py"))

    # 상단 헤더
    title, back = st.columns(
        [8, 2],
        vertical_alignment="center"
    )

    with title:
        # 로고를 누르면 검색 결과·필터를 지우고 갤러리 첫 화면(전체 사진)으로
        if st.button("Gallery AI", key="brand_home"):
            reset_selection_view()
            st.rerun()
        st.html("""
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

    # 폴더 선택은 대시보드에서만 (위의 '대시보드로 이동'), 갤러리에서는 고른 폴더의 사진만 보여 줌
    try:
        current_photos = folder_photos()
    except Exception as error:
        st.error(services.format_error(error))
        current_photos = []
    current_by_id = {p["photo_id"]: p for p in current_photos}

    # 둘러보기 카테고리 (미분류는 전체에서만 보임)
    categories = ["전체", *config.CATEGORIES]

    # AI 검색창: 카테고리는 문장으로 말하면 챗봇이 알아서 거름 (예: 맛집 사진 보여줘)
    with st.form("ai_search_form"):
        query_col, button_col = st.columns(
            [8, 2],
            vertical_alignment="bottom"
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
        selected_category = None

        st.session_state.search_page = 1
        st.session_state.gallery_page = 1
        st.session_state.search_photo_ids = []
        st.session_state.search_answer = ""
        st.session_state.has_searched = False

        if query.strip() and not current_photos:
            st.info("먼저 폴더 또는 사진을 선택해 주세요.")
        elif query.strip():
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
                        photo_ids = [pid for pid in result.get("photo_ids", []) if pid in current_by_id]
                        count_note = f"선택한 사진에서 확인된 AI 검색 결과: {len(photo_ids)}장"
                        answer = f"{answer}\n\n{count_note}" if answer else count_note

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
                        candidates = [p for p in current_photos if selected_category is None or p["category"] == selected_category]
                        photo_ids = []
                        search_text = query.strip().casefold()
                        for item in candidates:
                            photo = item if item.get("pending") else (services.get_photo(item["photo_id"]) or item)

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

    # 로컬 모드일 때만 안내 (AI 모드는 기본이라 따로 표시하지 않음)
    if not services.is_ai_configured():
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
                reset_selection_view()
                st.rerun()

        if st.session_state.search_answer:
            st.info(st.session_state.search_answer)

        photos = [current_by_id[pid] for pid in st.session_state.search_photo_ids if pid in current_by_id]

        render_gallery(photos, "search")

    # 기본 사진 갤러리
    else:
        st.subheader("사진 둘러보기")

        # 카테고리는 버튼으로 바로 고르기 (괄호 안은 장수, 미분류는 전체에서만)
        counts = {name: sum(p["category"] == name for p in current_photos) for name in config.CATEGORIES}
        if st.session_state.browse_category not in categories:
            st.session_state.browse_category = "전체"
        picked = st.segmented_control(
            "카테고리",
            categories,
            default=st.session_state.browse_category,
            format_func=lambda name: f"{name} ({len(current_photos) if name == '전체' else counts[name]})",
            label_visibility="collapsed",
            key="browse_category_pills",
        )
        picked = picked or "전체"   # 선택한 버튼을 다시 눌러 해제하면 전체 보기
        if picked != st.session_state.browse_category:
            st.session_state.browse_category = picked
            st.session_state.gallery_page = 1

        with st.expander("기간 필터"):
            with st.form("gallery_filter_form"):
                col2, col3, col4 = st.columns(
                    [3, 3, 2],
                    vertical_alignment="bottom"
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
                st.session_state.browse_date_from = date_from
                st.session_state.browse_date_to = date_to
                st.session_state.gallery_page = 1

        try:
            active_category = (
                st.session_state.browse_category
            )

            start = st.session_state.get("browse_date_from")
            end = st.session_state.get("browse_date_to")
            if start and end and start > end:
                raise ValueError("시작일은 종료일보다 늦을 수 없습니다.")
            photos = []
            for photo in current_photos:
                if active_category != "전체" and photo["category"] != active_category:
                    continue
                day = str(photo.get("taken_at") or photo.get("registered_at") or "")[:10]
                if (start or end) and not day:
                    continue
                if start and day < start.isoformat():
                    continue
                if end and day > end.isoformat():
                    continue
                photos.append(photo)
            st.caption(f"선택 사진 전체 {len(current_photos)}장 · 등록 {sum(not p.get('pending') for p in current_photos)}장")
            if start or end:
                st.caption("날짜 정보가 없는 미등록 사진은 기간 필터에서 제외됩니다.")

            render_gallery(photos, "gallery")

        except Exception as error:
            st.error(services.format_error(error))

    # 기존 사진 상세 정보 기능 유지
    raw_path = st.session_state.get("selected_raw_path")
    if raw_path:
        photo = next((p for p in current_photos if p.get("pending") and p.get("source_path") == raw_path), None)
        if photo:
            render_raw_detail(photo)
        else:
            close_detail()
    elif st.session_state.selected_photo_id in current_by_id:
        render_photo_detail(st.session_state.selected_photo_id)


if __name__ == "__main__":
    render_app()
