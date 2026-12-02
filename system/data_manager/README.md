# data_manager: 내부 시스템 및 데이터 관리

담당: 김민혁 · 브랜치 `feature/data-system` · 스키마 버전 `1.3`

사진 등록부터 분석, 분류, 저장, 조회, 삭제까지 처리합니다. 다른 팀원은 **4번의 함수만** 쓰면 됩니다.
지금은 **Mock 모드**라서 OpenAI Vision, 분류 모델, Vector Store 없이도 전부 동작합니다.

```bash
python -m venv .venv                        # 가상환경은 venv 사용 (conda X)
.venv/Scripts/activate                     # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                      # 실제 API 쓸 때만. .env 에 키 입력 (커밋 금지)
python scripts/make_mock_data.py --reset   # 가짜 사진 22장 생성 + 등록
```

| 스크립트 | 용도 |
| --- | --- |
| `scripts/make_mock_data.py --reset` | Mock 사진 22장 생성·등록 (`data/recall/`만 초기화, 모델 팀 데이터는 그대로) |
| `scripts/reclassify_all.py` | 카테고리·모델이 바뀌었을 때 전체 재분류 (Vision 재호출 없음, 직접 고친 사진은 제외). `--real`: 실제 모델, `--sync`: 검색 문서도 교체 |
| `scripts/add_location_names.py` | 이미 등록된 사진에 촬영 위치 주소 채우기 (`--sync`면 검색 문서도 교체) |
| `scripts/test_vision.py 사진.jpg` | 실제 Vision 단건 테스트. 저장 안 함, 비용 발생 |
| `scripts/bulk_register.py 폴더 [--real] [--limit N]` | 폴더 사진 일괄 등록 + 장당 시간·토큰·예상 비용 측정. `--real`은 시작 전 확인 질문 |

---

## 1. 카테고리

데이터수집/전처리 팀 `labeling.py`의 라벨을 그대로 따릅니다. 저장·화면에는 한국어 값을 씁니다.

| 라벨 번호 | 라벨 이름 | 값 (저장·화면) | 설명 |
| :---: | --- | --- | --- |
| 0 | `fashion` | `패션` | 옷, 신발, 가방, 코디, 쇼핑몰 상품 |
| 1 | `food` | `맛집` | 음식, 카페, 디저트, 식당, 메뉴판 |
| 2 | `travel` | `여행` | 여행지 풍경, 숙소, 교통, 예약 화면 |
| 3 | `information` | `정보` | 학습 자료, 일정, 레시피 등 글이 중심인 이미지 |
| 4 | `coupon` | `쿠폰` | 기프티콘, 쿠폰, 교환권 바코드 |
| 5 | `people` | `인물` | 셀카, 단체사진, 가족·친구 사진 (12-02 추가) |
| 6 | `animal` | `동물` | 반려동물, 야생동물, 동물원 (12-02 추가) |
| | | `미분류` | 모델 신뢰도가 기준값 미만일 때. 기준값은 모델 파일의 `threshold` (현재 0.6), Mock은 config의 0.5 |

- 카테고리는 `system/data_manager/config.py`의 `LABEL_NAMES`, `CATEGORY_DISPLAY`에만 정의돼 있어요. **값을 코드에 직접 쓰지 말고 불러 쓰세요.**
- 모델 출력(번호 `4`나 이름 `"coupon"`)은 `classifier.to_category()`가 한국어 값으로 바꿔요.
  ```python
  from system.data_manager.config import CATEGORIES, ALL_CATEGORIES
  ```
- 카테고리가 바뀌면 `config.py`를 수정한 뒤 `python scripts/reclassify_all.py --real --sync`를 실행하면 돼요 (실제 모델로 재분류 + 검색 문서 교체, Mock 사진은 건너뜀).

## 2. 폴더 구조

```
recall/
├── system/data_manager/   # 이 모듈
├── scripts/               # make_mock_data.py, reclassify_all.py
├── models/                # 모델 팀 전달 파일 (photo_siglip.joblib)
└── data/                  # git 제외
    ├── images/, test_images/   # 모델 팀 학습·평가 데이터 (Train_vit_siglip.py)
    └── recall/            # 이 모듈이 자동 생성
        ├── images/        # {photo_id}.jpg  전처리된 사진 (긴 변 1024px, JPEG)
        ├── metadata/      # {photo_id}.json 사진별 전체 정보
        └── index.json     # 전체 사진 요약 (목록 조회용)
```

- 원본 사진은 옮기거나 바꾸지 않아요. 등록할 때 축소한 복사본을 `data/recall/images/`에 저장하고, 원본 위치는 `source_path`에 적어요.

## 3. 사진 정보(PhotoRecord) JSON 형식

```json
{
  "photo_id": "3f9c2e1ab7d4",
  "file_name": "IMG_0012.jpg",
  "source_path": "C:\\Users\\EZ\\Pictures\\Saved Pictures\\IMG_0012.jpg",
  "image_path": "data/recall/images/3f9c2e1ab7d4.jpg",
  "file_hash": "3f9c2e1ab7d4...(SHA-256 64자)",
  "width": 768,
  "height": 1024,
  "registered_at": "2026-11-28T16:20:00",
  "taken_at": "2026-10-03T13:22:00",
  "location": {"lat": 37.5665, "lon": 126.978, "name": "서울특별시 중구 명동", "country": "대한민국"},
  "is_screenshot": false,
  "description": "흰 접시에 놓인 딸기 생크림 케이크 한 조각, 카페 디저트",
  "keywords": ["딸기", "케이크", "생크림", "디저트", "카페"],
  "ocr_text": "",
  "summary": "딸기 생크림 케이크",
  "category": "맛집",
  "confidence": 0.87,
  "is_manual_category": false,
  "vector_file_id": "file_abc123",
  "schema_version": "1.3"
}
```

| 필드 | 타입 | 필수 | 설명 | 만드는 곳 |
| --- | --- | :---: | --- | --- |
| `photo_id` | str | ✓ | 파일 해시 앞 12자리. 같은 사진은 항상 같은 ID | 전처리 |
| `file_name` | str | ✓ | 원래 파일명 | 입력 |
| `source_path` | str \| null | | 원본 사진의 절대 경로 (폴더 등록). bytes·업로드면 `null`. 1.1 이하 데이터엔 없음 | 입력 |
| `image_path` | str | ✓ | 저장된 이미지 경로 (프로젝트 루트 기준) | 저장 |
| `file_hash` | str | ✓ | SHA-256. 중복 확인용 | 전처리 |
| `width`, `height` | int | ✓ | 저장된 이미지 크기 | 전처리 |
| `registered_at` | str | ✓ | 등록 시각 (ISO 8601) | 저장 |
| `taken_at` | str \| null | | 촬영 시각. EXIF 없으면 `null` (카톡 전송 사진 등) | EXIF |
| `location` | obj \| null | | `{"lat", "lon", "name"?, "country"?}`. 없으면 `null`. `name`(예: "서울특별시 중구 명동", 해외는 "일본 오사카부 …")·`country`는 주소 변환을 켰을 때만 (1.3) | EXIF + OpenStreetMap |
| `is_screenshot` | bool | ✓ | 스크린샷 추정 여부 | 전처리 |
| `description` | str | ✓ | 검색용 사진 설명 | Vision |
| `keywords` | list[str] | ✓ | 검색 키워드 5~10개 | Vision |
| `ocr_text` | str | ✓ | 사진 속 글자. 없으면 `""` | Vision |
| `summary` | str | ✓ | 화면용 한 줄 요약 (20자 이내) | Vision |
| `category` | str | ✓ | 1번 표의 값 중 하나 | 분류 모델 |
| `confidence` | float | ✓ | 0~1. 직접 고친 사진은 `1.0` | 분류 모델 |
| `is_manual_category` | bool | | 사용자가 직접 고친 카테고리면 `true`. 재분류에서 제외. 1.0 데이터엔 없음 (`false`로 보면 됨) | `update_category` |
| `vector_file_id` | str \| null | | Vector Store 파일 ID | 검색 연동 |
| `schema_version` | str | ✓ | 형식 버전 (`1.1`: `is_manual_category` 추가, `1.2`: `source_path` 추가, `1.3`: `location.name`·`country` 추가) | 저장 |

## 4. 제공 함수

```python
from system.data_manager import (
    scan_folder, register_folder, register_photo, get_photo, list_photos, delete_photo,
    update_category, classify_photo, get_photo_detail, PhotoError)
```

| 함수 | 입력 | 반환 | 실패 시 | 사용 |
| --- | --- | --- | --- | --- |
| `scan_folder(folder)` | 폴더 경로 (하위 폴더 포함) | `{"total", "new", "registered", "est_seconds", "est_cost_won"}` | `PhotoError` (폴더 없음) | 박종완 (등록 전 안내) |
| `register_folder(folder, limit, on_progress)` | 폴더 경로, 최대 장수(선택), 진행 콜백(선택) | `{"registered", "duplicates", "failed", "remaining"}` | `PhotoError` (폴더 없음) | 박종완 (경로 입력 → 등록) |
| `register_photo(file)` | 파일 경로, Streamlit `UploadedFile`, bytes | `{"photo_id", "is_duplicate", "record"}` | `PhotoError` | (사진 1장. 폴더 등록 안에서 사용) |
| `get_photo(photo_id)` | str | PhotoRecord + `abs_image_path` | `None` | 김서현, 박종완 |
| `list_photos(category, date_from, date_to)` | 모두 선택. 날짜는 `"YYYY-MM-DD"`, 카테고리 `None`/`"전체"`는 전체 | 요약 목록 (최신 등록순) | 빈 리스트 | 박종완 |
| `delete_photo(photo_id)` | str | `True` / 없으면 `False` | | 박종완 |
| `update_category(photo_id, category)` | str, `config.ALL_CATEGORIES` 중 하나 | 바뀐 PhotoRecord + `abs_image_path` | `PhotoError` | 박종완 (상세 화면 카테고리 수정) |
| `classify_photo(photo_id)` | str | `{"photo_id", "category", "confidence"}` | `PhotoError` | 김서현 (Function Calling) |
| `get_photo_detail(photo_id)` | str | `{"photo_id", "category", "confidence", "taken_at", "location", "summary", "description", "keywords", "ocr_text", "is_screenshot"}` | `PhotoError` | 김서현 (Function Calling) |

- **사진은 폴더 경로로 등록해요** (11-30 UI 결정). 사용자가 `C:\Users\EZ\Pictures\Saved Pictures` 같은 경로를 입력하면 그 안(하위 폴더 포함) 사진을 등록·분류해요. 웹앱은 사용자 PC에서 실행(`streamlit run`)하는 걸 전제로 해요.
  - 같은 경로를 다시 넣으면 새로 생긴 사진만 등록해요. 이미 등록된 사진은 원본 경로(`source_path`)로 건너뛰고, 다른 경로에 있는 같은 사진은 해시로 중복 처리돼서 API 비용이 다시 들지 않아요.
  - 한 장이 실패(손상된 파일 등)해도 멈추지 않고 `failed`에 `{"file", "error"}`로 담고 계속해요.
  - 예상 시간·비용은 실제 Vision 기준(config `EST_SECONDS_PER_PHOTO` 4초, `EST_KRW_PER_PHOTO` 1원). 사진이 많으면 등록 전에 `scan_folder`로 안내하고 확인을 받아 주세요.
  - 한 번에 등록할 최대 장수는 config `FOLDER_REGISTER_LIMIT` (기본 `None` = 폴더 전체)
  - ⚠️ 폴더의 사진이 전부 OpenAI로 전송돼요. 테스트는 개인정보가 없는 사진 폴더로만 해 주세요.
- 지원 형식: jpg, jpeg, png, webp, bmp, heic, heif (아이폰 HEIC는 `pillow-heif`로 열어서 JPEG로 저장)
- 사진 둘러보기는 7개 카테고리(`config.CATEGORIES`)로 보여 주고, **미분류는 "전체 보기"에서만** 보여요 (11-30 UI 결정).
- `update_category`로 고치면 `confidence=1.0`, `is_manual_category=True`로 저장되고, 이후 `reclassify_all.py`에서 바뀌지 않아요. 카테고리가 바뀌면 Vector Store도 같이 갱신돼요.
- `PhotoError`의 메시지는 화면에 그대로 띄워도 되게 썼어요.
- 날짜 필터는 촬영일(`taken_at`) 기준이고, 없으면 등록일 기준이에요.
- Function Calling용 도구 정의는 `CLASSIFY_PHOTO_TOOL`, `GET_PHOTO_DETAIL_TOOL`에 있어요 (Responses API 형식, `strict: True`).

### 화면 예시 (박종완님)

```python
import streamlit as st
from system.data_manager import scan_folder, register_folder, list_photos, PhotoError
from system.data_manager.config import CATEGORIES

# 사진 경로 입력 → 미리 보기 → 등록
folder = st.text_input("사진 폴더 경로", placeholder=r"C:\Users\EZ\Pictures\Saved Pictures")
if folder:
    try:
        info = scan_folder(folder)
        total, new, minutes = info["total"], info["new"], info["est_seconds"] / 60
        st.caption(f"전체 {total}장 · 새 사진 {new}장 · 약 {minutes:.0f}분")
        if new and st.button("등록하기"):
            bar = st.progress(0.0)
            res = register_folder(folder, on_progress=lambda done, todo, name: bar.progress(done / todo, text=name))
            registered, duplicates, failed = res["registered"], res["duplicates"], res["failed"]
            st.success(f"등록 {registered}장 · 중복 {duplicates}장 · 실패 {len(failed)}장")
            for fail in failed:
                st.warning(fail["error"])
    except PhotoError as e:
        st.error(str(e))

# 사진 둘러보기: 7개 카테고리 (미분류 제외) + 전체 보기
for tab, cat in zip(st.tabs(CATEGORIES + ["전체 보기"]), CATEGORIES + ["전체"]):
    with tab:
        cols = st.columns(4)
        for i, p in enumerate(list_photos(category=cat)):
            cols[i % 4].image(p["abs_image_path"], caption=p["summary"])
```

## 5. 등록 흐름

```
register_photo(file)
 ├─ 확장자 확인
 ├─ SHA-256 해시 → photo_id  ── 이미 있으면 바로 반환 (중복)
 ├─ EXIF 추출 (촬영 시각, 위치, 카메라)
 ├─ 회전 보정 → RGB 변환 → 긴 변 1024px 축소 → JPEG
 ├─ 스크린샷 판별
 ├─ Vision 분석 (description, keywords, ocr_text, summary)   ← 실제 연동 완료 (기본 Mock). 검색 전용
 ├─ 분류 (저장된 사진 → SigLIP 2 특징 → 로지스틱 회귀 + 설명 문장 보정)   ← 웹 화면은 실제 모델 사용 (기본 Mock: 키워드 규칙)
 ├─ 형식 검증 → 이미지, JSON, index 저장
 └─ 검색 문서 생성 → Vector Store 등록 (실패해도 사진 등록은 유지) ← Mock
```

## 6. Mock → 실제 전환

| 부분 | 파일 | 할 일 | config 플래그 |
| --- | --- | --- | --- |
| Vision | `analyzer.py` | ✅ 연동 완료. `.env`에 `OPENAI_API_KEY=...` 넣고 플래그를 `False`로. 모델·detail·재시도는 config의 `VISION_*`. 단건 확인: `python scripts/test_vision.py 사진.jpg` (저장 안 함, 비용 발생) | `USE_MOCK_VISION` |
| 분류 모델 | `classifier.py` | ✅ 코드 준비 완료 (가짜 모델 파일로 확인). 모델 팀의 `photo_siglip.joblib`을 `models/`에 넣고 플래그를 `False`로. 이미 등록된 사진은 `python scripts/reclassify_all.py`로 다시 분류. 첫 실행 때 SigLIP 2 모델을 허깅페이스에서 내려받아요 | `USE_MOCK_CLASSIFIER` |
| Vector Store | `vector_store.py` | 문서 생성은 완료. 검색 쪽 `system/search/vector_store.py`가 생기면 플래그를 `False`로 | `USE_MOCK_VECTOR_STORE` |

- Vision 실패(키 없음, 429, 네트워크, 응답 파싱 실패)는 `register_photo`에서 `PhotoError("이미지 분석에 실패했습니다: ...")`로 나와요. 429·네트워크·5xx는 SDK가 자동으로 `VISION_MAX_RETRIES`번 재시도합니다.
- Vision은 카테고리를 판단하지 않아요. 분류는 분류 모델 담당입니다.
- 분류 모델 파일의 `categories` 순서가 config의 `LABEL_NAMES`와 다르면 분류하지 않고 `PhotoError("사진 분류에 실패했습니다: 모델 카테고리 순서 ...")`를 내요. 모델 팀이 카테고리를 바꾸면 config를 먼저 맞춰 주세요.
- 모델이 `use_ocr=True`로 학습됐으면 사진 속 글자는 Vision의 `ocr_text`를 써요 (학습 때는 easyocr라서 결과가 조금 다를 수 있어요).

## 7. 다른 팀과의 약속

- **모델학습/평가 팀**
  - 분류는 SigLIP 2 NaFlex 이미지 특징(768차원) + 로지스틱 회귀 (모델 팀 브랜치 `feature/model-siglip2&&TResNet-L`의 `SigLIP/Train_vit_siglip.py`, main에는 모델 코드 없음). 라벨은 데이터 팀 `labeling.py` 번호(0~6)를 그대로 따를게요.
  - 받을 것: `photo_siglip.joblib` (`clf`, `tfidf`, `categories`, `model_name`, `max_patches`, `use_ocr`, `threshold`). 카테고리 순서와 미분류 기준값(현재 0.6)은 이 파일 안의 값을 그대로 써요.
  - 12-01 설명 문장(DESC) 보정 반영: 모델 팀 브랜치 `SigLIP/Predictor_siglip.py`처럼 분류기 확률과 "카테고리 설명 문장"과의 유사도 확률을 `DESC_ALPHA`(0.5) 비율로 섞어요 (추가 학습 없음, joblib은 그대로). `DESC`·`DESC_ALPHA`는 `classifier.py`에 복사해 두었고, 모델 파일에 `desc`·`alpha`가 들어 있으면 그 값을 우선 써요. 모델 팀이 문장이나 비율을 바꾸면 `classifier.py`도 맞춰 주세요. 문장 처리에 `sentencepiece` 필요.
  - 성능 비교: `python scripts/compare_classifier.py 폴더 --detail` (파일 이름이 카테고리 이름으로 시작하는 사진만, 예: `맛집3.jpg`). 12-01 테스트 52장: ALPHA 0 → 정확도 88.5%·Macro F1 0.667, ALPHA 0.5 → 94.2%·0.851. 정보 사진은 쿠폰으로 가는 경우가 늘어남 (1/4).
  - 12-02 7개 카테고리 모델 반영 (모델 팀 `feature/model-siglip2&&TResNet-L`): 인물·동물 DESC 추가, **멀티 뷰**(모델 파일 `multi_view=True`: 세로/가로 ≥ `tall_ratio` 1.5 인 사진은 [전체, 위 절반, 아래 절반] 특징을 이어 붙여 2304차원, 일반 사진은 3번 복사, 설명 문장 확률은 보기별 평균). 모델 팀 `Predictor_siglip.py`와 확률 일치 확인. 테스트 70장(인물 11·동물 7 포함): ALPHA 0.5 → 정확도 90.0%·Macro F1 0.785, **정보 4장이 모두 쿠폰으로** 감 (모델 팀에 전달)
  - 입력 전처리는 학습 코드 `load_pil()`과 같게 맞춰요: EXIF 회전 보정 → 투명 배경은 흰 배경 → RGB, 비율 유지(`max_num_patches`). `resize_image.py`의 224×224는 쓰지 않아요.
  - 분류는 등록 때 저장한 이미지(긴 변 1024px JPEG)로 해요. 학습 사진과 해상도가 달라도 NaFlex가 `max_num_patches`에 맞춰 줄여서 영향이 작아요.
  - Vision 분석 결과(description, keywords, ocr_text)는 검색 전용이라 학습에는 필요 없어요.
- **데이터수집/전처리 팀**
  - 학습 이미지 전처리를 이 모듈과 맞춰 주세요: EXIF 회전 보정 → RGB → 긴 변 1024px → JPEG.
  - 받을 것: 라벨링 규칙, 테스트 사진 100장 이상, 검색 평가용 "검색어와 정답 사진" 쌍.
- **검색 (김서현님)** · 2026-11-29 합의
  - 데이터 쪽이 `vector_store.build_search_document(record)`로 검색 문서를 만들어 넘겨요.
    `{"photo_id": str, "text": str, "attributes": dict}` (파일 이름 `{photo_id}.txt`는 검색 쪽에서 만들어요. 11-30 검색 쪽 구현에 맞춰 변경)
  - 문서 내용: photo_id, 카테고리, 촬영일(없으면 "없음"), 등록일, 촬영 위치(주소가 있으면 "서울특별시 강남구 신사동 (대한민국)"처럼 주소 + 위도·경도, 없으면 위도·경도만. 있을 때만), 요약, 설명, 키워드, 사진 속 글자
  - attributes: `photo_id`, `category`, `has_taken_at`, `registered_ts`, `is_screenshot`, `taken_ts`(촬영일 있을 때만). 시간은 한국 시간 기준 유닉스 초
  - 검색 쪽(`system/search/vector_store.py`)이 구현할 함수
    - `add_to_vector_store(document) -> file_id`
    - `update_vector_store(file_id, document) -> 새 file_id` (문서·attributes 함께 재등록, 재분류로 카테고리가 바뀔 때 데이터 쪽이 호출)
    - `remove_from_vector_store(file_id)`
  - 챗봇 도구: `search_photos` 반환은 `[{"photo_id", "summary", "score"}]`
  - 11-30 합의
    - Vector Store 등록·갱신이 실패하면 검색 쪽은 예외를 던지고, 데이터 쪽은 사진 등록·재분류를 유지 (등록 실패면 `vector_file_id`는 `null`, 갱신 실패면 예전 값 유지)
    - `configure_search(client, store_id)`는 화면(박종완님)이 Streamlit 앱 시작할 때 한 번 호출. `.env` 키는 `OPENAI_API_KEY`, `VECTOR_STORE_ID`
    - 공식 Vector Store: `ai-gallery-search-test`. ID는 팀 단톡방 공지를 참고해 팀 전원 `.env`의 `VECTOR_STORE_ID`에 같은 값을 넣어요 (README·코드에는 적지 않음). API 키는 다른 팀도 함께 쓰니 다른 저장소는 건드리지 마세요
    - 사진이 없으면 데이터 쪽은 `PhotoError`를 던지고, 검색 쪽 `tools.py`가 잡아서 `{}`로 처리
    - 검색 쪽 삭제·갱신 때 OpenAI Files의 TXT 파일도 함께 삭제, 카테고리는 `config.ALL_CATEGORIES`를 불러 씀
    - 챗봇: `ask_chatbot(message, history) -> {"answer": str, "photo_ids": list[str]}` (박종완님·김서현님 OK, `history` 형식은 맞추는 중)
    - 역지오코딩(촬영 위치 → 지명): 12-01 OpenStreetMap(Nominatim)으로 결정. `geocode.py`, `config.USE_REVERSE_GEOCODE`(기본 False, 웹 AI 모드에서 켬). 좌표만 전송, 1초 1건, 같은 장소는 `data/recall/geocode_cache.json` 캐시
