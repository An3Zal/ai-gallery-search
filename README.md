# ai-gallery-search
AI 기반 갤러리 사진 검색

PC의 사진 폴더 경로만 입력하면 사진을 분석·분류하고, 자연어로 사진을 찾아 주는 Streamlit 웹 앱입니다.

- **분석:** OpenAI Vision이 사진 설명·키워드·사진 속 글자를 뽑고, 촬영 위치를 주소로 바꿉니다.
- **분류:** SigLIP 2 + 로지스틱 회귀 모델이 7개 카테고리(패션·맛집·여행·정보·쿠폰·인물·동물)로 나눕니다. 확신이 낮으면 미분류.
- **검색:** OpenAI Vector Store와 챗봇으로 "일본에서 먹은 음식", "디저트 쿠폰"처럼 물어보면 사진을 찾아 줍니다.

## 실행 방법

### 1. 최신 main 받기
```bash
git switch main
git pull
```

### 2. 가상환경 만들고 라이브러리 설치 (처음 한 번)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
torch 때문에 몇 분 걸립니다. Python 3.10 이상.

### 3. `.env` 만들기
`.env.example`을 복사해 `.env`로 이름을 바꾸고 값을 채웁니다 (값은 팀 단톡방 공지 참고).
```
OPENAI_API_KEY=...
VECTOR_STORE_ID=...
```
- `.env`가 있으면 **AI 모드**: Vision 분석 + 검색용 등록 + 챗봇 검색 (사진이 OpenAI로 전송, 1장 약 1원)
- `.env`가 없으면 **로컬 모드**: 분류만 하고 외부로 아무것도 보내지 않음 (챗봇 검색 안 됨)
- `.env`는 git에 올리지 않습니다 (`.gitignore`에 포함).

### 4. SigLIP 모델 미리 받기 (처음 한 번, 약 1.4GB) ⭐
앱은 사진을 분석할 때 모델을 인터넷에서 자동으로 받지 않습니다. 처음 한 번 아래 명령으로 받아 두세요. 마지막에 `OK`가 나오면 끝입니다.
```bash
python -c "from transformers import AutoModel, AutoImageProcessor, AutoTokenizer; n='google/siglip2-base-patch16-naflex'; AutoModel.from_pretrained(n); AutoImageProcessor.from_pretrained(n); AutoTokenizer.from_pretrained(n); print('OK')"
```
안 받아 두면 사진 분석 때 "수동 검토 필요" 오류가 납니다.

### 5. 앱 실행
```bash
python -m streamlit run system/web_ui/main.py
```
브라우저에서 `http://localhost:8501`이 열립니다.

### 6. 사용 순서
1. 첫 화면에 사진 폴더 경로를 넣고 Enter (또는 📂 폴더 선택). 하위 폴더까지 찾습니다.
2. "새 사진 N장 · 약 N분 · 약 N원"을 확인하고 **사진 분석 시작** (1장 약 15초). 이미 분석된 폴더면 바로 갤러리로 넘어갑니다.
3. 갤러리에서 카테고리 버튼·기간 필터로 둘러보고, 검색창에 자연어로 물어봅니다.
4. 사진 보기에서 카테고리를 직접 고치거나 삭제할 수 있습니다 (원본 사진은 지우지 않음).

## 주의할 점
- **개인정보:** AI 모드에서는 사진이 OpenAI로, 촬영 위치 좌표가 OpenStreetMap으로 전송됩니다. 시연·테스트에는 개인정보가 없는 사진만 쓰세요.
- **비용:** 사진 1장 분석에 약 1원. API 키는 다른 팀과 함께 쓰므로 수백 장을 한 번에 등록하기 전에 팀에 알려 주세요.
- **검색 저장소 공유:** 팀원 모두 같은 `VECTOR_STORE_ID`를 씁니다. 다른 PC에 등록된 사진은 검색 결과에서 자동으로 걸러지지만 문서는 쌓이므로, 발표 시연은 한 PC에서 하고 테스트한 사진은 갤러리에서 삭제해 주세요 (검색 문서도 함께 삭제).
- **처음 분석:** 첫 사진은 분류 모델을 불러오느라 30초쯤 더 걸립니다.
- **저장 위치:** 분석 결과와 사진 사본은 `data/recall/`에 저장됩니다 (git 제외).

## 폴더 구조
```
system/
├── web_ui/          # Streamlit 화면 (박종완)
├── search/          # 검색·챗봇, Vector Store (김서현)
└── data_manager/    # 사진 등록·분석·분류·저장 (김민혁) → 상세 규격: system/data_manager/README.md
models/              # 분류 모델 파일 photo_siglip.joblib (모델 팀)
scripts/             # 일괄 등록, 재분류, 재분석, 성능 비교 스크립트
labeling.py          # 카테고리 라벨 기준 (데이터 팀)
```
모델 학습 코드는 모델 팀 브랜치 `feature/model-siglip2&&TResNet-L`에 있습니다.

## 관리용 스크립트
| 명령 | 하는 일 |
| --- | --- |
| `python scripts/reclassify_all.py --real --sync` | 분류 모델·카테고리가 바뀐 뒤 전체 재분류 + 검색 문서 교체 (Vision 재호출 없음) |
| `python scripts/reanalyze.py --sync` | Vision 프롬프트를 바꾼 뒤 다시 분석 (비용 발생) |
| `python scripts/add_location_names.py --sync` | 이미 등록된 사진에 촬영 위치 주소 채우기 |
| `python scripts/compare_classifier.py 폴더 --detail` | 파일 이름이 정답인 사진(예: `맛집3.jpg`)으로 분류 정확도 측정 |
| `python scripts/make_mock_data.py --reset` | 가짜 사진으로 화면 개발용 Mock 데이터 만들기 (`data/recall` 초기화) |
