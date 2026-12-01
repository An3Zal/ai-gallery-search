# SigLIP 2 이미지 카테고리 분류

사진 → SigLIP 2 NaFlex 임베딩(768차원) → StandardScaler + 로지스틱 회귀 → **카테고리 설명 문장 보정(DESC)** → 카테고리 예측

- 카테고리: `coupon`, `fashion`, `food`, `information`, `travel`
- 최고 확률이 임계값(0.6) 미만이면 `unclassified`(미분류)



## 파일
| 파일 | 설명 |
|---|---|
| Train_vit_siglip.py | 학습 + 평가 + 모델 저장 |
| Predictor_siglip.py | 예측 함수 `predict_category(이미지경로)` + 카테고리 설명 문장(DESC) 보정 |
| photo_siglip.joblib | 최종 모델 (분류기 + 카테고리 목록 + 임계값) |
| Tune_alpha_siglip.py | 설명 문장 반영 비율(ALPHA) 검증 도구 (서비스에는 불필요) |



## 사전학습 모델
- `google/siglip2-base-patch16-naflex` (Hugging Face)



## 사용법
```python
from Predictor_siglip import predict_category

result = predict_category("사진.jpg")
print(result)
# 출력 예시:
# {'category': 'fashion', 'probability': 0.81,
#  'top2': [('fashion', 0.81), ('travel', 0.12)],
#  'clf_top': ('travel', 0.92),      ← 참고: 학습 분류기만 쓴 결과
#  'desc_top': ('fashion', 0.97)}    ← 참고: 설명 문장만 쓴 결과
```
- 직접 실행: `python Predictor_siglip.py` → 사진 경로 입력 (종료: `종료`)



## 카테고리 설명 문장 보정 (DESC)
학습 데이터에 없던 장면(옷가게 내부, 경기 티켓, 기차 시간표, 선물하기 교환권 등)을
SigLIP의 사전학습 지식(사진 ↔ 문장)으로 보완합니다.

```
최종 확률 = 학습 분류기 확률 × (1 - ALPHA)  +  설명 문장 유사도 × ALPHA   (로그 공간 기하평균)
```
- 설명 문장: `Predictor_siglip.py`의 `DESC`
- 반영 비율: `ALPHA = 0.5` (0 = 분류기만, 1 = 문장만)
- 새로 틀리는 유형이 생기면 → 해당 카테고리 `DESC`에 문장 추가 → `Tune_alpha_siglip.py`로 검증

- 

### 문장 작성 규칙
- 사진 속 글자보다 **생김새** 위주로 작성 (SigLIP은 글자를 잘 못 읽음)
- 카테고리마다 문장 수를 비슷하게 (한쪽으로 쏠림 방지)
- 다른 카테고리와 겹치지 않게 고유 특징 포함 (coupon: 도장·바코드, travel: 객실·체크인 등)



## 성능
| 평가 | 결과 |
|---|---|
| 공개 테스트 데이터 | 100% |
| 직접 수집 사진 185장 | 100% (카테고리 균형 가중치 적용) |



## 폴더 구조 (실행할 때 파일 위치)
```
SigLIP/
├── Train_vit_siglip.py
├── Predictor_siglip.py
├── Tune_alpha_siglip.py
├── photo_siglip.joblib      ← 학습하면 생성·덮어쓰기
├── features_siglip.npz      ← 학습하면 생성 (업로드 X)
├── labels.csv               ← 팀 labeling.py로 생성 (업로드 X)
└── data/                    ← 업로드 X
    ├── images/              ← 공개 데이터 (카테고리별 폴더)
    ├── test_images/         ← 직접 수집 사진 (폴더 이름 = 카테고리)
    │   ├── coupon/
    │   ├── fashion/
    │   ├── food/
    │   ├── information/
    │   └── travel/
    └── hard_test/           ← (선택) 학습에 안 넣은 헷갈리는 사진 (ALPHA 검증용)
```

| 하려는 것 | 필요한 파일 |
|---|---|
| 예측만 | `Predictor_siglip.py` + `photo_siglip.joblib` |
| 다시 학습 | `Train_vit_siglip.py` + `labels.csv` + `data/` |
| ALPHA 검증 | 위 파일 전부 + `features_siglip.npz` |
