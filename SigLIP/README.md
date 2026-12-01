# SigLIP 2 이미지 카테고리 분류

사진 → SigLIP 2 NaFlex 임베딩(768차원) → StandardScaler + 로지스틱 회귀 → 카테고리 예측



## 파일
| 파일 | 설명 |
|---|---|
| Train_vit_siglip.py | 학습 + 평가 + 모델 저장 |
| Predictor_siglip.py | 예측 함수 `predict_category(이미지경로)` |
| photo_siglip.joblib | 최종 모델 (분류기 + 카테고리 목록 + 임계값) |



## 사전학습 모델
- `google/siglip2-base-patch16-naflex` (Hugging Face)



## 성능
- 공개 테스트 데이터: 100%
- 직접 수집 사진 185장: 100% (카테고리 균형 가중치 적용)



## 다시 학습할 때
```
SigLIP/
├── Train_vit_siglip.py
├── labels.csv              
└── data/
    ├── images/              ← 공개 데이터 5,000장 (한 폴더에 전부)
    └── test_images/         ← 직접 수집 사진 (폴더 이름 = 카테고리)
        ├── food/
        ├── travel/
        ├── study/
        └── ...
```
