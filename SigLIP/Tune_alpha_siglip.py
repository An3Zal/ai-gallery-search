# 설명 문장 반영 비율(ALPHA) 고르기
# 기존 사진(공개 데이터, 직접 수집)은 정확도가 유지되고, 헷갈리는 사진(hard_test)은 좋아지는 값을 찾음
# 필요: features_siglip.npz (멀티 뷰면 features_siglip_mv.npz), photo_siglip.joblib, Predictor_siglip.py (같은 폴더)
# (선택) data/hard_test/<정답 카테고리>/  ← 학습에 안 넣은 헷갈리는 사진 (옷가게, 경기 티켓, 기차 시간표 등)
import os
import numpy as np
import pandas as pd
import Predictor_siglip as P                      # 분류기, 설명 문장 벡터, 합치는 함수 재사용

os.chdir(P.BASE_DIR)
ALPHAS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]      # 0.0 = 지금 모델 그대로
HARD_DIR = os.path.join("data", "hard_test")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def label_of(path):
    """경로의 폴더 이름 = 정답 카테고리 (카테고리가 아니면 None)"""
    folder = os.path.basename(os.path.dirname(path))
    return folder if folder in P.CATEGORIES else None


# ① 학습 때 저장한 사진 벡터 불러오기 (SigLIP 다시 안 돌림)
cache_file = "features_siglip_mv.npz" if P.MULTI_VIEW else "features_siglip.npz"   # 학습 때 쓴 특징 파일
data = np.load(cache_file, allow_pickle=True)
paths, feats = list(data["paths"]), data["feats"].astype(np.float32)
labels = [label_of(p) for p in paths]
keep = [i for i, l in enumerate(labels) if l]
paths, feats, labels = [paths[i] for i in keep], feats[keep], [labels[i] for i in keep]
group = ["직접 수집" if "test_images" in p else "공개 데이터" for p in paths]

# ② 헷갈리는 사진 (있으면 SigLIP으로 벡터 계산)
if os.path.isdir(HARD_DIR):
    for cat in os.listdir(HARD_DIR):
        d = os.path.join(HARD_DIR, cat)
        if cat not in P.CATEGORIES or not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            if name.lower().endswith(IMG_EXTS):
                p = os.path.join(d, name)
                feats = np.vstack([feats, P.embed_image(P.load_pil(p))])
                paths.append(p); labels.append(cat); group.append("헷갈리는 사진")

y = np.array([P.CATEGORIES.index(l) for l in labels])
group = np.array(group)
p_clf = P.clf.predict_proba(feats)                # 분류기 확률 (한 번만 계산)
p_desc = P.desc_proba(feats)                      # 설명 문장 확률 (한 번만 계산)

# ③ ALPHA별 정확도 비교
rows = []
for a in ALPHAS:
    prob = P.fuse(p_clf, p_desc, a)
    pred = prob.argmax(axis=1)
    row = {"ALPHA": a}
    for g in ["공개 데이터", "직접 수집", "헷갈리는 사진"]:
        m = group == g
        if m.any():
            row[f"{g} 정확도"] = round((pred[m] == y[m]).mean(), 4)
            row[f"{g} 미분류"] = int((prob[m].max(axis=1) < P.THRESHOLD).sum())
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
print("※ 공개·직접 수집 사진은 학습에 쓴 사진이 섞여 있어서 점수가 높게 나옴 → '떨어지지 않는지'만 확인")
print("※ 헷갈리는 사진은 학습에 안 넣은 사진이라 개선 효과를 보는 기준")

# ④ 헷갈리는 사진 상세 (현재 ALPHA 기준)
m = group == "헷갈리는 사진"
if m.any():
    prob = P.fuse(p_clf, p_desc, P.ALPHA)
    detail = pd.DataFrame({
        "사진": [os.path.basename(p) for p in np.array(paths)[m]],
        "정답": np.array(labels)[m],
        "분류기만": [f"{P.CATEGORIES[i]} {v:.2f}" for i, v in zip(p_clf[m].argmax(1), p_clf[m].max(1))],
        "문장만": [f"{P.CATEGORIES[i]} {v:.2f}" for i, v in zip(p_desc[m].argmax(1), p_desc[m].max(1))],
        f"합친 결과(ALPHA {P.ALPHA})": [f"{P.CATEGORIES[i]} {v:.2f}" for i, v in zip(prob[m].argmax(1), prob[m].max(1))],
    })
    print("\n=== 헷갈리는 사진 상세 ===")
    print(detail.to_string(index=False))
