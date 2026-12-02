# 사진 대분류 분류 모델 학습 및 평가 (SigLIP 2 NaFlex 특징 + 로지스틱 회귀)
# 멀티 뷰: 세로로 긴 캡처는 전체 + 위 절반 + 아래 절반 특징을 이어 붙여 사용 (768 × 3 = 2304차원)
#          → 큰 사진 하나가 화면 전체 판단을 덮어 버리는 문제 완화 (예: 숙소 예약 캡처 속 음식 사진)
#
# [데이터 구조]
#   labels.csv                       ← 공개 데이터 정답 (image_name, category, label)
#   data/images/<카테고리>/           ← 공개 데이터 (학습 + 테스트, 카테고리당 1000장)
#   data/test_images/<카테고리>/      ← 직접 수집 사진 (추가 테스트용, 폴더 이름 = 정답)
#   data/test_images/unknown/         ← (선택) 5개 카테고리에 없는 사진 (일상, 일정 등)
#
# [흐름]
#   사진 → SigLIP 2 NaFlex (비율 유지, 사전학습 모델 그대로 사용) → 768차원 특징 (캐시 저장)
#        → (선택) OCR 글자 → TF-IDF 특징과 합치기
#        → 로지스틱 회귀 학습 (C 값은 GridSearchCV로 선택)
#        → 직접 수집 사진도 섞어서 학습 (개선 모델, 카테고리별 가중치 균형)
#        → ① 직접 수집 사진 평가 (5묶음 교차검증)  ② 공개 데이터 테스트 20% 평가  ③ unknown 사진 확률 확인
#        → ④ 임계값 분석 (최고 확률이 임계값보다 낮으면 '미분류') → 저장

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import torch
from PIL import Image, ImageOps
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()                      # PIL이 HEIC(아이폰 사진)도 열 수 있게 등록
except ImportError:
    print("※ pillow-heif가 없어서 HEIC 사진은 열 수 없어요 (python -m pip install pillow-heif)")
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # 작업 위치를 이 파일이 있는 폴더로 고정

LABEL_CSV = "labels.csv"
TRAIN_DIR = os.path.join("data", "images")            # 공개 데이터
MY_TEST_DIR = os.path.join("data", "test_images")     # 직접 수집 사진
MODEL_NAME = "google/siglip2-base-patch16-naflex"     # 허깅페이스 모델 (첫 실행 때 자동 다운로드)
MAX_PATCHES = 256          # 사진 1장을 최대 몇 개 조각으로 나눌지 (클수록 세밀하지만 느림)
BATCH_SIZE = 32            # 한 번에 특징을 뽑을 사진 수 (메모리 부족하면 16으로)
MIX_MY_PHOTOS = True      # True: 직접 수집 사진도 학습에 섞음 (캡처 사진 등 실제 갤러리 모습을 배우게 함)
MY_FOLDS = 5               # 직접 수집 사진을 5묶음으로 나눠 → 4묶음 학습 + 1묶음 평가를 5번 반복 (모든 사진이 한 번씩 평가됨)
MY_WEIGHT = 10             # 직접 수집 사진의 기본 가중치 (공개 사진 1장 = 1 기준, 수가 적어서 가중치를 줌)
BALANCE_MY_WEIGHT = True   # True: 직접 수집 사진이 많은 카테고리는 한 장당 가중치를 낮춰서 카테고리별 영향력을 같게
                           #   (예: travel 80장, 다른 카테고리 40장 → travel 한 장 가중치를 절반 정도로)
UNKNOWN_TH = 0.6          # 임계값: 최고 확률이 이 값보다 낮으면 '미분류(unclassified)'로 처리 (예측 코드에서 사용)
TH_CANDIDATES = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]   # 임계값 분석에서 비교할 후보
UNCLASSIFIED = "unclassified"   # 미분류 카테고리 이름
USE_OCR = False            # True로 바꾸면 사진 속 글자(OCR)도 특징으로 사용 (easyocr 설치 필요, 5000장이면 몇 시간 걸림)
MULTI_VIEW = True          # True: 세로로 긴 사진은 전체 + 위 절반 + 아래 절반을 따로 보고 특징을 이어 붙임
TALL_RATIO = 1.5           # 세로 ÷ 가로가 이 값 이상이면 "세로로 긴 캡처"로 보고 나눔
FEATURE_CACHE = "features_siglip_mv.npz" if MULTI_VIEW else "features_siglip.npz"   # 특징 저장 파일 (방식이 다르면 다른 파일)
OCR_CACHE = "ocr_texts.csv"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif", ".heic", ".heif")   # 사진으로 인식할 확장자 (대소문자 무관)
SEED = 42


# 0. 사진 불러오기 + 특징 추출 함수 (예측 코드에서도 똑같은 방식 사용)
def load_pil(path):
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)          # 휴대폰 사진 회전 정보 반영
    if im.mode in ("RGBA", "LA", "P"):        # 투명 배경 PNG → 흰 배경으로
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def to_vector(out):
    # transformers 버전에 따라 결과가 텐서 또는 객체로 나옴 → 둘 다 처리
    return out if isinstance(out, torch.Tensor) else out.pooler_output


_siglip = {}                                   # 모델은 필요할 때 한 번만 불러옴
def get_siglip():
    if not _siglip:
        from transformers import AutoModel, AutoImageProcessor
        print(f"SigLIP 2 불러오는 중: {MODEL_NAME}")
        _siglip["model"] = AutoModel.from_pretrained(MODEL_NAME).eval()
        _siglip["processor"] = AutoImageProcessor.from_pretrained(MODEL_NAME)
    return _siglip["model"], _siglip["processor"]


def load_cache():
    if os.path.exists(FEATURE_CACHE):
        data = np.load(FEATURE_CACHE, allow_pickle=True)
        return dict(zip(data["paths"], data["feats"]))
    return {}


def save_cache(cache):
    np.savez(FEATURE_CACHE, paths=np.array(list(cache), dtype=object), feats=np.array(list(cache.values())))


def make_views(img):
    """멀티 뷰: 세로로 긴 사진은 [전체, 위 절반, 아래 절반], 아니면 [전체]"""
    w, h = img.size
    if not MULTI_VIEW or h / w < TALL_RATIO:
        return [img]
    return [img, img.crop((0, 0, w, h // 2)), img.crop((0, h // 2, w, h))]


def join_views(vecs):
    """보기별 768차원 벡터 → 하나의 특징으로 (멀티 뷰면 3개를 이어 붙여 2304차원, 보기가 1개면 3번 복사)"""
    if not MULTI_VIEW:
        return vecs[0]
    if len(vecs) == 1:
        vecs = vecs * 3                               # 일반 사진은 전체 특징을 3번 (차원 맞추기)
    return np.concatenate(vecs)


def get_features(paths, cache):
    """캐시에 없는 사진만 SigLIP 2로 특징 추출 (20배치마다 중간 저장)"""
    todo = [p for p in paths if p not in cache]
    if todo:
        model, processor = get_siglip()
        print(f"특징 추출 시작: {len(todo)}장 (이미 저장된 {len(paths) - len(todo)}장은 건너뜀)")
    for b, i in enumerate(range(0, len(todo), BATCH_SIZE), 1):
        batch, imgs = [], []
        for p in todo[i:i + BATCH_SIZE]:
            try:
                imgs.append(load_pil(p))
                batch.append(p)
            except Exception as e:                    # 깨진 사진은 건너뛰고 기록
                print(f"  [건너뜀] 열 수 없는 사진: {p} ({e})")
        if not imgs:
            continue
        views, owner = [], []                         # 보기들과, 각 보기가 몇 번째 사진 것인지
        for j, im in enumerate(imgs):
            vs = make_views(im)
            views += vs
            owner += [j] * len(vs)
        inputs = processor(images=views, return_tensors="pt", max_num_patches=MAX_PATCHES)  # 비율 유지
        with torch.no_grad():
            f = to_vector(model.get_image_features(**inputs))
        f = torch.nn.functional.normalize(f, dim=-1).numpy()   # 보기마다 길이를 1로 맞춤 (L2 정규화)
        groups = [[] for _ in imgs]
        for o, v in zip(owner, f):
            groups[o].append(v)
        cache.update(zip(batch, [join_views(g) for g in groups]))   # 사진 1장 = 특징 1줄
        print(f"  특징 추출: {min(i + BATCH_SIZE, len(todo))}/{len(todo)}장")
        if b % 20 == 0:
            save_cache(cache)                         # 중간 저장 (꺼져도 다음에 이어서 진행)
    if todo:
        save_cache(cache)
    ok = [p for p in paths if p in cache]             # 특징이 있는 사진만 사용
    return ok, np.array([cache[p] for p in ok])


def get_ocr_texts(paths):
    """OCR 결과를 캐시해 두고, 새 사진만 OCR 실행"""
    texts = {}
    if os.path.exists(OCR_CACHE):
        o = pd.read_csv(OCR_CACHE, encoding="utf-8-sig").fillna("")
        texts = dict(zip(o["path"], o["text"]))
    todo = [p for p in paths if p not in texts]
    if todo:
        import easyocr
        reader = easyocr.Reader(["ko", "en"], gpu=False)       # 한국어 + 영어
        for n, p in enumerate(todo, 1):
            texts[p] = " ".join(reader.readtext(np.array(load_pil(p)), detail=0))
            if n % 50 == 0 or n == len(todo):
                print(f"  OCR: {n}/{len(todo)}장")
                pd.DataFrame({"path": list(texts), "text": list(texts.values())}).to_csv(
                    OCR_CACHE, index=False, encoding="utf-8-sig")
    return [texts.get(p, "") for p in paths]


def plot_cm(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CATEGORIES)))
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CATEGORIES, yticklabels=CATEGORIES)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()


def report(y_true, y_pred, title):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")   # 카테고리별 F1의 평균 (불균형에 강함)
    print(f"\n=== {title} ===")
    print(f"Accuracy      : {acc:.4f}")
    print(f"F1-Score(macro): {f1:.4f}")
    present = sorted(set(y_true))                     # 실제로 있는 카테고리만 리포트
    print(classification_report(y_true, y_pred, labels=present,
                                target_names=[CATEGORIES[i] for i in present], zero_division=0))
    return acc, f1


# 1. 공개 데이터 정답 불러오기 (labels.csv) + 검사
labels_df = pd.read_csv(LABEL_CSV, encoding="utf-8-sig")
# 카테고리 순서 = labels.csv의 label 번호 순서 (팀 라벨 번호와 똑같이 맞춤)
CATEGORIES = labels_df.drop_duplicates("category").sort_values("label")["category"].tolist()
print("카테고리 순서:", {i: c for i, c in enumerate(CATEGORIES)})

labels_df["path"] = [os.path.join(TRAIN_DIR, c, f) for c, f in zip(labels_df["category"], labels_df["image_name"])]
exists = labels_df["path"].map(os.path.exists)
print(f"labels.csv: {len(labels_df)}행 / 사진 없음: {(~exists).sum()}개 / 중복 이름: {labels_df['image_name'].duplicated().sum()}개")
if (~exists).any():
    print("  사진 없는 예시:", labels_df.loc[~exists, "path"].head().tolist())
df = labels_df[exists].reset_index(drop=True)
df["label"] = df["category"].map(CATEGORIES.index)       # 이름 → 번호 (label 열과 같은 값)
print("\n=== 카테고리별 사진 수 ===")
print(df["category"].value_counts())


# 2. 직접 수집 사진 모으기 (폴더 이름 = 정답, unknown은 정답 없음)
my_rows, skipped = [], []
if os.path.isdir(MY_TEST_DIR):
    for folder in sorted(os.listdir(MY_TEST_DIR)):
        fpath = os.path.join(MY_TEST_DIR, folder)
        if not os.path.isdir(fpath):
            continue
        for name in sorted(os.listdir(fpath)):
            p = os.path.join(fpath, name)
            if name.lower().endswith(IMG_EXTS):
                my_rows.append({"path": p, "category": folder})
            elif not name.startswith("."):
                skipped.append(p)                       # zip, xlsx 같은 사진이 아닌 파일
my_df = pd.DataFrame(my_rows, columns=["path", "category"])
print("\n=== 직접 수집 사진 수 ===")
print(my_df["category"].value_counts() if len(my_df) else "없음")
if skipped:
    print("사진이 아니라서 제외한 파일:", skipped)


# 3. SigLIP 2 특징 추출 (한 번 뽑으면 저장 → 다음 실행부터는 바로 불러옴)
cache = load_cache()
ok_paths, X_all = get_features(df["path"].tolist() + my_df["path"].tolist(), cache)
feat = dict(zip(ok_paths, X_all))
df = df[df["path"].isin(feat)].reset_index(drop=True)
my_df = my_df[my_df["path"].isin(feat)].reset_index(drop=True)
X_pub = np.array([feat[p] for p in df["path"]])
X_my = np.array([feat[p] for p in my_df["path"]]) if len(my_df) else np.empty((0, X_pub.shape[1]))
print(f"\n특징 준비 완료 → 공개 데이터 {X_pub.shape}, 직접 수집 {X_my.shape}")
# → 결과: (사진 수, 768) 모양 = 사진 1장당 숫자 768개 (멀티 뷰면 2304개)


# 4. 데이터 분리 (공개 데이터: 학습 80% / 테스트 20%, 카테고리 비율 유지)
#    직접 수집 사진은 6-2에서 따로 나눠서 학습·평가
#    C 값 선택은 학습 데이터 안에서 교차검증으로 하므로 검증 데이터를 따로 떼지 않음
idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.2,
                                       random_state=SEED, stratify=df["label"])
train_df, test_df = df.iloc[idx_train], df.iloc[idx_test]
y_train, y_test = train_df["label"].values, test_df["label"].values
X_train, X_test = X_pub[idx_train], X_pub[idx_test]
print(f"\n학습: {len(train_df)}장, 공개 테스트: {len(test_df)}장, 직접 수집 테스트: {len(my_df)}장")

tfidf = None
if USE_OCR:
    print("\nOCR 실행 중...")
    tr_text = get_ocr_texts(train_df["path"].tolist())
    te_text = get_ocr_texts(test_df["path"].tolist())
    my_text = get_ocr_texts(my_df["path"].tolist())
    # 한국어는 띄어쓰기가 불규칙하므로 글자 2~3개 묶음(char n-gram)으로 TF-IDF
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), min_df=2, max_features=1000)
    X_train = np.hstack([X_train, tfidf.fit_transform(tr_text).toarray()])   # 학습 데이터로만 단어장 만들기
    X_test = np.hstack([X_test, tfidf.transform(te_text).toarray()])
    if len(my_df):
        X_my = np.hstack([X_my, tfidf.transform(my_text).toarray()])
    print(f"OCR 특징 추가 → 특징 수: {X_train.shape[1]}개")


# 5. 로지스틱 회귀 학습 (공개 데이터로 C 값을 바꿔 가며 F1 macro가 가장 좋은 값 선택)
pipe = Pipeline([
    ("scaler", StandardScaler()),                                        # 특징 크기 맞추기
    ("lr", LogisticRegression(max_iter=3000, class_weight="balanced")),  # 클래스 불균형 처리
])
param_grid = {"lr__C": [0.01, 0.1, 1, 10]}                     # C가 작을수록 과적합 방지가 강함
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train)

print("\n=== C 값별 교차검증 F1(macro) ===")
for c, s in zip(grid.cv_results_["param_lr__C"], grid.cv_results_["mean_test_score"]):
    print(f"C={c:<5} → {s:.4f}")
print(f"선택된 C: {grid.best_params_['lr__C']}")
clf = grid.best_estimator_                                     # C 값 선택용 모델 (개선 모델이 같은 C 값을 사용)


# 6. 직접 수집 사진 준비 (폴더 이름이 카테고리와 같은 사진만 정답이 있음)
known = my_df["category"].isin(CATEGORIES).values
my_k = my_df[known].reset_index(drop=True)
X_my_k = X_my[known]
y_my_k = my_k["category"].map(CATEGORIES.index).values


def my_weights(y_add):
    """직접 수집 사진의 사진별 가중치
    BALANCE_MY_WEIGHT = True  → MY_WEIGHT × (카테고리 평균 장수 ÷ 그 카테고리 장수)
                                 → 카테고리마다 가중치 합이 같아짐 (사진이 많은 카테고리로 쏠리지 않게)
    BALANCE_MY_WEIGHT = False → 모든 사진에 MY_WEIGHT"""
    if not BALANCE_MY_WEIGHT:
        return np.full(len(y_add), float(MY_WEIGHT))
    counts = np.bincount(y_add, minlength=len(CATEGORIES))       # 카테고리별 직접 수집 사진 수
    mean_cnt = counts[counts > 0].mean()                          # 사진이 있는 카테고리의 평균 장수
    w = MY_WEIGHT * mean_cnt / counts[y_add]
    return np.minimum(w, MY_WEIGHT * 1.5)                 # 많은 카테고리일수록 한 장당 가중치 ↓


def fit_mixed(X_add, y_add):
    """공개 학습 데이터 + 직접 수집 사진(카테고리별 가중치)으로 같은 C 값의 모델 학습"""
    model = clone(clf)
    X = np.vstack([X_train, X_add])
    y = np.concatenate([y_train, y_add])
    w = np.concatenate([np.ones(len(y_train)), my_weights(y_add)])   # 공개 사진은 1, 직접 수집은 계산한 가중치
    return model.fit(X, y, lr__sample_weight=w)


def apply_threshold(prob, th=UNKNOWN_TH):
    """최고 확률이 임계값보다 낮으면 미분류, 아니면 확률이 가장 높은 카테고리"""
    return [CATEGORIES[p.argmax()] if p.max() >= th else UNCLASSIFIED for p in prob]


def threshold_table(prob_known, y_known, prob_unknown=None):
    """임계값 후보별: 미분류로 빠지는 비율, 남은 사진 정확도, 카테고리 밖 사진을 미분류로 잡은 비율"""
    rows = []
    for th in TH_CANDIDATES:
        keep = prob_known.max(axis=1) >= th                         # 임계값 이상 = 카테고리로 분류되는 사진
        acc = (prob_known[keep].argmax(axis=1) == y_known[keep]).mean() if keep.any() else float("nan")
        row = {"임계값": th,
               "미분류로 빠진 비율": round(1 - keep.mean(), 3),
               "분류된 사진 정확도": round(acc, 4),
               "잘못 분류된 장수": int((prob_known[keep].argmax(axis=1) != y_known[keep]).sum())}
        if prob_unknown is not None and len(prob_unknown):
            row["카테고리 밖 사진을 미분류로 잡은 비율"] = round((prob_unknown.max(axis=1) < th).mean(), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def analyze(result, title):
    """카테고리별 정답률, 헷갈린 조합, 확신도, 틀린 사진 출력"""
    result = result.copy()
    result["correct"] = result["pred"] == result["category"]
    print(f"--- {title}: 카테고리별 정답률 ---")
    print(result.groupby("category")["correct"].agg(정답률="mean", 사진수="count").round(3))
    pairs = result[~result["correct"]].groupby(["category", "pred"]).size().sort_values(ascending=False)
    print(f"\n--- {title}: 자주 헷갈린 조합 (정답 → 예측) ---")
    print("없음" if pairs.empty else pairs.to_string())
    print(f"\n--- {title}: 예측 확신도 (최고 확률) ---")
    print(f"평균 {result['prob'].mean():.3f} / 최소 {result['prob'].min():.3f} / 임계값 {UNKNOWN_TH} 미만(미분류) {(result['prob'] < UNKNOWN_TH).sum()}장")
    wrong = result[~result["correct"]].sort_values("prob", ascending=False)
    print(f"\n--- {title}: 틀린 사진 {len(wrong)}장 (최대 20장) ---")
    print("없음" if wrong.empty else wrong[["path", "category", "pred", "prob"]].head(20).to_string(index=False))


# 7. 개선 모델 평가 ① 직접 수집 사진 (실제 갤러리 사진에서도 잘 되는지)
#    직접 수집 사진을 MY_FOLDS묶음으로 나눠서, 평가할 묶음은 학습에 쓰지 않음 (공정한 평가)
my_acc = my_f1 = None
final_clf = clf
use_mix = False
if MIX_MY_PHOTOS and len(my_k):
    n_splits = int(min(MY_FOLDS, np.bincount(y_my_k)[np.bincount(y_my_k) > 0].min()))
    use_mix = n_splits >= 2
    if not use_mix:
        print("\n※ 카테고리별 직접 수집 사진이 2장 미만이라 섞어서 학습하지 않음")

if len(my_k):
    if use_mix:
        # 카테고리별 가중치 확인 (사진 수가 많은 카테고리는 한 장당 가중치가 낮아짐)
        w_all = my_weights(y_my_k)
        print("\n=== 직접 수집 사진 가중치 (카테고리별) ===")
        for i, c in enumerate(CATEGORIES):
            m = y_my_k == i
            if m.any():
                print(f"{c:<12} {m.sum():>4}장 × 한 장당 {w_all[m][0]:>5.2f} = 가중치 합 {w_all[m].sum():>7.1f}")
        prob_my = np.zeros((len(my_k), len(CATEGORIES)))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        for k, (tr, te) in enumerate(skf.split(X_my_k, y_my_k), 1):
            m = fit_mixed(X_my_k[tr], y_my_k[tr])               # 나머지 묶음으로 학습
            prob_my[te] = m.predict_proba(X_my_k[te])          # 이번 묶음 평가 (학습에 안 쓴 사진)
            print(f"  직접 수집 교차검증 {k}/{n_splits} 완료")
        final_clf = fit_mixed(X_my_k, y_my_k)                   # 최종 모델: 직접 수집 사진 전부 섞어서 학습
        title = f"① 직접 수집 사진 평가 ({n_splits}묶음 교차검증)"
    else:
        prob_my = clf.predict_proba(X_my_k)
        title = "① 직접 수집 사진 평가"
    pred_my = prob_my.argmax(axis=1)
    my_acc, my_f1 = report(y_my_k, pred_my, title)
    plot_cm(y_my_k, pred_my, "Confusion Matrix - My Photos")

    my_result = my_k.copy()
    my_result["pred"] = [CATEGORIES[i] for i in pred_my]
    my_result["prob"] = prob_my.max(axis=1).round(3)
    analyze(my_result, "직접 수집")


# 8. 개선 모델 평가 ② 공개 데이터 테스트 20% (원래 성능이 유지되는지)
prob_test = final_clf.predict_proba(X_test)
pred_test = prob_test.argmax(axis=1)                           # 확률이 가장 높은 카테고리
pub_acc, pub_f1 = report(y_test, pred_test, "② 공개 데이터 테스트 평가")
plot_cm(y_test, pred_test, "Confusion Matrix - Public Test")

pub_result = test_df.copy()
pub_result["pred"] = [CATEGORIES[i] for i in pred_test]
pub_result["prob"] = prob_test.max(axis=1).round(3)
analyze(pub_result, "공개 테스트")

other = sorted(set(my_df["category"]) - set(CATEGORIES))
if other:
    print(f"\n※ 카테고리 이름과 다른 폴더 {other} → 정확도 계산에서 제외 (unknown 확인용으로만 사용)")


# 9. 개선 모델 평가 ③ unknown 사진 (카테고리 밖 사진은 확률이 낮게 나오는지)
if (~known).any():
    prob_unk = final_clf.predict_proba(X_my[~known])
    unk = my_df[~known].copy()
    unk["pred"] = [CATEGORIES[i] for i in prob_unk.argmax(axis=1)]
    unk["prob"] = prob_unk.max(axis=1).round(3)
    unk["final"] = apply_threshold(prob_unk)                   # 임계값 적용 결과
    print(f"\n=== ③ 카테고리 밖 사진 예측 (임계값 {UNKNOWN_TH} 미만이면 미분류) ===")
    print(unk[["path", "pred", "prob", "final"]].to_string(index=False))
    print(f"→ 미분류로 처리된 사진: {(unk['final'] == UNCLASSIFIED).sum()} / {len(unk)}장")


# 10. 임계값 분석 ④ (어떤 임계값이 적당한지)
#     임계값을 높이면 → 틀리는 사진은 줄지만, 맞는 사진도 미분류로 더 많이 빠짐 (서로 trade-off)
prob_eval = prob_my if len(my_k) else prob_test               # 실제 사진이 있으면 실제 사진 기준으로 분석
y_eval = y_my_k if len(my_k) else y_test
prob_out = prob_unk if (~known).any() else None
print(f"\n=== ④ 임계값 분석 ({'직접 수집 사진' if len(my_k) else '공개 테스트'} 기준) ===")
print(threshold_table(prob_eval, y_eval, prob_out).to_string(index=False))
print(f"현재 설정 임계값: {UNKNOWN_TH} (UNKNOWN_TH 값을 바꾸면 예측 코드에도 그대로 적용)")


# 11. 결과 요약
print("\n=== 결과 요약 ===")
if use_mix:
    print(f"학습 데이터 : 공개 {len(y_train)}장 + 직접 수집 {len(my_k)}장 "
          f"(기본 가중치 {MY_WEIGHT}배, 카테고리 균형 {'적용' if BALANCE_MY_WEIGHT else '미적용'}), C={grid.best_params_['lr__C']}")
if my_acc is not None:
    print(f"직접 수집 사진     : Accuracy {my_acc:.4f} / F1(macro) {my_f1:.4f}")
print(f"공개 데이터 테스트 : Accuracy {pub_acc:.4f} / F1(macro) {pub_f1:.4f}")
keep = prob_eval.max(axis=1) >= UNKNOWN_TH
print(f"임계값 {UNKNOWN_TH} 적용 : 미분류 {(~keep).sum()}장, 분류된 사진 정확도 "
      f"{(prob_eval[keep].argmax(axis=1) == y_eval[keep]).mean():.4f}")


# 12. 저장 (예측 함수에서 불러와 사용)
#     SigLIP 모델 자체는 저장하지 않고 이름만 기록 → 예측할 때 허깅페이스 캐시에서 다시 불러옴
joblib.dump({
    "clf": final_clf,                     # 직접 수집 사진까지 섞어서 학습한 최종 모델
    "tfidf": tfidf,
    "categories": CATEGORIES,
    "model_name": MODEL_NAME,
    "max_patches": MAX_PATCHES,
    "use_ocr": USE_OCR,
    "threshold": UNKNOWN_TH,              # 이 값보다 확률이 낮으면 미분류
    "multi_view": MULTI_VIEW,             # 예측할 때도 같은 방식으로 특징을 만들기 위해 저장
    "tall_ratio": TALL_RATIO,
}, "photo_siglip.joblib")
print("\n저장 완료: photo_siglip.joblib")
