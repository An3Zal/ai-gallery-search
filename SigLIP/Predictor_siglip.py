# 사진 대분류 예측 함수 (Train_vit_siglip.py로 학습한 모델용)
# 개선: 학습한 분류기 결과 + "카테고리 설명 문장"과의 유사도를 섞어서 판단
#   → 학습 데이터에 없던 장면(옷가게 내부, 경기 티켓, 기차 시간표 등)도
#     SigLIP이 원래 알고 있는 지식(사진 ↔ 문장)으로 보완 (추가 학습 없음)
# 사용 예:
#   from Predictor_siglip import predict_category
#   predict_category("새사진.jpg")
#   → {'category': 'fashion', 'probability': 0.81, 'top2': [('fashion', 0.81), ('travel', 0.12)],
#      'clf_top': ('travel', 0.92), 'desc_top': ('fashion', 0.97)}
#   → 확률이 임계값보다 낮으면 {'category': 'unclassified', ...}
# ※ 필요: python -m pip install sentencepiece protobuf pillow-heif (아이폰 HEIC 사진용)
import os
import numpy as np
import joblib
import torch
from PIL import Image, ImageOps
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()                      # PIL이 HEIC(아이폰 사진)도 열 수 있게 등록
except ImportError:
    print("※ pillow-heif가 없어서 HEIC 사진은 열 수 없어요 (python -m pip install pillow-heif)")
from transformers import AutoModel, AutoImageProcessor, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))     # 이 파일이 있는 폴더 기준으로 파일 찾기

# 학습 결과와 SigLIP 2 불러오기 (처음 한 번만)
saved = joblib.load(os.path.join(BASE_DIR, "photo_siglip.joblib"))
clf = saved["clf"]
CATEGORIES = saved["categories"]
MAX_PATCHES = saved["max_patches"]
THRESHOLD = saved.get("threshold", 0.6)                    # 최고 확률이 이 값보다 낮으면 미분류
MULTI_VIEW = saved.get("multi_view", False)                # 학습 때와 같은 특징 방식 (멀티 뷰)
TALL_RATIO = saved.get("tall_ratio", 1.5)
UNCLASSIFIED = "unclassified"

# 설명 문장을 얼마나 반영할지 (0 = 학습 분류기만, 1 = 설명 문장만)
# → Tune_alpha_siglip.py로 직접 수집 사진 정확도가 유지되는 값을 골라서 넣기
ALPHA = 0.5

# 카테고리 설명 문장 (카테고리 이름은 학습 모델과 똑같이, 카테고리당 6문장으로 균형)
# 학습 데이터에 부족한 장면을 문장으로 설명해 두면, 그런 사진이 들어와도 알아차릴 수 있음
DESC = {
    "coupon": [
        "a mobile coupon or gift card with a barcode",
        "a mobile ticket for a concert or a sports game",
        "a paper receipt with prices and a total",
        "a screenshot of a gift voucher in a messaging app",
        "a mobile exchange voucher with a round 'purchase confirmed' stamp",
        "카카오톡 선물하기 교환권 화면",
    ],
    "fashion": [
        "a full-body photo focusing on a stylish outfit",
        "a clothing store with clothes on hangers and shelves",
        "a shop displaying caps, shoes, and bags",
        "a screenshot of an online clothing store with many outfit photos",
        "a close-up photo of a jacket, dress, or sneakers",
        "a mirror selfie showing today's outfit",
    ],
    "food": [
        "a photo of food on a plate",
        "a photo of a meal at a restaurant",
        "a photo of a cafe drink and dessert",
        "a screenshot of a restaurant menu with dish names and prices",
        "a screenshot of a restaurant review with food photos and star ratings",
        "a photo of Korean side dishes on a table",
    ],
    "information": [
        "a screenshot of a timetable with many rows of departure times",
        "a monthly calendar table with weekdays at the top and a short list of text in each date box",
        "a photo of a document, a textbook page, or handwritten study notes",
        "a screenshot of a news article or a web page",
        "a slide or a chart with text and numbers",
        "a screenshot of a notice or an announcement with long text",
    ],
    "travel": [
        "a travel photo of scenery or a landmark",
        "a photo of a beach, mountains, or a city view",
        "a photo of a hotel room with a bed",
        "a screenshot of a hotel booking app with room photos and check-in dates",
        "a phone screen of an accommodation booking page with star ratings, reviews, dates, and a price",
        "a photo of a famous tourist attraction",
    ],
    "people": [
        "a selfie of a person's face",
        "a close-up portrait photo of a person",
        "a group photo of friends smiling together",
        "a family photo with parents and children",
        "a candid photo of people talking or laughing",
        "a portrait of a person outdoors with a blurred background",
    ],
    "animal": [
        "a photo of a pet dog or cat",
        "a close-up photo of a cute puppy or kitten",
        "a photo of a wild animal in nature",
        "a photo of birds or fish in a zoo or an aquarium",
        "a photo of a pet sleeping at home",
        "a photo of a farm animal such as a cow or a horse",
    ],
}
assert set(DESC) == set(CATEGORIES), f"DESC 키를 카테고리와 똑같이 맞추세요: {CATEGORIES}"

siglip = AutoModel.from_pretrained(saved["model_name"]).eval()
processor = AutoImageProcessor.from_pretrained(saved["model_name"])   # 사진 처리
tokenizer = AutoTokenizer.from_pretrained(saved["model_name"])        # 문장 처리


def to_vector(out):
    # transformers 버전에 따라 결과가 텐서 또는 객체로 나옴 → 둘 다 처리
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def build_desc_vectors():
    """카테고리마다 설명 문장 여러 개 → 벡터 평균 → 카테고리 대표 문장 벡터 (CATEGORIES 순서)"""
    vecs = []
    for cat in CATEGORIES:
        texts = [f"This is {s}." for s in DESC[cat]]
        inputs = tokenizer(texts, padding="max_length", max_length=64, return_tensors="pt")
        with torch.no_grad():
            t = to_vector(siglip.get_text_features(**inputs))
        t = torch.nn.functional.normalize(t, dim=-1).mean(dim=0)
        vecs.append(torch.nn.functional.normalize(t, dim=-1).numpy())
    return np.stack(vecs)                                          # (카테고리 수, 768)


DESC_VECS = build_desc_vectors()                                   # 시작할 때 한 번만 계산
SCALE = siglip.logit_scale.exp().item()                            # SigLIP이 학습한 점수 크기
BIAS = siglip.logit_bias.item()


def load_pil(path):
    """학습 때와 같은 방식으로 사진 열기 (회전 보정, 투명 배경 → 흰 배경)"""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def make_views(img):
    """학습 때와 같은 멀티 뷰: 세로로 긴 사진은 [전체, 위 절반, 아래 절반], 아니면 [전체]"""
    w, h = img.size
    if not MULTI_VIEW or h / w < TALL_RATIO:
        return [img]
    return [img, img.crop((0, 0, w, h // 2)), img.crop((0, h // 2, w, h))]


def embed_image(img):
    """사진 → 특징 (학습 때와 같은 방식: 멀티 뷰면 보기 3개를 이어 붙인 2304차원, 아니면 768차원)"""
    views = make_views(img)
    inputs = processor(images=views, return_tensors="pt", max_num_patches=MAX_PATCHES)
    with torch.no_grad():
        feat = to_vector(siglip.get_image_features(**inputs))
    feat = torch.nn.functional.normalize(feat, dim=-1).numpy()     # (보기 수, 768)
    if not MULTI_VIEW:
        return feat[:1]                                            # (1, 768)
    if len(feat) == 1:
        feat = np.repeat(feat, 3, axis=0)                          # 일반 사진은 3번 복사 (학습과 동일)
    return feat.reshape(1, -1)                                     # (1, 2304)


def desc_proba(x):
    """사진 벡터와 카테고리 설명 문장의 유사도 → 확률 (x: (N, 768) 또는 멀티 뷰 (N, 2304))"""
    n, d = x.shape
    v = x.reshape(n * (d // 768), 768)                             # 보기별 768차원으로 나누기
    logits = (v @ DESC_VECS.T) * SCALE + BIAS                       # SigLIP 방식 점수
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    p = e / e.sum(axis=1, keepdims=True)
    return p.reshape(n, d // 768, -1).mean(axis=1)                 # 보기들의 평균 확률


def fuse(p_clf, p_desc, alpha=ALPHA):
    """두 확률을 로그 공간에서 섞기 (기하평균) → 한쪽이 강하게 틀려도 다른 쪽이 바로잡을 수 있음"""
    eps = 1e-6
    logp = (1 - alpha) * np.log(p_clf + eps) + alpha * np.log(p_desc + eps)
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def predict_category(image_path):
    """사진 경로를 받아 대분류와 확률을 반환"""
    x = embed_image(load_pil(image_path))
    p_clf = clf.predict_proba(x)                                   # ① 학습한 분류기
    p_desc = desc_proba(x)                                         # ② 설명 문장 유사도
    prob = fuse(p_clf, p_desc)[0]                                  # ③ 두 결과 합치기

    order = prob.argsort()[::-1]                                   # 확률 높은 순서
    top2 = [(CATEGORIES[i], round(float(prob[i]), 4)) for i in order[:2]]
    category = top2[0][0] if top2[0][1] >= THRESHOLD else UNCLASSIFIED   # 확신이 낮으면 미분류
    return {"category": category, "probability": top2[0][1], "top2": top2,
            "clf_top": (CATEGORIES[p_clf[0].argmax()], round(float(p_clf[0].max()), 4)),     # 참고: 분류기만
            "desc_top": (CATEGORIES[p_desc[0].argmax()], round(float(p_desc[0].max()), 4))}  # 참고: 문장만


if __name__ == "__main__":
    # 사진 경로를 입력받아 계속 예측 (종료: 종료)
    print("카테고리:", CATEGORIES, f"/ 임계값 {THRESHOLD} 미만은 {UNCLASSIFIED} / 설명 문장 반영 {ALPHA}")
    while True:
        path = input("\n사진 경로 입력(종료를 원하시면 종료 입력): ").strip().strip('"')   # "경로로 복사"의 따옴표 제거
        if path == "종료":
            break
        if not os.path.isabs(path):
            path = os.path.join(BASE_DIR, path)                    # data\test_images\... 처럼 입력해도 됨
        if not os.path.exists(path):
            print("파일이 없어요. 경로와 확장자(.jpg/.png)를 확인하세요.")
            continue
        result = predict_category(path)
        if result["category"] == UNCLASSIFIED:
            print(f"예측: 미분류 (가장 높은 후보 {result['top2'][0][0]} {result['probability']:.1%} < 임계값 {THRESHOLD:.0%})")
        else:
            print(f"예측: {result['category']} ({result['probability']:.1%})")
        print(f"2위 후보: {result['top2'][1][0]} ({result['top2'][1][1]:.1%})")
        print(f"(참고) 분류기만: {result['clf_top']} / 설명 문장만: {result['desc_top']}")
