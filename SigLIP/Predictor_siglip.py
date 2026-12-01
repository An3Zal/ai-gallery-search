# 사진 대분류 예측 함수 (Train_siglip.py로 학습한 모델용)
# 사용 예:
#   from Predictor_siglip import predict_category
#   predict_category("새사진.jpg")
#   → {'category': 'food', 'probability': 0.91, 'top2': [('food', 0.91), ('travel', 0.04)]}
#   → 확률이 임계값보다 낮으면 {'category': 'unclassified', 'probability': 0.42, 'top2': [...]}
import os
import numpy as np
import joblib
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoImageProcessor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))     # 이 파일이 있는 폴더 기준으로 파일 찾기

# 학습 결과와 SigLIP 2 불러오기 (처음 한 번만)
saved = joblib.load(os.path.join(BASE_DIR, "photo_siglip.joblib"))
clf = saved["clf"]
tfidf = saved["tfidf"]
CATEGORIES = saved["categories"]
MAX_PATCHES = saved["max_patches"]
USE_OCR = saved["use_ocr"]
THRESHOLD = saved.get("threshold", 0.6)                    # 최고 확률이 이 값보다 낮으면 미분류
UNCLASSIFIED = "unclassified"

siglip = AutoModel.from_pretrained(saved["model_name"]).eval()
processor = AutoImageProcessor.from_pretrained(saved["model_name"])
reader = None
if USE_OCR:
    import easyocr
    reader = easyocr.Reader(["ko", "en"], gpu=False)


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


def predict_category(image_path):
    """사진 경로를 받아 대분류와 확률을 반환"""
    img = load_pil(image_path)
    inputs = processor(images=[img], return_tensors="pt", max_num_patches=MAX_PATCHES)
    with torch.no_grad():
        out = siglip.get_image_features(**inputs)
    feat = out if isinstance(out, torch.Tensor) else out.pooler_output
    x = torch.nn.functional.normalize(feat, dim=-1).numpy()       # 학습 때와 같은 L2 정규화

    if USE_OCR:
        text = " ".join(reader.readtext(np.array(img), detail=0))
        x = np.hstack([x, tfidf.transform([text]).toarray()])     # 이미지 특징 + 글자 특징

    prob = clf.predict_proba(x)[0]                                # 카테고리별 확률
    order = prob.argsort()[::-1]                                  # 확률 높은 순서
    top2 = [(CATEGORIES[i], round(float(prob[i]), 4)) for i in order[:2]]

    # 임계값보다 확신이 낮으면 억지로 카테고리에 넣지 않고 미분류로 처리 (top2는 참고용으로 그대로 제공)
    category = top2[0][0] if top2[0][1] >= THRESHOLD else UNCLASSIFIED
    return {"category": category, "probability": top2[0][1], "top2": top2}


if __name__ == "__main__":
    # 사진 경로를 입력받아 계속 예측 (종료: 종료)
    print("카테고리:", CATEGORIES, f"/ 임계값 {THRESHOLD} 미만은 {UNCLASSIFIED}")
    while True:
        path = input("\n사진 경로 입력: ").strip().strip('"')   # "경로로 복사"의 따옴표 제거
        if path == "종료":
            break
        if not os.path.isabs(path):
            path = os.path.join(BASE_DIR, path)                   # data\test_images\... 처럼 입력해도 됨
        if not os.path.exists(path):
            print("파일이 없어요. 경로와 확장자(.jpg/.png)를 확인하세요.")
            continue
        result = predict_category(path)
        if result["category"] == UNCLASSIFIED:
            print(f"예측: 미분류 (가장 높은 후보 {result['top2'][0][0]} {result['probability']:.1%} < 임계값 {THRESHOLD:.0%})")
        else:
            print(f"예측: {result['category']} ({result['probability']:.1%})")
        print(f"2위 후보: {result['top2'][1][0]} ({result['top2'][1][1]:.1%})")
