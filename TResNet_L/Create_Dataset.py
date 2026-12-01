import csv
from pathlib import Path
from TResNet_L import load_model, load_classes, predict


IMAGE_DIR = Path("./dataset_padding")
CSV_PATH = "./image_features_padding.csv"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

dataset_info = {
    "fashion": 0,
    "food": 1,
    "travel": 2,
    "information": 3,
    "coupon": 4,
    "people": 5,
    "animal": 6
}


def create_dataset() -> None:

    model = load_model()
    class_names = load_classes()

    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as file:

        writer = csv.writer(file)

        # 속성 정의
        writer.writerow(["image_name"] + class_names + ["label"])

        # 이미지 분석
        for image_path in sorted(IMAGE_DIR.rglob("*")):

            if not image_path.is_file() or \
                image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            # 파일명 기반 Label 추출
            image_name = image_path.name
            category = image_path.stem.split("_")[0].lower()

            if category not in dataset_info:
                print(f"Invalid category: {image_name}")
                continue

            label = dataset_info[category]

            # 이미지 분석
            predictions = predict(model, image_path, class_names)
            scores = [score for _, score in predictions]

            # CSV 저장
            writer.writerow([image_name] + scores + [label])

            print(f"Saved: {image_name} | Label: {label}")


if __name__ == "__main__":
    create_dataset()