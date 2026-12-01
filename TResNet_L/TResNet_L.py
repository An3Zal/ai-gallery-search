import argparse
import csv
import torch
import timm
from pathlib import Path
from PIL import Image
from collections import OrderedDict
from torch import nn
from timm.models.tresnet import checkpoint_filter_fn
from torchvision.transforms.functional import to_tensor

MODEL_PATH = "./weights/ML_Decoder/tresnet_l.pth"
CLASS_PATH = "./weights/oidv6-class-descriptions.csv"
TRAINABLE_PATH = "./weights/oidv6-classes-trainable.txt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 모델 로드
def load_model() -> nn.Module:

    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )

    state_dict = checkpoint["model"]

    hidden_features, in_features = state_dict[
        "head.fc.embedding_generator.0.weight"
    ].shape

    num_classes = state_dict["head.fc.FC.weight"].shape[0]

    model = timm.create_model(
        "tresnet_v2_l",
        pretrained=False,
        num_classes=num_classes
    )

    model.head.fc = nn.Sequential(OrderedDict([
        ("embedding_generator", nn.Sequential(
            nn.Linear(in_features, hidden_features)
        )),
        ("FC", nn.Linear(hidden_features, num_classes))
    ]))

    model.load_state_dict(checkpoint_filter_fn(state_dict, model))

    return model.to(device).eval()


# 클래스 이름 로드
def load_classes() -> list[str]:

    with open(CLASS_PATH, encoding="utf-8-sig") as file:
        class_descriptions = {
            row["LabelName"]: row["DisplayName"]
            for row in csv.DictReader(file)
        }

    with open(TRAINABLE_PATH, encoding="utf-8") as file:
        class_ids = sorted(file.read().splitlines())

    return [class_descriptions[mid] for mid in class_ids]


# 이미지 분석
def predict(model: nn.Module, image_path: str | Path, class_names: list[str]) -> list[tuple[str, float]]:

    with Image.open(image_path) as image:
        image_tensor = to_tensor(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        scores = torch.sigmoid(model(image_tensor))[0].tolist()

    assert len(scores) == len(class_names)

    return list(zip(class_names, scores))