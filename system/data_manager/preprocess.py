"""
사진 전처리: 해시, 형식 통일, 회전 보정, 리사이즈, EXIF 추출, 스크린샷 판별
"""
from __future__ import annotations

import hashlib
import io
from datetime import datetime
from typing import Any

from PIL import Image, ImageOps, ExifTags
from pillow_heif import register_heif_opener

from . import config

# 아이폰 사진(HEIC/HEIF)도 Image.open 으로 열 수 있게 등록
register_heif_opener()

# 흔한 스마트폰 화면 비율 (긴 변/짧은 변). 4:3 은 일반 카메라 사진 비율이라 제외
_SCREEN_RATIOS = [16 / 9, 18 / 9, 19 / 9, 19.5 / 9, 20 / 9]


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_image(data: bytes) -> Image.Image:
    """바이트를 열어 EXIF 회전 정보대로 바로 세운 이미지를 돌려줍니다."""
    try:
        img = Image.open(io.BytesIO(data))
    except Exception as e:  # 깨진 파일 등 Pillow가 못 여는 경우 (메시지는 화면에 그대로 나감)
        raise ValueError("이미지를 열 수 없습니다 (손상되었거나 지원하지 않는 파일)") from e
    return ImageOps.exif_transpose(img)


def normalize(img: Image.Image) -> Image.Image:
    """RGB 변환 + 긴 변 MAX_IMAGE_SIDE 로 축소 (확대는 하지 않음).
    투명 배경은 흰 배경으로 바꿉니다 (모델 팀 학습 코드 load_pil() 과 같게)."""
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        img = Image.new("RGB", rgba.size, (255, 255, 255))
        img.paste(rgba, mask=rgba.split()[-1])
    elif img.mode != "RGB":
        img = img.convert("RGB")
    img = img.copy()
    img.thumbnail((config.MAX_IMAGE_SIDE, config.MAX_IMAGE_SIDE))
    return img


def to_jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=config.SAVE_FORMAT, quality=config.SAVE_QUALITY)
    return buf.getvalue()


def _gps_to_float(value: tuple, ref: str | None) -> float:
    d, m, s = (float(x) for x in value)
    deg = d + m / 60 + s / 3600
    return -deg if ref in ("S", "W") else deg


def extract_exif(data: bytes) -> dict[str, Any]:
    """촬영 시각, 위치, 카메라 기종 추출. 없으면 None."""
    result = {"taken_at": None, "location": None, "camera": None}
    try:
        exif = Image.open(io.BytesIO(data)).getexif()
    except Exception:
        return result
    if not exif:
        return result

    tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    try:
        tags.update({ExifTags.TAGS.get(k, k): v
                     for k, v in exif.get_ifd(ExifTags.IFD.Exif).items()})
    except Exception:
        pass

    raw_dt = tags.get("DateTimeOriginal") or tags.get("DateTime")
    if raw_dt:
        try:
            result["taken_at"] = datetime.strptime(str(raw_dt), "%Y:%m:%d %H:%M:%S").isoformat()
        except ValueError:
            pass

    if tags.get("Model"):
        result["camera"] = str(tags.get("Model")).strip("\x00 ")

    try:
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        if gps and 2 in gps and 4 in gps:
            result["location"] = {
                "lat": round(_gps_to_float(gps[2], gps.get(1)), 6),
                "lon": round(_gps_to_float(gps[4], gps.get(3)), 6),
            }
    except Exception:
        pass
    return result


def is_screenshot(file_name: str, img: Image.Image, exif: dict[str, Any]) -> bool:
    """간단한 규칙 기반 판별. 파일명 > (카메라 정보 없음 + 화면 비율 + PNG) 순."""
    name = file_name.lower()
    if any(k in name for k in ("screenshot", "screen_shot", "스크린샷", "캡처", "capture")):
        return True
    if exif.get("camera"):
        return False
    w, h = img.size
    ratio = max(w, h) / max(min(w, h), 1)
    looks_like_screen = any(abs(ratio - r) < 0.03 for r in _SCREEN_RATIOS)
    return looks_like_screen and (img.format == "PNG" or exif.get("taken_at") is None)
