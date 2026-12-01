"""
촬영 위치 좌표 → 한국어 주소 (OpenStreetMap Nominatim 역지오코딩)

config.USE_REVERSE_GEOCODE=True 일 때만 좌표(위도·경도)를 OpenStreetMap 으로 보냅니다. 사진은 보내지 않습니다.
같은 장소(소수점 4자리, 약 10m)는 data/recall/geocode_cache.json 에 저장해 다시 묻지 않습니다.
Nominatim 이용 규칙: 1초에 1번 이하, 앱 이름이 담긴 User-Agent 필수.

반환 예: {"name": "서울특별시 영등포구 여의도동", "country": "대한민국"}
         {"name": "일본 오사카부 오사카시 기타구", "country": "일본"}
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from typing import Any

from . import config

_last_call = 0.0


def _cache_path():
    return config.DATA_DIR / "geocode_cache.json"


def _load_cache() -> dict[str, Any]:
    path = _cache_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict[str, Any]) -> None:
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")


def _format(display_name: str, country: str) -> str:
    """'여의도동, 영등포구, 서울특별시, 07xxx, 대한민국' → '서울특별시 영등포구 여의도동' (한국은 나라 이름 생략)."""
    parts = [p.strip() for p in display_name.split(",")]
    parts = [p for p in parts if p and not re.fullmatch(r"[\d\-\s]+", p)]   # 우편번호 등 숫자만 있는 부분 제외
    parts.reverse()
    if parts and parts[0] == "대한민국":
        parts = parts[1:]
    deduped: list[str] = []
    for part in parts:
        if part not in deduped:
            deduped.append(part)
    return " ".join(deduped) or country


def _request(lat: float, lon: float) -> dict[str, Any]:
    global _last_call
    wait = config.GEOCODE_MIN_INTERVAL - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    query = urllib.parse.urlencode({"format": "jsonv2", "lat": lat, "lon": lon,
                                    "zoom": config.GEOCODE_ZOOM, "accept-language": "ko"})
    request = urllib.request.Request(f"{config.GEOCODE_URL}?{query}", headers={"User-Agent": config.GEOCODE_USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=config.GEOCODE_TIMEOUT) as response:
            return json.load(response)
    finally:
        _last_call = time.monotonic()


def describe(lat: float, lon: float) -> dict[str, str] | None:
    """좌표를 주소로 바꿉니다. 실패하거나 결과가 없으면 None (등록은 그대로 진행)."""
    key = f"{lat:.4f},{lon:.4f}"
    cache = _load_cache()
    if key in cache:
        return cache[key]
    data = _request(lat, lon)
    if "display_name" not in data:
        return None
    country = data.get("address", {}).get("country", "")
    result = {"name": _format(data["display_name"], country), "country": country}
    cache[key] = result
    _save_cache(cache)
    return result


def add_location_name(location: dict[str, Any] | None) -> bool:
    """location 에 name·country 를 채웁니다. 바뀌었으면 True. 꺼져 있거나 실패하면 그대로 둡니다."""
    if not location or location.get("name") or not config.USE_REVERSE_GEOCODE:
        return False
    try:
        result = describe(location["lat"], location["lon"])
    except Exception as e:  # 네트워크 오류 등: 주소 없이 진행
        print(f"[warn] 촬영 위치 주소 변환 실패: {e}")
        return False
    if not result:
        return False
    location.update(result)
    return True
