"""Shared clinical encodings; index 0 is reserved for unknown values."""

from __future__ import annotations

import unicodedata
from typing import Any

UNKNOWN_TOKEN = "<UNK>"

SEX_MAP = {
    UNKNOWN_TOKEN: 0,
    "男": 1,
    "女": 2,
}

PATHOLOGY_MAP = {
    UNKNOWN_TOKEN: 0,
    "腺癌": 1,
    "鳞癌": 2,
    "腺鳞癌": 3,
    "其他": 4,
}

TNM_MAP = {
    UNKNOWN_TOKEN: 0,
    "IA": 1,
    "IB": 2,
    "IIA": 3,
    "IIB": 4,
    "IIIA": 5,
    "IIIB": 6,
}

CATEGORY_MAPS = {
    "sex": SEX_MAP,
    "pathology": PATHOLOGY_MAP,
    "tnm": TNM_MAP,
}

CATEGORY_NUM_CLASSES = {
    name: len(category_map) for name, category_map in CATEGORY_MAPS.items()
}

UNKNOWN_MARKERS = {
    "",
    "-",
    "--",
    "na",
    "n/a",
    "nan",
    "none",
    "null",
    "unk",
    "unknown",
    "不详",
    "未知",
    "未详",
    "不明",
    "不确定",
    "缺失",
    "未记录",
    "无记录",
}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(value != value)
    except (TypeError, ValueError):
        return False


def normalize_clinical_category(value: Any, category_name: str) -> str:
    """Normalize supported clinical values, falling back to ``<UNK>``."""
    if category_name not in CATEGORY_MAPS:
        raise KeyError(f"Unsupported clinical category field: {category_name!r}")
    if _is_missing(value):
        return UNKNOWN_TOKEN

    text = unicodedata.normalize("NFKC", str(value)).strip()
    if text.casefold() in UNKNOWN_MARKERS:
        return UNKNOWN_TOKEN

    # Keep supported categories only; do not merge clinical subtypes.
    normalized = text.upper() if category_name == "tnm" else text

    if normalized not in CATEGORY_MAPS[category_name]:
        return UNKNOWN_TOKEN
    return normalized


def encode_clinical_category(value: Any, category_name: str) -> int:
    normalized = normalize_clinical_category(value, category_name)
    return CATEGORY_MAPS[category_name][normalized]
