"""LaptopWorth의 분류와 모델 입력 특성 추출 함수입니다."""

import re
import unicodedata
from typing import Optional

import pandas as pd


UNKNOWN = "Unknown"

GAMING_FAMILY_RULES = {
    "asus": {
        "rog": "ASUS: ROG",
        "tuf": "ASUS: TUF",
    },
    "lenovo": {
        "legion": "Lenovo: Legion",
        "loq": "Lenovo: LOQ",
    },
    "hp": {
        "victus": "HP: Victus",
        "omen": "HP: Omen",
    },
    "acer": {
        "nitro": "Acer: Nitro",
        "predator": "Acer: Predator",
    },
    "dell": {
        "alienware": "Dell: Alienware",
        "g15": "Dell: G15",
        "g16": "Dell: G16",
    },
    "razer": {
        "blade": "Razer: Blade",
    },
    "msi": {
        family: f"MSI: {family.title()}"
        for family in (
            "stealth",
            "raider",
            "katana",
            "pulse",
            "leopard",
            "thin",
            "vector",
            "titan",
            "bravo",
            "crosshair",
            "cyborg",
            "delta",
            "gl65",
            "gl75",
            "sword",
        )
    },
    "gigabyte": {
        family: f"Gigabyte: {family.title()}"
        for family in ("aorus", "g5", "g7", "a5", "a7")
    },
    "medion": {
        "erazer": "Medion: Erazer",
        "beast": "Medion: Beast",
        "deputy": "Medion: Deputy",
    },
    "pccom": {
        "revolt": "PcCom: Revolt",
    },
    "deep gaming": {
        "nubian": "Deep Gaming: Nubian",
    },
}

INTEL_CORE_PATTERN = re.compile(
    r"\bIntel\s+Core\s+(?:(Ultra)\s+)?(i[3579]|[3579])\s*[- ]\s*"
    r"(\d{3,5}[A-Z0-9]{0,3})\b",
    re.IGNORECASE,
)
INTEL_OTHER_PATTERN = re.compile(
    r"\bIntel\s+(Celeron|Pentium)\s+([A-Z]?\d{3,5}[A-Z0-9]{0,3})\b",
    re.IGNORECASE,
)
AMD_RYZEN_PATTERN = re.compile(
    r"\bAMD\s+Ryzen\s+([3579])\s*[- ]\s*(\d{4,5}[A-Z0-9]{0,3})\b",
    re.IGNORECASE,
)


def normalize_text(value: object) -> Optional[str]:
    """유니코드 표기, 대소문자, 여러 공백을 일정한 문자열로 맞춥니다."""
    if value is None or pd.isna(value):
        return None
    text = unicodedata.normalize("NFKC", str(value))
    normalized = " ".join(text.split()).casefold()
    return normalized or None


def normalize_category(value: object) -> object:
    """범주형 입력은 정규화하고, 원래 결측값은 그대로 유지합니다."""
    normalized = normalize_text(value)
    return pd.NA if normalized is None else normalized


def matched_gaming_rule(brand: object, model: object) -> Optional[str]:
    """정규화 후 브랜드와 제품군이 정확히 일치할 때만 규칙을 돌려줍니다."""
    brand_key = normalize_text(brand)
    model_key = normalize_text(model)
    if brand_key is None or model_key is None:
        return None
    return GAMING_FAMILY_RULES.get(brand_key, {}).get(model_key)


def classify_gaming_product(brand: object, model: object) -> bool:
    """GPU가 아니라 명시적인 브랜드·제품군 규칙으로 잠정 분류합니다."""
    return matched_gaming_rule(brand, model) is not None


def gaming_rules_as_lines() -> list[str]:
    """보고서에 저장할 수 있도록 제품군 규칙을 읽기 쉬운 줄로 만듭니다."""
    lines = []
    for brand, families in GAMING_FAMILY_RULES.items():
        lines.append(f"- {brand}: {', '.join(families.keys())}")
    return lines


def _unknown_cpu_features() -> dict[str, str]:
    return {
        "cpu_family": UNKNOWN,
        "cpu_model": UNKNOWN,
        "cpu_generation": UNKNOWN,
        "cpu_suffix": UNKNOWN,
    }


def _cpu_model_parts(model: str) -> tuple[str, str]:
    match = re.fullmatch(r"(\d+)([A-Z][A-Z0-9]*)?", model.upper())
    if not match:
        return UNKNOWN, "None"
    return match.group(1), match.group(2) or "None"


def _ordinal(number: int) -> str:
    if 10 <= number % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def _intel_core_generation(model: str, ultra: bool) -> str:
    digits, _ = _cpu_model_parts(model)
    if digits == UNKNOWN:
        return UNKNOWN
    if ultra:
        return f"Intel Core Ultra Series {digits[0]}"

    if len(digits) >= 5 or digits[:2] in {
        "10",
        "11",
        "12",
        "13",
        "14",
    }:
        generation = int(digits[:2])
    else:
        generation = int(digits[0])
    return f"Intel {_ordinal(generation)} generation"


def extract_cpu_features(laptop_name: object) -> dict[str, str]:
    """Laptop 문자열에서 확인 가능한 Intel·AMD CPU 정보를 추출합니다."""
    if laptop_name is None or pd.isna(laptop_name):
        return _unknown_cpu_features()
    text = unicodedata.normalize("NFKC", str(laptop_name))

    intel_core = INTEL_CORE_PATTERN.search(text)
    if intel_core:
        ultra, tier, model = intel_core.groups()
        family = (
            f"Intel Core Ultra {tier}"
            if ultra
            else f"Intel Core {tier.lower()}"
        )
        _, suffix = _cpu_model_parts(model)
        return {
            "cpu_family": family,
            "cpu_model": model.upper(),
            "cpu_generation": _intel_core_generation(model, bool(ultra)),
            "cpu_suffix": suffix,
        }

    amd_ryzen = AMD_RYZEN_PATTERN.search(text)
    if amd_ryzen:
        tier, model = amd_ryzen.groups()
        digits, suffix = _cpu_model_parts(model)
        generation = (
            f"AMD Ryzen {digits[0]}000 series"
            if digits != UNKNOWN
            else UNKNOWN
        )
        return {
            "cpu_family": f"AMD Ryzen {tier}",
            "cpu_model": model.upper(),
            "cpu_generation": generation,
            "cpu_suffix": suffix,
        }

    intel_other = INTEL_OTHER_PATTERN.search(text)
    if intel_other:
        family, model = intel_other.groups()
        _, suffix = _cpu_model_parts(model)
        return {
            "cpu_family": f"Intel {family.title()}",
            "cpu_model": model.upper(),
            "cpu_generation": UNKNOWN,
            "cpu_suffix": suffix,
        }

    return _unknown_cpu_features()


def normalize_gpu_model(value: object) -> str:
    """GPU 결측값을 Unknown으로 남기며, 존재하는 모델명은 대문자화합니다."""
    normalized = normalize_text(value)
    if normalized is None:
        return UNKNOWN
    return normalized.upper()


def extract_gpu_features(gpu_value: object) -> dict[str, str]:
    """GPU 이름을 정규화하고 명확한 제품군·모델 시리즈만 추출합니다."""
    model = normalize_gpu_model(gpu_value)
    if model == UNKNOWN:
        return {
            "gpu_model": UNKNOWN,
            "gpu_family": UNKNOWN,
            "gpu_generation": UNKNOWN,
        }

    if re.match(r"^RTX\s+A\s*\d+", model):
        family = "RTX A (workstation)"
        generation = UNKNOWN
    elif re.match(r"^RTX\b", model):
        family = "RTX"
        match = re.match(r"^RTX\s+(\d{3,4})\b", model)
        generation = (
            f"{match.group(1)[:2]}-series"
            if match and len(match.group(1)) == 4
            else UNKNOWN
        )
    elif re.match(r"^GTX\b", model):
        family = "GTX"
        match = re.match(r"^GTX\s+(\d{3,4})\b", model)
        if match:
            digits = match.group(1)
            series = digits[:2] if len(digits) == 4 else digits[0]
            generation = f"{series}-series"
        else:
            generation = UNKNOWN
    elif re.match(r"^RADEON\s+PRO\s+RX\b", model):
        family = "Radeon Pro RX"
        generation = UNKNOWN
    elif re.match(r"^RADEON\s+PRO\b", model):
        family = "Radeon Pro"
        generation = UNKNOWN
    elif re.match(r"^(?:RADEON\s+)?RX\b", model):
        family = "Radeon RX"
        match = re.match(r"^(?:RADEON\s+)?RX\s*(\d{3,4})", model)
        generation = (
            f"{match.group(1)[0]}000-series"
            if match and len(match.group(1)) == 4
            else UNKNOWN
        )
    elif re.match(r"^MX\b", model):
        family = "NVIDIA MX"
        generation = UNKNOWN
    elif re.match(r"^T\s+\d+", model):
        family = "NVIDIA T"
        generation = UNKNOWN
    elif re.match(r"^P\s+\d+", model):
        family = "NVIDIA P"
        generation = UNKNOWN
    else:
        family = "Other"
        generation = UNKNOWN

    return {
        "gpu_model": model,
        "gpu_family": family,
        "gpu_generation": generation,
    }


def build_features(
    raw_data: pd.DataFrame, include_target: bool = True
) -> pd.DataFrame:
    """원본 행을 모델 입력 특성으로 바꿉니다(가격은 선택 시 target으로만)."""
    required_columns = (
        "Laptop",
        "Status",
        "Brand",
        "Model",
        "RAM",
        "Storage",
        "Storage type",
        "GPU",
        "Screen",
        "Touch",
    )
    missing_columns = [
        column for column in required_columns if column not in raw_data.columns
    ]
    if include_target and "Final Price" not in raw_data.columns:
        missing_columns.append("Final Price")
    if missing_columns:
        raise ValueError(
            "필수 컬럼이 원본 데이터에 없습니다: "
            + ", ".join(missing_columns)
        )

    features = pd.DataFrame(index=raw_data.index)
    cpu_rows = [
        extract_cpu_features(value) for value in raw_data["Laptop"].tolist()
    ]
    gpu_rows = [
        extract_gpu_features(value) for value in raw_data["GPU"].tolist()
    ]
    features = pd.concat(
        [
            features,
            pd.DataFrame(cpu_rows, index=raw_data.index),
            pd.DataFrame(gpu_rows, index=raw_data.index),
        ],
        axis=1,
    )

    features["is_gaming"] = [
        classify_gaming_product(brand, model)
        for brand, model in zip(raw_data["Brand"], raw_data["Model"])
    ]
    for column in ("Status", "Brand", "Model", "Storage type", "Touch"):
        features[column] = raw_data[column].map(normalize_category).astype("string")
    for column in ("RAM", "Storage", "Screen"):
        features[column] = pd.to_numeric(raw_data[column], errors="coerce")

    if include_target:
        features["Final Price"] = pd.to_numeric(
            raw_data["Final Price"], errors="coerce"
        )

    return features
