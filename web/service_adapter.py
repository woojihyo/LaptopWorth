"""Read-only adapters around the existing LaptopWorth services."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import features  # noqa: E402
import price_service  # noqa: E402
import recommendation_service  # noqa: E402
import uncertainty_service  # noqa: E402
import value_service  # noqa: E402


CATALOG_DISPLAY_COLUMNS = (
    "specification_key",
    "Brand",
    "Model",
    "cpu_family",
    "cpu_model",
    "gpu_model",
    "gpu_family",
    "RAM",
    "Storage",
    "Storage type",
    "Screen",
    "Touch",
    "Status",
    "source_observation_count",
    "observed_price_median",
    "observed_price_min",
    "observed_price_max",
    "oof_value_percentage_median",
    "empirical_q90_lower",
    "empirical_q90_upper",
    "prediction_price_unit",
    "observation_time_status",
    "sku_identity_verified",
    "identity_note",
)


class ServiceAssetError(RuntimeError):
    """A local model or validated research asset is unavailable or stale."""


def _option_label(column: str, value: object) -> str:
    labels = {
        "Status": {"new": "신품", "refurbished": "리퍼"},
        "Storage type": {"ssd": "SSD"},
        "Touch": {"no": "아니요", "yes": "예"},
    }
    if column == "Touch" and isinstance(value, bool):
        return "예" if value else "아니요"
    return labels.get(column, {}).get(str(value).casefold(), str(value))


def _option(value: object, column: str) -> dict:
    return {"value": value, "label": _option_label(column, value)}


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError("필수 서비스 옵션 파일을 찾을 수 없습니다.")
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ServiceAssetError("서비스 옵션 파일을 읽을 수 없습니다.") from error
    if not isinstance(value, dict):
        raise ServiceAssetError("서비스 옵션 파일 구조가 올바르지 않습니다.")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_only_options() -> tuple[dict, dict]:
    development = price_service.DEVELOPMENT_CSV
    input_options = _read_json(price_service.INPUT_OPTIONS_PATH)
    gaming_options = _read_json(price_service.GAMING_INPUT_OPTIONS_PATH)
    if not development.is_file():
        raise FileNotFoundError("로컬 개발 데이터가 준비되지 않았습니다.")
    current_hash = _sha256(development)
    if (
        input_options.get("format_version")
        != price_service.INPUT_OPTIONS_FORMAT_VERSION
        or gaming_options.get("format_version")
        != price_service.GAMING_OPTIONS_FORMAT_VERSION
        or input_options.get("development_data_sha256") != current_hash
        or gaming_options.get("development_data_sha256") != current_hash
    ):
        raise ServiceAssetError(
            "입력 옵션이 현재 개발 데이터와 일치하지 않습니다. 기존 파일은 수정하지 않았습니다."
        )
    return input_options, gaming_options


def _ensure_prediction_assets() -> None:
    _read_only_options()
    try:
        price_service.load_model()
        uncertainty_service.load_uncertainty_reference()
    except (FileNotFoundError, PermissionError, TypeError, ValueError, KeyError) as error:
        raise ServiceAssetError(
            "모델 또는 검증된 불확실성 참고 자료를 사용할 수 없습니다."
        ) from error


def get_options() -> dict:
    """Return only the fields needed to render validated forms."""
    input_options, gaming_options = _read_only_options()
    observed_rows = gaming_options["observed_combinations"]
    category_values = {column: set() for column in ("Status", "Storage type", "Touch")}
    for row in observed_rows:
        values = row.get("values")
        if not isinstance(values, dict):
            raise ServiceAssetError("게이밍 입력 옵션의 사양 구조가 올바르지 않습니다.")
        for column in category_values:
            value = values.get(column)
            if value is not None:
                category_values[column].add(value)
    if any(not values for values in category_values.values()):
        raise ServiceAssetError("필수 입력 선택지를 개발 데이터에서 찾을 수 없습니다.")
    categories = {
        column: [
            _option(value, column)
            for value in sorted(values, key=lambda item: str(item).casefold())
        ]
        for column, values in category_values.items()
    }
    if not gaming_options["cpu_options"] or not gaming_options["gpu_options"]:
        raise ServiceAssetError("CPU 또는 GPU 입력 선택지를 찾을 수 없습니다.")
    return {
        "brand_model_combinations": gaming_options["brand_model_combinations"],
        "cpu_options": [
            {"value": row["cpu_input"], "label": row["cpu_input"]}
            for row in gaming_options["cpu_options"]
        ],
        "gpu_options": [
            {"value": row["gpu_input"], "label": row["gpu_input"]}
            for row in gaming_options["gpu_options"]
        ],
        "categories": categories,
        "numeric_ranges": gaming_options["numeric_training_ranges"],
        "numeric_options": gaming_options["numeric_options"],
        "cpu_families": sorted(
            {row["cpu_family"] for row in gaming_options["cpu_options"]},
            key=str.casefold,
        ),
        "gpu_families": sorted(
            {row["gpu_family"] for row in gaming_options["gpu_options"]},
            key=str.casefold,
        ),
        "gpu_models": [
            {"value": row["gpu_model"], "label": row["gpu_input"]}
            for row in gaming_options["gpu_options"]
        ],
        "price_unit": {
            "status": "unconfirmed",
            "label_ko": "원본 데이터 단위 (통화 미확인, EUR 추정)",
        },
        "market_data_note": (
            "과거 또는 관측 시점 미확인 데이터이며 현재 판매 정보가 아닙니다."
        ),
    }


def get_recommendation_options() -> dict:
    catalog = _validated_catalog()
    options = {}
    for key, column in recommendation_service.FILTER_COLUMNS.items():
        values = catalog[column].dropna().astype(str).unique().tolist()
        options[key] = [
            _option(value, column if key not in {"brand", "model"} else key)
            for value in sorted(values, key=str.casefold)
        ]
    cpu_models = catalog[["cpu_family", "cpu_model"]].drop_duplicates()
    cpu_model_options = []
    for model, rows in cpu_models.groupby("cpu_model", sort=True):
        families = sorted(
            rows["cpu_family"].dropna().astype(str).unique().tolist(),
            key=str.casefold,
        )
        family_label = ", ".join(families) if families else "CPU"
        cpu_model_options.append(
            {"value": str(model), "label": f"{family_label} · {model}"}
        )
    gpu_model_options = options["gpu_model"]
    return {
        "filters": options,
        "cpu_model_options": cpu_model_options,
        "gpu_model_options": gpu_model_options,
        "brand_model_combinations": (
            catalog[["Brand", "Model"]]
            .drop_duplicates()
            .rename(columns={"Brand": "brand", "Model": "model"})
            .to_dict(orient="records")
        ),
        "numeric_ranges": {
            "RAM": {
                "minimum": float(catalog["RAM"].min()),
                "maximum": float(catalog["RAM"].max()),
            },
            "Storage": {
                "minimum": float(catalog["Storage"].min()),
                "maximum": float(catalog["Storage"].max()),
            },
            "Screen": {
                "minimum": float(catalog["Screen"].min()),
                "maximum": float(catalog["Screen"].max()),
            },
        },
        "catalog_groups": len(catalog),
    }


def _normalize_user_input(user_input: Mapping[str, object]) -> dict[str, object]:
    normalized = dict(user_input)
    touch = normalized.get("Touch")
    if isinstance(touch, bool):
        normalized["Touch"] = "yes" if touch else "no"
    return normalized


def _validated_catalog():
    _read_only_options()
    if (
        not recommendation_service.CATALOG_PATH.is_file()
        or not recommendation_service.METADATA_PATH.is_file()
    ):
        raise FileNotFoundError("검증된 추천 카탈로그가 준비되지 않았습니다.")
    try:
        catalog = recommendation_service._load_saved_catalog()
    except (FileNotFoundError, PermissionError, TypeError, ValueError, KeyError) as error:
        raise ServiceAssetError(
            "추천 카탈로그 검증을 통과하지 못했습니다."
        ) from error
    if len(catalog) != 372:
        raise ServiceAssetError("검증된 추천 카탈로그의 사양 그룹 수가 예상과 다릅니다.")
    if catalog["specification_key"].duplicated().any():
        raise ValueError("추천 카탈로그에 중복 사양 키가 있습니다.")
    return catalog


def predict(user_input: Mapping[str, object], percentile: int = 90) -> dict:
    if percentile not in (80, 90, 95):
        raise ValueError("참고 범위 기준은 80, 90, 95 중에서 선택해 주세요.")
    _ensure_prediction_assets()
    prediction = uncertainty_service.predict_with_uncertainty(
        _normalize_user_input(user_input)
    )
    prediction["selected_percentile"] = percentile
    prediction["selected_empirical_price_range"] = prediction[
        "empirical_price_ranges"
    ][str(percentile)]
    return prediction


def analyze_value(user_input: Mapping[str, object], actual_price: object) -> dict:
    _ensure_prediction_assets()
    return value_service.analyze_value(
        _normalize_user_input(user_input),
        actual_price,
    )


def _safe_catalog_record(row: Mapping[str, object]) -> dict:
    record = {column: row.get(column) for column in CATALOG_DISPLAY_COLUMNS}
    record["price_unit_note"] = (
        "원본 데이터 단위 (EUR 추정, 통화 미확인); 현재 가격이 아닙니다."
    )
    record["ranking_note"] = (
        "OOF 검증 행의 사양 그룹 중앙값이며 최종 모델 학습 행의 예측 점수가 아닙니다."
    )
    return record


def recommend(
    max_budget: object,
    *,
    filters: Mapping[str, object] | None = None,
    sort_by: str = "oof",
    limit: int = 12,
    offset: int = 0,
) -> dict:
    if sort_by not in {"oof", "price"}:
        raise ValueError("정렬은 oof 또는 price 중에서 선택해 주세요.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
        raise ValueError("한 페이지 결과 수는 1~50 사이여야 합니다.")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("결과 시작 위치는 0 이상의 정수여야 합니다.")

    catalog = _validated_catalog()
    result = recommendation_service.recommend_laptops(
        max_budget,
        filters=filters,
        limit=len(catalog),
        catalog=catalog,
    )
    rows = result["recommendations"]
    if sort_by == "price":
        rows = sorted(
            rows,
            key=lambda row: (
                float(row["observed_price_median"]),
                -float(row["oof_value_percentage_median"]),
                str(row["specification_key"]),
            ),
        )
    else:
        rows = sorted(
            rows,
            key=lambda row: (
                -float(row["oof_value_percentage_median"]),
                float(row["observed_price_median"]),
                str(row["specification_key"]),
            ),
        )

    total = len(rows)
    page_rows = rows[offset : offset + limit]
    return {
        "required_conditions": result["required_conditions"],
        "optional_hard_filters": result["optional_hard_filters"],
        "count": total,
        "offset": offset,
        "limit": limit,
        "has_more": offset + limit < total,
        "sort_by": sort_by,
        "recommendations": [_safe_catalog_record(row) for row in page_rows],
        "message_ko": result["message_ko"],
        "ranking_basis": result["ranking_basis"],
        "price_unit": result["price_unit"],
        "is_current_market_listing": False,
        "sku_identity_verified": False,
    }


def compare(specification_keys: object) -> dict:
    if not isinstance(specification_keys, list):
        raise ValueError("비교 대상은 사양 키 목록이어야 합니다.")
    if not 1 <= len(specification_keys) <= 4:
        raise ValueError("비교할 사양은 1~4개까지 선택해 주세요.")
    if any(
        not isinstance(key, str) or not key or len(key) > 512
        for key in specification_keys
    ):
        raise ValueError("비교 대상 사양 키가 올바르지 않습니다.")
    if len(set(specification_keys)) != len(specification_keys):
        raise ValueError("같은 사양 그룹을 중복 비교할 수 없습니다.")

    catalog = _validated_catalog()
    indexed = catalog.set_index("specification_key")
    if not indexed.index.is_unique:
        raise ServiceAssetError("추천 카탈로그에 중복 사양 키가 있습니다.")
    missing = [key for key in specification_keys if key not in indexed.index]
    if missing:
        raise ValueError("비교 대상이 검증된 추천 카탈로그에 없습니다.")
    rows = [
        _safe_catalog_record(indexed.loc[key].to_dict())
        for key in specification_keys
    ]
    return {
        "count": len(rows),
        "comparisons": rows,
        "message_ko": (
            "사양 및 관측 가격 비교이며 CPU/GPU 실성능 순위는 제공하지 않습니다."
        ),
        "price_unit": "원본 데이터 단위 (통화 미확인)",
    }
