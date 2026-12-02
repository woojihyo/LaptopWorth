"""개발 데이터의 게이밍 사양 관측치를 조건에 맞게 추천합니다."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

import features
import price_service
import uncertainty_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = PROJECT_ROOT / "models" / "recommendation_catalog.csv"
METADATA_PATH = PROJECT_ROOT / "results" / "value_recommendation_metadata.json"
TARGET_COLUMN = "Final Price"
RANKING_COLUMN = "oof_value_percentage_median"

FILTER_COLUMNS = {
    "gpu_model": "gpu_model",
    "gpu_family": "gpu_family",
    "cpu_model": "cpu_model",
    "cpu_family": "cpu_family",
    "brand": "Brand",
    "model": "Model",
    "status": "Status",
    "storage_type": "Storage type",
    "touch": "Touch",
}
NUMERIC_FILTERS = {
    "min_ram": "RAM",
    "min_storage": "Storage",
    "screen_min": "Screen",
    "screen_max": "Screen",
}
ALLOWED_FILTERS = set(FILTER_COLUMNS) | set(NUMERIC_FILTERS)


def _nullable(value: object) -> object:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _user_input_from_specification(row: Mapping[str, object]) -> dict:
    cpu_input = price_service.cpu_input_from_features(
        row["cpu_family"], row["cpu_model"]
    )
    gpu_input = (
        None
        if features.normalize_text(row["gpu_model"])
        == features.normalize_text(features.UNKNOWN)
        else str(row["gpu_model"])
    )
    return {
        "Brand": str(row["Brand"]),
        "Model": str(row["Model"]),
        "CPU": cpu_input,
        "GPU": gpu_input,
        "RAM": _nullable(row["RAM"]),
        "Storage": _nullable(row["Storage"]),
        "Storage type": _nullable(row["Storage type"]),
        "Screen": _nullable(row["Screen"]),
        "Touch": _nullable(row["Touch"]),
        "Status": _nullable(row["Status"]),
    }


def catalog_source_hashes() -> dict[str, str]:
    hashes = uncertainty_service.source_hashes()
    path = Path(__file__).resolve()
    hashes[path.relative_to(PROJECT_ROOT).as_posix()] = (
        uncertainty_service.sha256_file(path)
    )
    return hashes


def build_recommendation_catalog(
    *,
    context: dict | None = None,
    reference: dict | None = None,
) -> pd.DataFrame:
    """게이밍 development 행을 동일 사양별로 묶고 검증된 OOF 점수를 연결합니다."""
    data = (
        context
        if context is not None
        else uncertainty_service.load_validated_research_data()
    )
    development = data["development"].copy()
    development["development_row"] = np.arange(len(development), dtype=int)
    gaming = development.loc[data["gaming_mask"]].copy()
    if len(gaming) != 450:
        raise ValueError("추천 카탈로그는 게이밍 개발 행 450개를 사용해야 합니다.")

    oof = data["oof"].copy()
    spec_columns = price_service.SPECIFICATION_COMBINATION_COLUMNS
    oof_by_row = oof.set_index("development_row", verify_integrity=True)
    gaming["specification_key"] = gaming.apply(
        price_service.specification_combination_key, axis=1
    )
    oof_keys = []
    for row in gaming.to_dict(orient="records"):
        row_id = int(row["development_row"])
        if row_id not in oof_by_row.index:
            raise ValueError(f"게이밍 개발 행 {row_id}의 OOF 예측이 없습니다.")
        oof_row = oof_by_row.loc[row_id]
        for column in spec_columns:
            original_value = row[column]
            oof_value = oof_row[column]
            if pd.isna(original_value) and pd.isna(oof_value):
                continue
            if column in price_service.NUMERIC_COLUMNS:
                if not math.isclose(
                    float(original_value), float(oof_value), rel_tol=0, abs_tol=1e-10
                ):
                    raise ValueError(
                        f"OOF와 개발 행 {row_id}의 {column} 사양이 다릅니다."
                    )
            elif str(original_value) != str(oof_value):
                raise ValueError(
                    f"OOF와 개발 행 {row_id}의 {column} 사양이 다릅니다."
                )
        oof_keys.append(
            price_service.specification_combination_key(oof_row)
        )
    oof["specification_key"] = oof_keys
    if set(gaming["development_row"]) != set(oof["development_row"]):
        raise ValueError("추천 카탈로그와 OOF 개발 행 ID 집합이 다릅니다.")

    oof_groups = {}
    for key, group in oof.groupby("specification_key", sort=True):
        if group["group_id"].nunique() != 1:
            raise ValueError(
                "동일 사양 그룹에 여러 GroupKFold group_id가 연결되었습니다."
            )
        predictions = group["ensemble_prediction"].to_numpy(dtype=float)
        actuals = group["actual_price"].to_numpy(dtype=float)
        if not np.isfinite(predictions).all() or (predictions <= 0).any():
            raise ValueError("OOF 예측값이 가격 경쟁력 비율 계산에 적합하지 않습니다.")
        oof_groups[str(key)] = group.assign(
            oof_price_difference=predictions - actuals,
            oof_value_percentage=(predictions - actuals) / predictions * 100.0,
        )

    catalog_rows = []
    for key, group in gaming.groupby("specification_key", sort=True):
        row_ids = sorted(group["development_row"].astype(int).tolist())
        linked_oof = oof_groups.get(str(key))
        if linked_oof is None or len(linked_oof) != len(group):
            raise ValueError(
                f"사양 그룹 {key}가 OOF 행과 일대일로 연결되지 않습니다."
            )
        linked_rows = linked_oof.sort_values(
            "development_row", kind="stable"
        )
        if linked_rows["development_row"].astype(int).tolist() != row_ids:
            raise ValueError(f"사양 그룹 {key}의 OOF 개발 행 ID가 다릅니다.")
        ids = linked_rows["group_id"].astype(int).unique()
        if len(ids) != 1:
            raise ValueError(f"사양 그룹 {key}의 group_id가 하나가 아닙니다.")
        representative = group.iloc[0]
        spec = {
            column: _nullable(representative[column])
            for column in spec_columns
        }
        catalog_rows.append(
            {
                **spec,
                "is_gaming": True,
                "specification_key": str(key),
                "group_id": int(ids[0]),
                "source_observation_count": int(len(group)),
                "oof_observation_count": int(len(linked_rows)),
                "observed_price_median": float(
                    pd.to_numeric(group[TARGET_COLUMN], errors="raise").median()
                ),
                "observed_price_min": float(
                    pd.to_numeric(group[TARGET_COLUMN], errors="raise").min()
                ),
                "observed_price_max": float(
                    pd.to_numeric(group[TARGET_COLUMN], errors="raise").max()
                ),
                "oof_price_difference_median": float(
                    linked_rows["oof_price_difference"].median()
                ),
                "oof_value_percentage_median": float(
                    linked_rows["oof_value_percentage"].median()
                ),
                "oof_prediction_median": float(
                    linked_rows["ensemble_prediction"].median()
                ),
                "development_row_ids": json.dumps(
                    row_ids, separators=(",", ":")
                ),
                "oof_row_fold_group_mapping": json.dumps(
                    [
                        {
                            "development_row": int(item.development_row),
                            "fold": int(item.fold),
                            "group_id": int(item.group_id),
                        }
                        for item in linked_rows.itertuples(index=False)
                    ],
                    separators=(",", ":"),
                ),
            }
        )
    catalog = pd.DataFrame(catalog_rows)
    if catalog.empty or catalog["specification_key"].duplicated().any():
        raise ValueError("추천 카탈로그에 사양 그룹이 없거나 중복 키가 있습니다.")
    if int(catalog["source_observation_count"].sum()) != 450:
        raise ValueError("추천 카탈로그 그룹 수 합계가 gaming 개발 행 수와 다릅니다.")

    options = data["gaming_options"]
    if options["development_data_sha256"] != data["development_sha256"]:
        raise ValueError("게이밍 입력 옵션의 개발 데이터 지문이 다릅니다.")
    selected_reference = (
        reference
        if reference is not None
        else uncertainty_service.build_uncertainty_reference(data)
    )
    representative_rows = catalog.to_dict(orient="records")
    user_inputs = [
        _user_input_from_specification(row) for row in representative_rows
    ]
    predictions = price_service.predict_laptops(
        user_inputs, include_diagnostics=True
    )
    if len(predictions) != len(catalog):
        raise ValueError("최종 모델 예측 수가 추천 사양 그룹 수와 다릅니다.")
    catalog["ridge_prediction"] = predictions["ridge_prediction"].to_numpy(
        dtype=float
    )
    catalog["gradient_boosting_prediction"] = predictions[
        "gradient_boosting_prediction"
    ].to_numpy(dtype=float)
    catalog["predicted_price"] = predictions["predicted_price"].to_numpy(
        dtype=float
    )
    if not np.isfinite(catalog["predicted_price"]).all() or (
        catalog["predicted_price"] <= 0
    ).any():
        raise ValueError("카탈로그에 유효하지 않은 최종 모델 예측값이 있습니다.")
    catalog["empirical_q90_lower"] = np.maximum(
        0.0,
        catalog["predicted_price"]
        - float(
            selected_reference["empirical_absolute_oof_residual_quantiles"]["90"][
                "absolute_residual_quantile"
            ]
        ),
    )
    catalog["empirical_q90_upper"] = (
        catalog["predicted_price"]
        + float(
            selected_reference["empirical_absolute_oof_residual_quantiles"]["90"][
                "absolute_residual_quantile"
            ]
        )
    )
    catalog["prediction_price_unit"] = "unconfirmed original dataset units"
    catalog["observation_time_status"] = (
        "unknown; historical dataset observations, not current listings"
    )
    catalog["sku_identity_verified"] = False
    catalog["identity_note"] = (
        "Exact feature-vector group only; individual physical SKU identity is unverified."
    )
    catalog["ranking_basis"] = (
        "median row-level OOF value percentage; not final-model training predictions"
    )
    catalog = catalog.sort_values(
        "specification_key", kind="stable"
    ).reset_index(drop=True)
    return catalog


def _positive_number(value: object, field: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field}은 bool이 아닌 숫자여야 합니다.")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field}은 유한한 숫자여야 합니다.") from error
    if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
        qualifier = "0 이상" if allow_zero else "0보다 큰"
        raise ValueError(f"{field}은 {qualifier} 유한한 숫자여야 합니다.")
    return number


def _normalize_touch(value: object) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    normalized = features.normalize_text(value)
    if normalized not in {"yes", "no"}:
        raise ValueError("touch 필터는 yes/no 또는 bool이어야 합니다.")
    return normalized


def _validate_filters(
    catalog: pd.DataFrame, filters: Mapping[str, object] | None
) -> dict:
    if filters is None:
        return {}
    if not isinstance(filters, Mapping):
        raise TypeError("filters는 필터명과 값으로 된 Mapping이어야 합니다.")
    unexpected = set(filters) - ALLOWED_FILTERS
    if unexpected:
        raise ValueError("지원하지 않는 추천 필터: " + ", ".join(sorted(unexpected)))
    validated = {}
    for name, column in NUMERIC_FILTERS.items():
        if name in filters:
            value = _positive_number(
                filters[name], name, allow_zero=name in {"min_storage"}
            )
            validated[name] = value
    if (
        "screen_min" in validated
        and "screen_max" in validated
        and validated["screen_min"] > validated["screen_max"]
    ):
        raise ValueError("screen_min은 screen_max보다 클 수 없습니다.")

    for name, column in FILTER_COLUMNS.items():
        if name not in filters:
            continue
        value = _normalize_touch(filters[name]) if name == "touch" else features.normalize_text(filters[name])
        if value is None:
            raise ValueError(f"{name} 필터는 비어 있을 수 없습니다.")
        known_values = {
            features.normalize_text(item)
            for item in catalog[column].dropna().unique().tolist()
        }
        if value not in known_values:
            raise ValueError(
                f"{name} 필터 값 {value!r}은 개발 데이터 카탈로그에 없습니다."
            )
        validated[name] = value
    return validated


def _load_saved_catalog() -> pd.DataFrame:
    if not CATALOG_PATH.is_file():
        return build_recommendation_catalog()
    if not METADATA_PATH.is_file():
        raise ValueError(
            "기존 추천 카탈로그에 대응하는 생성 메타데이터가 없어 안전하게 읽을 수 없습니다."
        )
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8-sig"))
    if metadata.get("status") != "completed":
        raise ValueError("추천 카탈로그 생성 메타데이터가 완료 상태가 아닙니다.")
    output_hashes = metadata.get("output_sha256", {})
    expected_catalog_hash = output_hashes.get(
        "models/recommendation_catalog.csv"
    )
    if expected_catalog_hash != uncertainty_service.sha256_file(CATALOG_PATH):
        raise ValueError("추천 카탈로그 파일 지문이 메타데이터와 다릅니다.")
    expected_sources = metadata.get("source_sha256")
    if not isinstance(expected_sources, dict):
        raise ValueError("추천 카탈로그 메타데이터에 입력 지문이 없습니다.")
    current_sources = catalog_source_hashes()
    if expected_sources != current_sources:
        raise ValueError(
            "추천 카탈로그 입력 데이터 또는 코드가 변경되어 다시 검증해야 합니다."
        )
    return pd.read_csv(CATALOG_PATH, encoding="utf-8-sig")


def recommend_laptops(
    max_budget: object,
    *,
    filters: Mapping[str, object] | None = None,
    limit: int = 10,
    catalog: pd.DataFrame | None = None,
) -> dict:
    """필수 예산과 선택한 모든 하드 필터를 충족하는 gaming 사양을 정렬합니다."""
    budget = _positive_number(max_budget, "max_budget")
    if isinstance(limit, (bool, np.bool_)) or not isinstance(limit, (int, np.integer)):
        raise ValueError("limit은 양의 정수여야 합니다.")
    if limit <= 0:
        raise ValueError("limit은 양의 정수여야 합니다.")
    source = catalog.copy() if catalog is not None else _load_saved_catalog()
    required_columns = {
        "specification_key",
        "observed_price_median",
        "oof_value_percentage_median",
        "source_observation_count",
        "oof_observation_count",
    }
    if not required_columns.issubset(source.columns):
        raise ValueError("추천 카탈로그의 필수 열이 없습니다.")
    validated = _validate_filters(source, filters)
    selected = source[
        pd.to_numeric(source["observed_price_median"], errors="coerce") <= budget
    ].copy()
    mask = pd.Series(True, index=selected.index)
    for name, column in NUMERIC_FILTERS.items():
        if name not in validated:
            continue
        threshold = validated[name]
        values = pd.to_numeric(selected[column], errors="coerce")
        if name == "min_ram":
            mask &= values >= threshold
        elif name == "min_storage":
            mask &= values >= threshold
        elif name == "screen_min":
            mask &= values >= threshold
        else:
            mask &= values <= threshold
    for name, column in FILTER_COLUMNS.items():
        if name in validated:
            values = selected[column].map(features.normalize_text)
            mask &= values.eq(validated[name])
    selected = selected.loc[mask]
    selected = selected.sort_values(
        [RANKING_COLUMN, "observed_price_median", "specification_key"],
        ascending=[False, True, True],
        kind="stable",
    ).head(int(limit))

    if selected.empty:
        message = (
            "필수 예산과 지정한 모든 사양 조건을 만족하는 개발 데이터 관측 사례가 없습니다. "
            "조건은 자동 완화하지 않았습니다."
        )
    else:
        message = (
            "결과는 개발 데이터의 과거 또는 시점 미확인 관측 사례입니다. "
            "현재 판매 상품, 실제 SKU 동일성, 구매 안전성 또는 성능 순위를 보장하지 않습니다."
        )
    return {
        "required_conditions": {
            "max_budget": budget,
            "budget_basis": "observed_price_median in original dataset units",
        },
        "optional_hard_filters": validated,
        "count": int(len(selected)),
        "recommendations": selected.to_dict(orient="records"),
        "message_ko": message,
        "ranking_basis": (
            "OOF 관측 행별 가격 경쟁력 비율의 사양 그룹 중앙값 내림차순, "
            "관측 가격 중앙값 오름차순, 사양 키 오름차순"
        ),
        "price_unit": "원본 데이터 단위 (통화 미확인)",
        "is_current_market_listing": False,
        "sku_identity_verified": False,
    }
