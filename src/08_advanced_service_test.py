"""게이밍 개발 데이터 전체와 경계 입력으로 예측 서비스의 강건성을 점검합니다."""

import hashlib
import json
import os
import platform
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

import price_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_CSV = PROJECT_ROOT / "data" / "processed" / "development.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "laptopworth_model.joblib"
REPORT_PATH = PROJECT_ROOT / "results" / "advanced_service_test_report.txt"
VALIDATION_CSV = PROJECT_ROOT / "results" / "service_validation_results.csv"
EDGE_CASE_CSV = PROJECT_ROOT / "results" / "service_edge_case_results.csv"
COVERAGE_CSV = PROJECT_ROOT / "results" / "gaming_input_coverage.csv"
PERFORMANCE_JSON = PROJECT_ROOT / "results" / "service_performance.json"

EXPECTED_DEVELOPMENT_ROWS = 1736
EXPECTED_GAMING_ROWS = 450
RARE_CATEGORY_LIMIT = 5
FEATURE_TOLERANCE = 1e-10
PREDICTION_TOLERANCE = 1e-10
WRITE_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 1.0
SINGLE_REPEAT_COUNT = 25
CACHED_LOAD_REPEAT_COUNT = 50

CATEGORICAL_COVERAGE_COLUMNS = [
    "Brand",
    "Model",
    "Status",
    "Storage type",
    "Touch",
    "cpu_family",
    "cpu_model",
    "cpu_generation",
    "cpu_suffix",
    "gpu_model",
    "gpu_family",
    "gpu_generation",
]
COVERAGE_COLUMNS = [
    "section",
    "population",
    "field",
    "value",
    "row_count",
    "percent",
    "details_json",
]
VALIDATION_COLUMNS = [
    "development_row_number",
    "input_restored",
    "feature_mismatch_count",
    "feature_mismatches",
    "max_numeric_feature_difference",
    "direct_ridge_prediction",
    "service_ridge_prediction",
    "ridge_prediction_difference",
    "direct_gradient_boosting_prediction",
    "service_gradient_boosting_prediction",
    "gradient_boosting_prediction_difference",
    "direct_final_prediction",
    "service_final_prediction",
    "final_prediction_difference",
    "single_batch_prediction_difference",
    "prediction_status",
    "is_valid_price",
    "prediction_warning_codes",
    "failure_reasons",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_atomically(path: Path, writer) -> None:
    """완성한 임시 파일을 교체하고 OneDrive 권한 오류는 재시도합니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(WRITE_ATTEMPTS):
        temporary_path = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.stem}.",
                suffix=".tmp",
                dir=path.parent,
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            writer(temporary_path)
            os.replace(temporary_path, path)
            return
        except PermissionError:
            if attempt + 1 == WRITE_ATTEMPTS:
                raise
            time.sleep(RETRY_DELAY_SECONDS * (attempt + 1))
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def write_csv(path: Path, dataframe: pd.DataFrame) -> None:
    write_atomically(
        path,
        lambda temporary_path: dataframe.to_csv(
            temporary_path,
            index=False,
            encoding="utf-8-sig",
        ),
    )


def write_json(path: Path, value: dict) -> None:
    write_atomically(
        path,
        lambda temporary_path: temporary_path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8-sig",
        ),
    )


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)


def value_equal(left: object, right: object) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    if isinstance(left, (bool, np.bool_)) or isinstance(
        right, (bool, np.bool_)
    ):
        return isinstance(left, (bool, np.bool_)) and isinstance(
            right, (bool, np.bool_)
        ) and bool(left) == bool(right)
    try:
        left_number = float(left)
        right_number = float(right)
    except (TypeError, ValueError):
        return str(left) == str(right)
    if np.isfinite(left_number) and np.isfinite(right_number):
        return bool(
            np.isclose(
                left_number,
                right_number,
                rtol=0.0,
                atol=FEATURE_TOLERANCE,
            )
        )
    return bool(np.isnan(left_number) and np.isnan(right_number))


def compare_feature_rows(
    service_features: pd.DataFrame,
    source_features: pd.Series,
) -> tuple[list[str], float]:
    mismatches = []
    max_numeric_difference = 0.0
    for column in price_service.MODEL_INPUT_COLUMNS:
        actual = service_features[column]
        expected = source_features[column]
        if value_equal(actual, expected):
            continue
        mismatches.append(column)
        if column in price_service.NUMERIC_COLUMNS:
            try:
                difference = abs(float(actual) - float(expected))
                if np.isfinite(difference):
                    max_numeric_difference = max(
                        max_numeric_difference, difference
                    )
            except (TypeError, ValueError):
                pass
    return mismatches, max_numeric_difference


def row_to_user_input(row: pd.Series) -> dict[str, object]:
    """전처리된 행에서 원본 모델 입력에 필요한 사용자 입력만 만듭니다."""
    return {
        "Brand": row["Brand"],
        "Model": row["Model"],
        "CPU": price_service.cpu_input_from_features(
            row["cpu_family"], row["cpu_model"]
        ),
        "GPU": row["gpu_model"],
        "RAM": row["RAM"],
        "Storage": row["Storage"],
        "Storage type": row["Storage type"],
        "Screen": row["Screen"],
        "Touch": row["Touch"],
        "Status": row["Status"],
    }


def _record_from_direct_predictions(
    row_number: int,
    direct_ridge: float,
    direct_gradient_boosting: float,
    direct_final: float,
) -> dict:
    return {
        "development_row_number": row_number,
        "input_restored": False,
        "feature_mismatch_count": np.nan,
        "feature_mismatches": "",
        "max_numeric_feature_difference": np.nan,
        "direct_ridge_prediction": float(direct_ridge),
        "service_ridge_prediction": np.nan,
        "ridge_prediction_difference": np.nan,
        "direct_gradient_boosting_prediction": float(
            direct_gradient_boosting
        ),
        "service_gradient_boosting_prediction": np.nan,
        "gradient_boosting_prediction_difference": np.nan,
        "direct_final_prediction": float(direct_final),
        "service_final_prediction": np.nan,
        "final_prediction_difference": np.nan,
        "single_batch_prediction_difference": np.nan,
        "prediction_status": "not_restored",
        "is_valid_price": False,
        "prediction_warning_codes": "",
        "failure_reasons": "",
    }


def _add_failure(record: dict, reason: str) -> None:
    previous = record["failure_reasons"]
    record["failure_reasons"] = (
        f"{previous} | {reason}" if previous else reason
    )


def _run_input_case(
    name: str,
    user_input: object,
    expected: str,
    *,
    warning_codes: set[str] | None = None,
    predict: bool = False,
) -> dict:
    try:
        if predict:
            result = price_service.predict_laptop(
                user_input,
                include_diagnostics=True,
            )
            warnings_found = result["warnings"]
        else:
            _, warnings_found = (
                price_service.user_input_to_model_features_with_warnings(
                    user_input
                )
            )
            result = None
    except (TypeError, ValueError) as error:
        actual = "error"
        passed = expected == "error"
        return {
            "case_name": name,
            "expected_behavior": expected,
            "actual_behavior": actual,
            "passed": passed,
            "warning_codes": "",
            "error_message": str(error),
        }

    codes = {warning["code"] for warning in warnings_found}
    if expected == "error":
        passed = False
        actual = "accepted"
    elif expected == "accepted":
        passed = True
        actual = "accepted"
    else:
        requested_codes = warning_codes or set()
        passed = requested_codes.issubset(codes)
        actual = "accepted_with_warnings"
    if result is not None and result["predicted_price"] <= 0:
        if result["prediction_status"] != "invalid_price":
            passed = False
    return {
        "case_name": name,
        "expected_behavior": expected,
        "actual_behavior": actual,
        "passed": bool(passed),
        "warning_codes": ";".join(sorted(codes)),
        "error_message": "",
    }


def find_unobserved_known_combination(
    base_input: dict[str, object],
    input_options: dict,
) -> dict[str, object] | None:
    """모든 값은 학습 범위 안에 두고 전체 조합만 미관측인 입력을 찾습니다."""
    accepted_warning = {"UNOBSERVED_SPECIFICATION_COMBINATION"}
    for column in price_service.NUMERIC_COLUMNS:
        for value in input_options["numeric_options"][column]:
            candidate = dict(base_input)
            candidate[column] = value
            try:
                _, records = (
                    price_service.user_input_to_model_features_with_warnings(
                        candidate
                    )
                )
            except (TypeError, ValueError):
                continue
            codes = {record["code"] for record in records}
            unexpected = codes - accepted_warning - {
                "STORAGE_ZERO_SEMANTICS_UNKNOWN"
            }
            if "UNOBSERVED_SPECIFICATION_COMBINATION" in codes and not unexpected:
                return candidate
    return None


def run_edge_cases(
    base_input: dict[str, object],
    input_options: dict,
) -> list[dict]:
    cases = []

    def add(
        name: str,
        value: object,
        expected: str,
        warning_codes: set[str] | None = None,
        predict: bool = False,
    ) -> None:
        cases.append(
            _run_input_case(
                name,
                value,
                expected,
                warning_codes=warning_codes,
                predict=predict,
            )
        )

    for value, label in (
        (0, "0"),
        (-1, "negative"),
        ("not-a-number", "string"),
        (True, "bool"),
        (float("nan"), "NaN"),
        (float("inf"), "infinity"),
    ):
        candidate = dict(base_input)
        candidate["RAM"] = value
        add(f"RAM_{label}", candidate, "error")

    zero_storage = dict(base_input)
    zero_storage["Storage"] = 0
    add(
        "Storage_zero",
        zero_storage,
        "warning",
        {"STORAGE_ZERO_SEMANTICS_UNKNOWN"},
    )
    negative_storage = dict(base_input)
    negative_storage["Storage"] = -1
    add("Storage_negative", negative_storage, "error")
    large_storage = dict(base_input)
    large_storage["Storage"] = 1_000_000_000_000.0
    add(
        "Storage_very_large",
        large_storage,
        "warning",
        {"OUTSIDE_TRAINING_RANGE"},
        predict=True,
    )

    for value, label in ((0, "zero"), (-1, "negative")):
        candidate = dict(base_input)
        candidate["Screen"] = value
        add(f"Screen_{label}", candidate, "error")
    outside_screen = dict(base_input)
    outside_screen["Screen"] = 1000
    add(
        "Screen_outside_training_range",
        outside_screen,
        "warning",
        {"OUTSIDE_TRAINING_RANGE"},
    )

    for value, label in (
        ((None, None), "missing"),
        (("", ""), "empty"),
        (("Unknown", "Unknown"), "unknown"),
    ):
        candidate = dict(base_input)
        candidate["CPU"], candidate["GPU"] = value
        add(
            f"CPU_GPU_{label}",
            candidate,
            "warning",
            {"CPU_FEATURE_UNKNOWN", "GPU_FEATURE_UNKNOWN"},
        )

    unseen_hardware = dict(base_input)
    unseen_hardware["CPU"] = "Intel Core i9 99999ZZ"
    unseen_hardware["GPU"] = "RTX 9999"
    add(
        "CPU_GPU_unseen_categories",
        unseen_hardware,
        "warning",
        {"UNSEEN_CATEGORY", "UNOBSERVED_SPECIFICATION_COMBINATION"},
    )

    wrong_product = dict(base_input)
    wrong_product["Brand"] = "asus"
    wrong_product["Model"] = "blade"
    add("Brand_model_invalid_pair", wrong_product, "error")

    unobserved = find_unobserved_known_combination(base_input, input_options)
    if unobserved is None:
        cases.append(
            {
                "case_name": "Known_categories_unobserved_combination",
                "expected_behavior": "warning",
                "actual_behavior": "case_not_constructed",
                "passed": False,
                "warning_codes": "",
                "error_message": (
                    "학습 범위 내의 미관측 조합 입력을 구성하지 못했습니다."
                ),
            }
        )
    else:
        add(
            "Known_categories_unobserved_combination",
            unobserved,
            "warning",
            {"UNOBSERVED_SPECIFICATION_COMBINATION"},
        )

    missing_required = dict(base_input)
    del missing_required["Touch"]
    add("Required_field_missing", missing_required, "error")
    extra_field = dict(base_input)
    extra_field["Unexpected"] = "value"
    add("Unexpected_field", extra_field, "error")
    target_field = dict(base_input)
    target_field["Final Price"] = 1
    add("Target_field_forbidden", target_field, "error")

    normalized_case = dict(base_input)
    for column in ("Brand", "Model", "Status", "Storage type", "Touch"):
        normalized_case[column] = f"  {str(normalized_case[column]).upper()}  "
    for column in ("CPU", "GPU"):
        if normalized_case[column] is not None:
            normalized_case[column] = f"  {str(normalized_case[column]).upper()}  "
    base_result = price_service.predict_laptop(
        base_input, include_diagnostics=True
    )
    normalized_result = price_service.predict_laptop(
        normalized_case, include_diagnostics=True
    )
    normalization_equal = all(
        np.isclose(
            base_result[column],
            normalized_result[column],
            rtol=0.0,
            atol=PREDICTION_TOLERANCE,
        )
        for column in (
            "ridge_prediction",
            "gradient_boosting_prediction",
            "predicted_price",
        )
    )
    cases.append(
        {
            "case_name": "Case_and_whitespace_normalization",
            "expected_behavior": "accepted_same_prediction",
            "actual_behavior": (
                "accepted_same_prediction"
                if normalization_equal
                else "prediction_changed"
            ),
            "passed": bool(normalization_equal),
            "warning_codes": ";".join(
                sorted(
                    {
                        warning["code"]
                        for warning in normalized_result["warnings"]
                    }
                )
            ),
            "error_message": "",
        }
    )

    empty_batch_passed = False
    try:
        price_service.predict_laptops([], include_diagnostics=True)
    except ValueError as error:
        empty_batch_passed = "입력" in str(error)
        empty_batch_error = str(error)
    else:
        empty_batch_error = "빈 일괄 요청이 거부되지 않았습니다."
    cases.append(
        {
            "case_name": "Empty_batch",
            "expected_behavior": "error",
            "actual_behavior": "error" if empty_batch_passed else "accepted",
            "passed": empty_batch_passed,
            "warning_codes": "",
            "error_message": empty_batch_error,
        }
    )

    invalid_in_batch = dict(base_input)
    invalid_in_batch["RAM"] = -1
    partial_batch_passed = False
    try:
        price_service.predict_laptops(
            [base_input, invalid_in_batch],
            include_diagnostics=True,
        )
    except ValueError as error:
        partial_batch_passed = "2번째" in str(error)
        partial_batch_error = str(error)
    else:
        partial_batch_error = "잘못된 항목이 포함된 일괄 요청이 거부되지 않았습니다."
    cases.append(
        {
            "case_name": "Batch_with_one_invalid_item",
            "expected_behavior": "whole_batch_error_with_row_number",
            "actual_behavior": "error" if partial_batch_passed else "accepted",
            "passed": partial_batch_passed,
            "warning_codes": "",
            "error_message": partial_batch_error,
        }
    )

    negative_status, negative_valid, negative_warnings = (
        price_service._prediction_warning_records(-12.5, [])
    )
    negative_guard_passed = (
        negative_status == "invalid_price"
        and not negative_valid
        and negative_warnings[-1]["code"] == "NON_POSITIVE_PREDICTION"
        and negative_warnings[-1]["details"]["raw_prediction"] == -12.5
    )
    cases.append(
        {
            "case_name": "Non_positive_prediction_not_presented_as_price",
            "expected_behavior": "invalid_price_warning_without_clamping",
            "actual_behavior": negative_status,
            "passed": negative_guard_passed,
            "warning_codes": ";".join(
                warning["code"] for warning in negative_warnings
            ),
            "error_message": "",
        }
    )
    return cases


def _display_value(value: object) -> str:
    if pd.isna(value):
        return "(missing)"
    return str(value)


def append_value_distribution(
    output: list[dict],
    data: pd.DataFrame,
    population: str,
    field: str,
    *,
    section: str = "value_distribution",
) -> None:
    counts = Counter(_display_value(value) for value in data[field].tolist())
    denominator = len(data)
    for value, count in sorted(counts.items(), key=lambda item: item[0].casefold()):
        output.append(
            {
                "section": section,
                "population": population,
                "field": field,
                "value": value,
                "row_count": count,
                "percent": count * 100.0 / denominator if denominator else 0.0,
                "details_json": "",
            }
        )


def append_group_counts(
    output: list[dict],
    data: pd.DataFrame,
    population: str,
    fields: list[str],
    section: str,
) -> None:
    counts = Counter(
        tuple(_display_value(value) for value in row)
        for row in data[fields].itertuples(index=False, name=None)
    )
    denominator = len(data)
    for key, count in sorted(counts.items(), key=lambda item: item[0]):
        details = dict(zip(fields, key))
        output.append(
            {
                "section": section,
                "population": population,
                "field": "+".join(fields),
                "value": " | ".join(key),
                "row_count": count,
                "percent": count * 100.0 / denominator if denominator else 0.0,
                "details_json": json_text(details),
            }
        )


def make_coverage_report(development: pd.DataFrame) -> pd.DataFrame:
    gaming_mask = price_service._boolean_mask(development["is_gaming"])
    populations = [
        ("all_development", development),
        ("gaming_development", development.loc[gaming_mask]),
    ]
    output = []

    for population, data in populations:
        for column in [
            "Brand",
            "Model",
            *CATEGORICAL_COVERAGE_COLUMNS[2:],
            *price_service.NUMERIC_COLUMNS,
        ]:
            append_value_distribution(output, data, population, column)
        append_group_counts(
            output,
            data,
            population,
            ["Brand", "Model"],
            "brand_product_family_count",
        )
        append_group_counts(
            output,
            data,
            population,
            ["cpu_family", "cpu_model", "cpu_generation"],
            "cpu_count",
        )
        append_group_counts(
            output,
            data,
            population,
            ["gpu_model", "gpu_family", "gpu_generation"],
            "gpu_count",
        )
        append_group_counts(
            output,
            data,
            population,
            ["Brand", "Model", "cpu_model", "gpu_model"],
            "observed_brand_product_cpu_gpu_combination",
        )

        for column in CATEGORICAL_COVERAGE_COLUMNS:
            values = data[column]
            missing_count = int(values.isna().sum())
            unknown_count = int(
                values.astype("string").str.strip().str.casefold().eq("unknown").sum()
            )
            for kind, count in (
                ("missing", missing_count),
                ("Unknown", unknown_count),
            ):
                output.append(
                    {
                        "section": "missing_and_unknown",
                        "population": population,
                        "field": column,
                        "value": kind,
                        "row_count": count,
                        "percent": (
                            count * 100.0 / len(data) if len(data) else 0.0
                        ),
                        "details_json": "",
                    }
                )

            counts = Counter(
                _display_value(value) for value in values.tolist()
            )
            for value, count in counts.items():
                if count <= RARE_CATEGORY_LIMIT:
                    output.append(
                        {
                            "section": "rare_category",
                            "population": population,
                            "field": column,
                            "value": value,
                            "row_count": count,
                            "percent": (
                                count * 100.0 / len(data) if len(data) else 0.0
                            ),
                            "details_json": json_text(
                                {"rare_category_limit": RARE_CATEGORY_LIMIT}
                            ),
                        }
                    )

    for population, data in populations:
        storage = pd.to_numeric(data["Storage"], errors="coerce")
        zero_rows = data.loc[storage.eq(0)]
        output.append(
            {
                "section": "storage_zero_summary",
                "population": population,
                "field": "Storage",
                "value": "0",
                "row_count": len(zero_rows),
                "percent": (
                    len(zero_rows) * 100.0 / len(data) if len(data) else 0.0
                ),
                "details_json": json_text(
                    {"meaning": "unknown; not interpreted or changed"}
                ),
            }
        )
        if not zero_rows.empty:
            append_group_counts(
                output,
                zero_rows,
                population,
                ["Brand", "Model", "cpu_family", "gpu_model", "RAM", "Screen"],
                "storage_zero_characteristics",
            )

    option_fields = [
        *CATEGORICAL_COVERAGE_COLUMNS,
        *price_service.NUMERIC_COLUMNS,
    ]
    all_data = populations[0][1]
    gaming_data = populations[1][1]
    for field in option_fields:
        all_values = {_display_value(value) for value in all_data[field].tolist()}
        gaming_values = {
            _display_value(value) for value in gaming_data[field].tolist()
        }
        all_counts = Counter(
            _display_value(value) for value in all_data[field].tolist()
        )
        for value in sorted(all_values - gaming_values, key=str.casefold):
            output.append(
                {
                    "section": "options_in_all_but_not_gaming",
                    "population": "all_only",
                    "field": field,
                    "value": value,
                    "row_count": all_counts[value],
                    "percent": (
                        all_counts[value] * 100.0 / len(all_data)
                        if len(all_data)
                        else 0.0
                    ),
                    "details_json": "",
                }
            )

    def pair_counter(data: pd.DataFrame) -> Counter:
        return Counter(
            tuple(_display_value(value) for value in row)
            for row in data[["Brand", "Model"]].itertuples(
                index=False, name=None
            )
        )

    all_pairs = pair_counter(all_data)
    gaming_pairs = pair_counter(gaming_data)
    for pair, count in sorted(
        (all_pairs - gaming_pairs).items(),
        key=lambda item: item[0],
    ):
        output.append(
            {
                "section": "product_pairs_in_all_but_not_gaming",
                "population": "all_only",
                "field": "Brand+Model",
                "value": " | ".join(pair),
                "row_count": count,
                "percent": count * 100.0 / len(all_data),
                "details_json": json_text(
                    {"brand": pair[0], "model": pair[1]}
                ),
            }
        )

    return pd.DataFrame(output, columns=COVERAGE_COLUMNS)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def main() -> None:
    if not DEVELOPMENT_CSV.is_file():
        raise FileNotFoundError(f"개발 데이터를 찾을 수 없습니다: {DEVELOPMENT_CSV}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"최종 모델 파일이 없습니다: {MODEL_PATH}")

    model_hash_before = sha256_file(MODEL_PATH)
    model_load_started = time.perf_counter()
    artifact = price_service.load_model()
    first_model_load_seconds = time.perf_counter() - model_load_started
    cached_load_times = []
    for _ in range(CACHED_LOAD_REPEAT_COUNT):
        started = time.perf_counter()
        if price_service.load_model() is not artifact:
            raise AssertionError("모델 캐시가 동일 객체를 반환하지 않았습니다.")
        cached_load_times.append(time.perf_counter() - started)

    development = pd.read_csv(DEVELOPMENT_CSV, encoding="utf-8-sig")
    if len(development) != EXPECTED_DEVELOPMENT_ROWS:
        raise ValueError(
            f"예상한 개발 데이터는 {EXPECTED_DEVELOPMENT_ROWS}행이지만 "
            f"{len(development)}행입니다."
        )
    gaming_mask = price_service._boolean_mask(development["is_gaming"])
    gaming = development.loc[gaming_mask].copy()
    if len(gaming) != EXPECTED_GAMING_ROWS:
        raise ValueError(
            f"예상한 게이밍 개발 행은 {EXPECTED_GAMING_ROWS}개지만 "
            f"{len(gaming)}개입니다."
        )

    input_options = price_service.load_input_options()
    gaming_options = price_service.save_gaming_input_options(development)
    price_service.load_gaming_input_options.cache_clear()
    gaming_options = price_service.load_gaming_input_options()
    observed_combo_keys = {
        record["combination_key"]
        for record in gaming_options["observed_combinations"]
    }
    if not observed_combo_keys:
        raise ValueError("실제 게이밍 사양 조합 정보가 비어 있습니다.")

    original_model_features = gaming[price_service.MODEL_INPUT_COLUMNS].copy()
    for column in price_service.NUMERIC_COLUMNS:
        original_model_features[column] = pd.to_numeric(
            original_model_features[column], errors="coerce"
        )

    direct_started = time.perf_counter()
    direct_ridge = artifact["ridge_pipeline"].predict(original_model_features)
    direct_gradient_boosting = artifact[
        "gradient_boosting_pipeline"
    ].predict(original_model_features)
    direct_final = (
        artifact["weights"]["ridge"] * direct_ridge
        + artifact["weights"]["gradient_boosting"] * direct_gradient_boosting
    )
    direct_pipeline_batch_seconds = time.perf_counter() - direct_started

    validation_records = [
        _record_from_direct_predictions(
            int(index) + 1,
            direct_ridge[position],
            direct_gradient_boosting[position],
            direct_final[position],
        )
        for position, index in enumerate(gaming.index)
    ]
    user_inputs = []
    restorable_positions = []
    service_feature_rows = {}
    for position, (_, source_row) in enumerate(gaming.iterrows()):
        record = validation_records[position]
        try:
            user_input = row_to_user_input(source_row)
            model_features, _ = (
                price_service.user_input_to_model_features_with_warnings(
                    user_input
                )
            )
        except (TypeError, ValueError, KeyError) as error:
            _add_failure(record, f"입력 복원 실패: {type(error).__name__}: {error}")
            continue

        mismatches, max_difference = compare_feature_rows(
            model_features.iloc[0],
            source_row,
        )
        record["input_restored"] = True
        record["feature_mismatch_count"] = len(mismatches)
        record["feature_mismatches"] = ";".join(mismatches)
        record["max_numeric_feature_difference"] = max_difference
        if mismatches:
            _add_failure(record, "모델 입력 특성 불일치: " + ", ".join(mismatches))

        user_inputs.append(user_input)
        restorable_positions.append(position)
        service_feature_rows[position] = model_features

    batch_results = pd.DataFrame()
    batch_elapsed = None
    repeat_batch_elapsed = None
    batch_error = None
    if user_inputs:
        try:
            batch_started = time.perf_counter()
            batch_results = price_service.predict_laptops(
                user_inputs,
                include_diagnostics=True,
            )
            batch_elapsed = time.perf_counter() - batch_started
            repeat_started = time.perf_counter()
            repeated_batch = price_service.predict_laptops(
                user_inputs,
                include_diagnostics=True,
            )
            repeat_batch_elapsed = time.perf_counter() - repeat_started
            for column in (
                "ridge_prediction",
                "gradient_boosting_prediction",
                "predicted_price",
            ):
                np.testing.assert_allclose(
                    batch_results[column].to_numpy(dtype=float),
                    repeated_batch[column].to_numpy(dtype=float),
                    rtol=0.0,
                    atol=PREDICTION_TOLERANCE,
                )
        except (TypeError, ValueError, AssertionError, RuntimeError) as error:
            batch_error = f"{type(error).__name__}: {error}"
            batch_elapsed = (
                time.perf_counter() - batch_started
                if "batch_started" in locals()
                else None
            )

    single_prediction_times = []
    if batch_error is None and user_inputs:
        for batch_position, original_position in enumerate(restorable_positions):
            record = validation_records[original_position]
            user_input = user_inputs[batch_position]
            started = time.perf_counter()
            try:
                single = price_service.predict_laptop(
                    user_input,
                    include_diagnostics=True,
                )
            except (TypeError, ValueError, RuntimeError) as error:
                _add_failure(
                    record,
                    f"단일 예측 실패: {type(error).__name__}: {error}",
                )
                continue
            single_prediction_times.append(time.perf_counter() - started)

            batch_row = batch_results.iloc[batch_position]
            differences = []
            for key, column in (
                ("ridge_prediction", "ridge_prediction"),
                ("gradient_boosting_prediction", "gradient_boosting_prediction"),
                ("predicted_price", "predicted_price"),
            ):
                difference = abs(float(single[key]) - float(batch_row[column]))
                differences.append(difference)
                if difference > PREDICTION_TOLERANCE:
                    _add_failure(
                        record,
                        f"단일·일괄 {key} 차이가 허용값을 초과했습니다.",
                    )
            record["single_batch_prediction_difference"] = max(differences)

            direct_values = {
                "ridge_prediction": float(direct_ridge[original_position]),
                "gradient_boosting_prediction": float(
                    direct_gradient_boosting[original_position]
                ),
                "predicted_price": float(direct_final[original_position]),
            }
            for key, direct_value, service_column, difference_column in (
                (
                    "ridge_prediction",
                    direct_values["ridge_prediction"],
                    "ridge_prediction",
                    "ridge_prediction_difference",
                ),
                (
                    "gradient_boosting_prediction",
                    direct_values["gradient_boosting_prediction"],
                    "gradient_boosting_prediction",
                    "gradient_boosting_prediction_difference",
                ),
                (
                    "predicted_price",
                    direct_values["predicted_price"],
                    "predicted_price",
                    "final_prediction_difference",
                ),
            ):
                service_value = float(batch_row[service_column])
                difference = abs(service_value - direct_value)
                record[
                    "service_ridge_prediction"
                    if key == "ridge_prediction"
                    else (
                        "service_gradient_boosting_prediction"
                        if key == "gradient_boosting_prediction"
                        else "service_final_prediction"
                    )
                ] = service_value
                record[difference_column] = difference
                if difference > PREDICTION_TOLERANCE:
                    _add_failure(
                        record,
                        f"직접 Pipeline과 서비스 {key} 예측이 다릅니다.",
                    )

            warning_codes = [
                warning["code"] for warning in batch_row["warnings"]
            ]
            record["prediction_warning_codes"] = ";".join(
                sorted(set(warning_codes))
            )
            record["prediction_status"] = batch_row["prediction_status"]
            record["is_valid_price"] = bool(batch_row["is_valid_price"])
            if not np.isfinite(
                [
                    record["service_ridge_prediction"],
                    record["service_gradient_boosting_prediction"],
                    record["service_final_prediction"],
                ]
            ).all():
                _add_failure(record, "예측값이 유한하지 않습니다.")
            if not record["is_valid_price"]:
                _add_failure(
                    record,
                    "최종 예측값이 0 이하이므로 정상 가격으로 사용할 수 없습니다.",
                )
    elif batch_error:
        for position in restorable_positions:
            _add_failure(
                validation_records[position],
                "일괄 예측 실패: " + batch_error,
            )

    for record in validation_records:
        record["passed"] = not bool(record["failure_reasons"])
    validation_frame = pd.DataFrame(
        validation_records,
        columns=VALIDATION_COLUMNS + ["passed"],
    )

    edge_base = (
        user_inputs[0]
        if user_inputs
        else row_to_user_input(gaming.iloc[0])
    )
    edge_results = run_edge_cases(edge_base, input_options)
    edge_frame = pd.DataFrame(edge_results)
    coverage_frame = make_coverage_report(development)

    repeated_single_times = []
    repeated_single_consistent = True
    repeated_single_reference = price_service.predict_laptop(
        edge_base,
        include_diagnostics=True,
    )
    for _ in range(SINGLE_REPEAT_COUNT):
        started = time.perf_counter()
        repeated_single = price_service.predict_laptop(
            edge_base,
            include_diagnostics=True,
        )
        repeated_single_times.append(time.perf_counter() - started)
        for column in (
            "ridge_prediction",
            "gradient_boosting_prediction",
            "predicted_price",
        ):
            if not np.isclose(
                repeated_single[column],
                repeated_single_reference[column],
                rtol=0.0,
                atol=PREDICTION_TOLERANCE,
            ):
                repeated_single_consistent = False

    model_hash_after = sha256_file(MODEL_PATH)
    if model_hash_before != model_hash_after:
        raise AssertionError("심화 검사 중 최종 Joblib 모델이 변경됐습니다.")

    passed_rows = int(validation_frame["passed"].sum())
    failed_rows = int(len(validation_frame) - passed_rows)
    unrestorable_rows = int((~validation_frame["input_restored"]).sum())
    feature_mismatch_rows = int(
        validation_frame["feature_mismatch_count"].fillna(0).gt(0).sum()
    )
    numeric_differences = validation_frame[
        "max_numeric_feature_difference"
    ].dropna()
    max_feature_difference = (
        float(numeric_differences.max()) if not numeric_differences.empty else 0.0
    )
    prediction_difference_columns = [
        "ridge_prediction_difference",
        "gradient_boosting_prediction_difference",
        "final_prediction_difference",
        "single_batch_prediction_difference",
    ]
    prediction_differences = validation_frame[
        prediction_difference_columns
    ].to_numpy(dtype=float)
    finite_prediction_differences = prediction_differences[
        np.isfinite(prediction_differences)
    ]
    max_prediction_difference = (
        float(finite_prediction_differences.max())
        if finite_prediction_differences.size
        else None
    )

    gaming_options = price_service.save_gaming_input_options(development)
    price_service.load_gaming_input_options.cache_clear()
    performance = {
        "created_at": datetime.now().astimezone().isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "model_load": {
            "first_load_seconds": first_model_load_seconds,
            "cached_load_repeats": CACHED_LOAD_REPEAT_COUNT,
            "cached_load_median_seconds": float(median(cached_load_times)),
            "cached_load_p95_seconds": percentile(cached_load_times, 95),
        },
        "prediction": {
            "direct_pipeline_batch_seconds": direct_pipeline_batch_seconds,
            "service_batch_rows": len(user_inputs),
            "service_batch_seconds": batch_elapsed,
            "repeat_batch_seconds": repeat_batch_elapsed,
            "single_prediction_calls": len(single_prediction_times),
            "single_prediction_median_seconds": (
                float(median(repeated_single_times))
                if repeated_single_times
                else None
            ),
            "single_prediction_p95_seconds": percentile(
                repeated_single_times, 95
            ),
            "single_prediction_repeats_same_input": SINGLE_REPEAT_COUNT,
            "single_prediction_repeat_consistent": repeated_single_consistent,
            "single_prediction_all_rows_median_seconds": (
                float(median(single_prediction_times))
                if single_prediction_times
                else None
            ),
            "single_prediction_all_rows_p95_seconds": percentile(
                single_prediction_times, 95
            ),
            "repeat_batch_consistent": batch_error is None,
            "batch_error": batch_error,
        },
        "model_sha256_before": model_hash_before,
        "model_sha256_after": model_hash_after,
        "model_unchanged": model_hash_before == model_hash_after,
        "note": (
            "처리 시간은 이 Windows/OneDrive 실행 환경의 측정값이며 "
            "다른 환경에서 달라질 수 있습니다."
        ),
    }

    write_csv(VALIDATION_CSV, validation_frame)
    write_csv(EDGE_CASE_CSV, edge_frame)
    write_csv(COVERAGE_CSV, coverage_frame)
    write_json(PERFORMANCE_JSON, performance)

    reasons = Counter()
    for record in validation_records:
        if record["failure_reasons"]:
            for reason in record["failure_reasons"].split(" | "):
                reasons[reason] += 1
    failed_edge_cases = int((~edge_frame["passed"].astype(bool)).sum())
    edge_passed = len(edge_frame) - failed_edge_cases
    unit_status = input_options["price_unit"]["status"]
    report_lines = [
        "LaptopWorth 가격 예측 서비스 심화 검사 보고서",
        "=" * 58,
        f"검사 시각: {datetime.now().astimezone().isoformat()}",
        f"개발 데이터 행 수: {len(development)}",
        f"게이밍 개발 행 수: {len(gaming)}",
        "독립 시험 데이터는 읽거나 사용하지 않았습니다.",
        "새 모델 학습·튜닝·성능 평가는 수행하지 않았습니다.",
        "",
        "전체 게이밍 행 입력 및 예측 일관성",
        f"- 전체 검사 행: {len(validation_frame)}",
        f"- 성공 행: {passed_rows}",
        f"- 실패 행: {failed_rows}",
        f"- 사용자 입력으로 복원하지 못한 행: {unrestorable_rows}",
        f"- 16개 특성 불일치 행: {feature_mismatch_rows}",
        f"- 개별 특성 수치 차이 최댓값: {max_feature_difference:.12g}",
        f"- 직접 Pipeline·서비스 예측 차이 최댓값: "
        f"{max_prediction_difference if max_prediction_difference is not None else 'N/A'}",
        "",
        "복원 제한 및 실패 원인",
        "- 전처리된 development.csv에는 원본 Laptop 열이 없어 CPU 원문 전체는 "
        "복원할 수 없습니다. 기존 cpu_family와 cpu_model로 만든 CPU 입력 예시를 "
        "사용하고, 16개 파생 입력이 일치하는지 검사했습니다.",
        "- gpu_model은 정규화되어 원본 대소문자는 복원할 수 없습니다.",
        "- Storage=0의 의미는 데이터에서 확인할 수 없어 해석하거나 변경하지 않았습니다.",
        *(
            [f"- {reason}: {count}행" for reason, count in reasons.most_common()]
            if reasons
            else ["- 전체 행에서 복원 실패 원인은 발견되지 않았습니다."]
        ),
        "",
        "경계값 및 예외 입력",
        f"- 통과: {edge_passed}/{len(edge_frame)}",
        f"- 실패: {failed_edge_cases}/{len(edge_frame)}",
        *[
            f"- 실패 사례: {row['case_name']} "
            f"(기대={row['expected_behavior']}, 실제={row['actual_behavior']}, "
            f"오류={row['error_message']})"
            for row in edge_results
            if not row["passed"]
        ],
        "",
        "입력 옵션 및 데이터 품질",
        f"- 전체 관측된 게이밍 전체 사양 조합: "
        f"{gaming_options['observed_combination_count']}",
        f"- 희소 범주 기준: {RARE_CATEGORY_LIMIT}개 이하",
        f"- 입력 옵션 가격 단위 상태: {unit_status}",
        "- 통화·단위를 기존 문서와 분석 결과에서 확인하지 못해 미확인으로 두었습니다.",
        "- 개별 옵션이 관측됐더라도 전체 조합이 관측된 것으로 간주하지 않습니다.",
        "- 전체/게이밍 표본 수, 값별 빈도, 결측·Unknown·희소 범주 및 "
        "Storage=0 특성은 gaming_input_coverage.csv에 기록했습니다.",
        "",
        "성능 및 모델 무결성",
        f"- 최초 모델 로딩 시간: {first_model_load_seconds:.6f}초",
        f"- 캐시 로딩 시간 중앙값: {performance['model_load']['cached_load_median_seconds']:.8f}초",
        f"- 단일 예측 시간 중앙값: "
        f"{performance['prediction']['single_prediction_median_seconds']}",
        f"- 단일 예측 시간 95백분위수: "
        f"{performance['prediction']['single_prediction_p95_seconds']}",
        f"- 동일 입력 단일 반복 횟수: {SINGLE_REPEAT_COUNT}",
        f"- 동일 입력 단일 예측 결과 일관성: "
        f"{repeated_single_consistent}",
        f"- 게이밍 전체 행별 단일 예측 시간 중앙값: "
        f"{performance['prediction']['single_prediction_all_rows_median_seconds']}",
        f"- 게이밍 전체 행별 단일 예측 시간 95백분위수: "
        f"{performance['prediction']['single_prediction_all_rows_p95_seconds']}",
        f"- 일괄 예측 행 수/시간: {len(user_inputs)} / {batch_elapsed}",
        f"- 모델 SHA-256 검사 전: {model_hash_before}",
        f"- 모델 SHA-256 검사 후: {model_hash_after}",
        f"- 모델 파일 변경 여부: {'아니오' if model_hash_before == model_hash_after else '예'}",
        "- 처리 시간은 실행 컴퓨터와 OneDrive 상태에 따라 달라집니다.",
        "",
        "저장 파일",
        f"- {VALIDATION_CSV.relative_to(PROJECT_ROOT)}",
        f"- {EDGE_CASE_CSV.relative_to(PROJECT_ROOT)}",
        f"- {COVERAGE_CSV.relative_to(PROJECT_ROOT)}",
        f"- {PERFORMANCE_JSON.relative_to(PROJECT_ROOT)}",
        f"- {price_service.GAMING_INPUT_OPTIONS_PATH.relative_to(PROJECT_ROOT)}",
        f"- {REPORT_PATH.relative_to(PROJECT_ROOT)}",
    ]
    report_text = "\n".join(report_lines) + "\n"
    write_atomically(
        REPORT_PATH,
        lambda temporary_path: temporary_path.write_text(
            report_text,
            encoding="utf-8-sig",
        ),
    )

    print(
        f"게이밍 개발 행: {len(validation_frame)}, 성공: {passed_rows}, "
        f"실패: {failed_rows}, 입력 복원 불가: {unrestorable_rows}",
        flush=True,
    )
    print(
        f"경계 테스트: {edge_passed}/{len(edge_frame)} 통과, "
        f"모델 변경 없음={model_hash_before == model_hash_after}",
        flush=True,
    )
    print(f"심화 검사 보고서: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
