"""STEP 13 통합 서비스 검증 및 첫 결과 파일 생성을 수행합니다."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import numpy as np
import pandas as pd

import features
import price_service
import recommendation_service
import uncertainty_service
import value_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_PATH = PROJECT_ROOT / "data" / "processed" / "development.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "laptopworth_model.joblib"
REFERENCE_PATH = PROJECT_ROOT / "models" / "uncertainty_reference.json"
CATALOG_PATH = PROJECT_ROOT / "models" / "recommendation_catalog.csv"
VALUE_RESULTS_PATH = PROJECT_ROOT / "results" / "value_service_test_results.csv"
RECOMMENDATION_RESULTS_PATH = (
    PROJECT_ROOT / "results" / "recommendation_test_results.csv"
)
REPORT_PATH = PROJECT_ROOT / "results" / "value_recommendation_test_report.txt"
METADATA_PATH = PROJECT_ROOT / "results" / "value_recommendation_metadata.json"
EXAMPLES_PATH = PROJECT_ROOT / "results" / "recommendation_examples.csv"

OUTPUT_PATHS = (
    REFERENCE_PATH,
    CATALOG_PATH,
    VALUE_RESULTS_PATH,
    RECOMMENDATION_RESULTS_PATH,
    REPORT_PATH,
    METADATA_PATH,
    EXAMPLES_PATH,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_outputs_available() -> None:
    existing = [str(path) for path in OUTPUT_PATHS if path.exists()]
    if existing:
        raise FileExistsError(
            "기존 결과를 덮어쓰지 않도록 실행을 중단했습니다: "
            + ", ".join(existing)
        )


def _write_new_text(path: Path, text: str) -> None:
    price_service._write_text_atomically(path, text, allow_replace=False)


def _write_new_json(path: Path, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _write_new_text(path, text)


def _write_new_csv(path: Path, frame: pd.DataFrame) -> None:
    _write_new_text(path, "\ufeff" + frame.to_csv(index=False, lineterminator="\n"))


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _assert_raises(
    expected_exception: type[BaseException]
    | tuple[type[BaseException], ...],
    callback: Callable[[], object],
) -> None:
    try:
        callback()
    except expected_exception:
        return
    if isinstance(expected_exception, tuple):
        names = ", ".join(item.__name__ for item in expected_exception)
    else:
        names = expected_exception.__name__
    raise AssertionError(f"예상한 {names}이 발생하지 않았습니다.")


def _record_test(
    target: list[dict],
    name: str,
    callback: Callable[[], str],
) -> None:
    try:
        details = callback()
    except AssertionError as error:
        target.append(
            {
                "test_name": name,
                "status": "failed",
                "details": str(error),
            }
        )
    else:
        target.append(
            {
                "test_name": name,
                "status": "passed",
                "details": details,
            }
        )


def _base_user_input(catalog_row: pd.Series) -> dict:
    return recommendation_service._user_input_from_specification(
        catalog_row.to_dict()
    )


def test_locked_hashes(before: dict, after: dict) -> str:
    _check(
        before == after,
        "개발 데이터 또는 최종 모델 SHA-256 지문이 변경됐습니다.",
    )
    return "개발 데이터와 최종 모델 SHA-256 불변"


def _build_examples(catalog: pd.DataFrame) -> pd.DataFrame:
    complete = catalog.dropna(
        subset=[
            "gpu_family",
            "cpu_family",
            "Brand",
            "Model",
            "Status",
            "Storage type",
            "Touch",
            "RAM",
            "Storage",
            "Screen",
        ]
    )
    if complete.empty:
        raise ValueError("예시 추천을 만들 완전한 사양 행이 없습니다.")
    representative = complete.sort_values(
        ["observed_price_median", "specification_key"], kind="stable"
    ).iloc[0]
    all_budget = float(catalog["observed_price_median"].quantile(0.75))
    common_gpu = (
        catalog["gpu_family"].dropna().value_counts().sort_values(
            ascending=False, kind="stable"
        ).index[0]
    )
    scenarios = [
        ("budget_only", all_budget, {}),
        (
            "gpu_family",
            float(catalog["observed_price_median"].max()),
            {"gpu_family": str(common_gpu)},
        ),
        (
            "specific_configuration",
            float(representative["observed_price_median"]),
            {
                "brand": str(representative["Brand"]),
                "model": str(representative["Model"]),
                "min_ram": float(representative["RAM"]),
                "gpu_model": str(representative["gpu_model"]),
            },
        ),
    ]
    records = []
    for scenario, budget, filters in scenarios:
        result = recommendation_service.recommend_laptops(
            budget, filters=filters, limit=5, catalog=catalog
        )
        for rank, item in enumerate(result["recommendations"], start=1):
            records.append(
                {
                    "scenario": scenario,
                    "rank": rank,
                    "max_budget": budget,
                    "filters_json": json.dumps(
                        filters, ensure_ascii=False, sort_keys=True
                    ),
                    **item,
                }
            )
    return pd.DataFrame(records)


def run(*, write_outputs: bool = True) -> dict:
    started = time.perf_counter()
    _assert_outputs_available()
    integrity_before = {
        "development_csv_sha256": _sha256(DEVELOPMENT_PATH),
        "final_model_sha256": _sha256(MODEL_PATH),
    }

    context = uncertainty_service.load_validated_research_data()
    reference = uncertainty_service.build_uncertainty_reference(context)
    catalog = recommendation_service.build_recommendation_catalog(
        context=context, reference=reference
    )
    value_tests: list[dict] = []
    recommendation_tests: list[dict] = []

    q_values = [
        reference["empirical_absolute_oof_residual_quantiles"][str(level)][
            "absolute_residual_quantile"
        ]
        for level in (80, 90, 95)
    ]
    suitable_rows = catalog[
        catalog["predicted_price"] > float(q_values[1]) + 1.0
    ]
    if suitable_rows.empty:
        raise ValueError("경계 테스트에 사용할 양의 가격 하한을 가진 사양이 없습니다.")
    sample_catalog_row = suitable_rows.iloc[0]
    sample_input = _base_user_input(sample_catalog_row)
    sample_prediction = uncertainty_service.predict_with_uncertainty(sample_input)

    def test_oof_quantiles() -> str:
        oof = context["oof"]
        expected_residuals = np.abs(
            oof["actual_price"].to_numpy(dtype=float)
            - oof["ensemble_prediction"].to_numpy(dtype=float)
        )
        expected = [
            float(np.quantile(expected_residuals, level))
            for level in (0.80, 0.90, 0.95)
        ]
        for actual, wanted in zip(q_values, expected):
            _check(
                math.isclose(actual, wanted, rel_tol=0, abs_tol=1e-8),
                f"OOF 절대잔차 분위수가 불일치: {actual} != {wanted}",
            )
        return f"재계산한 p80/p90/p95={q_values}"

    def test_interval_nesting() -> str:
        _check(q_values[0] <= q_values[1] <= q_values[2], "잔차 분위수 순서가 역전됐습니다.")
        ranges = sample_prediction["empirical_price_ranges"]
        for lower_level, upper_level in (("80", "90"), ("90", "95")):
            lower_range = ranges[lower_level]
            upper_range = ranges[upper_level]
            _check(
                upper_range["lower_bound"] <= lower_range["lower_bound"]
                and lower_range["upper_bound"] <= upper_range["upper_bound"],
                f"{lower_level}%/{upper_level}% 참고 범위의 포함 관계가 아닙니다.",
            )
        _check(
            all(item["lower_bound"] >= 0 for item in ranges.values()),
            "경험적 가격 범위의 하한이 0 미만입니다.",
        )
        return "80/90/95 참고 범위 포함 관계 및 0 하한 확인"

    def test_price_service_consistency() -> str:
        direct = price_service.predict_laptop(
            sample_input, include_diagnostics=True
        )
        _check(
            math.isclose(
                float(direct["predicted_price"]),
                float(sample_prediction["predicted_price"]),
                rel_tol=0,
                abs_tol=1e-10,
            ),
            "불확실성 서비스 예측이 기존 가격 서비스와 다릅니다.",
        )
        _check(sample_prediction["interval_type"] == "empirical_reference_not_guaranteed",
               "불확실성 범위 해석이 엄밀한 coverage로 표시됩니다.")
        _check(
            sample_prediction["model_prediction_difference_interpretation"].find(
                "확률"
            ) >= 0,
            "모델 예측 차이의 제한 설명이 없습니다.",
        )
        return "기존 predict_laptop 예측과 일치; 확률·보장 표현 없음"

    def test_value_equal_and_boundaries() -> str:
        predicted = float(sample_prediction["predicted_price"])
        q90_range = sample_prediction["empirical_price_ranges"]["90"]
        equal = value_service.analyze_value(sample_input, predicted)
        _check(
            math.isclose(equal["price_difference"], 0.0, abs_tol=1e-10)
            and math.isclose(equal["value_percentage"], 0.0, abs_tol=1e-10),
            "예측 가격과 실제 가격이 같을 때 값이 0이 아닙니다.",
        )
        _check(
            equal["value_classification"] == value_service.VALUE_WITHIN_RANGE,
            "동일 가격이 경험적 범위 내부로 분류되지 않았습니다.",
        )
        lower = value_service.analyze_value(
            sample_input, q90_range["lower_bound"]
        )
        upper = value_service.analyze_value(
            sample_input, q90_range["upper_bound"]
        )
        _check(
            lower["value_classification"] == value_service.VALUE_WITHIN_RANGE
            and upper["value_classification"] == value_service.VALUE_WITHIN_RANGE,
            "참고 범위 경계값을 내부로 분류하지 않았습니다.",
        )
        below_price = max(
            0.01, float(q90_range["lower_bound"]) - max(0.01, q_values[1] * 0.1)
        )
        above_price = float(q90_range["upper_bound"]) + max(0.01, q_values[1] * 0.1)
        below = value_service.analyze_value(sample_input, below_price)
        above = value_service.analyze_value(sample_input, above_price)
        _check(
            below["value_classification"] == value_service.VALUE_BELOW_RANGE,
            "참고 하한보다 낮은 가격이 저렴으로 분류되지 않았습니다.",
        )
        _check(
            above["value_classification"] == value_service.VALUE_ABOVE_RANGE,
            "참고 상한보다 높은 가격이 비쌈으로 분류되지 않았습니다.",
        )
        _check(
            math.isclose(
                below["value_percentage"],
                (predicted - below_price) / predicted * 100,
                rel_tol=0,
                abs_tol=1e-12,
            ),
            "가성비 비율 계산식이 다릅니다.",
        )
        return "동일 가격, 양 끝 경계, 범위 아래·위 분류 및 수식 확인"

    def test_invalid_prices() -> str:
        for value in (0, -1, float("nan"), float("inf"), "not-a-price", True, None):
            _assert_raises(
                ValueError,
                lambda bad=value: value_service.analyze_value(sample_input, bad),
            )
        return "0/음수/NaN/infinity/문자열/bool/None 입력 거부"

    def test_nonpositive_prediction_stops_value() -> str:
        fake = {
            "predicted_price": 0.0,
            "empirical_price_ranges": sample_prediction["empirical_price_ranges"],
            "warnings": [],
        }
        with patch.object(
            uncertainty_service, "predict_with_uncertainty", return_value=fake
        ):
            _assert_raises(
                ValueError,
                lambda: value_service.analyze_value(sample_input, 100.0),
            )
        return "0 이하 예측에서 가치 분류 중단"

    def test_rare_and_unseen_warnings() -> str:
        gaming = context["development"].loc[context["gaming_mask"]]
        eligible = gaming[
            gaming["cpu_model"].notna()
            & gaming["gpu_model"].notna()
            & gaming["cpu_model"].ne("Unknown")
            & gaming["gpu_model"].ne("Unknown")
        ]
        pair_counts = eligible.groupby(
            ["cpu_model", "gpu_model"], dropna=False
        ).size()
        rare_pairs = pair_counts[pair_counts.between(1, 4)]
        if rare_pairs.empty:
            raise AssertionError("개발 데이터에 1~4회 관측 CPU·GPU 조합이 없습니다.")
        rare_cpu, rare_gpu = rare_pairs.index[0]
        rare_row = eligible[
            eligible["cpu_model"].eq(rare_cpu)
            & eligible["gpu_model"].eq(rare_gpu)
        ].iloc[0]
        rare_result = uncertainty_service.predict_with_uncertainty(
            _base_user_input(
                catalog[
                    catalog["specification_key"].eq(
                        price_service.specification_combination_key(rare_row)
                    )
                ].iloc[0]
            )
        )
        _check(
            any(
                w["code"] == "RARE_CPU_GPU_COMBINATION"
                for w in rare_result["warnings"]
            ),
            "빈도 1~4인 CPU·GPU 조합 경고가 없습니다.",
        )

        known_cpu = context["gaming_options"]["cpu_options"][0]["cpu_input"]
        known_pairs = set(
            zip(gaming["cpu_model"].astype(str), gaming["gpu_model"].astype(str))
        )
        unseen_pair = None
        for cpu in context["gaming_options"]["cpu_options"]:
            for gpu in context["gaming_options"]["gpu_options"]:
                pair = (str(cpu["cpu_model"]), str(gpu["gpu_model"]))
                if pair not in known_pairs:
                    unseen_pair = (cpu["cpu_input"], gpu["gpu_input"])
                    break
            if unseen_pair:
                break
        if unseen_pair is None:
            unseen_pair = (known_cpu, "RTX 99999")
        unseen_input = dict(sample_input)
        unseen_input["CPU"], unseen_input["GPU"] = unseen_pair
        unseen_result = uncertainty_service.predict_with_uncertainty(unseen_input)
        codes = {item["code"] for item in unseen_result["warnings"]}
        _check(
            "UNSEEN_CPU_GPU_COMBINATION" in codes
            or "UNOBSERVED_SPECIFICATION_COMBINATION" in codes,
            "미관측 CPU·GPU 조합 경고가 없습니다.",
        )
        outside_input = dict(sample_input)
        outside_input["RAM"] = 256
        outside_result = uncertainty_service.predict_with_uncertainty(outside_input)
        _check(
            any(w["code"] == "OUTSIDE_TRAINING_RANGE" for w in outside_result["warnings"]),
            "학습 범위 밖 숫자 입력 경고가 없습니다.",
        )
        return "희귀/미관측 사양 및 학습 범위 밖 입력 경고 확인"

    def test_price_unit_caveat() -> str:
        value = value_service.analyze_value(sample_input, 1000)
        codes = {item["code"] for item in value["warnings"]}
        _check(
            {"PRICE_UNIT_UNCONFIRMED", "MARKET_PRICE_NOT_CURRENT"}.issubset(codes),
            "통화 미확인 또는 시장 시점 경고가 없습니다.",
        )
        _check(
            "미확인" in value["empirical_price_range"]["price_unit"],
            "가격 단위에 확인되지 않은 통화를 표시했습니다.",
        )
        return "통화 미확인 및 시점 불명확 경고 확인"

    _record_test(value_tests, "oof_quantile_recalculation", test_oof_quantiles)
    _record_test(value_tests, "interval_nesting_and_nonnegative_bounds", test_interval_nesting)
    _record_test(value_tests, "existing_price_service_consistency", test_price_service_consistency)
    _record_test(value_tests, "value_math_and_range_boundaries", test_value_equal_and_boundaries)
    _record_test(value_tests, "invalid_actual_price_inputs", test_invalid_prices)
    _record_test(value_tests, "invalid_prediction_stops_value_analysis", test_nonpositive_prediction_stops_value)
    _record_test(value_tests, "rare_unseen_and_out_of_range_warnings", test_rare_and_unseen_warnings)
    _record_test(value_tests, "unconfirmed_unit_and_time_warnings", test_price_unit_caveat)

    complete_catalog = catalog.dropna(
        subset=[
            "gpu_model", "gpu_family", "cpu_model", "cpu_family", "Brand", "Model",
            "Status", "Storage type", "Touch", "RAM", "Storage", "Screen",
        ]
    )
    if complete_catalog.empty:
        raise ValueError("추천 필터 검증을 위한 완전한 카탈로그 행이 없습니다.")
    selected_row = complete_catalog.iloc[0]
    selected_filters = {
        "min_ram": float(selected_row["RAM"]),
        "min_storage": float(selected_row["Storage"]),
        "gpu_model": str(selected_row["gpu_model"]),
        "gpu_family": str(selected_row["gpu_family"]),
        "cpu_model": str(selected_row["cpu_model"]),
        "cpu_family": str(selected_row["cpu_family"]),
        "brand": str(selected_row["Brand"]),
        "model": str(selected_row["Model"]),
        "screen_min": float(selected_row["Screen"]),
        "screen_max": float(selected_row["Screen"]),
        "status": str(selected_row["Status"]),
        "storage_type": str(selected_row["Storage type"]),
        "touch": str(selected_row["Touch"]),
    }
    selected_budget = float(selected_row["observed_price_median"])

    def test_recommendation_filters_and_budget() -> str:
        result = recommendation_service.recommend_laptops(
            selected_budget, filters=selected_filters, limit=20, catalog=catalog
        )
        _check(result["count"] > 0, "조건에 맞는 사양을 반환하지 않았습니다.")
        for item in result["recommendations"]:
            _check(item["observed_price_median"] <= selected_budget, "예산 초과 결과가 있습니다.")
            _check(item["RAM"] >= selected_filters["min_ram"], "최소 RAM 조건을 위반했습니다.")
            _check(item["Storage"] >= selected_filters["min_storage"], "최소 저장 용량 조건을 위반했습니다.")
            for filter_name, column in (
                ("gpu_model", "gpu_model"), ("gpu_family", "gpu_family"),
                ("cpu_model", "cpu_model"), ("cpu_family", "cpu_family"),
                ("brand", "Brand"), ("model", "Model"), ("status", "Status"),
                ("storage_type", "Storage type"), ("touch", "Touch"),
            ):
                _check(
                    features.normalize_text(item[column])
                    == features.normalize_text(selected_filters[filter_name]),
                    f"{filter_name} 필터 조건을 위반했습니다.",
                )
            _check(
                selected_filters["screen_min"] <= item["Screen"] <= selected_filters["screen_max"],
                "화면 크기 조건을 위반했습니다.",
            )
        return f"{result['count']}건, 모든 지정 필터를 AND 조건으로 적용"

    def test_duplicate_oof_mapping_and_ranking() -> str:
        _check(catalog["specification_key"].is_unique, "동일 사양이 중복 추천됩니다.")
        _check(
            int(catalog["source_observation_count"].sum()) == 450,
            "카탈로그의 원본 관측 행 수 합계가 450이 아닙니다.",
        )
        for item in catalog.to_dict(orient="records"):
            row_ids = json.loads(item["development_row_ids"])
            mapping = json.loads(item["oof_row_fold_group_mapping"])
            _check(len(row_ids) == item["oof_observation_count"], "OOF 행 연결 수가 다릅니다.")
            _check(
                [entry["development_row"] for entry in mapping] == row_ids,
                "OOF 행 번호와 사양 그룹의 연결이 다릅니다.",
            )
            _check(
                {entry["group_id"] for entry in mapping} == {item["group_id"]},
                "OOF group_id와 카탈로그 group_id가 다릅니다.",
            )
            _check(
                {entry["fold"] for entry in mapping}.issubset({1, 2, 3, 4, 5}),
                "OOF Fold 번호가 1~5 범위 밖입니다.",
            )
        result = recommendation_service.recommend_laptops(
            selected_budget, filters=selected_filters, limit=20, catalog=catalog
        )
        rows = result["recommendations"]
        expected = sorted(
            rows,
            key=lambda row: (
                -row["oof_value_percentage_median"],
                row["observed_price_median"],
                row["specification_key"],
            ),
        )
        _check(
            [row["specification_key"] for row in rows]
            == [row["specification_key"] for row in expected],
            "추천 순위가 OOF 가격 경쟁력·가격·사양 키 순서가 아닙니다.",
        )
        _check(
            all(
                row["ranking_basis"].startswith("median row-level OOF")
                for row in rows
            ),
            "순위가 final-model 학습 예측값을 사용했습니다.",
        )
        return f"{len(catalog)}개 사양 그룹, {int(catalog['source_observation_count'].sum())}개 OOF 관측 행 연결"

    def test_recommendation_empty_and_invalid_filters() -> str:
        impossible_budget = max(
            0.01, float(catalog["observed_price_median"].min()) / 2
        )
        empty = recommendation_service.recommend_laptops(
            impossible_budget, catalog=catalog
        )
        _check(empty["count"] == 0 and not empty["recommendations"], "빈 추천 결과 형식이 아닙니다.")
        _check("자동 완화하지 않았습니다" in empty["message_ko"], "빈 결과에서 조건 완화 경고가 없습니다.")
        for callback in (
            lambda: recommendation_service.recommend_laptops("not-a-budget", catalog=catalog),
            lambda: recommendation_service.recommend_laptops(0, catalog=catalog),
            lambda: recommendation_service.recommend_laptops(1000, filters={"unknown_filter": 1}, catalog=catalog),
            lambda: recommendation_service.recommend_laptops(1000, filters={"gpu_model": "RTX 99999"}, catalog=catalog),
            lambda: recommendation_service.recommend_laptops(1000, filters={"screen_min": 17, "screen_max": 15}, catalog=catalog),
            lambda: recommendation_service.recommend_laptops(1000, limit=True, catalog=catalog),
        ):
            _assert_raises((ValueError, TypeError), callback)
        return "빈 결과·미지원 키·미등록 범주·잘못된 범위·budget/limit 검증"

    def test_recommendation_reproducibility() -> str:
        first = recommendation_service.recommend_laptops(
            selected_budget, filters=selected_filters, limit=10, catalog=catalog
        )
        second = recommendation_service.recommend_laptops(
            selected_budget, filters=selected_filters, limit=10, catalog=catalog
        )
        _check(
            first["recommendations"] == second["recommendations"],
            "동일 입력의 추천 결과가 재현되지 않습니다.",
        )
        return f"동일 조건에서 {first['count']}개 추천의 순서와 값 일치"

    def test_independent_test_data_not_read() -> str:
        original_read_csv = pd.read_csv
        accessed_paths = []

        def guarded_read_csv(path, *args, **kwargs):
            candidate = Path(path)
            accessed_paths.append(candidate.name.casefold())
            if candidate.name.casefold() == "test.csv":
                raise AssertionError("독립 시험 파일 접근이 감지됐습니다.")
            return original_read_csv(path, *args, **kwargs)

        with patch("pandas.read_csv", side_effect=guarded_read_csv):
            uncertainty_service.load_validated_research_data()
        _check("test.csv" not in accessed_paths, "독립 시험 데이터에 접근했습니다.")
        _check(
            "development.csv" in accessed_paths
            and "residual_oof_predictions.csv" in accessed_paths,
            "데이터 연결 검증이 개발 데이터와 OOF를 읽지 않았습니다.",
        )
        return "검증 로더의 CSV 접근에서 독립 시험 데이터 제외 확인"

    _record_test(recommendation_tests, "budget_and_specification_filters", test_recommendation_filters_and_budget)
    _record_test(recommendation_tests, "deduplication_oof_mapping_and_ranking", test_duplicate_oof_mapping_and_ranking)
    _record_test(recommendation_tests, "empty_results_and_invalid_filters", test_recommendation_empty_and_invalid_filters)
    _record_test(recommendation_tests, "recommendation_reproducibility", test_recommendation_reproducibility)
    _record_test(recommendation_tests, "independent_test_data_not_read", test_independent_test_data_not_read)

    integrity_after = {
        "development_csv_sha256": _sha256(DEVELOPMENT_PATH),
        "final_model_sha256": _sha256(MODEL_PATH),
    }
    _record_test(
        recommendation_tests,
        "locked_model_and_development_hashes",
        lambda: test_locked_hashes(integrity_before, integrity_after),
    )

    value_results = pd.DataFrame(value_tests)
    recommendation_results = pd.DataFrame(recommendation_tests)
    examples = _build_examples(catalog)
    all_results = pd.concat(
        [
            value_results.assign(suite="value_service"),
            recommendation_results.assign(suite="recommendation_service"),
        ],
        ignore_index=True,
    )
    passed = int(all_results["status"].eq("passed").sum())
    failed = int(all_results["status"].eq("failed").sum())
    duration = time.perf_counter() - started
    source_sha256 = recommendation_service.catalog_source_hashes()

    report_lines = [
        "STEP 13 가격 경쟁력·불확실성·구매 추천 서비스 테스트",
        "=" * 68,
        f"실행 시간(초): {duration:.3f}",
        f"테스트: {passed} 통과, {failed} 실패, 총 {len(all_results)}",
        f"카탈로그: {len(catalog)}개 고유 사양 그룹 / {int(catalog['source_observation_count'].sum())}개 gaming 개발 행",
        "OOF 절대잔차 p80/p90/p95: "
        + ", ".join(f"{value:.6f}" for value in q_values),
        "OOF 참고 범위는 저장된 최종 모델의 보장된 conformal interval/신뢰구간이 아닙니다.",
        "독립 시험 데이터는 열거나 사용하지 않았습니다.",
        "최종 모델을 재학습·변경하지 않았고, 개발 데이터와 모델 SHA-256을 실행 전후 비교했습니다.",
        "가격 단위, 데이터 출처, 라이선스, 관측 시점은 확인되지 않았습니다.",
        "추천 카탈로그는 현재 판매 상품이 아니며 개별 SKU 동일성을 입증하지 않습니다.",
        "추천 기능 검증은 실제 구매 효과나 사용자 만족도 평가가 아닙니다.",
        "OOF 기반 경쟁력 순위는 개발 OOF 자료를 사용한 탐색적 비교이며, 제품 성능 순위가 아닙니다.",
        "",
        "테스트별 결과:",
    ]
    report_lines.extend(
        f"- [{row.status}] {row.suite}/{row.test_name}: {row.details}"
        for row in all_results.itertuples(index=False)
    )
    report = "\n".join(report_lines) + "\n"

    output_sha256 = {}
    if write_outputs:
        _assert_outputs_available()
        _write_new_json(REFERENCE_PATH, reference)
        _write_new_csv(CATALOG_PATH, catalog)
        _write_new_csv(VALUE_RESULTS_PATH, value_results)
        _write_new_csv(RECOMMENDATION_RESULTS_PATH, recommendation_results)
        _write_new_csv(EXAMPLES_PATH, examples)
        _write_new_text(REPORT_PATH, report)
        output_sha256 = {
            path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path)
            for path in OUTPUT_PATHS
            if path != METADATA_PATH
        }
    metadata = {
        "format_version": 1,
        "status": "completed" if failed == 0 else "completed_with_failures",
        "created_at": pd.Timestamp.now(tz="Asia/Seoul").isoformat(),
        "runtime_seconds": duration,
        "independent_test_data_used": False,
        "external_network_access": False,
        "final_model_modified": False,
        "development_data_modified": False,
        "test_count": len(all_results),
        "passed_tests": passed,
        "failed_tests": failed,
        "development_rows": int(len(context["development"])),
        "gaming_development_rows": int(context["gaming_mask"].sum()),
        "recommendation_catalog_groups": int(len(catalog)),
        "recommendation_catalog_observations": int(
            catalog["source_observation_count"].sum()
        ),
        "oof_residual_quantiles": reference[
            "empirical_absolute_oof_residual_quantiles"
        ],
        "price_unit_status": "unconfirmed original dataset units",
        "integrity_before": integrity_before,
        "integrity_after": integrity_after,
        "source_sha256": source_sha256,
        "output_sha256": output_sha256,
        "limitations": [
            "OOF absolute-residual ranges are empirical references, not guaranteed final-model intervals.",
            "Recommendation ranking uses gaming development OOF values and is not an independent purchase-effect evaluation.",
            "Historical/unknown-date observations are not current listings; currency and license remain unconfirmed.",
            "Exact feature matches do not establish physical SKU identity or benchmark performance.",
        ],
    }
    if write_outputs:
        _write_new_json(METADATA_PATH, metadata)

    print(
        f"[STEP 13] 완료: {passed} passed, {failed} failed; "
        f"{duration:.2f}s; {len(catalog)}개 추천 사양 그룹; "
        f"{'결과 저장' if write_outputs else 'dry-run, 파일 미저장'}",
        flush=True,
    )
    if failed:
        suffix = (
            f"상세 결과: {REPORT_PATH}"
            if write_outputs
            else "dry-run이므로 상세 보고서는 저장되지 않았습니다."
        )
        failure_details = "; ".join(
            f"{row.suite}/{row.test_name}: {row.details}"
            for row in all_results[all_results["status"].eq("failed")].itertuples(
                index=False
            )
        )
        raise RuntimeError(
            f"서비스 테스트 {failed}건이 실패했습니다. "
            f"{failure_details}. {suffix}"
        )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="모든 검사를 수행하되 요청된 결과 파일은 저장하지 않습니다.",
    )
    args = parser.parse_args()
    run(write_outputs=not args.dry_run)


if __name__ == "__main__":
    main()
