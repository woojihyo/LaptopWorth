"""최종 가격 예측의 경험적 OOF 오차 참고 범위를 제공합니다."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Mapping, Protocol, cast

import numpy as np
import pandas as pd

import features
import price_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_PATH = PROJECT_ROOT / "data" / "processed" / "development.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "laptopworth_model.joblib"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
INPUT_OPTIONS_PATH = PROJECT_ROOT / "models" / "input_options.json"
GAMING_OPTIONS_PATH = PROJECT_ROOT / "models" / "gaming_input_options.json"
REFERENCE_PATH = PROJECT_ROOT / "models" / "uncertainty_reference.json"
RESULTS_DIR = PROJECT_ROOT / "results"
OOF_PATH = RESULTS_DIR / "residual_oof_predictions.csv"
RESIDUAL_METADATA_PATH = RESULTS_DIR / "residual_analysis_metadata.json"
OVERALL_METRICS_PATH = RESULTS_DIR / "residual_overall_metrics.csv"
FREQUENCY_METRICS_PATH = RESULTS_DIR / "residual_frequency_metrics.csv"
SUBGROUP_METRICS_PATH = RESULTS_DIR / "residual_subgroup_metrics.csv"
UNCERTAINTY_SUMMARY_PATH = RESULTS_DIR / "uncertainty_coverage_summary.csv"
UNCERTAINTY_CALIBRATION_PATH = RESULTS_DIR / "uncertainty_calibration.csv"
UNCERTAINTY_METADATA_PATH = RESULTS_DIR / "uncertainty_metadata.json"
LEAKAGE_METADATA_PATH = RESULTS_DIR / "data_leakage_audit_metadata.json"
PROVENANCE_PATH = RESULTS_DIR / "dataset_provenance_preliminary.txt"
BASELINE_SOURCE_PATH = PROJECT_ROOT / "src" / "03_baseline_models.py"

QUANTILE_LEVELS = (0.80, 0.90, 0.95)
RARE_CPU_GPU_FREQUENCY_MAX = 4
TARGET_COLUMN = "Final Price"

SOURCE_PATHS = (
    DEVELOPMENT_PATH,
    MODEL_PATH,
    MODEL_METADATA_PATH,
    INPUT_OPTIONS_PATH,
    GAMING_OPTIONS_PATH,
    OOF_PATH,
    RESIDUAL_METADATA_PATH,
    OVERALL_METRICS_PATH,
    FREQUENCY_METRICS_PATH,
    SUBGROUP_METRICS_PATH,
    UNCERTAINTY_SUMMARY_PATH,
    UNCERTAINTY_CALIBRATION_PATH,
    UNCERTAINTY_METADATA_PATH,
    LEAKAGE_METADATA_PATH,
    PROVENANCE_PATH,
    BASELINE_SOURCE_PATH,
    Path(price_service.__file__).resolve(),
    Path(features.__file__).resolve(),
    Path(__file__).resolve(),
)


class BaselineGroupingModule(Protocol):
    def make_group_ids(self, development: pd.DataFrame) -> np.ndarray: ...

    def make_fold_plan(
        self,
        model_features: pd.DataFrame,
        gaming_mask: np.ndarray,
        groups: np.ndarray,
    ) -> list[dict[str, object]]: ...


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes() -> dict[str, str]:
    missing = [str(path) for path in SOURCE_PATHS if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "불확실성 참고 범위에 필요한 기존 파일이 없습니다: "
            + ", ".join(missing)
        )
    return {
        path.relative_to(PROJECT_ROOT).as_posix(): sha256_file(path)
        for path in SOURCE_PATHS
    }


def _normalized_path_key(value: str) -> str:
    return value.replace("/", "\\").casefold()


def _metadata_hash(
    payload: Mapping[str, object], target_path: Path, label: str
) -> str | None:
    hashes = payload.get(label)
    if not isinstance(hashes, dict):
        return None
    target = target_path.relative_to(PROJECT_ROOT).as_posix()
    expected = _normalized_path_key(target)
    for path, digest in hashes.items():
        if _normalized_path_key(str(path)) == expected:
            return str(digest)
    return None


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON 객체가 아닙니다: {path}")
    return payload


def _gaming_mask(values: pd.Series) -> np.ndarray:
    if not pd.api.types.is_bool_dtype(values.dtype):
        raise ValueError("development.csv의 is_gaming 자료형이 boolean이 아닙니다.")
    if values.isna().any():
        raise ValueError("development.csv의 is_gaming에 결측값이 있습니다.")
    return values.to_numpy(dtype=bool)


def _locked_model_parameters(model_metadata: Mapping[str, object]) -> tuple[dict, dict]:
    parameters = model_metadata.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError("최종 모델 메타데이터에 parameters가 없습니다.")
    expected_models = {
        "Ridge Regression": {"alpha": 2, "random_state": 42},
        "Gradient Boosting Regressor": {
            "learning_rate": 0.15,
            "max_depth": 4,
            "min_samples_leaf": 6,
            "n_estimators": 300,
            "subsample": 0.85,
            "random_state": 42,
        },
    }
    weights = {"ridge": 0.5, "gradient_boosting": 0.5}
    if parameters.get("Ridge Regression") != expected_models["Ridge Regression"]:
        raise ValueError("확정된 Ridge 설정과 모델 메타데이터가 다릅니다.")
    if (
        parameters.get("Gradient Boosting Regressor")
        != expected_models["Gradient Boosting Regressor"]
    ):
        raise ValueError("확정된 Gradient Boosting 설정과 모델 메타데이터가 다릅니다.")
    if parameters.get("ensemble_weights") != weights:
        raise ValueError("최종 앙상블 가중치가 50:50이 아닙니다.")
    return expected_models, weights


def _assert_hash(
    payload: Mapping[str, object],
    target_path: Path,
    label: str,
    actual_hash: str,
    description: str,
) -> None:
    found = _metadata_hash(payload, target_path, label)
    if found != actual_hash:
        raise ValueError(f"{description} 지문이 현재 파일과 다릅니다.")


def load_validated_research_data() -> dict:
    """개발 데이터와 OOF 행·Fold·그룹의 대응을 모든 관련 메타데이터로 검증합니다."""
    hashes = source_hashes()
    hash_by_path = {
        _normalized_path_key(path): digest for path, digest in hashes.items()
    }
    development_hash = hash_by_path[
        _normalized_path_key("data/processed/development.csv")
    ]
    model_hash = hash_by_path[
        _normalized_path_key("models/laptopworth_model.joblib")
    ]
    oof_hash = hash_by_path[
        _normalized_path_key("results/residual_oof_predictions.csv")
    ]
    residual_metadata_hash = hash_by_path[
        _normalized_path_key("results/residual_analysis_metadata.json")
    ]

    model_metadata = _read_json(MODEL_METADATA_PATH)
    if model_metadata.get("training_data_sha256") != development_hash:
        raise ValueError("최종 모델이 현재 development.csv로 학습된 것이 아닙니다.")
    if model_metadata.get("training_rows") != 1736:
        raise ValueError("최종 모델 메타데이터의 학습 행 수가 예상과 다릅니다.")
    expected_models, expected_weights = _locked_model_parameters(model_metadata)
    if model_metadata.get("target_column") != TARGET_COLUMN:
        raise ValueError("최종 모델 타깃 컬럼이 예상과 다릅니다.")

    residual_metadata = _read_json(RESIDUAL_METADATA_PATH)
    residual_config = residual_metadata.get("configuration")
    if (
        residual_metadata.get("status") != "completed"
        or not isinstance(residual_config, dict)
        or residual_config.get("strategy") != "A"
        or residual_config.get("folds") != 5
        or residual_config.get("independent_test_data_used") is not False
        or residual_metadata.get("oof_rows") != 450
    ):
        raise ValueError("Residual OOF 메타데이터의 상태 또는 분석 조건이 다릅니다.")
    if residual_config.get("final_parameters") != expected_models:
        raise ValueError("Residual OOF 모델 하이퍼파라미터가 최종 모델과 다릅니다.")
    if residual_config.get("weights") != expected_weights:
        raise ValueError("Residual OOF 앙상블 가중치가 최종 모델과 다릅니다.")
    if residual_metadata.get("development_csv_sha256_before") != development_hash:
        raise ValueError("Residual OOF 개발 데이터 시작 지문이 다릅니다.")
    if residual_metadata.get("development_csv_sha256_after") != development_hash:
        raise ValueError("Residual OOF 개발 데이터 종료 지문이 다릅니다.")
    _assert_hash(
        residual_metadata, DEVELOPMENT_PATH, "source_sha256", development_hash,
        "Residual OOF 개발 데이터",
    )
    _assert_hash(
        residual_metadata, MODEL_PATH, "source_sha256", model_hash,
        "Residual OOF 최종 모델",
    )

    uncertainty_metadata = _read_json(UNCERTAINTY_METADATA_PATH)
    uncertainty_config = uncertainty_metadata.get("configuration")
    if (
        uncertainty_metadata.get("status") != "completed"
        or not isinstance(uncertainty_config, dict)
        or uncertainty_config.get("folds") != 5
        or uncertainty_config.get("target_coverages") != [0.8, 0.9, 0.95]
        or uncertainty_metadata.get("oof_input_sha256") != oof_hash
        or uncertainty_metadata.get("residual_metadata_sha256")
        != residual_metadata_hash
    ):
        raise ValueError("중첩 불확실성 실험이 현재 OOF 결과와 맞지 않습니다.")
    if uncertainty_config.get("final_model_reference") != "A_full_OOF_descriptive_only":
        raise ValueError("저장 모델의 OOF 참고 범위가 설명용으로 구분되지 않았습니다.")
    for label in ("integrity_before", "integrity_after"):
        _assert_hash(
            uncertainty_metadata, DEVELOPMENT_PATH, label, development_hash,
            f"불확실성 실험 {label} 개발 데이터",
        )
        _assert_hash(
            uncertainty_metadata, MODEL_PATH, label, model_hash,
            f"불확실성 실험 {label} 최종 모델",
        )

    audit_metadata = _read_json(LEAKAGE_METADATA_PATH)
    audit_config = audit_metadata.get("configuration")
    if (
        audit_metadata.get("status") != "completed"
        or not isinstance(audit_config, dict)
        or audit_config.get("development_only") is not True
    ):
        raise ValueError("개발 데이터 누수 감사가 완료된 상태가 아닙니다.")
    for label in ("integrity_before", "integrity_after"):
        _assert_hash(
            audit_metadata, DEVELOPMENT_PATH, label, development_hash,
            f"데이터 감사 {label} 개발 데이터",
        )
        _assert_hash(
            audit_metadata, MODEL_PATH, label, model_hash,
            f"데이터 감사 {label} 최종 모델",
        )

    input_options = _read_json(INPUT_OPTIONS_PATH)
    gaming_options = _read_json(GAMING_OPTIONS_PATH)
    for name, options in (
        ("일반 입력 옵션", input_options),
        ("게이밍 입력 옵션", gaming_options),
    ):
        if options.get("development_data_sha256") != development_hash:
            raise ValueError(f"{name}이 현재 development.csv와 일치하지 않습니다.")
    price_unit = input_options.get("price_unit")
    if (
        not isinstance(price_unit, dict)
        or price_unit.get("status") != "unconfirmed"
        or price_unit.get("unit") is not None
    ):
        raise ValueError("기존 가격 단위 상태가 미확인 조건과 일치하지 않습니다.")
    provenance = PROVENANCE_PATH.read_text(encoding="utf-8-sig")
    if "미확인" not in provenance:
        raise ValueError("데이터 출처 예비 조사에서 미확인 상태를 찾지 못했습니다.")

    development = pd.read_csv(DEVELOPMENT_PATH, encoding="utf-8-sig")
    if len(development) != 1736 or TARGET_COLUMN not in development:
        raise ValueError("development.csv 행 수 또는 가격 컬럼이 예상과 다릅니다.")
    if not development.index.equals(pd.RangeIndex(start=0, stop=len(development))):
        raise ValueError("development.csv 행 번호를 개발 행 ID로 사용할 수 없습니다.")
    gaming_mask = _gaming_mask(development["is_gaming"])
    if int(gaming_mask.sum()) != 450:
        raise ValueError("개발 데이터의 게이밍 행 수가 450개가 아닙니다.")
    actual_prices = pd.to_numeric(development[TARGET_COLUMN], errors="coerce")
    if actual_prices.isna().any() or not np.isfinite(actual_prices).all():
        raise ValueError("개발 데이터 실제 가격에 결측 또는 비유한 값이 있습니다.")
    if (actual_prices <= 0).any():
        raise ValueError("개발 데이터에 0 이하 가격이 있어 OOF 비율 검증을 중단합니다.")

    baseline_module = cast(
        BaselineGroupingModule,
        cast(ModuleType, importlib.import_module("03_baseline_models")),
    )
    groups = baseline_module.make_group_ids(development)
    model_features = development.drop(columns=[TARGET_COLUMN])
    fold_plan = baseline_module.make_fold_plan(model_features, gaming_mask, groups)
    expected_fold_by_row = {}
    for fold in fold_plan:
        for row_index in fold["gaming_validation_indices"]:
            expected_fold_by_row[int(row_index)] = int(fold["fold"])
    expected_gaming_rows = np.flatnonzero(gaming_mask)
    if set(expected_fold_by_row) != set(expected_gaming_rows.tolist()):
        raise ValueError("기존 GroupKFold의 gaming 검증 행 집합이 다릅니다.")

    oof = pd.read_csv(OOF_PATH, encoding="utf-8-sig")
    required_oof = {
        "development_row", "fold", "actual_price", "group_id",
        "ridge_prediction", "gradient_boosting_prediction", "ensemble_prediction",
        "residual_ensemble", "absolute_error_ensemble", *price_service.MODEL_INPUT_COLUMNS,
    }
    if not required_oof.issubset(oof.columns):
        raise ValueError("Residual OOF에 필요한 행·예측·사양 컬럼이 없습니다.")
    row_ids = pd.to_numeric(oof["development_row"], errors="coerce")
    if (
        row_ids.isna().any()
        or not np.equal(row_ids.to_numpy(), np.floor(row_ids.to_numpy())).all()
    ):
        raise ValueError("OOF development_row에 정수가 아닌 값이 있습니다.")
    oof["development_row"] = row_ids.astype(int)
    if (
        len(oof) != 450
        or oof["development_row"].duplicated().any()
        or set(oof["development_row"]) != set(expected_gaming_rows.tolist())
    ):
        raise ValueError("OOF가 450개 gaming 개발 행을 정확히 한 번 포함하지 않습니다.")
    oof = oof.sort_values("development_row", kind="stable").reset_index(drop=True)
    oof_rows = oof["development_row"].to_numpy(dtype=int)
    expected_fold_values = np.asarray(
        [expected_fold_by_row[int(row)] for row in oof_rows], dtype=int
    )
    if not np.array_equal(oof["fold"].to_numpy(dtype=int), expected_fold_values):
        raise ValueError("Residual OOF Fold 배정이 기존 GroupKFold와 다릅니다.")
    if not oof["is_gaming"].astype(bool).all():
        raise ValueError("Residual OOF에 게이밍이 아닌 검증 행이 포함됐습니다.")
    expected_groups = groups[oof_rows].astype(int)
    if not np.array_equal(oof["group_id"].to_numpy(dtype=int), expected_groups):
        raise ValueError("OOF group_id가 기존 그룹 생성 규칙과 다릅니다.")

    aligned_development = development.iloc[oof_rows].reset_index(drop=True)
    for column in price_service.MODEL_INPUT_COLUMNS:
        observed = oof[column].reset_index(drop=True)
        expected = aligned_development[column].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(expected.dtype):
            if not np.allclose(
                pd.to_numeric(observed, errors="coerce").to_numpy(dtype=float),
                pd.to_numeric(expected, errors="coerce").to_numpy(dtype=float),
                rtol=0,
                atol=1e-10,
                equal_nan=True,
            ):
                raise ValueError(f"OOF 사양 열 {column}이 개발 행과 다릅니다.")
        else:
            left = observed.astype("string").fillna("<missing>")
            right = expected.astype("string").fillna("<missing>")
            if not left.equals(right):
                raise ValueError(f"OOF 사양 열 {column}이 개발 행과 다릅니다.")

    expected_prices = actual_prices.iloc[oof_rows].to_numpy(dtype=float)
    if not np.allclose(
        oof["actual_price"].to_numpy(dtype=float),
        expected_prices,
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("OOF 실제 가격이 개발 행과 다릅니다.")
    prediction_columns = (
        "ridge_prediction",
        "gradient_boosting_prediction",
        "ensemble_prediction",
    )
    for column in prediction_columns:
        if not np.isfinite(oof[column].to_numpy(dtype=float)).all():
            raise ValueError(f"OOF {column}에 유한하지 않은 값이 있습니다.")
    if not np.allclose(
        oof["ensemble_prediction"].to_numpy(dtype=float),
        0.5 * (
            oof["ridge_prediction"].to_numpy(dtype=float)
            + oof["gradient_boosting_prediction"].to_numpy(dtype=float)
        ),
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("OOF 앙상블 예측이 50:50 결합과 다릅니다.")
    residual = expected_prices - oof["ensemble_prediction"].to_numpy(dtype=float)
    if not np.allclose(
        oof["residual_ensemble"].to_numpy(dtype=float), residual, rtol=0, atol=1e-9
    ):
        raise ValueError("OOF 앙상블 잔차 정의 또는 값이 일치하지 않습니다.")
    absolute_residuals = np.abs(residual)
    if not np.allclose(
        oof["absolute_error_ensemble"].to_numpy(dtype=float),
        absolute_residuals,
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError("OOF 앙상블 절대잔차가 실제 가격과 예측값에서 재현되지 않습니다.")

    overall = pd.read_csv(OVERALL_METRICS_PATH, encoding="utf-8-sig")
    pooled = overall[
        overall["model"].eq("Ensemble")
        & overall["aggregation"].eq("pooled_oof")
    ]
    if len(pooled) != 1 or int(pooled.iloc[0]["n"]) != 450:
        raise ValueError("Residual pooled overall metrics가 450개 Ensemble OOF와 다릅니다.")
    quantiles = {
        f"{int(level * 100)}": float(np.quantile(absolute_residuals, level))
        for level in QUANTILE_LEVELS
    }
    pooled_row = pooled.iloc[0]
    for level in QUANTILE_LEVELS:
        column = f"absolute_error_p{int(level * 100)}"
        if column not in pooled.columns:
            continue
        if not math.isclose(
            float(pooled_row[column]),
            quantiles[str(int(level * 100))],
            rel_tol=0,
            abs_tol=1e-8,
        ):
            raise ValueError(f"{column}과 OOF 재계산 분위수가 다릅니다.")

    frequency_metrics = pd.read_csv(
        FREQUENCY_METRICS_PATH, encoding="utf-8-sig"
    )
    subgroup_metrics = pd.read_csv(SUBGROUP_METRICS_PATH, encoding="utf-8-sig")
    coverage_summary = pd.read_csv(
        UNCERTAINTY_SUMMARY_PATH, encoding="utf-8-sig"
    )
    calibration = pd.read_csv(
        UNCERTAINTY_CALIBRATION_PATH, encoding="utf-8-sig"
    )
    expected_coverages = {0.8, 0.9, 0.95}
    if not expected_coverages.issubset(
        set(coverage_summary["target_coverage"].astype(float))
    ):
        raise ValueError("기존 nested uncertainty 결과의 목표 coverage가 부족합니다.")
    if not calibration["method"].eq("A_full_OOF_descriptive_only").any():
        raise ValueError("전체 OOF 잔차 참고 범위가 별도 설명용으로 기록되지 않았습니다.")
    if not {
        "frequency_dimension", "training_scope", "frequency_band", "model",
        "validation_rows", "mae", "rmse",
    }.issubset(frequency_metrics.columns):
        raise ValueError("Residual frequency metrics의 기대 구조가 아닙니다.")
    if not {
        "subgroup", "category", "model", "validation_rows", "mae", "rmse",
    }.issubset(subgroup_metrics.columns):
        raise ValueError("Residual subgroup metrics의 기대 구조가 아닙니다.")

    return {
        "development": development,
        "gaming_mask": gaming_mask,
        "groups": groups,
        "fold_plan": fold_plan,
        "oof": oof,
        "absolute_residuals": absolute_residuals,
        "quantiles": quantiles,
        "model_metadata": model_metadata,
        "residual_metadata": residual_metadata,
        "input_options": input_options,
        "gaming_options": gaming_options,
        "frequency_metrics": frequency_metrics,
        "subgroup_metrics": subgroup_metrics,
        "uncertainty_coverage_summary": coverage_summary,
        "uncertainty_calibration": calibration,
        "source_sha256": hashes,
        "development_sha256": development_hash,
        "model_sha256": model_hash,
        "oof_sha256": oof_hash,
        "residual_metadata_sha256": residual_metadata_hash,
        "expected_models": expected_models,
        "expected_weights": expected_weights,
    }


def build_uncertainty_reference(context: dict | None = None) -> dict:
    """검증된 Ensemble OOF 절대잔차에서 서비스용 경험적 범위를 계산합니다."""
    data = context if context is not None else load_validated_research_data()
    development = data["development"]
    gaming = development.loc[data["gaming_mask"]]
    pair_counts = (
        gaming.groupby(["cpu_model", "gpu_model"], dropna=False, sort=True)
        .size()
        .to_dict()
    )
    serialized_pair_counts = {
        json.dumps(
            [str(cpu), str(gpu)],
            ensure_ascii=False,
            separators=(",", ":"),
        ): int(count)
        for (cpu, gpu), count in pair_counts.items()
    }
    prices = pd.to_numeric(development[TARGET_COLUMN], errors="raise")
    frequency_metrics = data["frequency_metrics"]
    gaming_cpu_gpu_metrics = frequency_metrics[
        frequency_metrics["frequency_dimension"].eq("cpu_gpu")
        & frequency_metrics["training_scope"].eq("gaming_training")
        & frequency_metrics["model"].eq("Ensemble")
    ].sort_values("frequency_band", kind="stable")
    rare_frequency_evidence = [
        {
            "frequency_band": str(row.frequency_band),
            "validation_rows": int(row.validation_rows),
            "mae": float(row.mae),
            "rmse": float(row.rmse),
            "unseen_validation_rows": int(row.unseen_validation_rows),
        }
        for row in gaming_cpu_gpu_metrics.itertuples(index=False)
    ]
    return {
        "format_version": 1,
        "reference_type": "empirical_oof_absolute_residual_reference",
        "created_at": pd.Timestamp.now(tz="Asia/Seoul").isoformat(),
        "source": "results/residual_oof_predictions.csv",
        "model_name": "50:50 Ridge Regression + Gradient Boosting Regressor",
        "oof_validation_rows": int(len(data["oof"])),
        "oof_unique_product_groups": int(data["oof"]["group_id"].nunique()),
        "oof_fold_counts": {
            str(int(fold)): int(count)
            for fold, count in data["oof"]["fold"].value_counts().sort_index().items()
        },
        "development_row_count": int(len(development)),
        "gaming_development_row_count": int(data["gaming_mask"].sum()),
        "development_target_price_p90": float(prices.quantile(0.90)),
        "development_target_price_max": float(prices.max()),
        "empirical_absolute_oof_residual_quantiles": {
            key: {
                "percentile": int(key),
                "absolute_residual_quantile": value,
                "sample_count": int(len(data["absolute_residuals"])),
            }
            for key, value in data["quantiles"].items()
        },
        "interval_interpretation": (
            "Empirical reference range only; not a guaranteed confidence interval or "
            "a conformal prediction interval for the saved final model."
        ),
        "range_rule": {
            "center": "saved final model 50:50 ensemble prediction",
            "lower": "max(0, predicted_price - OOF absolute-residual quantile)",
            "upper": "predicted_price + OOF absolute-residual quantile",
            "target_price_unit": "unconfirmed original dataset units",
            "price_stratification": "not applied; high-price inputs receive a caution",
        },
        "rare_cpu_gpu_frequency_rule": {
            "rare_count_range": "1-4 gaming development rows",
            "unseen_count": 0,
            "basis": "existing residual_frequency_metrics.csv frequency bands",
            "gaming_cpu_gpu_oof_evidence": rare_frequency_evidence,
        },
        "gaming_cpu_gpu_pair_counts": serialized_pair_counts,
        "source_sha256": data["source_sha256"],
        "development_data_sha256": data["development_sha256"],
        "final_model_sha256": data["model_sha256"],
        "residual_oof_sha256": data["oof_sha256"],
        "residual_metadata_sha256": data["residual_metadata_sha256"],
        "nested_split_conformal_experiment_applied_to_final_model": False,
    }


def load_uncertainty_reference() -> dict:
    """기존 참고 파일을 지문 검증해 읽거나, 없으면 메모리에서 재계산합니다."""
    if not REFERENCE_PATH.is_file():
        return build_uncertainty_reference()
    reference = _read_json(REFERENCE_PATH)
    if reference.get("format_version") != 1:
        raise ValueError("불확실성 참고 파일 형식 버전이 지원되지 않습니다.")
    expected_sources = reference.get("source_sha256")
    if not isinstance(expected_sources, dict):
        raise ValueError("불확실성 참고 파일에 입력 지문이 없습니다.")
    current_sources = source_hashes()
    if expected_sources != current_sources:
        raise ValueError(
            "불확실성 참고 파일의 입력 지문이 바뀌었습니다. "
            "기존 파일은 덮어쓰지 않았습니다."
        )
    return reference


def _warning(
    code: str,
    message: str,
    *,
    details: dict | None = None,
    severity: str = "warning",
) -> dict:
    return {
        "code": code,
        "severity": severity,
        "message_ko": message,
        "details": details or {},
    }


def predict_with_uncertainty(user_input: Mapping[str, object]) -> dict:
    """예측값 주위에 OOF 기반 경험적 범위를 붙이고 입력 경고를 보완합니다."""
    reference = load_uncertainty_reference()
    prediction = price_service.predict_laptop(
        user_input, include_diagnostics=True
    )
    predicted_price = float(prediction["predicted_price"])
    if not math.isfinite(predicted_price) or predicted_price <= 0:
        raise ValueError(
            "예측 가격이 양의 유한수가 아니므로 불확실성 범위를 계산하지 않습니다."
        )
    features_frame, _ = price_service.user_input_to_model_features_with_warnings(
        user_input
    )
    cpu_model = str(features_frame.iloc[0]["cpu_model"])
    gpu_model = str(features_frame.iloc[0]["gpu_model"])
    pair_key = json.dumps(
        [cpu_model, gpu_model], ensure_ascii=False, separators=(",", ":")
    )
    pair_count = int(reference["gaming_cpu_gpu_pair_counts"].get(pair_key, 0))
    warnings_out = list(prediction.get("warnings", []))
    existing_codes = {item.get("code") for item in warnings_out}
    if pair_count == 0 and "UNSEEN_CPU_GPU_COMBINATION" not in existing_codes:
        warnings_out.append(
            _warning(
                "UNSEEN_CPU_GPU_COMBINATION",
                "이 CPU·GPU 조합은 게이밍 개발 데이터에서 관측되지 않았습니다. "
                "전체 사양 및 예측 참고 범위를 특히 신중하게 확인하세요.",
                details={
                    "cpu_model": cpu_model,
                    "gpu_model": gpu_model,
                    "gaming_development_frequency": 0,
                },
            )
        )
    elif (
        0 < pair_count <= RARE_CPU_GPU_FREQUENCY_MAX
        and "RARE_CPU_GPU_COMBINATION" not in existing_codes
    ):
        warnings_out.append(
            _warning(
                "RARE_CPU_GPU_COMBINATION",
                "이 CPU·GPU 조합은 게이밍 개발 데이터에서 1~4회만 관측된 "
                "희귀 조합입니다. 희귀 빈도별 OOF 오차는 변동이 클 수 있습니다.",
                details={
                    "cpu_model": cpu_model,
                    "gpu_model": gpu_model,
                    "gaming_development_frequency": pair_count,
                    "frequency_evidence": "results/residual_frequency_metrics.csv",
                },
            )
        )

    high_price_threshold = float(reference["development_target_price_p90"])
    if predicted_price > high_price_threshold:
        warnings_out.append(
            _warning(
                "HIGH_PREDICTED_PRICE_BAND",
                "예측값이 개발 데이터 실제 가격의 90번째 백분위수를 넘습니다. "
                "참고 범위는 가격대별로 보정되지 않아 고가 구간의 실제 오차를 "
                "보장하지 않습니다.",
                details={
                    "predicted_price": predicted_price,
                    "development_price_p90": high_price_threshold,
                    "price_stratified_calibration": False,
                },
            )
        )
    if predicted_price > float(reference["development_target_price_max"]):
        warnings_out.append(
            _warning(
                "PREDICTION_ABOVE_DEVELOPMENT_PRICE_RANGE",
                "예측값이 개발 데이터의 최대 실제 가격보다 높습니다. "
                "학습 데이터 범위 밖 예측으로 간주해 주의하세요.",
                details={
                    "predicted_price": predicted_price,
                    "development_price_max": float(
                        reference["development_target_price_max"]
                    ),
                },
            )
        )

    intervals = {}
    quantile_records = reference["empirical_absolute_oof_residual_quantiles"]
    for label in ("80", "90", "95"):
        quantile = float(quantile_records[label]["absolute_residual_quantile"])
        intervals[label] = {
            "percentile": int(label),
            "lower_bound": max(0.0, predicted_price - quantile),
            "upper_bound": predicted_price + quantile,
            "absolute_oof_residual_quantile": quantile,
            "interpretation": "경험적 가격 참고 범위이며 coverage 보장이 아닙니다.",
        }

    return {
        "predicted_price": predicted_price,
        "ridge_prediction": float(prediction["ridge_prediction"]),
        "gradient_boosting_prediction": float(
            prediction["gradient_boosting_prediction"]
        ),
        "model_prediction_difference": abs(
            float(prediction["ridge_prediction"])
            - float(prediction["gradient_boosting_prediction"])
        ),
        "model_prediction_difference_interpretation": (
            "두 모델 예측 차이는 보조 진단값이며 확률·신뢰도·구간 coverage가 아닙니다."
        ),
        "empirical_price_ranges": intervals,
        "price_unit": "원본 데이터 가격 단위 (미확인)",
        "interval_type": "empirical_reference_not_guaranteed",
        "warnings": warnings_out,
    }
