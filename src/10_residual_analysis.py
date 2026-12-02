"""개발 데이터 OOF 예측으로 잔차·오차와 그룹 Bootstrap을 분석합니다."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures" / "residual_analysis"
CHECKPOINT_ROOT = RESULTS_DIR / ".residual_analysis_checkpoints"
SMOKE_DIR = RESULTS_DIR / "residual_analysis_smoke_test"

DEVELOPMENT_CSV = DATA_DIR / "development.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "laptopworth_model.joblib"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
BEST_PARAMS_PATH = RESULTS_DIR / "best_params.json"
TUNING_OOF_PATH = RESULTS_DIR / "tuning_oof_predictions.csv"
TUNING_REPORT_PATH = RESULTS_DIR / "tuning_report.txt"
TUNING_FOLD_PATH = RESULTS_DIR / "tuning_fold_results.csv"
TUNING_COMPARISON_PATH = RESULTS_DIR / "tuning_comparison.csv"
ENSEMBLE_COMPARISON_PATH = RESULTS_DIR / "ensemble_comparison.csv"
FEATURE_IMPORTANCE_BASELINE_PATH = (
    RESULTS_DIR / "feature_importance_cv_baseline.csv"
)
FEATURE_IMPORTANCE_METADATA_PATH = (
    RESULTS_DIR / "feature_importance_metadata.json"
)

TARGET_COLUMN = "Final Price"
RANDOM_STATE = 42
N_SPLITS = 5
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_CHUNK_SIZE = 100
WRITE_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 1.0
EXPECTED_DEVELOPMENT_ROWS = 1736
EXPECTED_GAMING_ROWS = 450
ENSEMBLE_WEIGHTS = {"ridge": 0.5, "gradient_boosting": 0.5}
MODEL_NAMES = ["Ridge", "Gradient Boosting", "Ensemble"]
MODEL_PREDICTIONS = {
    "Ridge": "ridge_prediction",
    "Gradient Boosting": "gradient_boosting_prediction",
    "Ensemble": "ensemble_prediction",
}

NUMERIC_COLUMNS = ["RAM", "Storage", "Screen"]
CATEGORICAL_COLUMNS = [
    "cpu_family",
    "cpu_model",
    "cpu_generation",
    "cpu_suffix",
    "gpu_model",
    "gpu_family",
    "gpu_generation",
    "is_gaming",
    "Status",
    "Brand",
    "Model",
    "Storage type",
    "Touch",
]
MODEL_INPUT_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

SUBGROUP_SPECS = [
    ("Brand", ["Brand"]),
    ("Model", ["Model"]),
    ("Brand + Model", ["Brand", "Model"]),
    ("CPU family", ["cpu_family"]),
    ("CPU model", ["cpu_model"]),
    ("CPU generation", ["cpu_generation"]),
    ("CPU suffix", ["cpu_suffix"]),
    ("GPU family", ["gpu_family"]),
    ("GPU model", ["gpu_model"]),
    ("GPU generation", ["gpu_generation"]),
    ("RAM", ["RAM"]),
    ("Storage", ["Storage"]),
    ("Storage type", ["Storage type"]),
    ("Screen", ["Screen"]),
    ("Touch", ["Touch"]),
    ("Status", ["Status"]),
]
FREQUENCY_SPECS = {
    "brand": ["Brand"],
    "model": ["Model"],
    "brand_model": ["Brand", "Model"],
    "cpu_model": ["cpu_model"],
    "gpu_model": ["gpu_model"],
    "cpu_gpu": ["cpu_model", "gpu_model"],
    "cpu_gpu_ram": ["cpu_model", "gpu_model", "RAM"],
}
SIMILARITY_WEIGHTS = {
    "RAM": 0.10,
    "Storage": 0.10,
    "Screen": 0.10,
    "Brand": 0.10,
    "Model": 0.15,
    "cpu_model": 0.20,
    "gpu_model": 0.25,
}
OUTPUT_FILENAMES = [
    "residual_oof_predictions.csv",
    "residual_overall_metrics.csv",
    "residual_fold_metrics.csv",
    "residual_price_bin_metrics.csv",
    "residual_subgroup_metrics.csv",
    "residual_training_frequency.csv",
    "residual_frequency_metrics.csv",
    "residual_correlation.csv",
    "ensemble_error_complementarity.json",
    "residual_extreme_cases.csv",
    "residual_similar_products.csv",
    "residual_bootstrap_raw.csv",
    "residual_bootstrap_summary.csv",
    "residual_analysis_report.txt",
    "residual_analysis_metadata.json",
]
FIGURE_FILENAMES = [
    "01_actual_vs_predicted.png",
    "02_residual_vs_predicted.png",
    "03_residual_vs_actual.png",
    "04_residual_distribution.png",
    "05_absolute_error_ecdf.png",
    "06_relative_error_coverage.png",
    "07_price_bin_mae.png",
    "08_price_bin_bias.png",
    "09_brand_error_comparison.png",
    "10_gpu_error_comparison.png",
    "11_cpu_error_comparison.png",
    "12_ram_error_comparison.png",
    "13_training_frequency_vs_error.png",
    "14_component_residual_correlation.png",
    "15_ensemble_error_improvement.png",
    "16_largest_prediction_errors.png",
    "17_bootstrap_metric_comparison.png",
    "18_fold_residual_comparison.png",
]
PRICE_PERCENT_THRESHOLDS = [5, 10, 15, 20, 30, 50]
FREQUENCY_BANDS = [
    ("0", 0, 0),
    ("1-4", 1, 4),
    ("5-9", 5, 9),
    ("10-19", 10, 19),
    ("20+", 20, None),
]
METRIC_TOLERANCE = {"absolute": 1e-8, "relative": 1e-10}
BOOTSTRAP_PAIRS = [
    ("Ridge - Gradient Boosting", "Ridge", "Gradient Boosting"),
    ("Ensemble - Ridge", "Ensemble", "Ridge"),
    ("Ensemble - Gradient Boosting", "Ensemble", "Gradient Boosting"),
]


def load_python_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Python 모듈을 불러올 수 없습니다: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if pd.isna(value):
        return None
    raise TypeError(f"JSON으로 변환할 수 없는 값입니다: {type(value).__name__}")


def atomic_write(path: Path, writer, allow_replace: bool = True) -> None:
    """같은 폴더의 임시 파일을 교체하고 OneDrive 잠금은 제한적으로 재시도합니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(WRITE_ATTEMPTS):
        temporary_path = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.stem}.",
                suffix=path.suffix or ".tmp",
                dir=path.parent,
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            writer(temporary_path)
            if not allow_replace and path.exists():
                raise FileExistsError(f"기존 파일을 덮어쓰지 않습니다: {path}")
            os.replace(temporary_path, path)
            return
        except PermissionError as error:
            last_error = error
            if attempt + 1 == WRITE_ATTEMPTS:
                raise
            time.sleep(RETRY_DELAY_SECONDS * (attempt + 1))
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
    if last_error is not None:
        raise last_error


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    atomic_write(
        path,
        lambda temporary_path: frame.to_csv(
            temporary_path,
            index=False,
            encoding="utf-8-sig",
        ),
    )


def write_json(path: Path, value: dict) -> None:
    def writer(temporary_path: Path) -> None:
        temporary_path.write_text(
            json.dumps(
                value,
                ensure_ascii=False,
                indent=2,
                default=json_default,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8-sig",
        )

    atomic_write(path, writer)


def parse_bool_series(values: pd.Series, name: str) -> np.ndarray:
    true_values = {"true", "1", "1.0", "yes"}
    false_values = {"false", "0", "0.0", "no"}
    output = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            output.append(bool(value))
            continue
        if pd.isna(value):
            raise ValueError(f"{name}에 결측값이 있습니다.")
        normalized = str(value).strip().casefold()
        if normalized in true_values:
            output.append(True)
        elif normalized in false_values:
            output.append(False)
        else:
            raise ValueError(
                f"{name}에서 bool로 해석할 수 없는 값이 있습니다: {value!r}"
            )
    return np.asarray(output, dtype=bool)


def required_input_paths() -> list[Path]:
    return [
        DEVELOPMENT_CSV,
        MODEL_PATH,
        MODEL_METADATA_PATH,
        BEST_PARAMS_PATH,
        TUNING_OOF_PATH,
        TUNING_REPORT_PATH,
        TUNING_FOLD_PATH,
        TUNING_COMPARISON_PATH,
        ENSEMBLE_COMPARISON_PATH,
        FEATURE_IMPORTANCE_BASELINE_PATH,
        FEATURE_IMPORTANCE_METADATA_PATH,
        SOURCE_DIR / "features.py",
        SOURCE_DIR / "02_preprocess.py",
        SOURCE_DIR / "03_baseline_models.py",
        SOURCE_DIR / "04_model_tuning.py",
        SOURCE_DIR / "05_train_final_model.py",
        SOURCE_DIR / "09_feature_importance.py",
        Path(__file__).resolve(),
    ]


def calculate_analysis_fingerprint(
    source_hashes: dict[str, str],
    configuration: dict,
) -> str:
    payload = json.dumps(
        {"source_sha256": source_hashes, "configuration": configuration},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=json_default,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_final_model_lock(
    artifact: dict,
    model_metadata: dict,
    best_params: dict,
) -> dict:
    parameters = model_metadata["parameters"]
    expected_artifact_parameters = {
        "Ridge Regression": parameters["Ridge Regression"],
        "Gradient Boosting Regressor": parameters[
            "Gradient Boosting Regressor"
        ],
    }
    if artifact.get("training_strategy") != "A":
        raise ValueError("Joblib의 학습 전략이 A가 아닙니다.")
    if artifact.get("parameters") != expected_artifact_parameters:
        raise ValueError("Joblib과 모델 메타데이터의 하이퍼파라미터가 다릅니다.")
    if artifact.get("weights") != ENSEMBLE_WEIGHTS:
        raise ValueError("Joblib의 앙상블 가중치가 50:50이 아닙니다.")
    if parameters.get("ensemble_weights") != ENSEMBLE_WEIGHTS:
        raise ValueError("모델 메타데이터의 앙상블 가중치가 다릅니다.")
    selected = best_params["ensemble_oof_selection"]["A"]
    if selected["ridge_params"] != parameters["Ridge Regression"]:
        raise ValueError("best_params.json의 Ridge 설정이 확정 설정과 다릅니다.")
    if selected["nonlinear_params"] != parameters[
        "Gradient Boosting Regressor"
    ]:
        raise ValueError(
            "best_params.json의 Gradient Boosting 설정이 확정 설정과 다릅니다."
        )
    if float(selected["best_ridge_weight"]) != ENSEMBLE_WEIGHTS["ridge"]:
        raise ValueError("best_params.json의 앙상블 가중치가 다릅니다.")
    if artifact.get("model_input_columns") != MODEL_INPUT_COLUMNS:
        raise ValueError("Joblib의 모델 입력 특성 순서가 예상과 다릅니다.")
    if model_metadata.get("model_input_columns") != MODEL_INPUT_COLUMNS:
        raise ValueError("모델 메타데이터의 입력 특성 순서가 다릅니다.")
    return {
        "Ridge Regression": parameters["Ridge Regression"],
        "Gradient Boosting Regressor": parameters[
            "Gradient Boosting Regressor"
        ],
    }


def build_context() -> dict:
    missing = [str(path) for path in required_input_paths() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "분석에 필요한 기존 파일이 없습니다:\n" + "\n".join(missing)
        )

    data_hash_before = sha256_file(DEVELOPMENT_CSV)
    model_hash_before = sha256_file(MODEL_PATH)
    development = pd.read_csv(DEVELOPMENT_CSV, encoding="utf-8-sig")
    if len(development) != EXPECTED_DEVELOPMENT_ROWS:
        raise ValueError(
            f"예상한 개발 데이터는 {EXPECTED_DEVELOPMENT_ROWS}행이지만 "
            f"현재 {len(development)}행입니다."
        )

    model_metadata = json.loads(
        MODEL_METADATA_PATH.read_text(encoding="utf-8-sig")
    )
    best_params = json.loads(
        BEST_PARAMS_PATH.read_text(encoding="utf-8-sig")
    )
    artifact = joblib.load(MODEL_PATH)
    final_parameters = validate_final_model_lock(
        artifact,
        model_metadata,
        best_params,
    )
    if model_metadata.get("training_data_sha256") != data_hash_before:
        raise ValueError(
            "현재 development.csv 지문이 최종 모델 메타데이터와 다릅니다."
        )

    baseline = load_python_module(
        "residual_analysis_baseline",
        SOURCE_DIR / "03_baseline_models.py",
    )
    features = development[MODEL_INPUT_COLUMNS].copy()
    for column in NUMERIC_COLUMNS:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    target = pd.to_numeric(development[TARGET_COLUMN], errors="coerce")
    target_values = target.to_numpy(dtype=float)
    if not np.isfinite(target_values).all():
        raise ValueError(
            "개발 데이터의 가격에 결측 또는 유한하지 않은 값이 있습니다."
        )
    gaming_mask = parse_bool_series(
        development["is_gaming"],
        "is_gaming",
    )
    if int(gaming_mask.sum()) != EXPECTED_GAMING_ROWS:
        raise ValueError(
            f"게이밍 개발 행이 {EXPECTED_GAMING_ROWS}개가 아닙니다: "
            f"{int(gaming_mask.sum())}"
        )

    groups = baseline.make_group_ids(development)
    folds = baseline.make_fold_plan(features, gaming_mask, groups)
    if len(folds) != N_SPLITS:
        raise AssertionError("기존 baseline helper가 5개 fold를 만들지 않았습니다.")

    fold_by_row = {}
    fold_descriptions = []
    gaming_rows_seen = []
    for fold in folds:
        fold_number = int(fold["fold"])
        train_indices = np.asarray(fold["train_indices"], dtype=int)
        validation_indices = np.asarray(
            fold["gaming_validation_indices"],
            dtype=int,
        )
        training_groups = set(groups[train_indices].tolist())
        validation_groups = set(groups[validation_indices].tolist())
        if not training_groups.isdisjoint(validation_groups):
            raise AssertionError(
                f"Fold {fold_number}에서 학습/검증 그룹이 겹칩니다."
            )
        for row_index in validation_indices:
            row_index = int(row_index)
            if row_index in fold_by_row:
                raise AssertionError(f"개발 행 {row_index}가 두 번 검증됩니다.")
            fold_by_row[row_index] = fold_number
            gaming_rows_seen.append(row_index)
        fold_descriptions.append(
            {
                "fold": fold_number,
                "training_rows": int(len(train_indices)),
                "gaming_validation_rows": int(len(validation_indices)),
                "training_group_count": int(len(training_groups)),
                "validation_group_count": int(len(validation_groups)),
                "groups_disjoint": True,
            }
        )
    expected_gaming_rows = set(np.flatnonzero(gaming_mask).tolist())
    if set(gaming_rows_seen) != expected_gaming_rows:
        raise AssertionError("게이밍 행이 GroupKFold 검증에서 모두 처리되지 않았습니다.")
    if len(gaming_rows_seen) != len(set(gaming_rows_seen)):
        raise AssertionError("게이밍 행이 여러 fold에서 검증되었습니다.")

    feature_baseline = pd.read_csv(
        FEATURE_IMPORTANCE_BASELINE_PATH,
        encoding="utf-8-sig",
    )
    feature_metadata = json.loads(
        FEATURE_IMPORTANCE_METADATA_PATH.read_text(encoding="utf-8-sig")
    )
    if feature_metadata.get("status") != "completed":
        raise ValueError("특성 중요도 분석이 완료된 결과가 아닙니다.")
    if feature_metadata.get("development_csv_sha256_before") != data_hash_before:
        raise ValueError(
            "특성 중요도 분석이 다른 development.csv를 사용했습니다."
        )
    if feature_metadata.get("fold_plan_signature") is None:
        raise ValueError("기존 특성 중요도 결과에 fold 지문이 없습니다.")

    hashes = {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in required_input_paths()
    }
    configuration = {
        "analysis_version": 1,
        "development_csv": str(DEVELOPMENT_CSV.relative_to(PROJECT_ROOT)),
        "oof_source_preference": "validated tuning_oof_predictions.csv",
        "target": TARGET_COLUMN,
        "model_input_columns": MODEL_INPUT_COLUMNS,
        "grouping_helper": "03_baseline_models.make_group_ids",
        "fold_helper": "03_baseline_models.make_fold_plan",
        "folds": N_SPLITS,
        "strategy": "A",
        "final_parameters": final_parameters,
        "weights": ENSEMBLE_WEIGHTS,
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": RANDOM_STATE,
            "unit": "group_id",
            "with_replacement": True,
        },
        "relative_error_policy": (
            "MAPE/Median APE/relative coverage use actual_price > 0; "
            "WAPE uses sum(abs residual)/sum(abs actual)."
        ),
        "frequency_specs": FREQUENCY_SPECS,
        "similarity_weights": SIMILARITY_WEIGHTS,
        "independent_test_data_used": False,
    }
    fingerprint = calculate_analysis_fingerprint(hashes, configuration)
    tuner = load_python_module(
        "residual_analysis_tuning",
        SOURCE_DIR / "04_model_tuning.py",
    )
    tuning_fingerprint, tuning_payload = tuner.build_run_fingerprint(
        tuner.build_general_parameter_sets(),
        development,
    )
    return {
        "development": development,
        "features": features,
        "target": target,
        "target_values": target_values,
        "gaming_mask": gaming_mask,
        "groups": groups,
        "folds": folds,
        "fold_by_row": fold_by_row,
        "fold_descriptions": fold_descriptions,
        "feature_baseline": feature_baseline,
        "feature_metadata": feature_metadata,
        "model_metadata": model_metadata,
        "best_params": best_params,
        "artifact": artifact,
        "final_parameters": final_parameters,
        "baseline_helpers": baseline,
        "tuning_helpers": tuner,
        "tuning_fingerprint": tuning_fingerprint,
        "tuning_fingerprint_payload": tuning_payload,
        "source_hashes": hashes,
        "configuration": configuration,
        "fingerprint": fingerprint,
        "model_hash_before": model_hash_before,
        "data_hash_before": data_hash_before,
        "group_count": int(pd.Series(groups).nunique()),
    }


def compare_numeric(left: float, right: float) -> bool:
    return bool(
        np.isclose(
            left,
            right,
            atol=METRIC_TOLERANCE["absolute"],
            rtol=METRIC_TOLERANCE["relative"],
        )
    )


def metric_bundle(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) != len(predicted):
        raise ValueError("실제값과 예측값의 행 수가 다릅니다.")
    if not len(actual):
        raise ValueError("빈 표본에 지표를 계산할 수 없습니다.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("지표 입력에 유한하지 않은 가격이 있습니다.")

    residual = actual - predicted
    absolute_error = np.abs(residual)
    positive_actual = actual > 0
    ape = (
        absolute_error[positive_actual] / actual[positive_actual]
        if positive_actual.any()
        else np.asarray([], dtype=float)
    )
    actual_variance = float(np.var(actual, ddof=0))
    r2_defined = len(actual) >= 2 and actual_variance > 0
    mse = float(mean_squared_error(actual, predicted))
    denominator = float(np.abs(actual).sum())
    wape = (
        float(absolute_error.sum() / denominator * 100.0)
        if denominator > 0
        else np.nan
    )
    results = {
        "n": int(len(actual)),
        "r2": float(r2_score(actual, predicted)) if r2_defined else np.nan,
        "r2_defined": bool(r2_defined),
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mean_residual": float(np.mean(residual)),
        "median_residual": float(np.median(residual)),
        "residual_std": (
            float(np.std(residual, ddof=1)) if len(residual) > 1 else 0.0
        ),
        "median_absolute_error": float(np.median(absolute_error)),
        "max_absolute_error": float(np.max(absolute_error)),
        "mape_percent": float(np.mean(ape) * 100.0) if len(ape) else np.nan,
        "median_ape_percent": (
            float(np.median(ape) * 100.0) if len(ape) else np.nan
        ),
        "wape_percent": wape,
        "positive_actual_count": int(positive_actual.sum()),
        "nonpositive_actual_count": int((~positive_actual).sum()),
        "zero_actual_count": int((actual == 0).sum()),
        "mape_valid_count": int(len(ape)),
        "wape_valid": bool(denominator > 0),
        "overprediction_fraction": float(np.mean(residual < 0)),
        "underprediction_fraction": float(np.mean(residual > 0)),
        "exact_prediction_fraction": float(np.mean(residual == 0)),
        "exact_prediction_count": int(np.sum(residual == 0)),
    }
    for percentile in (50, 75, 90, 95, 99):
        results[f"absolute_error_p{percentile}"] = float(
            np.percentile(absolute_error, percentile)
        )
    for threshold in PRICE_PERCENT_THRESHOLDS:
        results[f"within_{threshold}pct_fraction"] = (
            float(np.mean(ape <= threshold / 100.0))
            if len(ape)
            else np.nan
        )
    results["relative_error_policy"] = (
        "Relative errors require actual_price > 0; nonpositive actual prices "
        "are retained but excluded from MAPE, Median APE, and relative coverage. "
        "WAPE uses absolute actual values for all rows."
    )
    return results


def validate_oof_rows(context: dict) -> tuple[pd.DataFrame, dict]:
    """지문·설정·행/Fold·실제값·기준 지표가 모두 맞을 때만 저장 OOF를 재사용합니다."""
    expected_fingerprint = context["tuning_fingerprint"]
    best_params = context["best_params"]
    if best_params.get("run_fingerprint") != expected_fingerprint:
        raise ValueError(
            "best_params.json의 튜닝 지문이 현재 데이터/코드 지문과 다릅니다."
        )
    selected = best_params["ensemble_oof_selection"]["A"]
    selected_models = [
        (
            "Ridge Regression",
            selected["ridge_configuration_id"],
            selected["ridge_params"],
            "ridge_prediction",
        ),
        (
            "Gradient Boosting Regressor",
            selected["nonlinear_configuration_id"],
            selected["nonlinear_params"],
            "gradient_boosting_prediction",
        ),
    ]
    use_columns = [
        "phase",
        "outer_fold",
        "configuration_id",
        "model",
        "strategy",
        "params_json",
        "fold",
        "development_row",
        "is_gaming",
        "actual_price",
        "predicted_price",
        "run_fingerprint",
    ]
    saved = pd.read_csv(
        TUNING_OOF_PATH,
        usecols=use_columns,
        encoding="utf-8-sig",
    )
    saved = saved.loc[
        saved["phase"].eq("general")
        & saved["strategy"].eq("A")
        & saved["configuration_id"].isin(
            [item[1] for item in selected_models]
        )
    ].copy()
    expected_rows = set(np.flatnonzero(context["gaming_mask"]).tolist())
    model_frames = {}
    for expected_name, configuration_id, parameters, prediction_column in (
        selected_models
    ):
        model_rows = saved.loc[
            saved["configuration_id"].eq(configuration_id)
            & saved["model"].eq(expected_name)
        ].copy()
        if model_rows.empty:
            raise ValueError(f"{expected_name}의 확정 OOF 결과가 없습니다.")
        if not model_rows["run_fingerprint"].astype(str).eq(
            expected_fingerprint
        ).all():
            raise ValueError(f"{expected_name} OOF의 실행 지문이 다릅니다.")
        if not model_rows["outer_fold"].isna().all():
            raise ValueError(
                f"{expected_name} OOF에 nested outer-fold 결과가 섞여 있습니다."
            )
        if not model_rows["params_json"].map(
            lambda value: json.loads(value) == parameters
        ).all():
            raise ValueError(f"{expected_name} OOF 파라미터가 다릅니다.")
        model_rows["development_row"] = pd.to_numeric(
            model_rows["development_row"],
            errors="raise",
        ).astype(int)
        model_rows["fold"] = pd.to_numeric(
            model_rows["fold"],
            errors="raise",
        ).astype(int)
        if model_rows["development_row"].duplicated().any():
            raise ValueError(f"{expected_name} OOF에 중복 개발 행이 있습니다.")
        if set(model_rows["development_row"]) != expected_rows:
            raise ValueError(
                f"{expected_name} OOF의 게이밍 개발 행 집합이 다릅니다."
            )
        if len(model_rows) != EXPECTED_GAMING_ROWS:
            raise ValueError(f"{expected_name} OOF 행 수가 450개가 아닙니다.")
        if not parse_bool_series(model_rows["is_gaming"], "OOF is_gaming").all():
            raise ValueError(f"{expected_name} OOF에 비게이밍 행이 포함됐습니다.")
        model_rows["actual_price"] = pd.to_numeric(
            model_rows["actual_price"],
            errors="raise",
        )
        model_rows["predicted_price"] = pd.to_numeric(
            model_rows["predicted_price"],
            errors="raise",
        )
        if not np.isfinite(model_rows["predicted_price"]).all():
            raise ValueError(f"{expected_name} OOF에 유한하지 않은 예측이 있습니다.")
        for row in model_rows.itertuples(index=False):
            row_index = int(row.development_row)
            if int(row.fold) != context["fold_by_row"].get(row_index):
                raise ValueError(
                    f"{expected_name} OOF의 개발 행 {row_index} Fold가 다릅니다."
                )
            expected_actual = float(context["target_values"][row_index])
            if not compare_numeric(float(row.actual_price), expected_actual):
                raise ValueError(
                    f"{expected_name} OOF의 개발 행 {row_index} 실제값이 다릅니다."
                )
        model_frames[prediction_column] = model_rows.set_index(
            "development_row"
        )["predicted_price"]

    ridge_rows = saved.loc[
        saved["configuration_id"].eq(selected_models[0][1])
        & saved["model"].eq(selected_models[0][0])
    ].set_index("development_row")
    gb_rows = saved.loc[
        saved["configuration_id"].eq(selected_models[1][1])
        & saved["model"].eq(selected_models[1][0])
    ].set_index("development_row")
    if not ridge_rows.index.equals(gb_rows.index):
        raise ValueError("두 모델의 OOF 행 인덱스 또는 순서가 다릅니다.")
    if not ridge_rows["fold"].equals(gb_rows["fold"]):
        raise ValueError("두 모델의 OOF Fold 배정이 다릅니다.")
    if not np.allclose(
        ridge_rows["actual_price"].to_numpy(dtype=float),
        gb_rows["actual_price"].to_numpy(dtype=float),
        rtol=0.0,
        atol=METRIC_TOLERANCE["absolute"],
    ):
        raise ValueError("두 모델의 OOF 실제 가격이 다릅니다.")

    row_indices = ridge_rows.index.to_numpy(dtype=int)
    predictions = pd.DataFrame(
        {
            "development_row": row_indices,
            "fold": ridge_rows["fold"].to_numpy(dtype=int),
            "actual_price": ridge_rows["actual_price"].to_numpy(dtype=float),
            "ridge_prediction": model_frames["ridge_prediction"]
            .reindex(row_indices)
            .to_numpy(dtype=float),
            "gradient_boosting_prediction": model_frames[
                "gradient_boosting_prediction"
            ]
            .reindex(row_indices)
            .to_numpy(dtype=float),
        }
    )
    predictions["ensemble_prediction"] = (
        ENSEMBLE_WEIGHTS["ridge"] * predictions["ridge_prediction"]
        + ENSEMBLE_WEIGHTS["gradient_boosting"]
        * predictions["gradient_boosting_prediction"]
    )
    validate_oof_against_feature_importance(predictions, context)
    evidence = {
        "reused": True,
        "source": str(TUNING_OOF_PATH.relative_to(PROJECT_ROOT)),
        "tuning_run_fingerprint": expected_fingerprint,
        "configurations": {
            "Ridge": selected_models[0][1],
            "Gradient Boosting": selected_models[1][1],
        },
        "row_count_per_model": EXPECTED_GAMING_ROWS,
        "fold_row_counts": (
            predictions.groupby("fold").size().astype(int).to_dict()
        ),
        "all_target_rows_match": True,
        "fold_assignments_match": True,
        "validation_groups_disjoint": True,
        "metrics_match_feature_importance_baseline": True,
    }
    return predictions, evidence


def metrics_by_fold(
    predictions: pd.DataFrame,
    context: dict,
) -> pd.DataFrame:
    rows = []
    baseline = context["feature_baseline"]
    for fold_number, fold_frame in predictions.groupby("fold", sort=True):
        fold_plan = context["folds"][int(fold_number) - 1]
        train_indices = np.asarray(fold_plan["train_indices"], dtype=int)
        validation_groups = set(
            context["groups"][
                fold_frame["development_row"].to_numpy(dtype=int)
            ].tolist()
        )
        train_groups = set(context["groups"][train_indices].tolist())
        if not train_groups.isdisjoint(validation_groups):
            raise AssertionError(
                f"OOF Fold {fold_number}에 학습/검증 그룹 누수가 있습니다."
            )
        for model_name, prediction_column in MODEL_PREDICTIONS.items():
            result = metric_bundle(
                fold_frame["actual_price"].to_numpy(dtype=float),
                fold_frame[prediction_column].to_numpy(dtype=float),
            )
            expected_model = {
                "Ridge": "Ridge",
                "Gradient Boosting": "Gradient Boosting",
                "Ensemble": "Ensemble",
            }[model_name]
            expected = baseline.loc[
                baseline["fold"].eq(int(fold_number))
                & baseline["model"].eq(expected_model)
            ]
            if len(expected) != 1:
                raise ValueError(
                    "특성 중요도 기준 결과의 fold/model 행이 하나가 아닙니다."
                )
            expected = expected.iloc[0]
            for metric, column in (
                ("r2", "baseline_r2"),
                ("mae", "baseline_mae"),
                ("rmse", "baseline_rmse"),
            ):
                if not compare_numeric(
                    float(result[metric]),
                    float(expected[column]),
                ):
                    raise ValueError(
                        f"Fold {fold_number} {model_name} {metric}가 "
                        "특성 중요도 기준 점수와 다릅니다."
                    )
            rows.append(
                {
                    "fold": int(fold_number),
                    "model": model_name,
                    "validation_rows": result["n"],
                    "validation_groups": int(len(validation_groups)),
                    "training_rows": int(len(train_indices)),
                    "training_groups": int(len(train_groups)),
                    "groups_disjoint": True,
                    **result,
                    "matches_feature_importance_baseline": True,
                }
            )
    return pd.DataFrame(rows)


def validate_oof_against_feature_importance(
    predictions: pd.DataFrame,
    context: dict,
) -> pd.DataFrame:
    return metrics_by_fold(predictions, context)


def fit_fallback_oof(context: dict) -> tuple[pd.DataFrame, dict]:
    """저장된 튜닝 OOF를 검증할 수 없을 때만 전략 A 임시 모델을 학습합니다."""
    helper = context["baseline_helpers"]
    ridge_parameters = context["final_parameters"]["Ridge Regression"]
    gb_parameters = context["final_parameters"]["Gradient Boosting Regressor"]
    output_rows = []
    fit_seconds = {}
    for fold in context["folds"]:
        fold_number = int(fold["fold"])
        train_indices = np.asarray(fold["train_indices"], dtype=int)
        validation_indices = np.asarray(
            fold["gaming_validation_indices"],
            dtype=int,
        )
        print(
            f"[OOF fallback] Fold {fold_number}/{N_SPLITS}: "
            f"fit train={len(train_indices)}, validation={len(validation_indices)}",
            flush=True,
        )
        models = {
            "Ridge": helper.make_model_pipeline(
                Ridge(**ridge_parameters),
                NUMERIC_COLUMNS,
                CATEGORICAL_COLUMNS,
                scale_numeric=True,
                dense=False,
            ),
            "Gradient Boosting": helper.make_model_pipeline(
                GradientBoostingRegressor(**gb_parameters),
                NUMERIC_COLUMNS,
                CATEGORICAL_COLUMNS,
                scale_numeric=False,
                dense=True,
            ),
        }
        for name, pipeline in models.items():
            started = time.perf_counter()
            pipeline.fit(
                context["features"].iloc[train_indices],
                context["target"].iloc[train_indices],
            )
            fit_seconds[f"fold_{fold_number}_{name}"] = (
                time.perf_counter() - started
            )
        ridge_predictions = models["Ridge"].predict(
            context["features"].iloc[validation_indices]
        )
        gb_predictions = models["Gradient Boosting"].predict(
            context["features"].iloc[validation_indices]
        )
        if not (
            np.isfinite(ridge_predictions).all()
            and np.isfinite(gb_predictions).all()
        ):
            raise ValueError("임시 OOF 모델이 유한하지 않은 예측을 반환했습니다.")
        for index, ridge_prediction, gb_prediction in zip(
            validation_indices,
            ridge_predictions,
            gb_predictions,
        ):
            output_rows.append(
                {
                    "development_row": int(index),
                    "fold": fold_number,
                    "actual_price": float(context["target_values"][index]),
                    "ridge_prediction": float(ridge_prediction),
                    "gradient_boosting_prediction": float(gb_prediction),
                    "ensemble_prediction": float(
                        ENSEMBLE_WEIGHTS["ridge"] * ridge_prediction
                        + ENSEMBLE_WEIGHTS["gradient_boosting"] * gb_prediction
                    ),
                }
            )
    predictions = pd.DataFrame(output_rows).sort_values(
        "development_row",
        kind="stable",
    )
    validate_oof_against_feature_importance(predictions, context)
    return predictions, {
        "reused": False,
        "source": "new temporary fold models; Strategy A",
        "tuning_run_fingerprint": context["tuning_fingerprint"],
        "fit_seconds_by_fold_model": fit_seconds,
        "fold_assignments_match": True,
        "validation_groups_disjoint": True,
        "metrics_match_feature_importance_baseline": True,
    }


def attach_oof_features(
    predictions: pd.DataFrame,
    context: dict,
) -> pd.DataFrame:
    result = predictions.copy()
    result["development_row"] = result["development_row"].astype(int)
    expected_rows = set(np.flatnonzero(context["gaming_mask"]).tolist())
    if (
        len(result) != EXPECTED_GAMING_ROWS
        or result["development_row"].duplicated().any()
        or set(result["development_row"]) != expected_rows
    ):
        raise AssertionError("OOF에는 각 게이밍 개발 행이 정확히 한 번 있어야 합니다.")
    result["group_id"] = [
        int(context["groups"][row_index])
        for row_index in result["development_row"].to_numpy(dtype=int)
    ]
    feature_subset = context["features"].copy()
    feature_subset["development_row"] = np.arange(
        len(feature_subset),
        dtype=int,
    )
    result = result.merge(
        feature_subset,
        on="development_row",
        how="left",
        validate="one_to_one",
    )
    result = result.sort_values("development_row", kind="stable").reset_index(
        drop=True
    )
    result["residual_ridge"] = (
        result["actual_price"] - result["ridge_prediction"]
    )
    result["residual_gradient_boosting"] = (
        result["actual_price"] - result["gradient_boosting_prediction"]
    )
    result["residual_ensemble"] = (
        result["actual_price"] - result["ensemble_prediction"]
    )
    for model_name in MODEL_NAMES:
        suffix = model_name.lower().replace(" ", "_")
        prediction_column = MODEL_PREDICTIONS[model_name]
        residual_column = f"residual_{suffix}"
        result[f"absolute_error_{suffix}"] = result[residual_column].abs()
        result[f"relative_error_{suffix}"] = np.divide(
            result[f"absolute_error_{suffix}"].to_numpy(dtype=float),
            result["actual_price"].to_numpy(dtype=float),
            out=np.full(len(result), np.nan, dtype=float),
            where=result["actual_price"].to_numpy(dtype=float) > 0,
        )
        if not np.isfinite(result[prediction_column].to_numpy(dtype=float)).all():
            raise ValueError(f"{model_name} OOF 예측값이 유한하지 않습니다.")
    return result


def build_overall_and_fold_metrics(
    oof: pd.DataFrame,
    fold_metrics: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for model_name, prediction_column in MODEL_PREDICTIONS.items():
        overall = metric_bundle(
            oof["actual_price"].to_numpy(dtype=float),
            oof[prediction_column].to_numpy(dtype=float),
        )
        fold_rows = fold_metrics.loc[fold_metrics["model"].eq(model_name)]
        for metric in ("r2", "mae", "rmse"):
            fold_mean = float(fold_rows[metric].mean())
            overall[f"fold_mean_{metric}"] = fold_mean
            overall[f"pooled_minus_fold_mean_{metric}"] = (
                float(overall[metric]) - fold_mean
            )
        rows.append({"model": model_name, "aggregation": "pooled_oof", **overall})
    return pd.DataFrame(rows)


def correlation_pair(left: pd.Series, right: pd.Series) -> dict:
    left_values = pd.to_numeric(left, errors="coerce").to_numpy(dtype=float)
    right_values = pd.to_numeric(right, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(left_values) & np.isfinite(right_values)
    left_values = left_values[valid]
    right_values = right_values[valid]
    result = {
        "valid_pairs": int(len(left_values)),
        "pearson_r": None,
        "spearman_rho": None,
        "defined": False,
        "note": "",
    }
    if len(left_values) < 3:
        result["note"] = "Fewer than three finite paired observations."
        return result
    if np.unique(left_values).size < 2 or np.unique(right_values).size < 2:
        result["note"] = "At least one input is constant; correlations undefined."
        return result
    with np.errstate(invalid="ignore", divide="ignore"):
        pearson_result = stats.pearsonr(left_values, right_values)
        spearman_result = stats.spearmanr(left_values, right_values)
    result.update(
        {
            "pearson_r": float(pearson_result.statistic),
            "spearman_rho": float(spearman_result.statistic),
            "defined": True,
        }
    )
    return result


def build_correlation_table(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name in MODEL_NAMES:
        prediction_col = MODEL_PREDICTIONS[model_name]
        residual_col = f"residual_{model_name.lower().replace(' ', '_')}"
        absolute_col = f"absolute_error_{model_name.lower().replace(' ', '_')}"
        for x_name, x_values in (
            ("actual_price", oof["actual_price"]),
            ("predicted_price", oof[prediction_col]),
        ):
            correlation = correlation_pair(x_values, oof[absolute_col])
            rows.append(
                {
                    "analysis": "price_vs_absolute_error",
                    "model": model_name,
                    "x_variable": x_name,
                    "y_variable": absolute_col,
                    **correlation,
                    "interpretation_note": (
                        "Descriptive association only; price-bin selection "
                        "does not establish structural model bias."
                    ),
                }
            )
        for x_name, x_values in (
            ("actual_price", oof["actual_price"]),
            ("predicted_price", oof[prediction_col]),
        ):
            correlation = correlation_pair(x_values, oof[residual_col])
            rows.append(
                {
                    "analysis": "residual_vs_price",
                    "model": model_name,
                    "x_variable": x_name,
                    "y_variable": residual_col,
                    **correlation,
                    "interpretation_note": (
                        "Descriptive residual trend; price-based stratification "
                        "can exhibit regression-to-the-mean effects."
                    ),
                }
            )

    for analysis, left_col, right_col in (
        ("component_residual", "residual_ridge", "residual_gradient_boosting"),
        (
            "component_absolute_error",
            "absolute_error_ridge",
            "absolute_error_gradient_boosting",
        ),
    ):
        rows.append(
            {
                "analysis": analysis,
                "model": "Ridge vs Gradient Boosting",
                "x_variable": left_col,
                "y_variable": right_col,
                **correlation_pair(oof[left_col], oof[right_col]),
                "interpretation_note": (
                    "Paired OOF rows; descriptive association, not an "
                    "independent-sample significance test."
                ),
            }
        )
    return pd.DataFrame(rows)


def build_price_bins(oof: pd.DataFrame) -> pd.DataFrame:
    output_rows = []
    for model_name, prediction_col in MODEL_PREDICTIONS.items():
        for price_basis, basis_column in (
            ("actual_price", "actual_price"),
            ("predicted_price", prediction_col),
        ):
            price_values = pd.to_numeric(
                oof[basis_column],
                errors="coerce",
            )
            for requested_bins in (5, 10):
                try:
                    codes, edges = pd.qcut(
                        price_values,
                        q=requested_bins,
                        labels=False,
                        retbins=True,
                        duplicates="drop",
                    )
                except ValueError:
                    codes = pd.Series(
                        np.full(len(oof), np.nan),
                        index=oof.index,
                    )
                    edges = np.asarray([], dtype=float)
                actual_bin_count = max(0, len(edges) - 1)
                tie_reason = (
                    "No duplicate cut edges."
                    if actual_bin_count == requested_bins
                    else (
                        "Duplicate price quantile edges were dropped; "
                        f"requested {requested_bins}, observed {actual_bin_count}."
                    )
                )
                if actual_bin_count == 0:
                    output_rows.append(
                        {
                            "model": model_name,
                            "price_basis": price_basis,
                            "requested_bins": requested_bins,
                            "actual_bins": 0,
                            "bin_index": np.nan,
                            "bin_label": "unavailable",
                            "bin_lower": np.nan,
                            "bin_upper": np.nan,
                            "tie_reason": tie_reason,
                            "warning": "Not enough distinct price values.",
                        }
                    )
                    continue
                codes = pd.Series(codes, index=oof.index)
                for bin_index in range(actual_bin_count):
                    mask = codes.eq(bin_index).fillna(False).to_numpy()
                    if not mask.any():
                        continue
                    block = oof.loc[mask]
                    actual = block["actual_price"].to_numpy(dtype=float)
                    predicted = block[prediction_col].to_numpy(dtype=float)
                    metrics = metric_bundle(actual, predicted)
                    output_rows.append(
                        {
                            "model": model_name,
                            "price_basis": price_basis,
                            "requested_bins": requested_bins,
                            "actual_bins": actual_bin_count,
                            "bin_index": bin_index + 1,
                            "bin_label": (
                                f"Q{bin_index + 1} "
                                f"[{edges[bin_index]:.6g}, "
                                f"{edges[bin_index + 1]:.6g}]"
                            ),
                            "bin_lower": float(edges[bin_index]),
                            "bin_upper": float(edges[bin_index + 1]),
                            "tie_reason": tie_reason,
                            "validation_rows": metrics["n"],
                            "unique_groups": int(block["group_id"].nunique()),
                            "price_median": float(
                                price_values.loc[mask].median()
                            ),
                            "mean_predicted_price": float(np.mean(predicted)),
                            "mean_residual": metrics["mean_residual"],
                            "residual_std": metrics["residual_std"],
                            "residual_variance": float(
                                metrics["residual_std"] ** 2
                            ),
                            "mae": metrics["mae"],
                            "rmse": metrics["rmse"],
                            "mape_percent": metrics["mape_percent"],
                            "wape_percent": metrics["wape_percent"],
                            "overprediction_fraction": metrics[
                                "overprediction_fraction"
                            ],
                            "underprediction_fraction": metrics[
                                "underprediction_fraction"
                            ],
                            "within_10pct_fraction": metrics[
                                "within_10pct_fraction"
                            ],
                            "within_20pct_fraction": metrics[
                                "within_20pct_fraction"
                            ],
                            "warning": (
                                "Post-hoc actual-price bin; regression-to-the-mean "
                                "can affect conditional residual patterns."
                                if price_basis == "actual_price"
                                else (
                                    "Predicted-price bins describe service output "
                                    "strata, not a calibrated prediction interval."
                                )
                            ),
                        }
                    )
    return pd.DataFrame(output_rows)


def _category_label(value: object) -> str:
    if pd.isna(value):
        return "<Missing>"
    if isinstance(value, (float, np.floating)):
        return format(float(value), ".12g")
    return " ".join(str(value).split())


def build_subgroup_metrics(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subgroup, columns in SUBGROUP_SPECS:
        if len(columns) == 1:
            category = oof[columns[0]].map(_category_label)
        else:
            category = oof[columns].apply(
                lambda row: " | ".join(
                    f"{column}={_category_label(row[column])}"
                    for column in columns
                ),
                axis=1,
            )
        for category_value, indices in category.groupby(category, sort=True).groups.items():
            block = oof.loc[indices]
            for model_name, prediction_col in MODEL_PREDICTIONS.items():
                actual = block["actual_price"].to_numpy(dtype=float)
                predicted = block[prediction_col].to_numpy(dtype=float)
                metrics = metric_bundle(actual, predicted)
                group_count = int(block["group_id"].nunique())
                rows.append(
                    {
                        "subgroup": subgroup,
                        "category": str(category_value),
                        "model": model_name,
                        "validation_rows": metrics["n"],
                        "unique_groups": group_count,
                        "actual_price_median": float(np.median(actual)),
                        "mean_predicted_price": float(np.mean(predicted)),
                        "mean_residual": metrics["mean_residual"],
                        "mae": metrics["mae"],
                        "rmse": metrics["rmse"],
                        "mape_percent": metrics["mape_percent"],
                        "wape_percent": metrics["wape_percent"],
                        "r2": metrics["r2"]
                        if metrics["n"] >= 10 and metrics["r2_defined"]
                        else np.nan,
                        "r2_defined": bool(
                            metrics["n"] >= 10 and metrics["r2_defined"]
                        ),
                        "r2_note": (
                            "Defined for n>=10 and nonzero actual-price variance."
                            if metrics["n"] >= 10 and metrics["r2_defined"]
                            else (
                                "Not reported: fewer than 10 rows or "
                                "zero actual-price variance."
                            )
                        ),
                        "sparse_category_n_lt_10": bool(metrics["n"] < 10),
                        "few_groups_warning": bool(
                            metrics["n"] >= 10 and group_count < 5
                        ),
                        "few_groups_operational_threshold": 5,
                        "exploratory_row_threshold_note": (
                            "n<10 is an operational screening rule, not a "
                            "statistical significance threshold; fewer than 5 "
                            "groups is an additional exploratory caution."
                        ),
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["subgroup", "category", "model"],
        kind="stable",
    )


def _value_key(value: object) -> str:
    if pd.isna(value):
        return "<MISSING>"
    if isinstance(value, (int, float, np.integer, np.floating)):
        if not np.isfinite(float(value)):
            return "<MISSING>"
        return format(float(value), ".12g")
    return " ".join(str(value).split()).casefold()


def _tuple_key(row: pd.Series, columns: list[str]) -> tuple[str, ...]:
    return tuple(_value_key(row[column]) for column in columns)


def frequency_band(count: int) -> str:
    for label, lower, upper in FREQUENCY_BANDS:
        if count >= lower and (upper is None or count <= upper):
            return label
    raise ValueError(f"지원하지 않는 빈도입니다: {count}")


def build_training_frequencies(
    oof: pd.DataFrame,
    context: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frequency_rows = []
    for fold in context["folds"]:
        fold_number = int(fold["fold"])
        train_indices = np.asarray(fold["train_indices"], dtype=int)
        gaming_train_indices = train_indices[
            context["gaming_mask"][train_indices]
        ]
        validation_rows = oof.loc[oof["fold"].eq(fold_number)]
        counts = {}
        for spec_name, columns in FREQUENCY_SPECS.items():
            counts[(spec_name, "all_training")] = Counter(
                _tuple_key(context["features"].iloc[index], columns)
                for index in train_indices
            )
            counts[(spec_name, "gaming_training")] = Counter(
                _tuple_key(context["features"].iloc[index], columns)
                for index in gaming_train_indices
            )
        for row in validation_rows.itertuples(index=False):
            development_row = int(row.development_row)
            feature_row = context["features"].iloc[development_row]
            frequency_row = {
                "development_row": development_row,
                "fold": fold_number,
                "group_id": int(context["groups"][development_row]),
                "all_training_rows": int(len(train_indices)),
                "gaming_training_rows": int(len(gaming_train_indices)),
            }
            for spec_name, columns in FREQUENCY_SPECS.items():
                key = _tuple_key(feature_row, columns)
                for training_scope in ("all_training", "gaming_training"):
                    count = int(counts[(spec_name, training_scope)].get(key, 0))
                    column_name = f"{training_scope}_count_{spec_name}"
                    frequency_row[column_name] = count
                    frequency_row[f"{column_name}_unseen"] = count == 0
            frequency_rows.append(frequency_row)
    row_level = pd.DataFrame(frequency_rows).sort_values(
        "development_row",
        kind="stable",
    )
    if len(row_level) != len(oof) or row_level["development_row"].duplicated().any():
        raise AssertionError("학습 빈도는 OOF 각 행에 한 번씩 대응해야 합니다.")

    metric_rows = []
    for spec_name in FREQUENCY_SPECS:
        for training_scope in ("all_training", "gaming_training"):
            count_column = f"{training_scope}_count_{spec_name}"
            for band, lower, upper in FREQUENCY_BANDS:
                mask = row_level[count_column].map(
                    lambda value: value >= lower
                    and (upper is None or value <= upper)
                )
                rows = row_level.loc[mask, "development_row"]
                if rows.empty:
                    continue
                selected = oof.set_index("development_row").loc[rows.to_numpy()]
                for model_name, prediction_col in MODEL_PREDICTIONS.items():
                    metrics = metric_bundle(
                        selected["actual_price"].to_numpy(dtype=float),
                        selected[prediction_col].to_numpy(dtype=float),
                    )
                    metric_rows.append(
                        {
                            "frequency_dimension": spec_name,
                            "training_scope": training_scope,
                            "frequency_band": band,
                            "model": model_name,
                            "validation_rows": metrics["n"],
                            "unique_groups": int(selected["group_id"].nunique()),
                            "mean_frequency": float(
                                row_level.loc[mask, count_column].mean()
                            ),
                            "unseen_validation_rows": int(
                                row_level.loc[mask, count_column].eq(0).sum()
                            ),
                            "mean_residual": metrics["mean_residual"],
                            "mae": metrics["mae"],
                            "rmse": metrics["rmse"],
                            "mape_percent": metrics["mape_percent"],
                            "wape_percent": metrics["wape_percent"],
                            "sparse_frequency_band": bool(band in {"0", "1-4"}),
                        }
                    )
    return row_level, pd.DataFrame(metric_rows)


def build_ensemble_complementarity(oof: pd.DataFrame) -> dict:
    actual = oof["actual_price"].to_numpy(dtype=float)
    ridge_prediction = oof["ridge_prediction"].to_numpy(dtype=float)
    gb_prediction = oof["gradient_boosting_prediction"].to_numpy(dtype=float)
    ensemble_prediction = oof["ensemble_prediction"].to_numpy(dtype=float)
    ridge_residual = actual - ridge_prediction
    gb_residual = actual - gb_prediction
    ensemble_residual = actual - ensemble_prediction
    ridge_absolute = np.abs(ridge_residual)
    gb_absolute = np.abs(gb_residual)
    ensemble_absolute = np.abs(ensemble_residual)
    exact_ridge = ridge_residual == 0
    exact_gb = gb_residual == 0
    both_over = (ridge_residual < 0) & (gb_residual < 0)
    both_under = (ridge_residual > 0) & (gb_residual > 0)
    opposite = (ridge_residual * gb_residual) < 0

    tolerance = 1e-9
    ridge_better = ridge_absolute < gb_absolute - tolerance
    gb_better = gb_absolute < ridge_absolute - tolerance
    component_tie = ~(ridge_better | gb_better)
    ensemble_better_ridge = ensemble_absolute < ridge_absolute - tolerance
    ensemble_better_gb = ensemble_absolute < gb_absolute - tolerance
    ensemble_better_both = ensemble_better_ridge & ensemble_better_gb
    ensemble_better_exactly_one = (
        ensemble_better_ridge ^ ensemble_better_gb
    )
    ensemble_worse_both = (
        ensemble_absolute > np.maximum(ridge_absolute, gb_absolute) + tolerance
    )
    ensemble_tie_ridge = np.isclose(
        ensemble_absolute,
        ridge_absolute,
        atol=tolerance,
        rtol=0.0,
    )
    ensemble_tie_gb = np.isclose(
        ensemble_absolute,
        gb_absolute,
        atol=tolerance,
        rtol=0.0,
    )

    mse_ridge = float(np.mean(np.square(ridge_residual)))
    mse_gb = float(np.mean(np.square(gb_residual)))
    mse_ensemble = float(np.mean(np.square(ensemble_residual)))
    cross_term = float(np.mean(ridge_residual * gb_residual))
    decomposed_mse = (
        0.25 * mse_ridge
        + 0.25 * mse_gb
        + 0.5 * cross_term
    )
    residual_correlation = correlation_pair(
        pd.Series(ridge_residual),
        pd.Series(gb_residual),
    )
    absolute_error_correlation = correlation_pair(
        pd.Series(ridge_absolute),
        pd.Series(gb_absolute),
    )
    return {
        "sample_count": int(len(oof)),
        "residual_definition": "actual_price - predicted_price",
        "direction_definition": {
            "positive_residual": "underprediction",
            "negative_residual": "overprediction",
            "exact_zero": "predicted price equals actual price exactly",
        },
        "component_residual_correlation": residual_correlation,
        "component_absolute_error_correlation": absolute_error_correlation,
        "direction_counts": {
            "both_overpredict": int(both_over.sum()),
            "both_underpredict": int(both_under.sum()),
            "opposite_nonzero_directions": int(opposite.sum()),
            "ridge_exact_zero": int(exact_ridge.sum()),
            "gradient_boosting_exact_zero": int(exact_gb.sum()),
            "either_component_exact_zero": int((exact_ridge | exact_gb).sum()),
        },
        "component_absolute_error_comparison": {
            "ridge_more_accurate": int(ridge_better.sum()),
            "gradient_boosting_more_accurate": int(gb_better.sum()),
            "tie_within_absolute_tolerance": int(component_tie.sum()),
            "tolerance_price_units": tolerance,
        },
        "ensemble_absolute_error_comparison": {
            "ensemble_better_than_both": int(ensemble_better_both.sum()),
            "ensemble_better_than_exactly_one": int(
                ensemble_better_exactly_one.sum()
            ),
            "ensemble_worse_than_both": int(ensemble_worse_both.sum()),
            "ensemble_tied_with_ridge": int(ensemble_tie_ridge.sum()),
            "ensemble_tied_with_gradient_boosting": int(
                ensemble_tie_gb.sum()
            ),
            "tolerance_price_units": tolerance,
        },
        "mse_decomposition": {
            "equation": (
                "MSE(Ensemble)=0.25*MSE(Ridge)+0.25*MSE(Gradient Boosting)"
                "+0.5*mean(Ridge residual*Gradient Boosting residual)"
            ),
            "ridge_mse": mse_ridge,
            "gradient_boosting_mse": mse_gb,
            "mean_residual_product": cross_term,
            "decomposed_ensemble_mse": decomposed_mse,
            "direct_ensemble_mse": mse_ensemble,
            "absolute_difference": abs(decomposed_mse - mse_ensemble),
            "numerical_tolerance": {
                "absolute": METRIC_TOLERANCE["absolute"],
                "relative": METRIC_TOLERANCE["relative"],
            },
            "matches": compare_numeric(decomposed_mse, mse_ensemble),
        },
        "interpretation_note": (
            "Counts describe paired fixed OOF predictions. No weights were "
            "searched or changed. Row-level wins are not independent samples."
        ),
    }


def select_extreme_cases(
    oof: pd.DataFrame,
    frequency_rows: pd.DataFrame,
) -> pd.DataFrame:
    frame = oof.merge(
        frequency_rows,
        on=["development_row", "fold", "group_id"],
        how="left",
        validate="one_to_one",
    )
    residual = frame["residual_ensemble"]
    absolute_error = residual.abs()
    case_specs = [
        (
            "largest_absolute_error_top30",
            absolute_error.sort_values(ascending=False, kind="stable").index[:30],
        ),
        (
            "largest_relative_error_top30",
            frame["relative_error_ensemble"]
            .dropna()
            .sort_values(ascending=False, kind="stable")
            .index[:30],
        ),
        (
            "largest_overprediction_top20",
            residual.loc[residual < 0]
            .sort_values(ascending=True, kind="stable")
            .index[:20],
        ),
        (
            "largest_underprediction_top20",
            residual.loc[residual > 0]
            .sort_values(ascending=False, kind="stable")
            .index[:20],
        ),
        (
            "smallest_absolute_error_top20",
            absolute_error.sort_values(ascending=True, kind="stable").index[:20],
        ),
    ]
    case_frames = []
    for case_name, indices in case_specs:
        selected = frame.loc[indices].copy()
        selected = selected.assign(
            case_type=case_name,
            case_rank=np.arange(1, len(selected) + 1, dtype=int),
        )
        case_frames.append(selected)
    if not case_frames:
        return pd.DataFrame()
    return pd.concat(case_frames, ignore_index=True).sort_values(
        ["case_type", "case_rank"],
        kind="stable",
    )


def numeric_scale(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if not len(values):
        return 1.0
    q25, q75 = np.percentile(values, [25, 75])
    scale = float(q75 - q25)
    if scale <= 0:
        scale = float(np.max(values) - np.min(values))
    return scale if scale > 0 else 1.0


def specification_distances(
    query: pd.Series,
    candidates: pd.DataFrame,
    scales: dict[str, float],
) -> np.ndarray:
    distances = np.zeros(len(candidates), dtype=float)
    for column, weight in SIMILARITY_WEIGHTS.items():
        if column in NUMERIC_COLUMNS:
            query_value = pd.to_numeric(
                pd.Series([query[column]]),
                errors="coerce",
            ).iloc[0]
            candidate_values = pd.to_numeric(
                candidates[column],
                errors="coerce",
            ).to_numpy(dtype=float)
            if pd.isna(query_value):
                component = np.where(np.isnan(candidate_values), 0.0, 1.0)
            else:
                component = np.where(
                    np.isfinite(candidate_values),
                    np.minimum(
                        np.abs(candidate_values - float(query_value))
                        / scales[column],
                        1.0,
                    ),
                    1.0,
                )
        else:
            query_value = _value_key(query[column])
            candidate_values = candidates[column].map(_value_key).to_numpy()
            component = (candidate_values != query_value).astype(float)
        distances += weight * component
    return distances


def find_similar_products(
    extreme_cases: pd.DataFrame,
    context: dict,
) -> pd.DataFrame:
    if extreme_cases.empty:
        return pd.DataFrame()
    query_groups = (
        extreme_cases.groupby("development_row", sort=True)
        .agg(
            case_types=("case_type", lambda values: "|".join(sorted(set(values)))),
            fold=("fold", "first"),
            group_id=("group_id", "first"),
            actual_price=("actual_price", "first"),
            ensemble_prediction=("ensemble_prediction", "first"),
            residual_ensemble=("residual_ensemble", "first"),
        )
        .reset_index()
    )
    output_rows = []
    for query_row in query_groups.itertuples(index=False):
        fold = context["folds"][int(query_row.fold) - 1]
        train_indices = np.asarray(fold["train_indices"], dtype=int)
        training_features = context["features"].iloc[train_indices]
        scales = {
            column: numeric_scale(training_features[column])
            for column in ("RAM", "Storage", "Screen")
        }
        query = context["features"].iloc[int(query_row.development_row)]
        distances = specification_distances(
            query,
            training_features,
            scales,
        )
        neighbor_order = np.lexsort((train_indices, distances))[:5]
        for rank, position in enumerate(neighbor_order, start=1):
            neighbor_index = int(train_indices[position])
            neighbor_features = context["features"].iloc[neighbor_index]
            output_rows.append(
                {
                    "query_development_row": int(query_row.development_row),
                    "query_case_types": query_row.case_types,
                    "query_fold": int(query_row.fold),
                    "query_group_id": int(query_row.group_id),
                    "query_actual_price": float(query_row.actual_price),
                    "query_ensemble_prediction": float(
                        query_row.ensemble_prediction
                    ),
                    "query_ensemble_residual": float(
                        query_row.residual_ensemble
                    ),
                    "similar_rank": rank,
                    "similar_development_row": neighbor_index,
                    "similar_group_id": int(context["groups"][neighbor_index]),
                    "specification_distance": float(distances[position]),
                    "similar_actual_price": float(
                        context["target_values"][neighbor_index]
                    ),
                    **{
                        f"similar_{column}": neighbor_features[column]
                        for column in MODEL_INPUT_COLUMNS
                    },
                    "similarity_method": (
                        "Weighted mixed distance: numeric absolute differences "
                        "scaled by fold-training IQR (fallback range), capped at "
                        "1; categorical mismatch=1, match=0."
                    ),
                    "distance_weights": json.dumps(
                        SIMILARITY_WEIGHTS,
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    "price_and_prediction_error_used_in_distance": False,
                }
            )
    return pd.DataFrame(output_rows)


def run_group_bootstrap(
    oof: pd.DataFrame,
    context: dict,
    checkpoint_dir: Path,
    run_metadata: dict,
    metadata_path: Path,
    *,
    replicate_count: int = BOOTSTRAP_REPLICATES,
    seed: int = RANDOM_STATE,
    progress: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique_groups, inverse = np.unique(
        oof["group_id"].to_numpy(dtype=int),
        return_inverse=True,
    )
    group_count = len(unique_groups)
    if group_count < 2:
        raise ValueError("그룹 Bootstrap에는 최소 2개 고유 그룹이 필요합니다.")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    completed_replicates = set()
    for checkpoint_path in sorted(checkpoint_dir.glob("bootstrap_*.csv")):
        saved = pd.read_csv(checkpoint_path, encoding="utf-8-sig")
        if (
            "run_fingerprint" not in saved
            or not saved["run_fingerprint"].astype(str).eq(
                context["fingerprint"]
            ).all()
        ):
            continue
        if saved.empty:
            continue
        ids = set(pd.to_numeric(saved["bootstrap_id"], errors="raise").astype(int))
        if len(saved) != len(ids) * 6:
            continue
        if any(value < 0 or value >= replicate_count for value in ids):
            continue
        chunks.append(saved)
        completed_replicates.update(ids)

    rng = np.random.default_rng(seed)
    model_predictions = {
        name: oof[column].to_numpy(dtype=float)
        for name, column in MODEL_PREDICTIONS.items()
    }
    actual = oof["actual_price"].to_numpy(dtype=float)
    raw_rows = []
    pending_rows = []

    def checkpoint_rows(rows: list[dict]) -> None:
        if not rows:
            return
        checkpoint_frame = pd.DataFrame(rows)
        start = int(checkpoint_frame["bootstrap_id"].min())
        end = int(checkpoint_frame["bootstrap_id"].max())
        path = checkpoint_dir / f"bootstrap_{start:04d}_{end:04d}.csv"
        write_csv(path, checkpoint_frame)
        run_metadata["bootstrap_completed_replicates"] = sorted(
            completed_replicates
            | set(checkpoint_frame["bootstrap_id"].astype(int))
        )
        run_metadata["current_stage"] = (
            f"bootstrap checkpoint through replicate {end + 1}"
        )
        write_json(metadata_path, run_metadata)

    for bootstrap_id in range(replicate_count):
        sampled_groups = rng.integers(0, group_count, size=group_count)
        if bootstrap_id in completed_replicates:
            continue
        multiplicity = np.bincount(sampled_groups, minlength=group_count)
        sample_weights = multiplicity[inverse].astype(float)
        valid_rows = sample_weights > 0
        metrics = {}
        for model_name, prediction in model_predictions.items():
            y = actual[valid_rows]
            p = prediction[valid_rows]
            weights = sample_weights[valid_rows]
            total_weight = float(weights.sum())
            weighted_mae = float(
                np.average(np.abs(y - p), weights=weights)
            )
            weighted_mse = float(
                np.average(np.square(y - p), weights=weights)
            )
            weighted_variance = float(
                np.average(
                    np.square(y - np.average(y, weights=weights)),
                    weights=weights,
                )
            )
            r2_defined = len(y) >= 2 and weighted_variance > 0
            weighted_r2 = (
                float(r2_score(y, p, sample_weight=weights))
                if r2_defined
                else np.nan
            )
            metrics[model_name] = {
                "r2": weighted_r2,
                "mae": weighted_mae,
                "rmse": float(np.sqrt(weighted_mse)),
                "r2_defined": bool(r2_defined),
            }
            pending_rows.append(
                {
                    "bootstrap_id": bootstrap_id,
                    "result_type": "model",
                    "model": model_name,
                    "comparison": "",
                    **metrics[model_name],
                    "effective_rows": int(valid_rows.sum()),
                    "sampled_group_count": int(group_count),
                    "weighted_row_count": int(total_weight),
                    "undefined_r2": not r2_defined,
                    "replicate_failed": False,
                    "run_fingerprint": context["fingerprint"],
                }
            )
        for comparison, model_left, model_right in BOOTSTRAP_PAIRS:
            left = metrics[model_left]
            right = metrics[model_right]
            r2_delta = (
                left["r2"] - right["r2"]
                if left["r2_defined"] and right["r2_defined"]
                else np.nan
            )
            pending_rows.append(
                {
                    "bootstrap_id": bootstrap_id,
                    "result_type": "paired_difference",
                    "model": "",
                    "comparison": comparison,
                    "r2": r2_delta,
                    "mae": left["mae"] - right["mae"],
                    "rmse": left["rmse"] - right["rmse"],
                    "r2_defined": bool(np.isfinite(r2_delta)),
                    "effective_rows": int(valid_rows.sum()),
                    "sampled_group_count": int(group_count),
                    "weighted_row_count": int(sample_weights.sum()),
                    "undefined_r2": not np.isfinite(r2_delta),
                    "replicate_failed": False,
                    "run_fingerprint": context["fingerprint"],
                }
            )
        completed_replicates.add(bootstrap_id)
        if (bootstrap_id + 1) % BOOTSTRAP_CHUNK_SIZE == 0 or (
            bootstrap_id + 1 == replicate_count
        ):
            checkpoint_rows(pending_rows)
            raw_rows.extend(pending_rows)
            pending_rows = []
            if progress:
                print(
                    f"[Bootstrap] {bootstrap_id + 1}/{replicate_count} "
                    f"그룹 재표집 완료",
                    flush=True,
                )

    if pending_rows:
        checkpoint_rows(pending_rows)
        raw_rows.extend(pending_rows)
    if chunks:
        raw_rows = []
        for frame in chunks:
            raw_rows.extend(frame.to_dict(orient="records"))
        raw_rows.extend(
            row
            for chunk_path in sorted(checkpoint_dir.glob("bootstrap_*.csv"))
            for row in pd.read_csv(
                chunk_path,
                encoding="utf-8-sig",
            ).to_dict(orient="records")
            if int(row["bootstrap_id"]) not in {
                int(value)
                for frame in chunks
                for value in frame["bootstrap_id"].unique()
            }
        )
    bootstrap_raw = pd.DataFrame(raw_rows)
    bootstrap_raw = bootstrap_raw.drop_duplicates(
        ["bootstrap_id", "result_type", "model", "comparison"],
        keep="last",
    )
    expected_records = replicate_count * 6
    if len(bootstrap_raw) != expected_records:
        raise AssertionError(
            f"Bootstrap 결과가 {expected_records}행이 아닙니다: "
            f"{len(bootstrap_raw)}"
        )
    bootstrap_raw = bootstrap_raw.sort_values(
        ["bootstrap_id", "result_type", "model", "comparison"],
        kind="stable",
    ).reset_index(drop=True)
    summaries = []
    for keys, block in bootstrap_raw.groupby(
        ["result_type", "model", "comparison"],
        dropna=False,
        sort=True,
    ):
        result_type, model_name, comparison = keys
        for metric in ("r2", "mae", "rmse"):
            values = pd.to_numeric(block[metric], errors="coerce").dropna()
            summaries.append(
                {
                    "result_type": result_type,
                    "model": model_name,
                    "comparison": comparison,
                    "metric": metric,
                    "replicates_requested": replicate_count,
                    "valid_replicates": int(len(values)),
                    "undefined_r2_replicates": int(
                        block["undefined_r2"].astype(bool).sum()
                    )
                    if metric == "r2"
                    else 0,
                    "failed_replicates": int(
                        block["replicate_failed"].astype(bool).sum()
                    ),
                    "mean": float(values.mean()) if len(values) else np.nan,
                    "median": float(values.median()) if len(values) else np.nan,
                    "percentile_2_5": (
                        float(values.quantile(0.025)) if len(values) else np.nan
                    ),
                    "percentile_97_5": (
                        float(values.quantile(0.975)) if len(values) else np.nan
                    ),
                    "interval_interpretation": (
                        "Percentile range from group resampling of fixed OOF "
                        "predictions; does not include model refitting or "
                        "selection uncertainty and is not an individual-price interval."
                    ),
                }
            )
    return bootstrap_raw, pd.DataFrame(summaries)


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def writer(temporary_path: Path) -> None:
        fig.savefig(
            temporary_path,
            format="png",
            dpi=300,
            bbox_inches="tight",
        )

    atomic_write(path, writer)
    plt.close(fig)


def _model_color(model_name: str) -> str:
    return {
        "Ridge": "#4472C4",
        "Gradient Boosting": "#ED7D31",
        "Ensemble": "#70AD47",
    }[model_name]


def create_figures(
    oof: pd.DataFrame,
    overall: pd.DataFrame,
    price_bins: pd.DataFrame,
    subgroups: pd.DataFrame,
    frequency_rows: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generated = []

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for axis, model_name in zip(axes, MODEL_NAMES):
        prediction = oof[MODEL_PREDICTIONS[model_name]]
        axis.scatter(oof["actual_price"], prediction, alpha=0.65, s=22)
        lower = min(float(oof["actual_price"].min()), float(prediction.min()))
        upper = max(float(oof["actual_price"].max()), float(prediction.max()))
        axis.plot([lower, upper], [lower, upper], "k--", linewidth=1)
        axis.set_title(model_name)
        axis.set_xlabel("Actual price (source unit unconfirmed)")
        axis.set_ylabel("OOF predicted price")
    fig.suptitle("Out-of-fold actual vs predicted prices")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[0])
    generated.append(FIGURE_FILENAMES[0])

    for figure_index, x_column, title, xlabel in (
        (1, "ensemble_prediction", "Residual vs predicted price", "OOF predicted price"),
        (2, "actual_price", "Residual vs actual price", "Actual price (source unit unconfirmed)"),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for axis, model_name in zip(axes, MODEL_NAMES):
            suffix = model_name.lower().replace(" ", "_")
            axis.scatter(
                oof[x_column],
                oof[f"residual_{suffix}"],
                alpha=0.6,
                s=22,
                color=_model_color(model_name),
            )
            axis.axhline(0, color="black", linestyle="--", linewidth=1)
            axis.set_title(model_name)
            axis.set_xlabel(xlabel)
            axis.set_ylabel("Residual (actual - predicted)")
        fig.suptitle(title)
        fig.tight_layout()
        save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[figure_index])
        generated.append(FIGURE_FILENAMES[figure_index])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for axis, model_name in zip(axes, MODEL_NAMES):
        suffix = model_name.lower().replace(" ", "_")
        sns.histplot(
            oof[f"residual_{suffix}"],
            bins=30,
            stat="density",
            kde=True,
            ax=axis,
            color=_model_color(model_name),
        )
        axis.axvline(0, color="black", linestyle="--", linewidth=1)
        axis.set_title(model_name)
        axis.set_xlabel("Residual (actual - predicted)")
        axis.set_ylabel("Density")
    fig.suptitle("Out-of-fold residual distributions")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[3])
    generated.append(FIGURE_FILENAMES[3])

    fig, axis = plt.subplots(figsize=(8, 6))
    for model_name in MODEL_NAMES:
        suffix = model_name.lower().replace(" ", "_")
        values = np.sort(oof[f"absolute_error_{suffix}"].to_numpy(dtype=float))
        y = np.arange(1, len(values) + 1) / len(values)
        axis.plot(values, y, label=model_name, color=_model_color(model_name))
    axis.set_xlabel("Absolute error (source price units)")
    axis.set_ylabel("Empirical cumulative proportion")
    axis.set_title("Absolute error ECDF")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[4])
    generated.append(FIGURE_FILENAMES[4])

    fig, axis = plt.subplots(figsize=(8, 6))
    for model_name in MODEL_NAMES:
        overall_row = overall.loc[overall["model"].eq(model_name)].iloc[0]
        rates = [
            overall_row[f"within_{threshold}pct_fraction"] * 100
            for threshold in PRICE_PERCENT_THRESHOLDS
        ]
        axis.plot(
            PRICE_PERCENT_THRESHOLDS,
            rates,
            marker="o",
            label=model_name,
            color=_model_color(model_name),
        )
    axis.set_xlabel("Relative absolute error threshold (%)")
    axis.set_ylabel("OOF rows within threshold (%)")
    axis.set_title("Relative error coverage (actual price > 0)")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[5])
    generated.append(FIGURE_FILENAMES[5])

    actual_bins = price_bins.loc[
        price_bins["price_basis"].eq("actual_price")
        & price_bins["requested_bins"].eq(5)
    ]
    for figure_index, metric, title, ylabel in (
        (6, "mae", "MAE by actual-price quintile", "MAE (source price units)"),
        (7, "mean_residual", "Residual bias by actual-price quintile", "Mean residual (source price units)"),
    ):
        fig, axis = plt.subplots(figsize=(10, 6))
        for model_name in MODEL_NAMES:
            block = actual_bins.loc[
                actual_bins["model"].eq(model_name)
            ].sort_values("bin_index")
            axis.plot(
                block["bin_index"],
                block[metric],
                marker="o",
                label=model_name,
                color=_model_color(model_name),
            )
        if metric == "mean_residual":
            axis.axhline(0, color="black", linestyle="--", linewidth=1)
        axis.set_xlabel("Actual-price quantile bin (Q1 = lowest)")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.legend()
        fig.tight_layout()
        save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[figure_index])
        generated.append(FIGURE_FILENAMES[figure_index])

    for figure_index, subgroup_name, title in (
        (8, "Brand", "Brand error comparison"),
        (9, "GPU model", "GPU model error comparison"),
        (10, "CPU model", "CPU model error comparison"),
        (11, "RAM", "RAM error comparison"),
    ):
        frame = subgroups.loc[subgroups["subgroup"].eq(subgroup_name)].copy()
        counts = (
            frame.loc[frame["model"].eq("Ensemble")]
            .set_index("category")["validation_rows"]
            .to_dict()
        )
        categories = sorted(
            counts,
            key=lambda category: (-int(counts[category]), str(category)),
        )[:15]
        frame = frame.loc[frame["category"].isin(categories)].copy()
        pivot = frame.pivot(index="category", columns="model", values="mae")
        pivot = pivot.reindex(categories)
        axis = pivot.plot(
            kind="bar",
            figsize=(12, 6),
            color=[_model_color(name) for name in pivot.columns],
        )
        labels = [
            f"{category}{'*' if counts.get(category, 0) < 10 else ''}"
            for category in categories
        ]
        axis.set_xticklabels(labels, rotation=45, ha="right")
        axis.set_xlabel(
            f"{subgroup_name} (* indicates n<10; displayed categories selected by support)"
        )
        axis.set_ylabel("MAE (source price units)")
        axis.set_title(title)
        axis.legend(title="Model")
        axis.figure.tight_layout()
        save_figure(axis.figure, FIGURES_DIR / FIGURE_FILENAMES[figure_index])
        generated.append(FIGURE_FILENAMES[figure_index])

    freq_column = "all_training_count_cpu_gpu_ram"
    fig, axis = plt.subplots(figsize=(9, 6))
    for model_name in MODEL_NAMES:
        suffix = model_name.lower().replace(" ", "_")
        temp = oof[["development_row", f"absolute_error_{suffix}"]].merge(
            frequency_rows[["development_row", freq_column]],
            on="development_row",
            validate="one_to_one",
        )
        axis.scatter(
            temp[freq_column] + 1,
            temp[f"absolute_error_{suffix}"],
            alpha=0.55,
            s=20,
            label=model_name,
            color=_model_color(model_name),
        )
    axis.set_xscale("log")
    axis.set_xlabel("Training count for CPU+GPU+RAM combination (log scale; +1)")
    axis.set_ylabel("Absolute error (source price units)")
    axis.set_title("Training combination frequency vs absolute error")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[12])
    generated.append(FIGURE_FILENAMES[12])

    correlation_matrix = oof[
        ["residual_ridge", "residual_gradient_boosting", "residual_ensemble"]
    ].corr(method="pearson")
    fig, axis = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        correlation_matrix,
        annot=True,
        vmin=-1,
        vmax=1,
        cmap="vlag",
        square=True,
        ax=axis,
        cbar_kws={"label": "Pearson correlation"},
    )
    axis.set_title("OOF component residual correlation")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[13])
    generated.append(FIGURE_FILENAMES[13])

    fig, axis = plt.subplots(figsize=(8, 6))
    component_best = np.minimum(
        oof["absolute_error_ridge"],
        oof["absolute_error_gradient_boosting"],
    )
    axis.scatter(
        component_best,
        oof["absolute_error_ensemble"],
        alpha=0.6,
        s=22,
    )
    upper = float(
        max(component_best.max(), oof["absolute_error_ensemble"].max())
    )
    axis.plot([0, upper], [0, upper], "k--", linewidth=1)
    axis.set_xlabel("Better component absolute error")
    axis.set_ylabel("Ensemble absolute error")
    axis.set_title("Ensemble error vs better component (below line = improvement)")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[14])
    generated.append(FIGURE_FILENAMES[14])

    largest = oof.nlargest(20, "absolute_error_ensemble").sort_values(
        "absolute_error_ensemble",
        ascending=True,
    )
    fig, axis = plt.subplots(figsize=(11, 8))
    axis.barh(
        largest["development_row"].astype(str),
        largest["absolute_error_ensemble"],
        color="#C0504D",
    )
    axis.set_xlabel("Ensemble absolute error (source price units)")
    axis.set_ylabel("Development row identifier")
    axis.set_title("20 largest ensemble OOF errors (all cases retained in CSV)")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[15])
    generated.append(FIGURE_FILENAMES[15])

    bootstrap_models = bootstrap_summary.loc[
        bootstrap_summary["result_type"].eq("model")
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, metric, label in zip(
        axes,
        ("r2", "mae", "rmse"),
        ("R²", "MAE (source price units)", "RMSE (source price units)"),
    ):
        block = bootstrap_models.loc[
            bootstrap_models["metric"].eq(metric)
        ].set_index("model").reindex(MODEL_NAMES)
        centers = block["median"].to_numpy(dtype=float)
        lower = centers - block["percentile_2_5"].to_numpy(dtype=float)
        upper = block["percentile_97_5"].to_numpy(dtype=float) - centers
        positions = np.arange(len(MODEL_NAMES))
        axis.errorbar(
            positions,
            centers,
            yerr=np.vstack([lower, upper]),
            fmt="o",
            capsize=4,
        )
        axis.set_xticks(positions, MODEL_NAMES, rotation=25)
        axis.set_ylabel(label)
        axis.set_title(f"{metric.upper()} median and 95% percentile interval")
    fig.suptitle(
        "Group-bootstrap intervals for fixed OOF predictions (not prediction intervals)"
    )
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[16])
    generated.append(FIGURE_FILENAMES[16])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for axis, model_name in zip(axes, MODEL_NAMES):
        suffix = model_name.lower().replace(" ", "_")
        sns.boxplot(
            data=oof,
            x="fold",
            y=f"residual_{suffix}",
            color=_model_color(model_name),
            ax=axis,
        )
        axis.axhline(0, color="black", linestyle="--", linewidth=1)
        axis.set_title(model_name)
        axis.set_xlabel("GroupKFold fold")
        axis.set_ylabel("Residual (actual - predicted)")
    fig.suptitle("Fold-wise OOF residual comparison")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / FIGURE_FILENAMES[17])
    generated.append(FIGURE_FILENAMES[17])

    if set(generated) != set(FIGURE_FILENAMES):
        raise AssertionError("18개 잔차 그래프가 모두 생성되지 않았습니다.")
    return generated


def _format_metric(value: object, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):,.{digits}f}"


def build_report(
    context: dict,
    oof: pd.DataFrame,
    overall: pd.DataFrame,
    folds: pd.DataFrame,
    price_bins: pd.DataFrame,
    subgroups: pd.DataFrame,
    frequency_metrics: pd.DataFrame,
    correlations: pd.DataFrame,
    complementarity: dict,
    extremes: pd.DataFrame,
    similar: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    oof_evidence: dict,
    warnings: list[str],
    runtime_seconds: float,
    model_hash_after: str,
    data_hash_after: str,
    figures: list[str],
) -> str:
    lines = [
        "LaptopWorth STEP 12-3 잔차 및 오차 심화 분석 보고서",
        "=" * 68,
        f"작성 시각: {datetime.now().astimezone().isoformat()}",
        "",
        "1. 분석 범위와 핵심 방법",
        f"- 개발 데이터 {len(context['development'])}행, 게이밍 개발 데이터 "
        f"{int(context['gaming_mask'].sum())}행, 그룹 {context['group_count']}개.",
        "- 독립 시험 데이터는 열거나 사용하지 않았습니다. 본 보고서는 개발 데이터 "
        "OOF 분석이며 독립 시험 성능을 재평가하지 않았습니다.",
        "- 잔차는 실제 가격 - 예측 가격으로 정의했습니다. 양수는 과소 예측, "
        "음수는 과대 예측입니다.",
        "- 그룹 분할은 기존 03_baseline_models의 make_group_ids와 "
        "make_fold_plan, GroupKFold 5개 분할을 재사용했습니다.",
        "- 전략 A: 검증 그룹을 제외한 나머지 개발 행 전체로 각 fold 모델을 학습합니다.",
        "- OOF 예측 출처: "
        + (
            "현재 실행 지문, 확정 구성, 행별 Fold, 실제 가격, 기본 지표가 "
            "모두 일치한 tuning_oof_predictions.csv를 재사용했습니다."
            if oof_evidence.get("reused")
            else "검증 실패로 확정 파라미터의 fold별 임시 모델을 학습했습니다."
        ),
        f"- 최종 모델 설정은 Ridge alpha={context['final_parameters']['Ridge Regression']['alpha']}, "
        "Gradient Boosting learning_rate=0.15, max_depth=4, "
        "min_samples_leaf=6, n_estimators=300, subsample=0.85, "
        "가중치 50:50으로 고정했습니다.",
        "- 가격 통화와 단위는 확인되지 않았으므로 통화 기호를 부여하지 않았습니다.",
        "",
        "2. OOF 무결성 검증",
        f"- 각 게이밍 행이 정확히 한 번 OOF 검증됨: {len(oof)}행; "
        f"모델별 OOF 데이터 수 {len(oof)}행.",
        f"- Fold별 검증 표본 수: "
        + "; ".join(
            f"F{int(row.fold)}={int(row.validation_rows)}"
            for row in folds.loc[folds["model"].eq("Ensemble")].itertuples()
        ),
        "- 모든 fold에서 학습 그룹과 검증 그룹의 교집합은 0입니다.",
        "- OOF fold 점수는 feature_importance_cv_baseline.csv와 R², MAE, "
        "RMSE를 모두 비교해 일치 여부를 확인했습니다.",
        "",
        "3. 전체 OOF 성능과 잔차",
    ]
    for row in overall.itertuples(index=False):
        lines.append(
            f"- {row.model}: pooled R²={_format_metric(row.r2, 5)}, "
            f"MAE={_format_metric(row.mae)}, RMSE={_format_metric(row.rmse)}, "
            f"평균 잔차={_format_metric(row.mean_residual)}, "
            f"잔차 중앙값={_format_metric(row.median_residual)}, "
            f"MAPE/Median APE={_format_metric(row.mape_percent)}%/"
            f"{_format_metric(row.median_ape_percent)}%, "
            f"WAPE={_format_metric(row.wape_percent)}%."
        )
        lines.append(
            f"  Fold 평균 - pooled: R²={_format_metric(float(row.fold_mean_r2)-float(row.r2), 5)}, "
            f"MAE={_format_metric(float(row.fold_mean_mae)-float(row.mae))}, "
            f"RMSE={_format_metric(float(row.fold_mean_rmse)-float(row.rmse))}."
        )
    ensemble_overall = overall.loc[overall["model"].eq("Ensemble")].iloc[0]
    lines.append(
        "- 앙상블 절대오차 P50/P75/P90/P95/P99: "
        + " / ".join(
            _format_metric(ensemble_overall[f"absolute_error_p{p}"])
            for p in (50, 75, 90, 95, 99)
        )
        + f"; 최대 절대오차={_format_metric(ensemble_overall['max_absolute_error'])}."
    )
    lines.append(
        "- 실제 가격이 0 이하인 행은 상대 오차가 정의되지 않아 MAPE, Median APE, "
        "상대 오차 coverage에서 제외하고 개수를 별도 기록했습니다. WAPE는 "
        "절대 실제값 합을 분모로 사용했습니다."
    )
    lines.append(
        "- Fold별 전체 지표와 모델 점수는 residual_fold_metrics.csv 및 "
        "residual_overall_metrics.csv에 저장했습니다."
    )

    lines.extend(["", "4. 가격 구간 오차"])
    ensemble_actual_bins = price_bins.loc[
        price_bins["model"].eq("Ensemble")
        & price_bins["price_basis"].eq("actual_price")
        & price_bins["requested_bins"].eq(5)
    ].sort_values("bin_index")
    for row in ensemble_actual_bins.itertuples(index=False):
        lines.append(
            f"- 실제가격 Q{int(row.bin_index)} (n={int(row.validation_rows)}, "
            f"그룹={int(row.unique_groups)}, 중앙값={_format_metric(row.price_median)}): "
            f"MAE={_format_metric(row.mae)}, RMSE={_format_metric(row.rmse)}, "
            f"평균 잔차={_format_metric(row.mean_residual)}, "
            f"잔차 SD={_format_metric(row.residual_std)}, "
            f"10% 이내={_format_metric(row.within_10pct_fraction*100, 1)}%."
        )
    ensemble_pred_bins = price_bins.loc[
        price_bins["model"].eq("Ensemble")
        & price_bins["price_basis"].eq("predicted_price")
        & price_bins["requested_bins"].eq(5)
    ].sort_values("bin_index")
    lines.append(
        f"- 예측가격 구간은 {len(ensemble_pred_bins)}개 구간으로 기록했습니다. "
        "실제가격 기반 구간은 사후 오차분석이며, 예측가격 기반 구간은 출력 가격대별 "
        "오차 특성이지 개별 예측의 신뢰구간이 아닙니다."
    )
    tie_bins = price_bins.loc[
        price_bins["actual_bins"].lt(price_bins["requested_bins"])
    ]
    if not tie_bins.empty:
        lines.append(
            f"- 동점 가격의 분위수 경계 중복으로 요청 구간 수보다 적게 생성된 "
            f"가격구간 결과 {len(tie_bins)}건이 있습니다. 실제 구간 수와 원인은 "
            "residual_price_bin_metrics.csv에 기록했습니다."
        )
    else:
        lines.append("- 가격 분위수에서 동점으로 인한 구간 축소는 관찰되지 않았습니다.")
    correlation_ensemble = correlations.loc[
        correlations["model"].eq("Ensemble")
        & correlations["analysis"].eq("price_vs_absolute_error")
    ]
    for row in correlation_ensemble.itertuples(index=False):
        lines.append(
            f"- 앙상블 {row.x_variable}와 절대오차 상관: "
            f"Pearson={_format_metric(row.pearson_r, 4)}, "
            f"Spearman={_format_metric(row.spearman_rho, 4)} "
            f"(n={int(row.valid_pairs)})."
        )
    lines.append(
        "- 가격대별 오차 분산은 잔차 산포와 실제가격 구간별 잔차 표준편차로 "
        "기술적으로 비교했습니다. 실제가격 구간에서의 회귀-평균 현상을 곧바로 "
        "모델 구조 결함으로 해석하지 않습니다."
    )

    lines.extend(["", "5. 브랜드·하드웨어·제품군별 오차"])
    for model_name in MODEL_NAMES:
        block = subgroups.loc[
            subgroups["model"].eq(model_name)
            & subgroups["validation_rows"].ge(10)
            & subgroups["unique_groups"].ge(5)
        ]
        block = block.sort_values(
            ["mae", "validation_rows"],
            ascending=[False, False],
        ).head(5)
        lines.append(f"- {model_name}에서 n>=10 및 그룹>=5 범주 MAE 상위(탐색용):")
        if block.empty:
            lines.append("  - 표시 기준을 만족하는 범주가 없습니다.")
        for row in block.itertuples(index=False):
            lines.append(
                f"  - {row.subgroup}={row.category}: n={int(row.validation_rows)}, "
                f"groups={int(row.unique_groups)}, MAE={_format_metric(row.mae)}, "
                f"RMSE={_format_metric(row.rmse)}."
            )
    rare_count = int(subgroups["sparse_category_n_lt_10"].sum())
    few_group_count = int(subgroups["few_groups_warning"].sum())
    lines.append(
        f"- 전체 subgroup/model 행 중 n<10 희소 표시 {rare_count}건, "
        f"n>=10이지만 고유 그룹<5 경고 {few_group_count}건입니다. "
        "희소 범주도 CSV에서 삭제하지 않았습니다."
    )
    lines.append(
        "- n<10은 탐색용 운영 기준이며 통계적 유의성 기준이 아닙니다. "
        "고유 그룹 5개 미만도 추가 주의 표시일 뿐 유의성 기준이 아닙니다. "
        "가격 단위와 원본 데이터의 수집 시점은 추정하지 않았습니다."
    )

    lines.extend(["", "6. Fold 학습 데이터 내 빈도와 오차"])
    ensemble_frequency = frequency_metrics.loc[
        frequency_metrics["model"].eq("Ensemble")
        & frequency_metrics["frequency_dimension"].eq("cpu_gpu_ram")
    ]
    for training_scope in ("all_training", "gaming_training"):
        lines.append(f"- {training_scope} / CPU+GPU+RAM 조합 빈도:")
        for row in ensemble_frequency.loc[
            ensemble_frequency["training_scope"].eq(training_scope)
        ].sort_values("frequency_band", key=lambda s: s.map(
            {label: index for index, (label, _, _) in enumerate(FREQUENCY_BANDS)}
        )).itertuples(index=False):
            lines.append(
                f"  - 빈도 {row.frequency_band}: n={int(row.validation_rows)}, "
                f"미관측={int(row.unseen_validation_rows)}, "
                f"MAE={_format_metric(row.mae)}, RMSE={_format_metric(row.rmse)}."
            )
    lines.append(
        "- 빈도는 각 fold의 학습 행에서만 계산했습니다. 전체 학습 행과 게이밍 "
        "학습 행을 분리했으며 검증 행이나 독립 시험 행을 count에 포함하지 않았습니다."
    )

    lines.extend(["", "7. Ridge·Gradient Boosting 잔차 보완과 앙상블"])
    residual_corr = complementarity["component_residual_correlation"]
    absolute_corr = complementarity["component_absolute_error_correlation"]
    lines.append(
        f"- 성분 잔차 상관: Pearson={_format_metric(residual_corr['pearson_r'], 4)}, "
        f"Spearman={_format_metric(residual_corr['spearman_rho'], 4)}; "
        f"절대오차 상관: Pearson={_format_metric(absolute_corr['pearson_r'], 4)}, "
        f"Spearman={_format_metric(absolute_corr['spearman_rho'], 4)}."
    )
    direction = complementarity["direction_counts"]
    lines.append(
        f"- 두 모델 모두 과대 예측 {direction['both_overpredict']}, "
        f"모두 과소 예측 {direction['both_underpredict']}, "
        f"방향이 반대인 행 {direction['opposite_nonzero_directions']}; "
        f"성분 잔차가 정확히 0인 행은 Ridge "
        f"{direction['ridge_exact_zero']}, Gradient Boosting "
        f"{direction['gradient_boosting_exact_zero']}입니다."
    )
    comparison = complementarity["ensemble_absolute_error_comparison"]
    lines.append(
        f"- 앙상블 절대오차가 두 성분 모두보다 작은 행 "
        f"{comparison['ensemble_better_than_both']}, 정확히 하나보다 작은 행 "
        f"{comparison['ensemble_better_than_exactly_one']}, 두 성분 모두보다 큰 행 "
        f"{comparison['ensemble_worse_than_both']}입니다."
    )
    decomposition = complementarity["mse_decomposition"]
    lines.append(
        f"- MSE 분해: 직접 계산={_format_metric(decomposition['direct_ensemble_mse'], 6)}, "
        f"분해식={_format_metric(decomposition['decomposed_ensemble_mse'], 6)}, "
        f"차이={decomposition['absolute_difference']:.3g}, "
        f"허용오차 내 일치={decomposition['matches']}."
    )
    lines.append(
        "- 동일 OOF 행에서의 오차 보완 정도를 확인했으며, 새 가중치를 탐색하거나 "
        "확정된 50:50 가중치를 변경하지 않았습니다."
    )

    lines.extend(["", "8. 큰 오차 사례 및 유사 사양"])
    ensemble_extremes = extremes.loc[
        extremes["case_type"].eq("largest_absolute_error_top30")
    ].head(5)
    for row in ensemble_extremes.itertuples(index=False):
        lines.append(
            f"- 행 {int(row.development_row)} (Fold {int(row.fold)}): "
            f"실제={_format_metric(row.actual_price)}, "
            f"예측={_format_metric(row.ensemble_prediction)}, "
            f"잔차={_format_metric(row.residual_ensemble)}, "
            f"상대오차={_format_metric(row.relative_error_ensemble*100, 1)}%, "
            f"제품={row.Brand} / {row.Model}; GPU={row.gpu_model}, "
            f"CPU={row.cpu_model}, RAM={row.RAM}, Storage={row.Storage}."
        )
        neighbors = similar.loc[
            similar["query_development_row"].eq(int(row.development_row))
        ].sort_values("similar_rank")
        if not neighbors.empty:
            neighbor_prices = neighbors["similar_actual_price"].to_numpy(
                dtype=float
            )
            lines.append(
                f"  - Fold 학습 데이터 최근접 {len(neighbors)}개 사양 가격 범위: "
                f"{_format_metric(float(neighbor_prices.min()))}–"
                f"{_format_metric(float(neighbor_prices.max()))}; "
                "거리 계산에는 가격을 사용하지 않았습니다."
            )
    lines.append(
        f"- 극단 사례 테이블은 {len(extremes)}개 case-type별 행을 포함하고, "
        f"유사 제품 탐색은 {len(similar)}개 학습 후보 행을 제공합니다."
    )
    lines.append(
        "- 유사 사양 거리에는 가격과 예측 오차를 사용하지 않았습니다. RAM, Storage, "
        "Screen은 해당 fold 학습 데이터 IQR(불가 시 범위)로 정규화·상한 처리하고, "
        "범주형 일치/불일치와 사전 정의한 가중치를 적용했습니다. 후보의 가격은 "
        "거리 계산 후 설명 목적으로만 기록했습니다."
    )
    lines.append(
        "- 큰 오차는 확인할 분석 사례이지 원본 데이터 오류의 증거가 아닙니다. "
        "관측 사실과 가능한 원인을 구분해야 합니다."
    )

    lines.extend(["", "9. 그룹 단위 Bootstrap"])
    lines.append(
        f"- 고유 그룹 {int(oof['group_id'].nunique())}개를 복원추출해 "
        f"{BOOTSTRAP_REPLICATES:,}회 반복했습니다. 그룹에 속한 행은 함께 포함하고 "
        "OOF 예측값은 고정했습니다."
    )
    for row in bootstrap_summary.loc[
        bootstrap_summary["result_type"].eq("model")
        & bootstrap_summary["metric"].isin(["r2", "mae", "rmse"])
    ].itertuples(index=False):
        lines.append(
            f"- {row.model} {row.metric}: 중앙값={_format_metric(row.median, 5)}, "
            f"95% 백분위 범위=[{_format_metric(row.percentile_2_5, 5)}, "
            f"{_format_metric(row.percentile_97_5, 5)}], "
            f"정의된 재표집={int(row.valid_replicates)}/"
            f"{int(row.replicates_requested)}, "
            f"R² 정의불가={int(row.undefined_r2_replicates)}."
        )
    paired_bootstrap = bootstrap_summary.loc[
        bootstrap_summary["result_type"].eq("paired_difference")
        & bootstrap_summary["comparison"].isin(
            ["Ensemble - Ridge", "Ensemble - Gradient Boosting"]
        )
        & bootstrap_summary["metric"].isin(["mae", "rmse"])
    ]
    lines.append(
        "- Paired model difference는 첫 모델 minus 두 번째 모델입니다. "
        "음수는 첫 모델의 오차가 더 작음을 뜻합니다."
    )
    for row in paired_bootstrap.itertuples(index=False):
        lines.append(
            f"- {row.comparison} {row.metric} 차이: median="
            f"{_format_metric(row.median)}, 95% percentile range="
            f"[{_format_metric(row.percentile_2_5)}, "
            f"{_format_metric(row.percentile_97_5)}]."
        )
    lines.append(
        "- 이 범위는 고정된 OOF 예측에 대한 그룹 재표집 변동성의 근사치입니다. "
        "모델 재학습·선택 불확실성을 포함하는 엄밀한 일반화 성능 신뢰구간이나 "
        "개별 노트북 예측 가격 구간이 아닙니다."
    )

    lines.extend(
        [
            "",
            "10. 한계와 향후 서비스 활용",
            "- 표본은 게이밍 개발 데이터 450개이고, 행은 그룹 단위 Fold 안에서 "
            "평가했습니다. 희소한 하드웨어/제품군의 하위집단 수치는 불안정할 수 있습니다.",
            "- 가격 분위수·상관·빈도 분석은 탐색적입니다. 상관이나 오차 패턴을 "
            "인과관계 또는 제품 사양의 인과효과로 해석하지 않습니다.",
            "- 그룹 Bootstrap은 고정 OOF 예측의 표본 변동성을 보여주며 모델 재학습 "
            "변동성은 반영하지 않습니다.",
            "- 서비스에는 전체 OOF 절대오차 분포, 가격대별 오차, 범주별 표본 수, "
            "학습 빈도와 유사 학습 제품 정보를 설명용으로 제공할 수 있습니다. "
            "이 분석만으로 개별 입력의 예측구간을 보장하지 않습니다.",
            "- 통화 단위와 데이터 수집 시점은 출처가 확인되지 않아 미확인 상태입니다.",
            "",
            "11. 경고, 무결성 및 실행 정보",
            *(
                [f"- {warning}" for warning in warnings]
                if warnings
                else ["- 정식 실행 중 기록된 경고 및 실패가 없습니다."]
            ),
            f"- 실행 시간: {runtime_seconds:.2f}초 ({runtime_seconds/60:.2f}분).",
            f"- 최종 모델 SHA-256 전/후 동일: "
            f"{context['model_hash_before'] == model_hash_after}; "
            f"값={model_hash_after}.",
            f"- development.csv SHA-256 전/후 동일: "
            f"{context['data_hash_before'] == data_hash_after}; "
            f"값={data_hash_after}.",
            "- 독립 시험 데이터 파일은 열지 않았고, 최종 모델을 재학습·수정하지 않았습니다.",
            "- 보고서와 그래프의 가격 축은 출처 단위를 미확인으로 표시했습니다.",
            "",
            "그래프 18개 (300 DPI):",
            *[
                f"- results/figures/residual_analysis/{name}"
                for name in figures
            ],
        ]
    )
    return "\n".join(lines) + "\n"


def initialize_run(context: dict, started_at: str) -> tuple[Path, dict]:
    metadata_path = RESULTS_DIR / "residual_analysis_metadata.json"
    output_paths = [RESULTS_DIR / name for name in OUTPUT_FILENAMES]
    figure_paths = [FIGURES_DIR / name for name in FIGURE_FILENAMES]
    existing_metadata = None
    archived_metadata = None
    if metadata_path.is_file():
        existing_metadata = json.loads(
            metadata_path.read_text(encoding="utf-8-sig")
        )
        if (
            existing_metadata.get("run_fingerprint")
            == context["fingerprint"]
            and existing_metadata.get("status") == "completed"
        ):
            raise FileExistsError(
                "동일 지문의 잔차 분석이 이미 완료되어 있습니다. "
                "기존 결과를 덮어쓰지 않습니다."
            )
        if existing_metadata.get("run_fingerprint") != context["fingerprint"]:
            conflicts = [
                str(path)
                for path in [*output_paths, *figure_paths]
                if path != metadata_path and path.exists()
            ]
            if (
                existing_metadata.get("status") not in {"running", "failed"}
                or conflicts
            ):
                raise ValueError(
                    "이전 잔차 분석의 실행 지문이 다르며 기존 결과가 있습니다. "
                    "덮어쓰지 않습니다."
                )
            archived_metadata = existing_metadata
            existing_metadata = None
    else:
        conflicts = [
            str(path)
            for path in [*output_paths, *figure_paths]
            if path.exists()
        ]
        if conflicts:
            raise FileExistsError(
                "지문 메타데이터 없이 잔차 분석 결과가 이미 있습니다:\n"
                + "\n".join(conflicts)
            )
    checkpoint_dir = CHECKPOINT_ROOT / context["fingerprint"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if archived_metadata is not None:
        write_json(
            checkpoint_dir / "superseded_previous_run.json",
            {
                "previous_metadata": archived_metadata,
                "archived_at": datetime.now().astimezone().isoformat(),
                "checkpoint_reuse": False,
            },
        )
    if existing_metadata is not None:
        metadata = existing_metadata
        metadata["status"] = "running"
        metadata["resumed_at"] = datetime.now().astimezone().isoformat()
    else:
        metadata = {
            "analysis_version": 1,
            "run_fingerprint": context["fingerprint"],
            "status": "running",
            "started_at": started_at,
            "source_sha256": context["source_hashes"],
            "configuration": context["configuration"],
            "development_rows": int(len(context["development"])),
            "gaming_development_rows": int(context["gaming_mask"].sum()),
            "group_count": context["group_count"],
            "folds": context["fold_descriptions"],
            "library_versions": {
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
            "model_file_sha256_before": context["model_hash_before"],
            "development_csv_sha256_before": context["data_hash_before"],
            "tuning_run_fingerprint": context["tuning_fingerprint"],
            "checkpoint_directory": str(
                checkpoint_dir.relative_to(PROJECT_ROOT)
            ),
            "warnings": [],
        }
        if archived_metadata is not None:
            metadata["superseded_previous_run"] = {
                "run_fingerprint": archived_metadata.get("run_fingerprint"),
                "status": archived_metadata.get("status"),
                "checkpoint_reused": False,
            }
    metadata["current_stage"] = "validating and assembling development OOF"
    write_json(metadata_path, metadata)
    return checkpoint_dir, metadata


def run_smoke_test(context: dict) -> dict:
    """정식 결과와 분리된 데이터·OOF·지표·Bootstrap 연결 검사입니다."""
    smoke_started = time.perf_counter()
    predictions, evidence = validate_oof_rows(context)
    oof = attach_oof_features(predictions, context)
    fold_metrics = metrics_by_fold(oof, context)
    overall = build_overall_and_fold_metrics(oof, fold_metrics)
    price_bins = build_price_bins(oof)
    subgroups = build_subgroup_metrics(oof)
    frequency_rows, frequency_metrics = build_training_frequencies(oof, context)
    correlations = build_correlation_table(oof)
    complementarity = build_ensemble_complementarity(oof)
    if not complementarity["mse_decomposition"]["matches"]:
        raise AssertionError("Smoke test MSE 분해가 일치하지 않습니다.")
    extremes = select_extreme_cases(oof, frequency_rows)
    similar = find_similar_products(extremes, context)
    bootstrap_raw, bootstrap_summary = run_group_bootstrap(
        oof,
        context,
        SMOKE_DIR / "bootstrap_checkpoints",
        {"bootstrap_completed_replicates": []},
        SMOKE_DIR / "smoke_metadata.json",
        replicate_count=20,
        seed=RANDOM_STATE,
        progress=False,
    )
    smoke_figures_dir = SMOKE_DIR / "figures"
    original_figures_dir = FIGURES_DIR
    try:
        globals()["FIGURES_DIR"] = smoke_figures_dir
        generated = create_figures(
            oof,
            overall,
            price_bins,
            subgroups,
            frequency_rows,
            bootstrap_summary,
        )
    finally:
        globals()["FIGURES_DIR"] = original_figures_dir
    smoke_report = build_report(
        context,
        oof,
        overall,
        fold_metrics,
        price_bins,
        subgroups,
        frequency_metrics,
        correlations,
        complementarity,
        extremes,
        similar,
        bootstrap_summary,
        evidence,
        ["Smoke-test report only; not formal results."],
        time.perf_counter() - smoke_started,
        sha256_file(MODEL_PATH),
        sha256_file(DEVELOPMENT_CSV),
        generated,
    )
    report = {
        "status": "smoke_test_only_not_formal_results",
        "passed": True,
        "created_at": datetime.now().astimezone().isoformat(),
        "development_rows": len(context["development"]),
        "gaming_oof_rows": len(oof),
        "oof_evidence": evidence,
        "fold_metric_rows": len(fold_metrics),
        "overall_metric_rows": len(overall),
        "price_bin_rows": len(price_bins),
        "subgroup_metric_rows": len(subgroups),
        "frequency_rows": len(frequency_rows),
        "frequency_metric_rows": len(frequency_metrics),
        "correlation_rows": len(correlations),
        "extreme_case_rows": len(extremes),
        "similar_product_rows": len(similar),
        "mse_decomposition_matches": complementarity[
            "mse_decomposition"
        ]["matches"],
        "bootstrap_replicates": 20,
        "bootstrap_raw_rows": len(bootstrap_raw),
        "bootstrap_summary_rows": len(bootstrap_summary),
        "smoke_figures": generated,
        "smoke_report_lines": len(smoke_report.splitlines()),
        "model_sha256_unchanged": (
            sha256_file(MODEL_PATH) == context["model_hash_before"]
        ),
        "development_sha256_unchanged": (
            sha256_file(DEVELOPMENT_CSV) == context["data_hash_before"]
        ),
        "independent_test_data_used": False,
        "note": (
            "이 결과는 20회 소규모 연결 검사이며 정식 2,000회 Bootstrap "
            "및 정식 보고서와 혼합하지 않습니다."
        ),
    }
    write_json(SMOKE_DIR / "smoke_test_report.json", report)
    print(
        f"Smoke test passed (separate output): "
        f"{SMOKE_DIR / 'smoke_test_report.json'}",
        flush=True,
    )
    return report


def run_formal_analysis(context: dict, started_at: str) -> dict:
    run_started = time.perf_counter()
    metadata_path = RESULTS_DIR / "residual_analysis_metadata.json"
    checkpoint_dir, metadata = initialize_run(context, started_at)
    warnings = []
    try:
        print("1/10: validating existing tuning OOF predictions", flush=True)
        try:
            predictions, oof_evidence = validate_oof_rows(context)
        except Exception as error:
            warning = (
                "Existing tuning OOF failed validation and was not reused: "
                f"{type(error).__name__}: {error}"
            )
            warnings.append(warning)
            print(f"OOF reuse rejected; transparent fallback: {warning}", flush=True)
            predictions, oof_evidence = fit_fallback_oof(context)
            oof_evidence["reuse_rejection_reason"] = warning
        oof = attach_oof_features(predictions, context)
        fold_metrics = metrics_by_fold(oof, context)
        overall = build_overall_and_fold_metrics(oof, fold_metrics)

        print("2/10: calculating price-bin and subgroup error summaries", flush=True)
        price_bins = build_price_bins(oof)
        subgroups = build_subgroup_metrics(oof)

        print("3/10: calculating fold-training category frequencies", flush=True)
        frequency_rows, frequency_metrics = build_training_frequencies(
            oof,
            context,
        )
        correlations = build_correlation_table(oof)

        print("4/10: checking ensemble error complementarity", flush=True)
        complementarity = build_ensemble_complementarity(oof)
        if not complementarity["mse_decomposition"]["matches"]:
            raise AssertionError("앙상블 MSE 분해 관계가 수치 오차 내에서 일치하지 않습니다.")

        print("5/10: extracting extreme errors and nearest training specifications", flush=True)
        extremes = select_extreme_cases(oof, frequency_rows)
        similar = find_similar_products(extremes, context)

        print("6/10: running group bootstrap (2,000 replicates)", flush=True)
        metadata["current_stage"] = "group bootstrap"
        write_json(metadata_path, metadata)
        bootstrap_raw, bootstrap_summary = run_group_bootstrap(
            oof,
            context,
            checkpoint_dir / "bootstrap",
            metadata,
            metadata_path,
        )

        print("7/10: generating 18 publication-resolution figures", flush=True)
        figures = create_figures(
            oof,
            overall,
            price_bins,
            subgroups,
            frequency_rows,
            bootstrap_summary,
        )

        model_hash_after = sha256_file(MODEL_PATH)
        data_hash_after = sha256_file(DEVELOPMENT_CSV)
        if model_hash_after != context["model_hash_before"]:
            raise AssertionError("분석 중 저장된 최종 모델 파일이 변경됐습니다.")
        if data_hash_after != context["data_hash_before"]:
            raise AssertionError("분석 중 development.csv가 변경됐습니다.")

        print("8/10: writing OOF and analysis result tables", flush=True)
        output_frames = {
            "residual_oof_predictions.csv": oof,
            "residual_overall_metrics.csv": overall,
            "residual_fold_metrics.csv": fold_metrics,
            "residual_price_bin_metrics.csv": price_bins,
            "residual_subgroup_metrics.csv": subgroups,
            "residual_training_frequency.csv": frequency_rows,
            "residual_frequency_metrics.csv": frequency_metrics,
            "residual_correlation.csv": correlations,
            "residual_extreme_cases.csv": extremes,
            "residual_similar_products.csv": similar,
            "residual_bootstrap_raw.csv": bootstrap_raw,
            "residual_bootstrap_summary.csv": bootstrap_summary,
        }
        for filename, frame in output_frames.items():
            write_csv(RESULTS_DIR / filename, frame)
        write_json(
            RESULTS_DIR / "ensemble_error_complementarity.json",
            complementarity,
        )

        runtime_seconds = time.perf_counter() - run_started
        report_text = build_report(
            context,
            oof,
            overall,
            fold_metrics,
            price_bins,
            subgroups,
            frequency_metrics,
            correlations,
            complementarity,
            extremes,
            similar,
            bootstrap_summary,
            oof_evidence,
            warnings,
            runtime_seconds,
            model_hash_after,
            data_hash_after,
            figures,
        )
        atomic_write(
            RESULTS_DIR / "residual_analysis_report.txt",
            lambda path: path.write_text(report_text, encoding="utf-8-sig"),
        )
        metadata.update(
            {
                "status": "completed",
                "finished_at": datetime.now().astimezone().isoformat(),
                "runtime_seconds": runtime_seconds,
                "current_stage": "completed",
                "oof_source": oof_evidence,
                "oof_rows": len(oof),
                "oof_rows_by_fold": {
                    str(int(key)): int(value)
                    for key, value in oof.groupby("fold").size().items()
                },
                "group_count_in_gaming_oof": int(oof["group_id"].nunique()),
                "frequency_dimensions": list(FREQUENCY_SPECS),
                "similarity_method_weights": SIMILARITY_WEIGHTS,
                "bootstrap": {
                    "replicates": BOOTSTRAP_REPLICATES,
                    "seed": RANDOM_STATE,
                    "unique_groups": int(oof["group_id"].nunique()),
                    "raw_rows": len(bootstrap_raw),
                    "failed_replicates": int(
                        bootstrap_raw["replicate_failed"].astype(bool).sum()
                    ),
                    "undefined_r2_values": int(
                        bootstrap_raw["undefined_r2"].astype(bool).sum()
                    ),
                },
                "mse_decomposition": complementarity["mse_decomposition"],
                "model_file_sha256_after": model_hash_after,
                "development_csv_sha256_after": data_hash_after,
                "model_unchanged": model_hash_after
                == context["model_hash_before"],
                "development_data_unchanged": data_hash_after
                == context["data_hash_before"],
                "warnings": warnings,
                "figures": [
                    str((FIGURES_DIR / name).relative_to(PROJECT_ROOT))
                    for name in figures
                ],
                "output_files": [
                    str((RESULTS_DIR / name).relative_to(PROJECT_ROOT))
                    for name in OUTPUT_FILENAMES
                ],
            }
        )
        write_json(metadata_path, metadata)
        print(
            f"Completed: {len(oof)} OOF rows, "
            f"{len(bootstrap_raw)} bootstrap result rows; "
            f"{runtime_seconds:.1f}s.",
            flush=True,
        )
        return {
            "metadata": metadata,
            "oof": oof,
            "overall": overall,
            "fold_metrics": fold_metrics,
            "price_bins": price_bins,
            "subgroups": subgroups,
            "frequency_rows": frequency_rows,
            "frequency_metrics": frequency_metrics,
            "correlations": correlations,
            "complementarity": complementarity,
            "extremes": extremes,
            "similar": similar,
            "bootstrap_raw": bootstrap_raw,
            "bootstrap_summary": bootstrap_summary,
            "figures": figures,
        }
    except Exception as error:
        metadata.update(
            {
                "status": "failed",
                "failed_at": datetime.now().astimezone().isoformat(),
                "current_stage": metadata.get("current_stage", "unknown"),
                "failure": f"{type(error).__name__}: {error}",
                "warnings": warnings,
            }
        )
        write_json(metadata_path, metadata)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="개발 데이터의 GroupKFold OOF 잔차 및 오차 심화 분석"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="정식 분석 결과와 분리된 소규모 연결 검사를 수행합니다.",
    )
    args = parser.parse_args()
    started_at = datetime.now().astimezone().isoformat()
    context = build_context()
    if args.smoke_test:
        run_smoke_test(context)
        return
    run_formal_analysis(context, started_at)


if __name__ == "__main__":
    main()
