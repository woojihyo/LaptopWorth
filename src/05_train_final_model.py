"""학습 데이터 전체로 확정된 최종 Ridge·Gradient Boosting 앙상블을 학습합니다."""

import hashlib
import importlib.util
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "src"
DEVELOPMENT_CSV = PROJECT_ROOT / "data" / "processed" / "development.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = MODELS_DIR / "laptopworth_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
REPORT_PATH = RESULTS_DIR / "final_training_report.txt"

TARGET_COLUMN = "Final Price"
EXPECTED_DEVELOPMENT_ROWS = 1736
RANDOM_STATE = 42
ENSEMBLE_WEIGHTS = {"ridge": 0.5, "gradient_boosting": 0.5}

RIDGE_PARAMETERS = {
    "alpha": 2,
    "random_state": RANDOM_STATE,
}
GRADIENT_BOOSTING_PARAMETERS = {
    "learning_rate": 0.15,
    "max_depth": 4,
    "min_samples_leaf": 6,
    "n_estimators": 300,
    "subsample": 0.85,
    "random_state": RANDOM_STATE,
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
WRITE_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 1.0
MODEL_FORMAT_VERSION = 1


def load_baseline_helpers():
    """튜닝에서 재사용한 것과 같은 Pipeline 함수를 baseline에서 불러옵니다."""
    if str(SOURCE_DIR) not in sys.path:
        sys.path.insert(0, str(SOURCE_DIR))
    baseline_path = SOURCE_DIR / "03_baseline_models.py"
    spec = importlib.util.spec_from_file_location(
        "laptopworth_baseline_helpers", baseline_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"baseline Pipeline을 불러올 수 없습니다: {baseline_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def boolean_mask(values: pd.Series, column_name: str) -> np.ndarray:
    """CSV의 bool 표기를 확인해 명시적인 True/False 배열로 변환합니다."""
    if values.isna().any():
        raise ValueError(f"{column_name}에 결측값이 있습니다.")

    true_values = {"true", "1", "1.0", "yes"}
    false_values = {"false", "0", "0.0", "no"}
    output = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            output.append(bool(value))
            continue
        normalized = str(value).strip().casefold()
        if normalized in true_values:
            output.append(True)
        elif normalized in false_values:
            output.append(False)
        else:
            raise ValueError(
                f"{column_name}에서 bool로 해석할 수 없는 값이 있습니다: "
                f"{value!r}"
            )
    return np.asarray(output, dtype=bool)


def sha256_file(path: Path) -> str:
    """파일 내용을 일정 크기로 나누어 읽고 SHA-256 지문을 계산합니다."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_outputs_do_not_exist(paths: list[Path]) -> None:
    """예상치 못한 결과 덮어쓰기를 막습니다."""
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "최종 학습 결과 파일이 이미 있어 덮어쓰지 않습니다. "
            "내용을 확인한 뒤 직접 이동하거나 이름을 바꿔 주세요:\n"
            + "\n".join(existing)
        )


def write_atomically(path: Path, writer) -> None:
    """같은 폴더의 임시 파일을 완성한 뒤 교체하며 OneDrive 잠금을 재시도합니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"기존 파일을 덮어쓰지 않습니다: {path}")

    last_error = None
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
            if path.exists():
                raise FileExistsError(f"저장 중 대상 파일이 생겼습니다: {path}")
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


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(actual, predicted))
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
    }


def main() -> None:
    ensure_outputs_do_not_exist([MODEL_PATH, METADATA_PATH, REPORT_PATH])
    if not DEVELOPMENT_CSV.is_file():
        raise FileNotFoundError(f"개발 데이터를 찾을 수 없습니다: {DEVELOPMENT_CSV}")

    development = pd.read_csv(DEVELOPMENT_CSV, encoding="utf-8-sig")
    if len(development) != EXPECTED_DEVELOPMENT_ROWS:
        raise ValueError(
            f"예상한 개발 데이터는 {EXPECTED_DEVELOPMENT_ROWS}행이지만 "
            f"현재 {len(development)}행입니다. 데이터를 임의로 줄이지 않습니다."
        )
    missing_columns = [
        column
        for column in [TARGET_COLUMN, *MODEL_INPUT_COLUMNS]
        if column not in development.columns
    ]
    if missing_columns:
        raise ValueError(
            "개발 데이터에 필요한 열이 없습니다: " + ", ".join(missing_columns)
        )

    target = pd.to_numeric(development[TARGET_COLUMN], errors="coerce")
    target_values = target.to_numpy(dtype=float)
    if not np.isfinite(target_values).all():
        raise ValueError(
            f"{TARGET_COLUMN}에 결측 또는 유한하지 않은 값이 있습니다. "
            "행을 자동으로 제거하지 않습니다."
        )

    gaming_mask = boolean_mask(development["is_gaming"], "is_gaming")
    model_inputs = development[MODEL_INPUT_COLUMNS].copy()
    for column in NUMERIC_COLUMNS:
        model_inputs[column] = pd.to_numeric(
            model_inputs[column], errors="coerce"
        )

    baseline_helpers = load_baseline_helpers()
    ridge_pipeline = baseline_helpers.make_model_pipeline(
        Ridge(**RIDGE_PARAMETERS),
        NUMERIC_COLUMNS,
        CATEGORICAL_COLUMNS,
        scale_numeric=True,
        dense=False,
    )
    gradient_boosting_pipeline = baseline_helpers.make_model_pipeline(
        GradientBoostingRegressor(**GRADIENT_BOOSTING_PARAMETERS),
        NUMERIC_COLUMNS,
        CATEGORICAL_COLUMNS,
        scale_numeric=False,
        dense=True,
    )

    print(
        f"전략 A: 개발 데이터 {len(development)}행 전체로 두 Pipeline을 학습합니다.",
        flush=True,
    )
    ridge_pipeline.fit(model_inputs, target)
    gradient_boosting_pipeline.fit(model_inputs, target)

    ridge_predictions = ridge_pipeline.predict(model_inputs)
    gradient_boosting_predictions = gradient_boosting_pipeline.predict(model_inputs)
    training_predictions = (
        ENSEMBLE_WEIGHTS["ridge"] * ridge_predictions
        + ENSEMBLE_WEIGHTS["gradient_boosting"] * gradient_boosting_predictions
    )
    if not np.isfinite(training_predictions).all():
        raise ValueError("학습 데이터에 대해 유한하지 않은 예측값이 생성됐습니다.")
    training_metrics = calculate_metrics(target_values, training_predictions)

    sample_size = min(32, len(model_inputs))
    sample_inputs = model_inputs.iloc[:sample_size]
    pre_save_predictions = (
        ENSEMBLE_WEIGHTS["ridge"] * ridge_pipeline.predict(sample_inputs)
        + ENSEMBLE_WEIGHTS["gradient_boosting"]
        * gradient_boosting_pipeline.predict(sample_inputs)
    )
    artifact = {
        "model_format_version": MODEL_FORMAT_VERSION,
        "ridge_pipeline": ridge_pipeline,
        "gradient_boosting_pipeline": gradient_boosting_pipeline,
        "weights": ENSEMBLE_WEIGHTS,
        "model_input_columns": MODEL_INPUT_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "target_column": TARGET_COLUMN,
        "training_strategy": "A",
        "parameters": {
            "Ridge Regression": RIDGE_PARAMETERS,
            "Gradient Boosting Regressor": GRADIENT_BOOSTING_PARAMETERS,
        },
        "training_metrics": training_metrics,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    write_atomically(
        MODEL_PATH,
        lambda temporary_path: joblib.dump(
            artifact, temporary_path, compress=3
        ),
    )
    saved_artifact = joblib.load(MODEL_PATH)
    reloaded_predictions = (
        saved_artifact["weights"]["ridge"]
        * saved_artifact["ridge_pipeline"].predict(sample_inputs)
        + saved_artifact["weights"]["gradient_boosting"]
        * saved_artifact["gradient_boosting_pipeline"].predict(sample_inputs)
    )
    max_prediction_difference = float(
        np.max(np.abs(pre_save_predictions - reloaded_predictions))
    )
    np.testing.assert_allclose(
        pre_save_predictions,
        reloaded_predictions,
        rtol=0.0,
        atol=1e-10,
        err_msg="저장 전후 예측값이 일치하지 않습니다.",
    )

    metadata = {
        "model_format_version": MODEL_FORMAT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "model_file": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "training_data_file": str(DEVELOPMENT_CSV.relative_to(PROJECT_ROOT)),
        "training_data_sha256": sha256_file(DEVELOPMENT_CSV),
        "training_strategy": "A: 전체 개발 데이터 사용",
        "training_rows": len(development),
        "gaming_training_rows": int(gaming_mask.sum()),
        "target_column": TARGET_COLUMN,
        "target_min": float(target.min()),
        "target_max": float(target.max()),
        "model_input_columns": MODEL_INPUT_COLUMNS,
        "model_input_dtypes": {
            column: str(model_inputs[column].dtype)
            for column in MODEL_INPUT_COLUMNS
        },
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "parameters": {
            "Ridge Regression": RIDGE_PARAMETERS,
            "Gradient Boosting Regressor": GRADIENT_BOOSTING_PARAMETERS,
            "ensemble_weights": ENSEMBLE_WEIGHTS,
        },
        "training_metrics": training_metrics,
        "save_reload_check": {
            "sample_rows": sample_size,
            "max_absolute_prediction_difference": max_prediction_difference,
            "passed": True,
        },
        "library_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    write_atomically(
        METADATA_PATH,
        lambda temporary_path: temporary_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8-sig",
        ),
    )

    report_lines = [
        "LaptopWorth 최종 모델 학습 보고서",
        "=" * 44,
        f"학습 파일: {DEVELOPMENT_CSV.relative_to(PROJECT_ROOT)}",
        f"학습 전략: A (전체 개발 데이터), 행 수 {len(development)}",
        f"게이밍 개발 행 수: {int(gaming_mask.sum())}",
        "최종 모델: Ridge Regression + Gradient Boosting Regressor",
        "앙상블 가중치: Ridge 0.50, Gradient Boosting 0.50",
        f"Ridge 파라미터: {json.dumps(RIDGE_PARAMETERS, ensure_ascii=False)}",
        "Gradient Boosting 파라미터: "
        + json.dumps(GRADIENT_BOOSTING_PARAMETERS, ensure_ascii=False),
        "",
        "학습 데이터 지표 (시험 성능이 아님)",
        f"- R²: {training_metrics['r2']:.6f}",
        f"- MAE: {training_metrics['mae']:.6f}",
        f"- MSE: {training_metrics['mse']:.6f}",
        f"- RMSE: {training_metrics['rmse']:.6f}",
        "",
        "저장 및 재불러오기 확인",
        f"- 모델: {MODEL_PATH.relative_to(PROJECT_ROOT)}",
        f"- 메타데이터: {METADATA_PATH.relative_to(PROJECT_ROOT)}",
        f"- 확인 표본 수: {sample_size}",
        f"- 저장 전후 최대 절대 예측 차이: {max_prediction_difference:.12g}",
        "- 저장한 Joblib을 다시 불러온 예측값이 허용 오차 내에서 일치했습니다.",
        "",
        "누수 방지",
        "- Final Price는 예측 대상이며 입력 특성에서 제외했습니다.",
        "- Laptop 원문, 행 번호, 그룹 ID는 입력에 포함하지 않았습니다.",
        "- 독립 시험 데이터는 열거나 평가하지 않았습니다.",
    ]
    write_atomically(
        REPORT_PATH,
        lambda temporary_path: temporary_path.write_text(
            "\n".join(report_lines) + "\n",
            encoding="utf-8-sig",
        ),
    )

    print(f"최종 모델 저장: {MODEL_PATH}", flush=True)
    print(f"학습 보고서 저장: {REPORT_PATH}", flush=True)
    print("독립 시험 데이터는 읽지 않았습니다.", flush=True)


if __name__ == "__main__":
    main()
