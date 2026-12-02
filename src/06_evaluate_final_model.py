"""저장된 최종 앙상블을 독립 시험 데이터의 게이밍 행에서 한 번 평가합니다."""

import json
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

# 그래픽 화면 없이도 결과 그림 파일을 저장합니다.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = PROJECT_ROOT / "data" / "processed" / "test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "laptopworth_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
EVALUATION_JSON = RESULTS_DIR / "final_evaluation.json"
EVALUATION_REPORT = RESULTS_DIR / "final_evaluation_report.txt"
PREDICTIONS_CSV = RESULTS_DIR / "final_test_predictions.csv"
SCATTER_PLOT = FIGURES_DIR / "final_test_actual_vs_predicted.png"
RESIDUAL_PLOT = FIGURES_DIR / "final_test_residuals.png"

TARGET_COLUMN = "Final Price"
EXPECTED_GAMING_TEST_ROWS = 108
EXPECTED_WEIGHTS = {"ridge": 0.5, "gradient_boosting": 0.5}
EXPECTED_PARAMETERS = {
    "Ridge Regression": {
        "alpha": 2,
        "random_state": 42,
    },
    "Gradient Boosting Regressor": {
        "learning_rate": 0.15,
        "max_depth": 4,
        "min_samples_leaf": 6,
        "n_estimators": 300,
        "subsample": 0.85,
        "random_state": 42,
    },
}
WRITE_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 1.0
MODEL_FORMAT_VERSION = 1


def ensure_evaluation_has_not_run() -> None:
    """평가 산출물 중 하나라도 있으면 재평가와 덮어쓰기를 막습니다."""
    outputs = [
        EVALUATION_JSON,
        EVALUATION_REPORT,
        PREDICTIONS_CSV,
        SCATTER_PLOT,
        RESIDUAL_PLOT,
    ]
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "최종 평가 산출물이 이미 있습니다. 시험 데이터를 다시 평가하거나 "
            "결과를 덮어쓰지 않습니다. 기존 파일을 검토해 주세요:\n"
            + "\n".join(existing)
        )


def write_atomically(path: Path, writer) -> None:
    """임시 파일을 완성한 뒤 저장하고, OneDrive PermissionError는 재시도합니다."""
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


def boolean_mask(values: pd.Series, column_name: str) -> np.ndarray:
    """CSV의 bool 표기를 모호하지 않게 True/False로 변환합니다."""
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


def validate_model_artifact(artifact: object, metadata: dict) -> dict:
    """저장된 아티팩트의 종류와 사전 확정 설정을 확인합니다."""
    if not isinstance(artifact, dict):
        raise TypeError("Joblib 파일의 최상위 값이 모델 아티팩트 형식이 아닙니다.")
    if artifact.get("model_format_version") != MODEL_FORMAT_VERSION:
        raise ValueError("지원하지 않는 최종 모델 파일 형식입니다.")
    required_keys = {
        "ridge_pipeline",
        "gradient_boosting_pipeline",
        "weights",
        "model_input_columns",
        "numeric_columns",
        "categorical_columns",
        "target_column",
        "parameters",
        "training_metrics",
    }
    missing_keys = required_keys - set(artifact)
    if missing_keys:
        raise ValueError(
            "모델 아티팩트에 필수 항목이 없습니다: "
            + ", ".join(sorted(missing_keys))
        )
    if artifact["target_column"] != TARGET_COLUMN:
        raise ValueError("저장된 모델의 예측 대상이 예상과 다릅니다.")
    if artifact["weights"] != EXPECTED_WEIGHTS:
        raise ValueError("저장된 앙상블 가중치가 확정 설정과 다릅니다.")
    if artifact["parameters"] != EXPECTED_PARAMETERS:
        raise ValueError("저장된 모델 파라미터가 확정 설정과 다릅니다.")
    if metadata.get("parameters", {}).get("Ridge Regression") != (
        EXPECTED_PARAMETERS["Ridge Regression"]
    ):
        raise ValueError("메타데이터의 Ridge 설정이 확정 설정과 다릅니다.")
    if metadata.get("parameters", {}).get("Gradient Boosting Regressor") != (
        EXPECTED_PARAMETERS["Gradient Boosting Regressor"]
    ):
        raise ValueError(
            "메타데이터의 Gradient Boosting 설정이 확정 설정과 다릅니다."
        )
    columns = artifact["model_input_columns"]
    if not isinstance(columns, list) or not columns:
        raise ValueError("모델 입력 특성 목록이 올바르지 않습니다.")
    forbidden = {
        TARGET_COLUMN.casefold(),
        "laptop",
        "group_id",
        "row_number",
        "row_index",
        "development_row",
        "test_row_number",
        "split",
        "fold",
    }
    forbidden_inputs = [
        column for column in columns if str(column).casefold() in forbidden
    ]
    if forbidden_inputs:
        raise ValueError(
            "누수 위험 변수가 모델 입력에 포함되어 있습니다: "
            + ", ".join(forbidden_inputs)
        )
    return artifact


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(actual, predicted))
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
    }


def save_scatter_plot(actual: np.ndarray, predicted: np.ndarray) -> None:
    """실제 가격과 예측 가격의 산점도 및 기준선을 저장합니다."""
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.scatter(actual, predicted, alpha=0.75, edgecolors="none")
    lower = float(min(actual.min(), predicted.min()))
    upper = float(max(actual.max(), predicted.max()))
    if lower == upper:
        lower -= 1.0
        upper += 1.0
    axis.plot([lower, upper], [lower, upper], color="red", linestyle="--")
    axis.set_title("Final Test: Actual vs Predicted")
    axis.set_xlabel("Actual Price")
    axis.set_ylabel("Predicted Price")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    try:
        write_atomically(
            SCATTER_PLOT,
            lambda temporary_path: figure.savefig(
                temporary_path,
                format="png",
                dpi=160,
                bbox_inches="tight",
            ),
        )
    finally:
        plt.close(figure)


def save_residual_plot(predicted: np.ndarray, residuals: np.ndarray) -> None:
    """예측 가격에 따른 잔차 분포와 0 기준선을 저장합니다."""
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.scatter(predicted, residuals, alpha=0.75, edgecolors="none")
    axis.axhline(0.0, color="red", linestyle="--")
    axis.set_title("Final Test: Residuals")
    axis.set_xlabel("Predicted Price")
    axis.set_ylabel("Residual (Actual - Predicted)")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    try:
        write_atomically(
            RESIDUAL_PLOT,
            lambda temporary_path: figure.savefig(
                temporary_path,
                format="png",
                dpi=160,
                bbox_inches="tight",
            ),
        )
    finally:
        plt.close(figure)


def main() -> None:
    # 이미 평가 결과가 있으면 여기서 종료해 시험 데이터를 다시 열지 않습니다.
    ensure_evaluation_has_not_run()
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"최종 모델 파일이 없습니다. 먼저 학습 스크립트를 실행하세요: "
            f"{MODEL_PATH}"
        )
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"모델 메타데이터를 찾을 수 없습니다: {METADATA_PATH}")

    artifact = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8-sig"))
    artifact = validate_model_artifact(artifact, metadata)

    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"독립 시험 파일을 찾을 수 없습니다: {TEST_CSV}")
    test_data = pd.read_csv(TEST_CSV, encoding="utf-8-sig")
    required_columns = {
        TARGET_COLUMN,
        "is_gaming",
        *artifact["model_input_columns"],
    }
    missing_columns = sorted(required_columns - set(test_data.columns))
    if missing_columns:
        raise ValueError(
            "시험 데이터에 필요한 열이 없습니다: " + ", ".join(missing_columns)
        )

    gaming_mask = boolean_mask(test_data["is_gaming"], "is_gaming")
    gaming_indices = np.flatnonzero(gaming_mask)
    if len(gaming_indices) != EXPECTED_GAMING_TEST_ROWS:
        raise ValueError(
            f"예상한 게이밍 시험 행은 {EXPECTED_GAMING_TEST_ROWS}개지만 "
            f"현재 {len(gaming_indices)}개입니다. 표본을 임의로 바꾸지 않습니다."
        )

    gaming_rows = test_data.iloc[gaming_indices]
    actual_series = pd.to_numeric(
        gaming_rows[TARGET_COLUMN], errors="coerce"
    )
    actual = actual_series.to_numpy(dtype=float)
    if not np.isfinite(actual).all():
        raise ValueError(
            "게이밍 시험 표본의 실제 가격에 결측 또는 유한하지 않은 값이 있습니다. "
            "표본을 자동 삭제하지 않습니다."
        )

    input_columns = artifact["model_input_columns"]
    model_inputs = gaming_rows[input_columns].copy()
    numeric_columns = artifact["numeric_columns"]
    for column in numeric_columns:
        if column not in model_inputs.columns:
            raise ValueError(f"모델 입력 숫자 열이 없습니다: {column}")
        model_inputs[column] = pd.to_numeric(
            model_inputs[column], errors="coerce"
        )

    # 여기서는 저장된 Pipeline의 predict만 호출하며 fit이나 fit_transform은 하지 않습니다.
    ridge_predictions = artifact["ridge_pipeline"].predict(model_inputs)
    gradient_boosting_predictions = artifact[
        "gradient_boosting_pipeline"
    ].predict(model_inputs)
    predictions = (
        artifact["weights"]["ridge"] * ridge_predictions
        + artifact["weights"]["gradient_boosting"]
        * gradient_boosting_predictions
    )
    if not np.isfinite(predictions).all():
        raise ValueError("시험 데이터에서 유한하지 않은 예측값이 생성됐습니다.")

    test_metrics = calculate_metrics(actual, predictions)
    residuals = actual - predictions
    training_metrics = artifact["training_metrics"]
    evaluation = {
        "evaluated_at": datetime.now().astimezone().isoformat(),
        "model_file": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "test_data_file": str(TEST_CSV.relative_to(PROJECT_ROOT)),
        "test_rows_total": len(test_data),
        "gaming_test_rows_evaluated": len(gaming_indices),
        "filter": "is_gaming == true",
        "training_metrics": training_metrics,
        "test_metrics": test_metrics,
        "r2_threshold": 0.8,
        "r2_threshold_reached": bool(test_metrics["r2"] >= 0.8),
        "parameters": artifact["parameters"],
        "ensemble_weights": artifact["weights"],
        "training_data_sha256": metadata.get("training_data_sha256"),
        "evaluation_note": (
            "독립 시험 데이터는 평가에만 사용했으며 모델과 전처리기를 학습하지 않았습니다."
        ),
    }

    prediction_rows = pd.DataFrame(
        {
            "test_row_number": gaming_rows.index.to_numpy() + 1,
            "actual_price": actual,
            "predicted_price": predictions,
            "residual_actual_minus_predicted": residuals,
        }
    )
    write_atomically(
        PREDICTIONS_CSV,
        lambda temporary_path: prediction_rows.to_csv(
            temporary_path,
            index=False,
            encoding="utf-8-sig",
        ),
    )
    write_atomically(
        EVALUATION_JSON,
        lambda temporary_path: temporary_path.write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8-sig",
        ),
    )
    save_scatter_plot(actual, predictions)
    save_residual_plot(predictions, residuals)

    threshold_result = (
        "달성" if evaluation["r2_threshold_reached"] else "미달성"
    )
    report_lines = [
        "LaptopWorth 독립 시험 데이터 최종 평가 보고서",
        "=" * 50,
        f"평가 파일: {TEST_CSV.relative_to(PROJECT_ROOT)}",
        f"최종 모델: Ridge + Gradient Boosting (50:50)",
        f"평가 대상: is_gaming=True인 {len(gaming_indices)}개 행",
        "",
        "학습 데이터 지표 (개발 데이터 전체)",
        f"- R²: {training_metrics['r2']:.6f}",
        f"- MAE: {training_metrics['mae']:.6f}",
        f"- MSE: {training_metrics['mse']:.6f}",
        f"- RMSE: {training_metrics['rmse']:.6f}",
        "",
        "독립 시험 데이터 지표 (게이밍 노트북만)",
        f"- R²: {test_metrics['r2']:.6f}",
        f"- MAE: {test_metrics['mae']:.6f}",
        f"- MSE: {test_metrics['mse']:.6f}",
        f"- RMSE: {test_metrics['rmse']:.6f}",
        f"- R² 0.8 기준: {threshold_result}",
        "",
        "평가 절차",
        "- 저장된 Joblib Pipeline의 predict만 사용했으며 fit을 호출하지 않았습니다.",
        "- 가격이나 예측 오차를 기준으로 시험 행을 삭제하지 않았습니다.",
        "- 시험 성능을 이용해 모델 파라미터나 가중치를 변경하지 않았습니다.",
        "- 잔차는 실제 가격 - 예측 가격으로 계산했습니다.",
        "",
        f"예측 결과 CSV: {PREDICTIONS_CSV.relative_to(PROJECT_ROOT)}",
        f"평가 JSON: {EVALUATION_JSON.relative_to(PROJECT_ROOT)}",
        f"산점도: {SCATTER_PLOT.relative_to(PROJECT_ROOT)}",
        f"잔차 그래프: {RESIDUAL_PLOT.relative_to(PROJECT_ROOT)}",
    ]
    write_atomically(
        EVALUATION_REPORT,
        lambda temporary_path: temporary_path.write_text(
            "\n".join(report_lines) + "\n",
            encoding="utf-8-sig",
        ),
    )

    print(
        f"게이밍 시험 표본 {len(gaming_indices)}개 평가 완료. "
        f"시험 R²={test_metrics['r2']:.6f} ({threshold_result})",
        flush=True,
    )
    print(f"결과 보고서: {EVALUATION_REPORT}", flush=True)


if __name__ == "__main__":
    main()
