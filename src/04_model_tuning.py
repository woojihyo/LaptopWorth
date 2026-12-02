"""개발 데이터만으로 그룹 교차검증 하이퍼파라미터 탐색을 수행합니다."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, ParameterSampler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "src"
DEVELOPMENT_CSV = PROJECT_ROOT / "data" / "processed" / "development.csv"
BASELINE_COMPARISON_CSV = PROJECT_ROOT / "results" / "baseline_model_comparison.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TUNING_COMPARISON_CSV = RESULTS_DIR / "tuning_comparison.csv"
TUNING_FOLD_CSV = RESULTS_DIR / "tuning_fold_results.csv"
TUNING_OOF_CSV = RESULTS_DIR / "tuning_oof_predictions.csv"
BEST_MODELS_CSV = RESULTS_DIR / "tuned_best_models.csv"
ENSEMBLE_CSV = RESULTS_DIR / "ensemble_comparison.csv"
NESTED_CV_CSV = RESULTS_DIR / "nested_cv_results.csv"
BEST_PARAMS_JSON = RESULTS_DIR / "best_params.json"
REPORT_TXT = RESULTS_DIR / "tuning_report.txt"
TUNED_PLOT = FIGURES_DIR / "tuned_model_comparison.png"

TARGET_COLUMN = "Final Price"
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 3
MAX_RANDOM_CONFIGS = 15
RIDGE_ALPHAS = [0.01, 0.1, 0.3, 0.5, 1, 2, 3, 5, 10, 20]
ELASTIC_ALPHAS = [0.001, 0.01, 0.1, 0.5, 1]
ELASTIC_L1_RATIOS = [0.1, 0.5, 0.9]
ELASTIC_MAX_ITER = 100000
ENSEMBLE_RIDGE_WEIGHTS = [0.25, 0.5, 0.75]
OOF_PATH_PATTERN = "results/*oof*.csv"
ENSEMBLE_MINIMUM_GAIN = 0.005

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

RANDOM_SEARCH_SPACES = {
    "Gradient Boosting Regressor": {
        "n_estimators": [100, 150, 200, 300],
        "learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
        "max_depth": [2, 3, 4],
        "min_samples_leaf": [2, 4, 6, 10],
        "subsample": [0.7, 0.85, 1.0],
    },
    "Random Forest Regressor": {
        "n_estimators": [100, 150, 200, 300],
        "max_depth": [None, 10, 20, 30],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": [1.0, "sqrt", 0.7],
    },
    "HistGradientBoosting Regressor": {
        "learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
        "max_iter": [50, 100, 150, 200],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [10, 20, 30, 40],
        "l2_regularization": [0.0, 0.1, 1.0, 10.0],
    },
}

COMPARISON_COLUMNS = [
    "configuration_id",
    "model",
    "strategy",
    "params_json",
    "training_r2_mean",
    "mean_validation_r2",
    "validation_r2_std",
    "pooled_oof_r2",
    "mae",
    "mse",
    "rmse",
    "training_time_seconds",
    "successful_folds",
    "total_folds",
    "status",
    "error",
    "run_fingerprint",
]
FOLD_COLUMNS = [
    "phase",
    "outer_fold",
    "configuration_id",
    "model",
    "strategy",
    "params_json",
    "fold",
    "train_rows",
    "gaming_validation_rows",
    "training_r2",
    "validation_r2",
    "mae",
    "mse",
    "rmse",
    "fit_seconds",
    "status",
    "error",
    "run_fingerprint",
]
OOF_COLUMNS = [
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
NESTED_COLUMNS = [
    "record_type",
    "configuration_id",
    "outer_fold",
    "candidate_type",
    "model",
    "strategy",
    "params_json",
    "ensemble_ridge_weight",
    "inner_mean_validation_r2",
    "inner_validation_r2_std",
    "inner_rmse",
    "outer_training_r2",
    "outer_validation_r2",
    "outer_validation_r2_std",
    "outer_mae",
    "outer_mse",
    "outer_rmse",
    "fit_seconds",
    "successful_folds",
    "total_folds",
    "status",
    "error",
    "run_fingerprint",
]


def load_baseline_helpers():
    """기존 baseline의 그룹 ID와 fold 생성 함수를 그대로 재사용합니다."""
    if str(SOURCE_DIR) not in sys.path:
        sys.path.insert(0, str(SOURCE_DIR))
    baseline_path = SOURCE_DIR / "03_baseline_models.py"
    spec = importlib.util.spec_from_file_location(
        "laptopworth_baseline_helpers", baseline_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"기존 baseline 코드를 불러올 수 없습니다: {baseline_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_development_context():
    """개발 데이터와 baseline 요약만 읽고 공통 그룹 fold를 만듭니다."""
    if not DEVELOPMENT_CSV.is_file():
        raise FileNotFoundError(f"개발 데이터를 찾을 수 없습니다: {DEVELOPMENT_CSV}")
    if not BASELINE_COMPARISON_CSV.is_file():
        raise FileNotFoundError(
            "기존 baseline 비교표를 찾을 수 없습니다: "
            f"{BASELINE_COMPARISON_CSV}"
        )

    development = pd.read_csv(DEVELOPMENT_CSV, encoding="utf-8-sig")
    baseline_results = pd.read_csv(BASELINE_COMPARISON_CSV, encoding="utf-8-sig")
    if TARGET_COLUMN not in development.columns:
        raise ValueError(f"예측 대상 컬럼이 없습니다: {TARGET_COLUMN}")
    if "is_gaming" not in development.columns:
        raise ValueError("개발 데이터에 is_gaming 컬럼이 없습니다.")

    required_baseline_columns = {
        "model",
        "strategy",
        "validation_r2_mean",
        "status",
    }
    if not required_baseline_columns.issubset(baseline_results.columns):
        raise ValueError(
            "기존 baseline 비교표에 필요한 열이 없습니다: "
            + ", ".join(sorted(required_baseline_columns))
        )
    if not baseline_results["status"].eq("success").all():
        raise ValueError(
            "기존 baseline 비교표에 실패한 실행이 있어 finalist 선정 전 검토가 필요합니다."
        )

    baseline_helpers = load_baseline_helpers()
    target = pd.to_numeric(development[TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        raise ValueError(
            f"개발 데이터의 {TARGET_COLUMN}에 변환 불가/결측값이 "
            f"{int(target.isna().sum())}개 있습니다. 행은 자동 삭제하지 않습니다."
        )

    excluded = {
        TARGET_COLUMN.casefold(),
        "laptop",
        "group_id",
        "row_number",
        "row_index",
        "development_row",
        "split",
        "fold",
    }
    feature_columns = [
        column
        for column in development.columns
        if column.casefold() not in excluded
        and not column.casefold().startswith("unnamed:")
    ]
    model_features = development[feature_columns].copy()
    required_features = set(NUMERIC_COLUMNS + CATEGORICAL_COLUMNS)
    missing_features = sorted(required_features - set(model_features.columns))
    if missing_features:
        raise ValueError(
            "필수 모델 입력 변수가 없습니다: " + ", ".join(missing_features)
        )
    for column in NUMERIC_COLUMNS:
        model_features[column] = pd.to_numeric(
            model_features[column], errors="coerce"
        )

    gaming_values = development["is_gaming"]
    if gaming_values.isna().any():
        raise ValueError("개발 데이터의 is_gaming 컬럼에 결측값이 있습니다.")
    gaming_mask = gaming_values.astype(bool).to_numpy()
    if not gaming_mask.any():
        raise ValueError("개발 데이터에 게이밍 검증 표본이 없습니다.")

    # 기존 baseline과 같은 그룹 구성 및 GroupKFold 5개 분할을 생성합니다.
    groups = baseline_helpers.make_group_ids(development)
    folds = baseline_helpers.make_fold_plan(model_features, gaming_mask, groups)
    return {
        "development": development,
        "baseline_results": baseline_results,
        "baseline_helpers": baseline_helpers,
        "model_features": model_features,
        "target": target,
        "gaming_mask": gaming_mask,
        "groups": groups,
        "folds": folds,
    }


def build_general_parameter_sets() -> dict[str, list[dict[str, object]]]:
    """고정 Grid와 seeded Randomized Search 조합을 만듭니다."""
    parameters = {
        "Ridge Regression": [
            {"alpha": alpha, "random_state": RANDOM_STATE}
            for alpha in [0.01, 0.1, 0.3, 0.5, 1, 2, 3, 5, 10, 20]
        ],
        "ElasticNet": [
            {
                "alpha": alpha,
                "l1_ratio": l1_ratio,
                "max_iter": ELASTIC_MAX_ITER,
                "random_state": RANDOM_STATE,
            }
            for alpha in ELASTIC_ALPHAS
            for l1_ratio in ELASTIC_L1_RATIOS
        ],
    }
    for model_name, search_space in RANDOM_SEARCH_SPACES.items():
        sampled = list(
            ParameterSampler(
                search_space,
                n_iter=MAX_RANDOM_CONFIGS,
                random_state=RANDOM_STATE,
            )
        )
        for values in sampled:
            values["random_state"] = RANDOM_STATE
            if model_name == "Random Forest Regressor":
                values["n_jobs"] = 1
        parameters[model_name] = sampled
    return parameters


def make_estimator(model_name: str, parameters: dict[str, object]):
    """모델 이름과 파라미터로 매번 새로운 회귀기를 생성합니다."""
    if model_name == "Ridge Regression":
        return Ridge(
            alpha=float(parameters["alpha"]),
            random_state=RANDOM_STATE,
        )
    if model_name == "ElasticNet":
        return ElasticNet(
            alpha=float(parameters["alpha"]),
            l1_ratio=float(parameters["l1_ratio"]),
            max_iter=int(parameters["max_iter"]),
            random_state=RANDOM_STATE,
        )
    if model_name == "Gradient Boosting Regressor":
        return GradientBoostingRegressor(
            n_estimators=int(parameters["n_estimators"]),
            learning_rate=float(parameters["learning_rate"]),
            max_depth=int(parameters["max_depth"]),
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            subsample=float(parameters["subsample"]),
            random_state=RANDOM_STATE,
        )
    if model_name == "Random Forest Regressor":
        return RandomForestRegressor(
            n_estimators=int(parameters["n_estimators"]),
            max_depth=parameters["max_depth"],
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            max_features=parameters["max_features"],
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    if model_name == "HistGradientBoosting Regressor":
        return HistGradientBoostingRegressor(
            learning_rate=float(parameters["learning_rate"]),
            max_iter=int(parameters["max_iter"]),
            max_leaf_nodes=int(parameters["max_leaf_nodes"]),
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            l2_regularization=float(parameters["l2_regularization"]),
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"지원하지 않는 모델입니다: {model_name}")


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"JSON으로 바꿀 수 없는 값입니다: {type(value).__name__}")


def parameters_to_json(parameters: dict[str, object]) -> str:
    return json.dumps(
        parameters,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=_json_default,
    )


def make_configuration_id(
    model_name: str,
    strategy: str,
    parameters_json: str,
    phase: str = "general",
    outer_fold: object = "",
) -> str:
    identity = "|".join(
        [phase, str(outer_fold), model_name, strategy, parameters_json]
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]


def build_configurations(
    parameter_sets: dict[str, list[dict[str, object]]],
    phase: str = "general",
    outer_fold: object = "",
) -> list[dict[str, object]]:
    configurations = []
    for model_name, parameter_values in parameter_sets.items():
        for parameters in parameter_values:
            parameters_json = parameters_to_json(parameters)
            for strategy in ("A", "B"):
                configurations.append(
                    {
                        "phase": phase,
                        "outer_fold": outer_fold,
                        "configuration_id": make_configuration_id(
                            model_name,
                            strategy,
                            parameters_json,
                            phase,
                            outer_fold,
                        ),
                        "model": model_name,
                        "strategy": strategy,
                        "params": parameters,
                        "params_json": parameters_json,
                    }
                )
    return configurations


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_run_fingerprint(
    parameter_sets: dict[str, list[dict[str, object]]],
    development: pd.DataFrame,
) -> tuple[str, dict[str, object]]:
    """데이터·코드·탐색 설정이 바뀌면 이전 중간 결과를 재사용하지 않습니다."""
    source_paths = [
        SOURCE_DIR / "features.py",
        SOURCE_DIR / "02_preprocess.py",
        SOURCE_DIR / "03_baseline_models.py",
        Path(__file__).resolve(),
    ]
    payload = {
        "development_file_sha256": sha256_file(DEVELOPMENT_CSV),
        "baseline_comparison_sha256": sha256_file(BASELINE_COMPARISON_CSV),
        "source_sha256": {
            path.name: sha256_file(path) for path in source_paths
        },
        "versions": {
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "data_shape": list(development.shape),
        "target": TARGET_COLUMN,
        "random_state": RANDOM_STATE,
        "outer_splits": OUTER_SPLITS,
        "inner_splits": INNER_SPLITS,
        "ridge_alphas": RIDGE_ALPHAS,
        "elastic_alphas": ELASTIC_ALPHAS,
        "elastic_l1_ratios": ELASTIC_L1_RATIOS,
        "elastic_max_iter": ELASTIC_MAX_ITER,
        "randomized_max_configs": MAX_RANDOM_CONFIGS,
        "random_search_spaces": RANDOM_SEARCH_SPACES,
        "generated_parameter_sets": parameter_sets,
        "ensemble_ridge_weights": ENSEMBLE_RIDGE_WEIGHTS,
        "nested_minimum_gain": ENSEMBLE_MINIMUM_GAIN,
    }
    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        default=_json_default,
    )
    fingerprint = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return fingerprint, payload


def _atomic_csv(
    rows: list[dict[str, object]],
    columns: list[str],
    path: Path,
) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows, columns=columns).to_csv(
        temporary_path,
        index=False,
        encoding="utf-8-sig",
    )
    os.replace(temporary_path, path)


def save_search_progress(
    comparison_rows: list[dict[str, object]],
    fold_rows: list[dict[str, object]],
    oof_rows: list[dict[str, object]],
) -> None:
    """매 fold와 조합 완료 시 CSV를 갱신해 중단 후 이어갈 수 있게 합니다."""
    _atomic_csv(comparison_rows, COMPARISON_COLUMNS, TUNING_COMPARISON_CSV)
    _atomic_csv(fold_rows, FOLD_COLUMNS, TUNING_FOLD_CSV)
    _atomic_csv(oof_rows, OOF_COLUMNS, TUNING_OOF_CSV)


def save_nested_progress(nested_rows: list[dict[str, object]]) -> None:
    _atomic_csv(nested_rows, NESTED_COLUMNS, NESTED_CV_CSV)


def validate_fingerprint_column(
    path: Path,
    expected_fingerprint: str,
) -> pd.DataFrame:
    table = pd.read_csv(path, encoding="utf-8-sig")
    if "run_fingerprint" not in table.columns:
        raise ValueError(
            f"{path.name}에 실행 지문이 없어 안전하게 재사용할 수 없습니다."
        )
    found = set(table["run_fingerprint"].dropna().astype(str))
    if found and found != {expected_fingerprint}:
        raise ValueError(
            f"{path.name}의 데이터·코드·설정 지문이 현재 실행과 다릅니다. "
            "기존 결과를 보관한 뒤 직접 검토해 주세요."
        )
    return table


def load_or_initialize_results(
    fingerprint: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    core_paths = [TUNING_COMPARISON_CSV, TUNING_FOLD_CSV, TUNING_OOF_CSV]
    all_paths = [
        *core_paths,
        BEST_MODELS_CSV,
        ENSEMBLE_CSV,
        NESTED_CV_CSV,
        BEST_PARAMS_JSON,
        REPORT_TXT,
        TUNED_PLOT,
    ]
    existing_core = [path.exists() for path in core_paths]
    existing_any = [path.exists() for path in all_paths]

    if any(existing_any) and not all(existing_core):
        raise FileExistsError(
            "일부 튜닝 결과 파일만 존재합니다. 기존 결과를 검토·보관한 뒤 "
            "동일한 실행 파일을 복원하거나 정리해 주세요."
        )

    comparison_rows = []
    fold_rows = []
    oof_rows = []
    nested_rows = []
    if all(existing_core):
        comparison_rows = validate_fingerprint_column(
            TUNING_COMPARISON_CSV, fingerprint
        ).to_dict(orient="records")
        fold_rows = validate_fingerprint_column(
            TUNING_FOLD_CSV, fingerprint
        ).to_dict(orient="records")
        oof_rows = validate_fingerprint_column(
            TUNING_OOF_CSV, fingerprint
        ).to_dict(orient="records")

    if NESTED_CV_CSV.exists():
        nested_rows = validate_fingerprint_column(
            NESTED_CV_CSV, fingerprint
        ).to_dict(orient="records")
    if BEST_PARAMS_JSON.exists():
        with BEST_PARAMS_JSON.open("r", encoding="utf-8-sig") as file:
            stored = json.load(file)
        if stored.get("run_fingerprint") != fingerprint:
            raise ValueError(
                "best_params.json의 실행 지문이 달라 재사용을 중단했습니다."
            )
    if REPORT_TXT.exists():
        report_text = REPORT_TXT.read_text(encoding="utf-8-sig")
        if f"실행 지문: {fingerprint}" not in report_text:
            raise ValueError(
                "tuning_report.txt의 실행 지문이 달라 결과를 덮어쓰지 않습니다."
            )
    for path in (BEST_MODELS_CSV, ENSEMBLE_CSV):
        if path.exists():
            validate_fingerprint_column(path, fingerprint)

    return comparison_rows, fold_rows, oof_rows, nested_rows


def make_pipeline(
    baseline_helpers,
    model_name: str,
    parameters: dict[str, object],
):
    estimator = make_estimator(model_name, parameters)
    linear_model = model_name in {"Ridge Regression", "ElasticNet"}
    dense_model = model_name in {
        "Gradient Boosting Regressor",
        "Random Forest Regressor",
        "HistGradientBoosting Regressor",
    }
    return baseline_helpers.make_model_pipeline(
        estimator,
        NUMERIC_COLUMNS,
        CATEGORICAL_COLUMNS,
        scale_numeric=linear_model,
        dense=dense_model,
    )


def training_indices_for_strategy(
    fold: dict[str, object],
    strategy: str,
    gaming_mask: np.ndarray,
) -> np.ndarray:
    all_training = fold["train_indices"]
    if strategy == "A":
        return all_training
    if strategy == "B":
        return all_training[gaming_mask[all_training]]
    raise ValueError(f"알 수 없는 학습 전략입니다: {strategy}")


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    mse = float(mean_squared_error(actual, predicted))
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
    }


def evaluate_configuration(
    configuration: dict[str, object],
    folds: list[dict[str, object]],
    model_features: pd.DataFrame,
    target: pd.Series,
    gaming_mask: np.ndarray,
    baseline_helpers,
    run_fingerprint: str,
    comparison_rows: list[dict[str, object]],
    fold_rows: list[dict[str, object]],
    oof_rows: list[dict[str, object]],
    nested_rows: list[dict[str, object]],
    save_nested: bool = False,
) -> dict[str, object]:
    """한 파라미터 조합을 동일한 gamer-fold에서 평가하고 결과를 저장합니다."""
    model_name = str(configuration["model"])
    strategy = str(configuration["strategy"])
    params_json = str(configuration["params_json"])
    configuration_id = str(configuration["configuration_id"])
    phase = str(configuration["phase"])
    outer_fold = configuration.get("outer_fold", "")
    fold_rows_for_configuration = []
    oof_rows_for_configuration = []
    errors = []
    fit_time_total = 0.0
    total_folds = len(folds)

    for fold in folds:
        fold_number = int(fold["fold"])
        train_indices = training_indices_for_strategy(
            fold, strategy, gaming_mask
        )
        validation_indices = fold["gaming_validation_indices"]
        print(
            f"[{phase} {outer_fold} | {model_name} | 전략 {strategy} | "
            f"{params_json}] fold {fold_number}/{total_folds} 시작",
            flush=True,
        )
        fit_seconds = 0.0
        try:
            pipeline = make_pipeline(
                baseline_helpers, model_name, configuration["params"]
            )
            started = time.perf_counter()
            pipeline.fit(
                model_features.iloc[train_indices],
                target.iloc[train_indices],
            )
            fit_seconds = time.perf_counter() - started
            fit_time_total += fit_seconds
            training_predictions = pipeline.predict(
                model_features.iloc[train_indices]
            )
            validation_predictions = pipeline.predict(
                model_features.iloc[validation_indices]
            )
            if (
                not np.isfinite(training_predictions).all()
                or not np.isfinite(validation_predictions).all()
            ):
                raise ValueError("예측 결과에 유한하지 않은 값이 있습니다.")

            fold_metrics = baseline_helpers.calculate_fold_metrics(
                target.iloc[train_indices],
                training_predictions,
                target.iloc[validation_indices],
                validation_predictions,
            )
            fold_row = {
                "phase": phase,
                "outer_fold": outer_fold,
                "configuration_id": configuration_id,
                "model": model_name,
                "strategy": strategy,
                "params_json": params_json,
                "fold": fold_number,
                "train_rows": len(train_indices),
                "gaming_validation_rows": len(validation_indices),
                "training_r2": fold_metrics["training_r2"],
                "validation_r2": fold_metrics["validation_r2"],
                "mae": fold_metrics["mae"],
                "mse": fold_metrics["mse"],
                "rmse": fold_metrics["rmse"],
                "fit_seconds": fit_seconds,
                "status": "success",
                "error": "",
                "run_fingerprint": run_fingerprint,
            }
            fold_rows_for_configuration.append(fold_row)
            fold_rows.append(fold_row)

            actual_values = target.iloc[validation_indices].to_numpy(dtype=float)
            new_oof_rows = [
                {
                    "phase": phase,
                    "outer_fold": outer_fold,
                    "configuration_id": configuration_id,
                    "model": model_name,
                    "strategy": strategy,
                    "params_json": params_json,
                    "fold": fold_number,
                    "development_row": int(row_index),
                    "is_gaming": True,
                    "actual_price": float(actual),
                    "predicted_price": float(predicted),
                    "run_fingerprint": run_fingerprint,
                }
                for row_index, actual, predicted in zip(
                    validation_indices, actual_values, validation_predictions
                )
            ]
            oof_rows_for_configuration.extend(new_oof_rows)
            oof_rows.extend(new_oof_rows)
            print(
                f"[{model_name} | 전략 {strategy}] fold {fold_number} 완료 "
                f"(학습 R²={fold_metrics['training_r2']:.4f}, "
                f"게이밍 검증 R²={fold_metrics['validation_r2']:.4f}, "
                f"{fit_seconds:.2f}s)",
                flush=True,
            )
        except Exception as error:
            message = f"fold {fold_number}: {type(error).__name__}: {error}"
            errors.append(message)
            fold_row = {
                "phase": phase,
                "outer_fold": outer_fold,
                "configuration_id": configuration_id,
                "model": model_name,
                "strategy": strategy,
                "params_json": params_json,
                "fold": fold_number,
                "train_rows": len(train_indices),
                "gaming_validation_rows": len(validation_indices),
                "training_r2": np.nan,
                "validation_r2": np.nan,
                "mae": np.nan,
                "mse": np.nan,
                "rmse": np.nan,
                "fit_seconds": fit_seconds,
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "run_fingerprint": run_fingerprint,
            }
            fold_rows_for_configuration.append(fold_row)
            fold_rows.append(fold_row)
            print(
                f"[{model_name} | 전략 {strategy}] fold {fold_number} 실패: "
                f"{message}",
                flush=True,
            )

        # 조합 도중 중단되어도 마지막 완료 fold까지는 보존합니다.
        save_search_progress(comparison_rows, fold_rows, oof_rows)
        if save_nested:
            save_nested_progress(nested_rows)

    successful_folds = [
        row
        for row in fold_rows_for_configuration
        if row["status"] == "success"
    ]
    complete = len(successful_folds) == total_folds
    summary = {
        "configuration_id": configuration_id,
        "model": model_name,
        "strategy": strategy,
        "params_json": params_json,
        "training_r2_mean": np.nan,
        "mean_validation_r2": np.nan,
        "validation_r2_std": np.nan,
        "pooled_oof_r2": np.nan,
        "mae": np.nan,
        "mse": np.nan,
        "rmse": np.nan,
        "training_time_seconds": fit_time_total,
        "successful_folds": len(successful_folds),
        "total_folds": total_folds,
        "status": "success" if complete else "failed",
        "error": " | ".join(errors),
        "run_fingerprint": run_fingerprint,
    }

    if complete:
        expected_rows = {
            int(row)
            for fold in folds
            for row in fold["gaming_validation_indices"]
        }
        actual_rows = {
            int(row["development_row"])
            for row in oof_rows_for_configuration
        }
        if (
            len(oof_rows_for_configuration) != len(expected_rows)
            or actual_rows != expected_rows
        ):
            summary["status"] = "failed"
            summary["error"] = (
                "OOF 행이 현재 fold 계획의 게이밍 검증 행과 일치하지 않습니다."
            )
        else:
            y_true = np.asarray(
                [row["actual_price"] for row in oof_rows_for_configuration],
                dtype=float,
            )
            y_pred = np.asarray(
                [row["predicted_price"] for row in oof_rows_for_configuration],
                dtype=float,
            )
            fold_scores = [
                float(row["validation_r2"]) for row in successful_folds
            ]
            summary.update(
                {
                    "training_r2_mean": float(
                        np.mean(
                            [row["training_r2"] for row in successful_folds]
                        )
                    ),
                    "mean_validation_r2": float(np.mean(fold_scores)),
                    "validation_r2_std": float(np.std(fold_scores, ddof=0)),
                    "pooled_oof_r2": float(r2_score(y_true, y_pred)),
                    **calculate_metrics(y_true, y_pred),
                }
            )

    if phase == "general":
        comparison_rows.append(summary)
    elif save_nested:
        nested_rows.append(
            {
                "record_type": "inner_candidate",
                "configuration_id": configuration_id,
                "outer_fold": outer_fold,
                "candidate_type": "inner_search",
                "model": model_name,
                "strategy": strategy,
                "params_json": params_json,
                "ensemble_ridge_weight": np.nan,
                "inner_mean_validation_r2": summary["mean_validation_r2"],
                "inner_validation_r2_std": summary["validation_r2_std"],
                "inner_rmse": summary["rmse"],
                "outer_training_r2": np.nan,
                "outer_validation_r2": np.nan,
                "outer_mae": np.nan,
                "outer_mse": np.nan,
                "outer_rmse": np.nan,
                "fit_seconds": fit_time_total,
                "successful_folds": summary["successful_folds"],
                "total_folds": total_folds,
                "status": summary["status"],
                "error": summary["error"],
                "run_fingerprint": run_fingerprint,
            }
        )
    save_search_progress(comparison_rows, fold_rows, oof_rows)
    if save_nested:
        save_nested_progress(nested_rows)
    print(
        f"조합 완료: {model_name}, 전략 {strategy}, "
        f"{summary['successful_folds']}/{total_folds} fold, "
        f"상태={summary['status']}",
        flush=True,
    )
    return summary


def make_run_configuration(
    model_name: str,
    strategy: str,
    parameters: dict[str, object],
    phase: str,
    outer_fold: object = "",
) -> dict[str, object]:
    params_json = parameters_to_json(parameters)
    return {
        "phase": phase,
        "outer_fold": outer_fold,
        "configuration_id": make_configuration_id(
            model_name, strategy, params_json, phase, outer_fold
        ),
        "model": model_name,
        "strategy": strategy,
        "params": parameters,
        "params_json": params_json,
    }


def run_ridge_smoke_search(context: dict[str, object]) -> None:
    """세 alpha × 두 전략을 5개 fold로 확인하는 작은 사전 탐색입니다."""
    baseline_helpers = context["baseline_helpers"]
    features = context["model_features"]
    target = context["target"]
    gaming_mask = context["gaming_mask"]
    folds = context["folds"]
    smoke_scores = []

    for alpha in (0.1, 1.0, 10.0):
        for strategy in ("A", "B"):
            fold_scores = []
            for fold in folds:
                train_indices = training_indices_for_strategy(
                    fold, strategy, gaming_mask
                )
                validation_indices = fold["gaming_validation_indices"]
                pipeline = baseline_helpers.make_model_pipeline(
                    Ridge(alpha=alpha, random_state=RANDOM_STATE),
                    NUMERIC_COLUMNS,
                    CATEGORICAL_COLUMNS,
                    scale_numeric=True,
                    dense=False,
                )
                pipeline.fit(
                    features.iloc[train_indices],
                    target.iloc[train_indices],
                )
                predictions = pipeline.predict(
                    features.iloc[validation_indices]
                )
                fold_scores.append(
                    float(
                        r2_score(
                            target.iloc[validation_indices],
                            predictions,
                        )
                    )
                )
                print(
                    f"[Ridge 사전 탐색 alpha={alpha}, 전략={strategy}] "
                    f"fold {fold['fold']}/{len(folds)} 완료",
                    flush=True,
                )
            smoke_scores.append(
                {
                    "alpha": alpha,
                    "strategy": strategy,
                    "mean_validation_r2": float(np.mean(fold_scores)),
                }
            )
    print("Ridge 소규모 사전 탐색 통과:", flush=True)
    for row in smoke_scores:
        print(
            f"  alpha={row['alpha']}, 전략={row['strategy']}, "
            f"평균 게이밍 검증 R²={row['mean_validation_r2']:.4f}",
            flush=True,
        )


def build_nested_parameter_sets(
    nonlinear_model: str,
) -> dict[str, list[dict[str, object]]]:
    """Nested CV에는 전체 탐색 최적값이 아닌 사전 정의한 축소 grid를 씁니다."""
    ridge = [
        {"alpha": alpha, "random_state": RANDOM_STATE}
        for alpha in RIDGE_ALPHAS
    ]
    if nonlinear_model == "Gradient Boosting Regressor":
        nonlinear = [
            {
                "n_estimators": 100,
                "learning_rate": 0.05,
                "max_depth": 2,
                "min_samples_leaf": 2,
                "subsample": 0.8,
                "random_state": RANDOM_STATE,
            },
            {
                "n_estimators": 150,
                "learning_rate": 0.05,
                "max_depth": 3,
                "min_samples_leaf": 4,
                "subsample": 0.8,
                "random_state": RANDOM_STATE,
            },
            {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 2,
                "min_samples_leaf": 4,
                "subsample": 1.0,
                "random_state": RANDOM_STATE,
            },
        ]
    elif nonlinear_model == "Random Forest Regressor":
        nonlinear = [
            {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_leaf": 1,
                "max_features": 1.0,
                "random_state": RANDOM_STATE,
                "n_jobs": 1,
            },
            {
                "n_estimators": 150,
                "max_depth": 20,
                "min_samples_leaf": 2,
                "max_features": "sqrt",
                "random_state": RANDOM_STATE,
                "n_jobs": 1,
            },
            {
                "n_estimators": 100,
                "max_depth": 15,
                "min_samples_leaf": 4,
                "max_features": 0.7,
                "random_state": RANDOM_STATE,
                "n_jobs": 1,
            },
        ]
    elif nonlinear_model == "HistGradientBoosting Regressor":
        nonlinear = [
            {
                "learning_rate": 0.05,
                "max_iter": 100,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 20,
                "l2_regularization": 0.0,
                "random_state": RANDOM_STATE,
            },
            {
                "learning_rate": 0.08,
                "max_iter": 150,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "random_state": RANDOM_STATE,
            },
            {
                "learning_rate": 0.05,
                "max_iter": 200,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 30,
                "l2_regularization": 10.0,
                "random_state": RANDOM_STATE,
            },
        ]
    else:
        raise ValueError(f"Nested CV 후보가 아닙니다: {nonlinear_model}")
    return {
        "Ridge Regression": ridge,
        nonlinear_model: nonlinear,
    }


def build_inner_folds(
    outer_train_indices: np.ndarray,
    model_features: pd.DataFrame,
    gaming_mask: np.ndarray,
    groups: np.ndarray,
) -> list[dict[str, object]]:
    """outer 학습 그룹만으로 Inner GroupKFold 3개를 만듭니다."""
    outer_groups = groups[outer_train_indices]
    if len(np.unique(outer_groups)) < INNER_SPLITS:
        raise ValueError(
            f"Inner GroupKFold({INNER_SPLITS}) 그룹 수가 부족합니다."
        )
    splitter = GroupKFold(n_splits=INNER_SPLITS)
    inner_folds = []
    for fold_number, (local_train, local_validation) in enumerate(
        splitter.split(
            model_features.iloc[outer_train_indices],
            groups=outer_groups,
        ),
        start=1,
    ):
        global_train = outer_train_indices[local_train]
        global_validation = outer_train_indices[local_validation]
        gaming_validation = global_validation[
            gaming_mask[global_validation]
        ]
        assert set(groups[global_train]).isdisjoint(
            set(groups[global_validation])
        )
        inner_folds.append(
            {
                "fold": fold_number,
                "train_indices": global_train,
                "gaming_validation_indices": gaming_validation,
            }
        )

    expected = {
        int(index)
        for index in outer_train_indices
        if gaming_mask[index]
    }
    actual = [
        int(index)
        for fold in inner_folds
        for index in fold["gaming_validation_indices"]
    ]
    assert len(actual) == len(expected)
    assert set(actual) == expected
    assert len(actual) == len(set(actual))
    return inner_folds


def rank_candidate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    complete = [
        row
        for row in rows
        if row.get("status") == "success"
        and pd.notna(row.get("mean_validation_r2"))
    ]
    return sorted(
        complete,
        key=lambda row: (
            -float(row["mean_validation_r2"]),
            float(row["validation_r2_std"]),
            float(row["rmse"]),
            1 if row["model"] in {"Ridge Regression", "ElasticNet"} else 2,
        ),
    )


def index_oof_rows(rows: list[dict[str, object]]) -> dict[int, dict[str, object]]:
    indexed = {}
    for row in rows:
        key = int(row["development_row"])
        if key in indexed:
            raise ValueError(f"중복된 OOF 개발 행이 있습니다: {key}")
        indexed[key] = row
    return indexed


def compare_oof_alignment(
    first_rows: list[dict[str, object]],
    second_rows: list[dict[str, object]],
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """앙상블 두 모델이 동일한 실제 행·fold·실제 가격을 썼는지 확인합니다."""
    first = index_oof_rows(first_rows)
    second = index_oof_rows(second_rows)
    if set(first) != set(second):
        raise ValueError("앙상블 구성 모델의 OOF 검증 행 집합이 다릅니다.")
    row_order = sorted(first)
    folds_first = np.asarray([first[row]["fold"] for row in row_order])
    folds_second = np.asarray([second[row]["fold"] for row in row_order])
    actual_first = np.asarray(
        [first[row]["actual_price"] for row in row_order], dtype=float
    )
    actual_second = np.asarray(
        [second[row]["actual_price"] for row in row_order], dtype=float
    )
    if not np.array_equal(folds_first, folds_second):
        raise ValueError("앙상블 구성 모델의 fold 배치가 다릅니다.")
    if not np.array_equal(actual_first, actual_second):
        raise ValueError("앙상블 구성 모델의 실제 가격 행 정렬이 다릅니다.")
    first_predictions = np.asarray(
        [first[row]["predicted_price"] for row in row_order], dtype=float
    )
    second_predictions = np.asarray(
        [second[row]["predicted_price"] for row in row_order], dtype=float
    )
    return (
        row_order,
        folds_first,
        actual_first,
        first_predictions,
        second_predictions,
    )


def fold_score_summary(
    actual: np.ndarray,
    predicted: np.ndarray,
    fold_ids: np.ndarray,
) -> dict[str, float]:
    fold_scores = []
    for fold_number in sorted(np.unique(fold_ids)):
        mask = fold_ids == fold_number
        fold_scores.append(float(r2_score(actual[mask], predicted[mask])))
    return {
        "mean_validation_r2": float(np.mean(fold_scores)),
        "validation_r2_std": float(np.std(fold_scores, ddof=0)),
        "pooled_oof_r2": float(r2_score(actual, predicted)),
        **calculate_metrics(actual, predicted),
    }


def build_ensemble_comparison(
    comparison_rows: list[dict[str, object]],
    oof_rows: list[dict[str, object]],
    run_fingerprint: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    general_rows = [
        row
        for row in comparison_rows
        if row.get("status") == "success"
    ]
    output_rows = []
    selections = {}
    non_linear_models = {
        "Gradient Boosting Regressor",
        "Random Forest Regressor",
        "HistGradientBoosting Regressor",
    }

    for strategy in ("A", "B"):
        strategy_rows = [row for row in general_rows if row["strategy"] == strategy]
        ranked_ridge = rank_candidate_rows(
            [row for row in strategy_rows if row["model"] == "Ridge Regression"]
        )
        ranked_nonlinear = rank_candidate_rows(
            [row for row in strategy_rows if row["model"] in non_linear_models]
        )
        if not ranked_ridge or not ranked_nonlinear:
            selections[strategy] = {"status": "no_complete_pair"}
            continue
        ridge = ranked_ridge[0]
        nonlinear = ranked_nonlinear[0]
        ridge_oof = [
            row
            for row in oof_rows
            if row.get("phase") == "general"
            and row["configuration_id"] == ridge["configuration_id"]
        ]
        nonlinear_oof = [
            row
            for row in oof_rows
            if row.get("phase") == "general"
            and row["configuration_id"] == nonlinear["configuration_id"]
        ]
        (
            row_order,
            fold_ids,
            actual,
            ridge_predictions,
            nonlinear_predictions,
        ) = compare_oof_alignment(ridge_oof, nonlinear_oof)

        best_single_pooled = max(
            float(ridge["pooled_oof_r2"]),
            float(nonlinear["pooled_oof_r2"]),
        )
        ensemble_rows = []
        for ridge_weight in ENSEMBLE_RIDGE_WEIGHTS:
            prediction = (
                ridge_weight * ridge_predictions
                + (1.0 - ridge_weight) * nonlinear_predictions
            )
            metrics = fold_score_summary(actual, prediction, fold_ids)
            ensemble_rows.append(
                {
                    "ridge_weight": ridge_weight,
                    **metrics,
                    "pooled_r2_gain_vs_best_single": (
                        metrics["pooled_oof_r2"] - best_single_pooled
                    ),
                }
            )
        best_ensemble = sorted(
            ensemble_rows,
            key=lambda row: (
                -row["mean_validation_r2"],
                row["validation_r2_std"],
                row["rmse"],
            ),
        )[0]
        selections[strategy] = {
            "status": "success",
            "ridge_configuration_id": ridge["configuration_id"],
            "ridge_model": ridge["model"],
            "ridge_params": json.loads(ridge["params_json"]),
            "nonlinear_configuration_id": nonlinear["configuration_id"],
            "nonlinear_model": nonlinear["model"],
            "nonlinear_params": json.loads(nonlinear["params_json"]),
            "best_ridge_weight": best_ensemble["ridge_weight"],
            "best_inner_oof": best_ensemble,
            "common_oof_rows": len(row_order),
        }
        for result in ensemble_rows:
            pooled_gain = result["pooled_r2_gain_vs_best_single"]
            output_rows.append(
                {
                    "strategy": strategy,
                    "ridge_model": ridge["model"],
                    "ridge_params_json": ridge["params_json"],
                    "nonlinear_model": nonlinear["model"],
                    "nonlinear_params_json": nonlinear["params_json"],
                    "ridge_weight": result["ridge_weight"],
                    "nonlinear_weight": 1.0 - result["ridge_weight"],
                    "mean_validation_r2": result["mean_validation_r2"],
                    "validation_r2_std": result["validation_r2_std"],
                    "pooled_oof_r2": result["pooled_oof_r2"],
                    "mae": result["mae"],
                    "mse": result["mse"],
                    "rmse": result["rmse"],
                    "pooled_r2_gain_vs_best_single": pooled_gain,
                    "common_oof_rows": len(row_order),
                    "row_and_fold_alignment": "passed",
                    "recommendation": (
                        "single model preferred"
                        if pooled_gain <= ENSEMBLE_MINIMUM_GAIN
                        else "ensemble is a candidate; confirm with Nested CV"
                    ),
                    "run_fingerprint": run_fingerprint,
                }
            )

    return pd.DataFrame(output_rows), selections


def _nested_result_row(
    record_type: str,
    configuration_id: str,
    outer_fold: object,
    candidate_type: str,
    model: str,
    strategy: str,
    params_json: str,
    run_fingerprint: str,
    **values,
) -> dict[str, object]:
    row = {
        "record_type": record_type,
        "configuration_id": configuration_id,
        "outer_fold": outer_fold,
        "candidate_type": candidate_type,
        "model": model,
        "strategy": strategy,
        "params_json": params_json,
        "ensemble_ridge_weight": np.nan,
        "inner_mean_validation_r2": np.nan,
        "inner_validation_r2_std": np.nan,
        "inner_rmse": np.nan,
        "outer_training_r2": np.nan,
        "outer_validation_r2": np.nan,
        "outer_mae": np.nan,
        "outer_mse": np.nan,
        "outer_rmse": np.nan,
        "fit_seconds": np.nan,
        "successful_folds": np.nan,
        "total_folds": np.nan,
        "status": "success",
        "error": "",
        "run_fingerprint": run_fingerprint,
    }
    row.update(values)
    return row


def inner_oof_for_configuration(
    oof_rows: list[dict[str, object]],
    configuration_id: str,
    outer_fold: int,
) -> list[dict[str, object]]:
    def fold_matches(value: object) -> bool:
        try:
            return int(float(value)) == outer_fold
        except (TypeError, ValueError):
            return False

    return [
        row
        for row in oof_rows
        if row.get("phase") == "nested_inner"
        and fold_matches(row.get("outer_fold"))
        and row["configuration_id"] == configuration_id
    ]


def run_nested_cv(
    context: dict[str, object],
    nonlinear_model: str,
    run_fingerprint: str,
    comparison_rows: list[dict[str, object]],
    fold_rows: list[dict[str, object]],
    oof_rows: list[dict[str, object]],
    nested_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    features = context["model_features"]
    target = context["target"]
    gaming_mask = context["gaming_mask"]
    groups = context["groups"]
    baseline_helpers = context["baseline_helpers"]
    outer_folds = context["folds"]
    parameter_sets = build_nested_parameter_sets(nonlinear_model)

    # 요약은 매 실행에서 다시 계산하고, 완료된 inner 조합·outer 평가 행은 보존합니다.
    nested_rows[:] = [
        row for row in nested_rows if row.get("record_type") != "summary"
    ]
    save_nested_progress(nested_rows)
    candidate_families = ["Ridge Regression", nonlinear_model]
    print(
        "Nested CV 후보 모델:",
        ", ".join(candidate_families),
        flush=True,
    )

    for outer_fold in outer_folds:
        outer_number = int(outer_fold["fold"])
        outer_train_indices = outer_fold["train_indices"]
        outer_validation_indices = outer_fold["gaming_validation_indices"]
        inner_folds = build_inner_folds(
            outer_train_indices,
            features,
            gaming_mask,
            groups,
        )
        configs = build_configurations(
            parameter_sets,
            phase="nested_inner",
            outer_fold=outer_number,
        )
        inner_outcomes = []

        for config_number, configuration in enumerate(configs, start=1):
            configuration_id = str(configuration["configuration_id"])
            existing_summary = next(
                (
                    row
                    for row in nested_rows
                    if row.get("record_type") == "inner_candidate"
                    and row.get("configuration_id") == configuration_id
                ),
                None,
            )
            expected_inner_rows = {
                int(index)
                for fold in inner_folds
                for index in fold["gaming_validation_indices"]
            }
            saved_oof = inner_oof_for_configuration(
                oof_rows, configuration_id, outer_number
            )
            if (
                existing_summary
                and existing_summary.get("status") == "success"
                and {int(row["development_row"]) for row in saved_oof}
                == expected_inner_rows
                and len(saved_oof) == len(expected_inner_rows)
            ):
                print(
                    f"[Nested outer {outer_number} | "
                    f"{configuration['model']} | 전략 {configuration['strategy']}] "
                    f"완료된 inner 조합 재사용 "
                    f"({config_number}/{len(configs)})",
                    flush=True,
                )
                outcome = {
                    "configuration_id": configuration_id,
                    "model": existing_summary["model"],
                    "strategy": existing_summary["strategy"],
                    "params_json": existing_summary["params_json"],
                    "mean_validation_r2": existing_summary[
                        "inner_mean_validation_r2"
                    ],
                    "validation_r2_std": existing_summary[
                        "inner_validation_r2_std"
                    ],
                    "rmse": existing_summary["inner_rmse"],
                    "status": existing_summary["status"],
                }
            else:
                if existing_summary:
                    nested_rows[:] = [
                        row
                        for row in nested_rows
                        if row.get("configuration_id") != configuration_id
                    ]
                fold_rows[:] = [
                    row for row in fold_rows
                    if row.get("configuration_id") != configuration_id
                ]
                oof_rows[:] = [
                    row for row in oof_rows
                    if row.get("configuration_id") != configuration_id
                ]
                print(
                    f"[Nested outer {outer_number}] "
                    f"inner 조합 {config_number}/{len(configs)}: "
                    f"{configuration['model']} {configuration['params_json']} "
                    f"전략 {configuration['strategy']}",
                    flush=True,
                )
                outcome = evaluate_configuration(
                    configuration,
                    inner_folds,
                    features,
                    target,
                    gaming_mask,
                    baseline_helpers,
                    run_fingerprint,
                    comparison_rows,
                    fold_rows,
                    oof_rows,
                    nested_rows,
                    save_nested=True,
                )

            if outcome.get("status") == "success":
                inner_outcomes.append(
                    {
                        "summary": outcome,
                        "configuration": configuration,
                        "oof": inner_oof_for_configuration(
                            oof_rows, configuration_id, outer_number
                        ),
                    }
                )

        ridge_outcomes = [
            outcome
            for outcome in inner_outcomes
            if outcome["configuration"]["model"] == "Ridge Regression"
        ]
        nonlinear_outcomes = [
            outcome
            for outcome in inner_outcomes
            if outcome["configuration"]["model"] == nonlinear_model
        ]
        ranked_ridge = rank_candidate_rows(
            [outcome["summary"] for outcome in ridge_outcomes]
        )
        ranked_nonlinear = rank_candidate_rows(
            [outcome["summary"] for outcome in nonlinear_outcomes]
        )
        if not ranked_ridge or not ranked_nonlinear:
            nested_rows.append(
                _nested_result_row(
                    "outer_fold",
                    f"outer-{outer_number}-selection-failed",
                    outer_number,
                    "selection",
                    "Ridge Regression + " + nonlinear_model,
                    "inner search",
                    "",
                    run_fingerprint,
                    status="failed",
                    error="유효한 Ridge 또는 비선형 inner 후보가 없습니다.",
                    total_folds=1,
                    successful_folds=0,
                )
            )
            save_nested_progress(nested_rows)
            continue

        best_ridge_summary = ranked_ridge[0]
        best_nonlinear_summary = ranked_nonlinear[0]
        best_ridge = next(
            outcome
            for outcome in ridge_outcomes
            if outcome["summary"]["configuration_id"]
            == best_ridge_summary["configuration_id"]
        )
        best_nonlinear = next(
            outcome
            for outcome in nonlinear_outcomes
            if outcome["summary"]["configuration_id"]
            == best_nonlinear_summary["configuration_id"]
        )
        (
            _,
            inner_fold_ids,
            inner_actual,
            inner_ridge_predictions,
            inner_nonlinear_predictions,
        ) = compare_oof_alignment(best_ridge["oof"], best_nonlinear["oof"])

        inner_ensemble_options = []
        for ridge_weight in ENSEMBLE_RIDGE_WEIGHTS:
            blended = (
                ridge_weight * inner_ridge_predictions
                + (1.0 - ridge_weight) * inner_nonlinear_predictions
            )
            inner_ensemble_options.append(
                {
                    "ridge_weight": ridge_weight,
                    **fold_score_summary(inner_actual, blended, inner_fold_ids),
                }
            )
        best_inner_ensemble = sorted(
            inner_ensemble_options,
            key=lambda row: (
                -row["mean_validation_r2"],
                row["validation_r2_std"],
                row["rmse"],
            ),
        )[0]

        cached_outer_rows = [
            row
            for row in nested_rows
            if row.get("record_type") == "outer_fold"
            and _same_fold_number(row.get("outer_fold"), outer_number)
            and row.get("candidate_type") in {"ridge", "nonlinear", "ensemble"}
        ]
        cached_types = {row["candidate_type"] for row in cached_outer_rows}
        if cached_types == {"ridge", "nonlinear", "ensemble"}:
            print(
                f"[Nested outer {outer_number}] 완료된 outer 평가 재사용",
                flush=True,
            )
            continue
        nested_rows[:] = [
            row
            for row in nested_rows
            if not (
                row.get("record_type") == "outer_fold"
                and _same_fold_number(row.get("outer_fold"), outer_number)
                and row.get("candidate_type")
                in {"ridge", "nonlinear", "ensemble"}
            )
        ]

        selected_models = [
            {
                "candidate_type": "ridge",
                "configuration": best_ridge["configuration"],
                "inner_summary": best_ridge["summary"],
                "weight": None,
            },
            {
                "candidate_type": "nonlinear",
                "configuration": best_nonlinear["configuration"],
                "inner_summary": best_nonlinear["summary"],
                "weight": None,
            },
        ]
        ridge_configuration = best_ridge["configuration"]
        nonlinear_configuration = best_nonlinear["configuration"]
        ensemble_parameters = {
            "ridge_configuration_id": ridge_configuration["configuration_id"],
            "ridge_params": ridge_configuration["params"],
            "ridge_strategy": ridge_configuration["strategy"],
            "nonlinear_configuration_id": nonlinear_configuration[
                "configuration_id"
            ],
            "nonlinear_model": nonlinear_model,
            "nonlinear_params": nonlinear_configuration["params"],
            "nonlinear_strategy": nonlinear_configuration["strategy"],
            "ridge_weight": best_inner_ensemble["ridge_weight"],
            "nonlinear_weight": 1.0 - best_inner_ensemble["ridge_weight"],
        }
        selected_models.append(
            {
                "candidate_type": "ensemble",
                "configuration": None,
                "inner_summary": best_inner_ensemble,
                "weight": best_inner_ensemble["ridge_weight"],
                "ensemble_parameters": ensemble_parameters,
            }
        )

        cached_by_type = {row["candidate_type"]: row for row in cached_outer_rows}
        for candidate in selected_models:
            candidate_type = candidate["candidate_type"]
            if candidate_type in cached_by_type:
                continue
            print(
                f"[Nested outer {outer_number}] 외부 검증: "
                f"{candidate_type}",
                flush=True,
            )
            try:
                if candidate_type == "ensemble":
                    ridge_pipeline = make_pipeline(
                        baseline_helpers,
                        str(ridge_configuration["model"]),
                        ridge_configuration["params"],
                    )
                    nonlinear_pipeline = make_pipeline(
                        baseline_helpers,
                        str(nonlinear_configuration["model"]),
                        nonlinear_configuration["params"],
                    )
                    ridge_train = training_indices_for_strategy(
                        {
                            "train_indices": outer_train_indices,
                        },
                        str(ridge_configuration["strategy"]),
                        gaming_mask,
                    )
                    nonlinear_train = training_indices_for_strategy(
                        {
                            "train_indices": outer_train_indices,
                        },
                        str(nonlinear_configuration["strategy"]),
                        gaming_mask,
                    )
                    fit_started = time.perf_counter()
                    ridge_pipeline.fit(
                        features.iloc[ridge_train], target.iloc[ridge_train]
                    )
                    nonlinear_pipeline.fit(
                        features.iloc[nonlinear_train],
                        target.iloc[nonlinear_train],
                    )
                    fit_seconds = time.perf_counter() - fit_started
                    ridge_predictions = ridge_pipeline.predict(
                        features.iloc[outer_validation_indices]
                    )
                    nonlinear_predictions = nonlinear_pipeline.predict(
                        features.iloc[outer_validation_indices]
                    )
                    ridge_weight = float(candidate["weight"])
                    outer_predictions = (
                        ridge_weight * ridge_predictions
                        + (1.0 - ridge_weight) * nonlinear_predictions
                    )
                    gaming_outer_train = outer_train_indices[
                        gaming_mask[outer_train_indices]
                    ]
                    train_ridge_predictions = ridge_pipeline.predict(
                        features.iloc[gaming_outer_train]
                    )
                    train_nonlinear_predictions = nonlinear_pipeline.predict(
                        features.iloc[gaming_outer_train]
                    )
                    train_predictions = (
                        ridge_weight * train_ridge_predictions
                        + (1.0 - ridge_weight) * train_nonlinear_predictions
                    )
                    training_actual_indices = gaming_outer_train
                    model_label = f"Ridge + {nonlinear_model}"
                    strategy_label = (
                        f"Ridge {ridge_configuration['strategy']} + "
                        f"Nonlinear {nonlinear_configuration['strategy']}"
                    )
                    params_json = parameters_to_json(
                        candidate["ensemble_parameters"]
                    )
                    inner_metrics = candidate["inner_summary"]
                    ensemble_weight = ridge_weight
                else:
                    configuration = candidate["configuration"]
                    model_label = str(configuration["model"])
                    strategy_label = str(configuration["strategy"])
                    params_json = str(configuration["params_json"])
                    inner_metrics = candidate["inner_summary"]
                    pipeline = make_pipeline(
                        baseline_helpers,
                        model_label,
                        configuration["params"],
                    )
                    train_indices = training_indices_for_strategy(
                        {"train_indices": outer_train_indices},
                        strategy_label,
                        gaming_mask,
                    )
                    fit_started = time.perf_counter()
                    pipeline.fit(
                        features.iloc[train_indices],
                        target.iloc[train_indices],
                    )
                    fit_seconds = time.perf_counter() - fit_started
                    train_predictions = pipeline.predict(
                        features.iloc[train_indices]
                    )
                    outer_predictions = pipeline.predict(
                        features.iloc[outer_validation_indices]
                    )
                    training_actual_indices = train_indices
                    ensemble_weight = np.nan

                if (
                    not np.isfinite(outer_predictions).all()
                    or not np.isfinite(train_predictions).all()
                ):
                    raise ValueError("outer 예측에 유한하지 않은 값이 있습니다.")
                actual_outer = target.iloc[
                    outer_validation_indices
                ].to_numpy(dtype=float)
                actual_train = target.iloc[
                    training_actual_indices
                ].to_numpy(dtype=float)
                outer_metrics = calculate_metrics(
                    actual_outer, outer_predictions
                )
                outer_training_r2 = float(
                    r2_score(actual_train, train_predictions)
                )
                row_id = (
                    f"outer-{outer_number}-{candidate_type}-"
                    f"{hashlib.sha256(params_json.encode('utf-8')).hexdigest()[:8]}"
                )
                nested_rows.append(
                    _nested_result_row(
                        "outer_fold",
                        row_id,
                        outer_number,
                        candidate_type,
                        model_label,
                        strategy_label,
                        params_json,
                        run_fingerprint,
                        ensemble_ridge_weight=ensemble_weight,
                        inner_mean_validation_r2=inner_metrics[
                            "mean_validation_r2"
                        ],
                        inner_validation_r2_std=inner_metrics[
                            "validation_r2_std"
                        ],
                        inner_rmse=inner_metrics["rmse"],
                        outer_training_r2=outer_training_r2,
                        outer_validation_r2=float(
                            r2_score(actual_outer, outer_predictions)
                        ),
                        outer_mae=outer_metrics["mae"],
                        outer_mse=outer_metrics["mse"],
                        outer_rmse=outer_metrics["rmse"],
                        fit_seconds=fit_seconds,
                        successful_folds=1,
                        total_folds=1,
                    )
                )
            except Exception as error:
                nested_rows.append(
                    _nested_result_row(
                        "outer_fold",
                        f"outer-{outer_number}-{candidate_type}-failed",
                        outer_number,
                        candidate_type,
                        (
                            f"Ridge + {nonlinear_model}"
                            if candidate_type == "ensemble"
                            else str(candidate["configuration"]["model"])
                        ),
                        (
                            "ensemble"
                            if candidate_type == "ensemble"
                            else str(candidate["configuration"]["strategy"])
                        ),
                        (
                            parameters_to_json(
                                candidate.get("ensemble_parameters", {})
                            )
                            if candidate_type == "ensemble"
                            else str(candidate["configuration"]["params_json"])
                        ),
                        run_fingerprint,
                        status="failed",
                        error=f"{type(error).__name__}: {error}",
                        successful_folds=0,
                        total_folds=1,
                    )
                )
            save_nested_progress(nested_rows)

    outer_results = [
        row
        for row in nested_rows
        if row.get("record_type") == "outer_fold"
        and row.get("candidate_type") in {"ridge", "nonlinear", "ensemble"}
    ]
    summaries = []
    for candidate_type in ("ridge", "nonlinear", "ensemble"):
        candidate_rows = [
            row
            for row in outer_results
            if row.get("candidate_type") == candidate_type
            and row.get("status") == "success"
        ]
        if len(candidate_rows) == OUTER_SPLITS:
            summary_values = {
                "outer_training_r2": float(
                    np.mean(
                        [row["outer_training_r2"] for row in candidate_rows]
                    )
                ),
                "outer_validation_r2": float(
                    np.mean(
                        [
                            row["outer_validation_r2"]
                            for row in candidate_rows
                        ]
                    )
                ),
                "outer_validation_r2_std": float(
                    np.std(
                        [
                            row["outer_validation_r2"]
                            for row in candidate_rows
                        ],
                        ddof=0,
                    )
                ),
                "outer_mae": float(
                    np.mean([row["outer_mae"] for row in candidate_rows])
                ),
                "outer_mse": float(
                    np.mean([row["outer_mse"] for row in candidate_rows])
                ),
                "outer_rmse": float(
                    np.mean([row["outer_rmse"] for row in candidate_rows])
                ),
                "status": "success",
                "error": "",
            }
        else:
            summary_values = {
                "outer_training_r2": np.nan,
                "outer_validation_r2": np.nan,
                "outer_validation_r2_std": np.nan,
                "outer_mae": np.nan,
                "outer_mse": np.nan,
                "outer_rmse": np.nan,
                "status": "failed",
                "error": (
                    f"성공한 outer fold 수가 {len(candidate_rows)}/{OUTER_SPLITS}입니다."
                ),
            }
        summary_row = _nested_result_row(
            "summary",
            f"nested-summary-{candidate_type}",
            "all",
            candidate_type,
            nonlinear_model if candidate_type == "nonlinear" else (
                "Ridge Regression"
                if candidate_type == "ridge"
                else f"Ridge + {nonlinear_model}"
            ),
            "inner-selected",
            "",
            run_fingerprint,
            total_folds=OUTER_SPLITS,
            successful_folds=len(candidate_rows),
            **summary_values,
        )
        summaries.append(summary_row)
    nested_rows[:] = [
        row for row in nested_rows if row.get("record_type") != "summary"
    ]
    nested_rows.extend(summaries)
    save_nested_progress(nested_rows)

    nested_ensemble = next(
        row for row in summaries if row["candidate_type"] == "ensemble"
    )
    nested_ridge = next(
        row for row in summaries if row["candidate_type"] == "ridge"
    )
    nested_nonlinear = next(
        row for row in summaries if row["candidate_type"] == "nonlinear"
    )
    return summaries, {
        "ridge_model": "Ridge Regression",
        "nonlinear_model": nonlinear_model,
        "ridge_outer_validation_r2": nested_ridge["outer_validation_r2"],
        "nonlinear_outer_validation_r2": nested_nonlinear[
            "outer_validation_r2"
        ],
        "ensemble_outer_validation_r2": nested_ensemble[
            "outer_validation_r2"
        ],
    }


def _same_fold_number(value: object, expected: int) -> bool:
    try:
        return int(float(value)) == expected
    except (TypeError, ValueError):
        return False


def run_nested_cv_with_resume(
    context: dict[str, object],
    nonlinear_model: str,
    run_fingerprint: str,
    comparison_rows: list[dict[str, object]],
    fold_rows: list[dict[str, object]],
    oof_rows: list[dict[str, object]],
    nested_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """완료된 inner 조합과 outer 평가를 같은 실행 지문에서 이어서 씁니다."""
    return run_nested_cv(
        context,
        nonlinear_model,
        run_fingerprint,
        comparison_rows,
        fold_rows,
        oof_rows,
        nested_rows,
    )


def select_nested_nonlinear_model(
    comparison_rows: list[dict[str, object]],
) -> str:
    eligible = [
        row
        for row in comparison_rows
        if row.get("status") == "success"
        and row.get("model")
        in RANDOM_SEARCH_SPACES
        and pd.notna(row.get("mean_validation_r2"))
    ]
    if not eligible:
        raise ValueError(
            "Nested CV에 사용할 성공한 비선형 튜닝 결과가 없습니다."
        )
    ranked = rank_candidate_rows(eligible)
    return str(ranked[0]["model"])


def select_best_rows(
    comparison: pd.DataFrame,
) -> pd.DataFrame:
    successful = comparison[comparison["status"] == "success"].copy()
    complexity = {
        "Ridge Regression": 1,
        "ElasticNet": 1,
        "HistGradientBoosting Regressor": 2,
        "Gradient Boosting Regressor": 3,
        "Random Forest Regressor": 3,
    }
    successful["complexity_rank"] = successful["model"].map(complexity)
    successful = successful.sort_values(
        [
            "mean_validation_r2",
            "validation_r2_std",
            "rmse",
            "complexity_rank",
        ],
        ascending=[False, True, True, True],
    )
    return (
        successful.groupby(["model", "strategy"], sort=False, as_index=False)
        .head(1)
        .reset_index(drop=True)
    )


def select_best_nonlinear_by_baseline(
    baseline_results: pd.DataFrame,
) -> dict[str, object]:
    non_linear = baseline_results[
        baseline_results["model"].isin(RANDOM_SEARCH_SPACES)
    ]
    if non_linear.empty:
        raise ValueError("기존 baseline에서 비선형 후보를 찾지 못했습니다.")
    return non_linear.sort_values(
        "validation_r2_mean", ascending=False
    ).iloc[0].to_dict()


def save_best_params_json(
    best_by_family_strategy: pd.DataFrame,
    ensemble_selections: dict[str, object],
    nested_families: list[str],
    run_fingerprint: str,
) -> None:
    content = {
        "run_fingerprint": run_fingerprint,
        "selection_note": (
            "평균 게이밍 검증 R²를 우선하고, 유사한 결과는 fold 표준편차, "
            "RMSE, 단순성 순으로 검토합니다. 최종 모델을 확정한 파일이 아닙니다."
        ),
        "best_configuration_per_model_and_strategy": (
            best_by_family_strategy[
                [
                    "model",
                    "strategy",
                    "configuration_id",
                    "params_json",
                    "mean_validation_r2",
                    "validation_r2_std",
                    "rmse",
                    "pooled_oof_r2",
                ]
            ].to_dict(orient="records")
        ),
        "ensemble_oof_selection": ensemble_selections,
        "nested_finalist_families": nested_families,
    }
    temporary_path = BEST_PARAMS_JSON.with_name(BEST_PARAMS_JSON.name + ".tmp")
    temporary_path.write_text(
        json.dumps(
            content,
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8-sig",
    )
    os.replace(temporary_path, BEST_PARAMS_JSON)


def create_tuned_plot(best_models: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(16, 8))
    sns.barplot(
        data=best_models,
        x="model",
        y="mean_validation_r2",
        hue="strategy",
        errorbar=None,
    )
    plt.title("Tuned Models: Mean Gaming Validation R²")
    plt.xlabel("Regression Model")
    plt.ylabel("Mean Gaming Validation R²")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    temporary_path = TUNED_PLOT.with_name(TUNED_PLOT.name + ".tmp.png")
    plt.savefig(temporary_path, dpi=150, bbox_inches="tight")
    plt.close()
    os.replace(temporary_path, TUNED_PLOT)


def write_tuning_report(
    context: dict[str, object],
    baseline_top_nonlinear: dict[str, object],
    comparison: pd.DataFrame,
    best_models: pd.DataFrame,
    ensemble: pd.DataFrame,
    nested_summary: pd.DataFrame,
    nested_families: list[str],
    run_fingerprint: str,
) -> None:
    successful = comparison[comparison["status"] == "success"]
    failed = comparison[comparison["status"] != "success"]
    lines = [
        "LaptopWorth 하이퍼파라미터 탐색 보고서",
        "=" * 44,
        f"실행 지문: {run_fingerprint}",
        f"입력 데이터: {DEVELOPMENT_CSV.relative_to(PROJECT_ROOT)}",
        f"개발 행 수: {len(context['development'])}",
        f"게이밍 검증 표본 수: {int(context['gaming_mask'].sum())}",
        f"개발 그룹 수: {len(np.unique(context['groups']))}",
        "독립 시험 파일은 열거나 평가하지 않았습니다.",
        "기존 baseline_model_comparison.csv는 읽기 전용으로 사용했습니다.",
        "",
        "기존 baseline 참고",
        f"- 최고 비선형 baseline: {baseline_top_nonlinear['model']} "
        f"(전략 {baseline_top_nonlinear['strategy']}, "
        f"평균 게이밍 검증 R² "
        f"{float(baseline_top_nonlinear['validation_r2_mean']):.6f})",
        "",
        "탐색 설정",
        "- 그룹 생성과 5개 fold는 기존 baseline 구현을 재사용합니다.",
        "- 전략 A는 검증 fold 그룹 전체를 제외한 모든 개발 행으로 학습합니다.",
        "- 전략 B는 같은 학습 fold에서 게이밍 행만 사용합니다.",
        "- 두 전략의 게이밍 검증 행은 모든 fold에서 동일합니다.",
        "- Ridge alpha 10개와 ElasticNet 15개 조합을 Grid Search했습니다.",
        "- Gradient Boosting, Random Forest, HistGradientBoosting은 모델별 "
        f"최대 {MAX_RANDOM_CONFIGS}개 무작위 조합을 사용했습니다.",
        "- 난수 시드는 42이며 Random Forest는 n_jobs=1로 제한했습니다.",
        "- 탐색 중간 결과는 실행 지문이 같은 경우에만 재사용합니다.",
        "",
        "Nested CV",
        f"- 최종 후보 가족: {', '.join(nested_families)}",
        f"- Outer GroupKFold: {OUTER_SPLITS}, Inner GroupKFold: {INNER_SPLITS}",
        "- 각 outer 학습 데이터 내부에서 Ridge/비선형 파라미터, 전략, "
        "앙상블 가중치를 다시 선택했습니다.",
        "- 전체 개발 데이터에서 고른 최적 파라미터를 outer fold에 그대로 적용하지 않았습니다.",
        "- Nested 결과는 위 후보 가족 사전 선택에 조건부인 추정치입니다.",
        "- 일반 CV와 Nested CV 점수는 서로 다른 표에 저장했습니다.",
        "",
        "선정 기준과 해석",
        "- 기본 기준은 평균 게이밍 검증 R²이며, 유사하면 표준편차·RMSE·단순성을 함께 검토합니다.",
        "- R²는 회귀 결정계수이며 분류 정확도가 아닙니다.",
        "- 앙상블 가중치는 Ridge 0.25, 0.5, 0.75만 비교하고 나머지는 비선형 모델에 배정합니다.",
        "- 앙상블은 동일 OOF 행·fold·실제값 정렬을 검사했습니다.",
        "- OOF 가중치 선택 점수는 선택 편향이 있을 수 있으므로 Nested CV에서 개선 여부를 확인해야 합니다.",
        f"- 단일 모델 대비 Pooled OOF R² 개선이 {ENSEMBLE_MINIMUM_GAIN:.3f} 이하이면 "
        "단일 모델을 우선 고려합니다.",
        "- 가격 또는 예측 오차에 따른 행 삭제는 하지 않았습니다.",
        "- 최종 모델 학습, Joblib 저장, 시험 데이터 평가, UI 구현은 하지 않았습니다.",
        "",
        f"성공한 일반 CV 조합: {len(successful)}",
        f"실패한 일반 CV 조합: {len(failed)}",
        "",
        "일반 CV 상위 결과",
        successful.sort_values(
            "mean_validation_r2", ascending=False
        ).head(10).to_string(index=False),
        "",
        "모델별 최적 조합",
        best_models.to_string(index=False),
        "",
        "앙상블 결과",
        ensemble.to_string(index=False) if not ensemble.empty else "사용 가능한 조합 없음",
        "",
        "Nested CV 요약",
        nested_summary.to_string(index=False),
        "",
        "파일별 역할",
        "- tuning_comparison.csv: 모든 일반 CV 파라미터 조합 요약",
        "- tuning_fold_results.csv: 일반 CV와 Nested inner fold별 결과",
        "- tuning_oof_predictions.csv: OOF 실제·예측 가격(행 단위, Git 제외)",
        "- tuned_best_models.csv: 모델·전략별 일반 CV 최상 파라미터",
        "- ensemble_comparison.csv: 동일 행의 OOF 가중 앙상블",
        "- nested_cv_results.csv: Inner 선택과 Outer 평가 결과",
        "- best_params.json: 재현 가능한 파라미터 선택 요약",
    ]
    temporary_path = REPORT_TXT.with_name(REPORT_TXT.name + ".tmp")
    temporary_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8-sig",
    )
    os.replace(temporary_path, REPORT_TXT)


def smoke_test_only() -> bool:
    parser = argparse.ArgumentParser(
        description="LaptopWorth 회귀 모델 하이퍼파라미터 탐색"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Ridge의 작은 탐색만 실행하고 결과 파일은 생성하지 않습니다.",
    )
    return parser.parse_args().smoke_test


def main() -> None:
    smoke_only = smoke_test_only()
    context = load_development_context()
    if smoke_only:
        run_ridge_smoke_search(context)
        return

    parameter_sets = build_general_parameter_sets()
    run_fingerprint, _ = build_run_fingerprint(
        parameter_sets, context["development"]
    )
    (
        comparison_rows,
        fold_rows,
        oof_rows,
        nested_rows,
    ) = load_or_initialize_results(run_fingerprint)

    run_ridge_smoke_search(context)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_search_progress(comparison_rows, fold_rows, oof_rows)
    save_nested_progress(nested_rows)

    completed = {
        row["configuration_id"]
        for row in comparison_rows
        if row.get("status") in {"success", "failed"}
    }
    configurations = build_configurations(parameter_sets)
    pending = [
        configuration
        for configuration in configurations
        if configuration["configuration_id"] not in completed
    ]
    print(
        f"일반 CV 조합 {len(configurations)}개 중 "
        f"{len(completed)}개 완료, {len(pending)}개 남음",
        flush=True,
    )
    for number, configuration in enumerate(pending, start=1):
        configuration_id = str(configuration["configuration_id"])
        # 중단됐던 조합의 fold 일부는 처음부터 다시 계산해 중복 OOF를 막습니다.
        fold_rows[:] = [
            row
            for row in fold_rows
            if row.get("configuration_id") != configuration_id
        ]
        oof_rows[:] = [
            row
            for row in oof_rows
            if row.get("configuration_id") != configuration_id
        ]
        print(
            f"\n일반 탐색 {number}/{len(pending)}: "
            f"{configuration['model']} 전략 {configuration['strategy']} "
            f"{configuration['params_json']}",
            flush=True,
        )
        evaluate_configuration(
            configuration,
            context["folds"],
            context["model_features"],
            context["target"],
            context["gaming_mask"],
            context["baseline_helpers"],
            run_fingerprint,
            comparison_rows,
            fold_rows,
            oof_rows,
            nested_rows,
        )

    comparison = pd.DataFrame(comparison_rows, columns=COMPARISON_COLUMNS)
    if comparison.empty:
        raise RuntimeError("일반 CV 결과가 하나도 없습니다.")
    best_models = select_best_rows(comparison)
    if best_models.empty:
        raise RuntimeError("성공한 모델 조합이 없어 결과를 선택할 수 없습니다.")
    baseline_top_nonlinear = select_best_nonlinear_by_baseline(
        context["baseline_results"]
    )
    # Nested 최종 후보 가족은 기존 baseline CV에서 사전 선정합니다.
    # Outer 평가 결과를 본 뒤 후보 가족을 고르지 않으며, inner CV가
    # 각 outer 학습 fold 안에서 파라미터·전략·앙상블 가중치를 선택합니다.
    nonlinear_finalist = str(baseline_top_nonlinear["model"])
    nested_families = ["Ridge Regression", nonlinear_finalist]

    ensemble, ensemble_selections = build_ensemble_comparison(
        comparison_rows,
        oof_rows,
        run_fingerprint,
    )
    best_models = best_models.copy()
    best_models["run_fingerprint"] = run_fingerprint
    _atomic_csv(
        best_models.to_dict(orient="records"),
        list(best_models.columns),
        BEST_MODELS_CSV,
    )
    if "run_fingerprint" not in ensemble.columns:
        ensemble["run_fingerprint"] = run_fingerprint
    _atomic_csv(
        ensemble.to_dict(orient="records"),
        list(ensemble.columns),
        ENSEMBLE_CSV,
    )
    save_best_params_json(
        best_models,
        ensemble_selections,
        nested_families,
        run_fingerprint,
    )

    nested_summary_rows, nested_selection = run_nested_cv_with_resume(
        context,
        nonlinear_finalist,
        run_fingerprint,
        comparison_rows,
        fold_rows,
        oof_rows,
        nested_rows,
    )
    nested_summary = pd.DataFrame(nested_summary_rows)
    best_params = json.loads(BEST_PARAMS_JSON.read_text(encoding="utf-8-sig"))
    best_params["nested_cv_selection"] = nested_selection
    BEST_PARAMS_JSON.write_text(
        json.dumps(best_params, ensure_ascii=False, indent=2, default=_json_default)
        + "\n",
        encoding="utf-8-sig",
    )
    create_tuned_plot(best_models)
    write_tuning_report(
        context,
        baseline_top_nonlinear,
        comparison,
        best_models,
        ensemble,
        nested_summary,
        nested_families,
        run_fingerprint,
    )
    print("\n하이퍼파라미터 탐색 및 Nested CV 완료", flush=True)
    print(f"요약: {TUNING_COMPARISON_CSV}")
    print(f"Nested CV: {NESTED_CV_CSV}")
    print(f"보고서: {REPORT_TXT}")
    print(f"파라미터: {BEST_PARAMS_JSON}")
    print(f"그래프: {TUNED_PLOT}")


if __name__ == "__main__":
    main()
