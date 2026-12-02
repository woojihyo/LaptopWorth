"""개발 데이터만 사용해 기본 회귀 모델과 두 학습 전략을 비교합니다."""

from pathlib import Path
import time

import matplotlib

# 그래픽 사용자 인터페이스가 없는 환경에서도 PNG 파일을 저장합니다.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.dummy import DummyRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_CSV = PROJECT_ROOT / "data" / "processed" / "development.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

TARGET_COLUMN = "Final Price"
N_SPLITS = 5
RANDOM_STATE = 42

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

# 이 컬럼들은 행 분리·식별용 또는 타깃이므로 모델 입력에서 제외합니다.
EXCLUDED_COLUMNS = {
    TARGET_COLUMN.casefold(),
    "laptop",
    "group_id",
    "row_number",
    "row_index",
    "development_row",
    "split",
    "fold",
}

GROUP_COLUMNS = [
    "Brand",
    "Model",
    "cpu_family",
    "cpu_model",
    "RAM",
    "Storage",
    "Storage type",
    "gpu_model",
    "Screen",
    "Touch",
]

STRATEGIES = [
    ("A", "전체 노트북으로 학습"),
    ("B", "게이밍 노트북만으로 학습"),
]

COMPARISON_COLUMNS = [
    "model",
    "strategy",
    "strategy_description",
    "training_r2_mean",
    "validation_r2_mean",
    "mae",
    "mse",
    "rmse",
    "validation_r2_std",
    "pooled_oof_r2",
    "training_time_seconds",
    "successful_folds",
    "total_folds",
    "status",
    "error",
]
FOLD_COLUMNS = [
    "model",
    "strategy",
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
]
OOF_COLUMNS = [
    "model",
    "strategy",
    "fold",
    "development_row",
    "is_gaming",
    "actual_price",
    "predicted_price",
]


def build_model_specs() -> list[dict[str, object]]:
    """초기 비교에 사용할 모델을 기본값 중심으로 새로 만듭니다."""
    return [
        {
            "name": "Dummy Regressor",
            "estimator": DummyRegressor(strategy="mean"),
            "scale_numeric": False,
            "dense": False,
        },
        {
            "name": "Linear Regression",
            "estimator": LinearRegression(n_jobs=1),
            "scale_numeric": True,
            "dense": False,
        },
        {
            "name": "Ridge Regression",
            "estimator": Ridge(alpha=1.0, random_state=RANDOM_STATE),
            "scale_numeric": True,
            "dense": False,
        },
        {
            "name": "KNeighbors Regressor",
            "estimator": KNeighborsRegressor(n_neighbors=5, n_jobs=1),
            "scale_numeric": True,
            "dense": False,
        },
        {
            "name": "Decision Tree Regressor",
            "estimator": DecisionTreeRegressor(random_state=RANDOM_STATE),
            "scale_numeric": False,
            "dense": True,
        },
        {
            "name": "Random Forest Regressor",
            "estimator": RandomForestRegressor(
                n_estimators=100,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            "scale_numeric": False,
            "dense": True,
        },
        {
            "name": "Extra Trees Regressor",
            "estimator": ExtraTreesRegressor(
                n_estimators=100,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            "scale_numeric": False,
            "dense": True,
        },
        {
            "name": "Gradient Boosting Regressor",
            "estimator": GradientBoostingRegressor(
                random_state=RANDOM_STATE
            ),
            "scale_numeric": False,
            "dense": True,
        },
        {
            "name": "HistGradientBoosting Regressor",
            "estimator": HistGradientBoostingRegressor(
                random_state=RANDOM_STATE
            ),
            "scale_numeric": False,
            "dense": True,
        },
    ]


def make_model_pipeline(
    estimator,
    numeric_columns: list[str],
    categorical_columns: list[str],
    scale_numeric: bool,
    dense: bool,
) -> Pipeline:
    """Imputer, 인코더, 스케일러를 모델과 한 Pipeline 안에 묶습니다."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=not dense,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    # 트리 계열과 부스팅은 밀집 입력을 사용해 sparse 미지원 문제를 피합니다.
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        sparse_threshold=0.0 if dense else 0.3,
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ]
    )


def make_group_ids(development: pd.DataFrame) -> np.ndarray:
    """가격과 상태를 제외한 제품·사양 조합으로 GroupKFold 그룹을 만듭니다."""
    missing = [column for column in GROUP_COLUMNS if column not in development]
    if missing:
        raise ValueError(
            "그룹을 만들 필수 특성이 없습니다: " + ", ".join(missing)
        )

    group_material = development[GROUP_COLUMNS].copy()
    for column in GROUP_COLUMNS:
        values = group_material[column]
        if pd.api.types.is_numeric_dtype(values):
            numeric_values = pd.to_numeric(values, errors="coerce")
            group_material[column] = numeric_values.map(
                lambda value: (
                    "<missing>"
                    if pd.isna(value)
                    else format(float(value), ".12g")
                )
            )
        else:
            group_material[column] = values.map(
                lambda value: (
                    "<missing>"
                    if pd.isna(value)
                    else " ".join(str(value).split()).casefold()
                )
            )

    # MultiIndex.factorize는 동일한 사양 조합에 같은 정수 ID를 부여합니다.
    return pd.MultiIndex.from_frame(group_material).factorize(sort=True)[0]


def make_fold_plan(
    model_features: pd.DataFrame,
    gaming_mask: np.ndarray,
    groups: np.ndarray,
) -> list[dict[str, object]]:
    """GroupKFold를 한 번만 만들어 두 전략의 게이밍 검증 행을 공유합니다."""
    splitter = GroupKFold(n_splits=N_SPLITS)
    folds = []
    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(model_features, groups=groups), start=1
    ):
        gaming_validation_indices = validation_indices[
            gaming_mask[validation_indices]
        ]
        train_groups = set(groups[train_indices])
        validation_groups = set(groups[validation_indices])
        assert train_groups.isdisjoint(validation_groups)
        folds.append(
            {
                "fold": fold_number,
                "train_indices": train_indices,
                "gaming_validation_indices": gaming_validation_indices,
            }
        )

    expected_gaming_rows = set(np.flatnonzero(gaming_mask))
    actual_validation_rows = [
        int(index)
        for fold in folds
        for index in fold["gaming_validation_indices"]
    ]
    assert len(actual_validation_rows) == len(expected_gaming_rows)
    assert set(actual_validation_rows) == expected_gaming_rows
    assert len(actual_validation_rows) == len(set(actual_validation_rows))
    return folds


def save_progress(
    comparison_rows: list[dict[str, object]],
    fold_rows: list[dict[str, object]],
    oof_rows: list[dict[str, object]],
) -> None:
    """각 fold가 끝날 때 지금까지의 결과를 덮어써서 즉시 보존합니다."""
    pd.DataFrame(comparison_rows, columns=COMPARISON_COLUMNS).to_csv(
        RESULTS_DIR / "baseline_model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(fold_rows, columns=FOLD_COLUMNS).to_csv(
        RESULTS_DIR / "baseline_fold_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(oof_rows, columns=OOF_COLUMNS).to_csv(
        RESULTS_DIR / "baseline_oof_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )


def run_ridge_smoke_test(
    fold: dict[str, object],
    model_features: pd.DataFrame,
    target: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> None:
    """전체 비교에 앞서 한 fold에서 Ridge Pipeline 입출력을 확인합니다."""
    train_indices = fold["train_indices"]
    validation_indices = fold["gaming_validation_indices"]
    estimator = Ridge(alpha=1.0, random_state=RANDOM_STATE)
    pipeline = make_model_pipeline(
        estimator,
        numeric_columns,
        categorical_columns,
        scale_numeric=True,
        dense=False,
    )
    try:
        pipeline.fit(
            model_features.iloc[train_indices],
            target.iloc[train_indices],
        )
        predictions = pipeline.predict(model_features.iloc[validation_indices])
        if len(predictions) != len(validation_indices):
            raise ValueError("Ridge Pipeline 예측 행 수가 입력과 다릅니다.")
        if not np.isfinite(predictions).all():
            raise ValueError("Ridge Pipeline이 유한하지 않은 예측값을 만들었습니다.")
    except Exception as error:
        raise RuntimeError(
            f"Ridge Pipeline 사전 검증에 실패했습니다: "
            f"{type(error).__name__}: {error}"
        ) from error


def calculate_fold_metrics(
    y_train: pd.Series,
    training_predictions: np.ndarray,
    y_validation: pd.Series,
    validation_predictions: np.ndarray,
) -> dict[str, float]:
    training_r2 = float(r2_score(y_train, training_predictions))
    validation_r2 = float(r2_score(y_validation, validation_predictions))
    mae = float(mean_absolute_error(y_validation, validation_predictions))
    mse = float(mean_squared_error(y_validation, validation_predictions))
    return {
        "training_r2": training_r2,
        "validation_r2": validation_r2,
        "mae": mae,
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
    }


def run_model_strategy(
    model_spec: dict[str, object],
    strategy_code: str,
    strategy_description: str,
    folds: list[dict[str, object]],
    model_features: pd.DataFrame,
    target: pd.Series,
    gaming_mask: np.ndarray,
    comparison_rows: list[dict[str, object]],
    fold_rows: list[dict[str, object]],
    oof_rows: list[dict[str, object]],
) -> None:
    model_name = str(model_spec["name"])
    strategy_fold_rows = []
    strategy_oof_rows = []
    error_messages = []
    total_fit_seconds = 0.0
    total_folds = len(folds)

    for fold in folds:
        fold_number = int(fold["fold"])
        all_training_indices = fold["train_indices"]
        if strategy_code == "A":
            training_indices = all_training_indices
        else:
            training_indices = all_training_indices[
                gaming_mask[all_training_indices]
            ]
        validation_indices = fold["gaming_validation_indices"]

        print(
            f"[{model_name} | 전략 {strategy_code}] "
            f"fold {fold_number}/{total_folds} 시작 "
            f"(train={len(training_indices)}, "
            f"gaming validation={len(validation_indices)})",
            flush=True,
        )

        fit_seconds = 0.0
        try:
            estimator = clone(model_spec["estimator"])
            pipeline = make_model_pipeline(
                estimator,
                NUMERIC_COLUMNS,
                CATEGORICAL_COLUMNS,
                scale_numeric=bool(model_spec["scale_numeric"]),
                dense=bool(model_spec["dense"]),
            )
            start_time = time.perf_counter()
            pipeline.fit(
                model_features.iloc[training_indices],
                target.iloc[training_indices],
            )
            fit_seconds = time.perf_counter() - start_time
            total_fit_seconds += fit_seconds

            training_predictions = pipeline.predict(
                model_features.iloc[training_indices]
            )
            validation_predictions = pipeline.predict(
                model_features.iloc[validation_indices]
            )
            if not np.isfinite(training_predictions).all():
                raise ValueError("학습 예측값에 유한하지 않은 값이 있습니다.")
            if not np.isfinite(validation_predictions).all():
                raise ValueError("검증 예측값에 유한하지 않은 값이 있습니다.")

            metrics = calculate_fold_metrics(
                target.iloc[training_indices],
                training_predictions,
                target.iloc[validation_indices],
                validation_predictions,
            )
            fold_row = {
                "model": model_name,
                "strategy": strategy_code,
                "fold": fold_number,
                "train_rows": len(training_indices),
                "gaming_validation_rows": len(validation_indices),
                **metrics,
                "fit_seconds": fit_seconds,
                "status": "success",
                "error": "",
            }
            strategy_fold_rows.append(fold_row)
            fold_rows.append(fold_row)

            actual_values = target.iloc[validation_indices].to_numpy()
            strategy_oof_rows.extend(
                {
                    "model": model_name,
                    "strategy": strategy_code,
                    "fold": fold_number,
                    "development_row": int(row_index),
                    "is_gaming": True,
                    "actual_price": float(actual),
                    "predicted_price": float(predicted),
                }
                for row_index, actual, predicted in zip(
                    validation_indices, actual_values, validation_predictions
                )
            )
            print(
                f"[{model_name} | 전략 {strategy_code}] "
                f"fold {fold_number}/{total_folds} 완료 "
                f"(fit {fit_seconds:.2f}s, "
                f"train R² {metrics['training_r2']:.4f}, "
                f"gaming validation R² {metrics['validation_r2']:.4f})",
                flush=True,
            )
        except Exception as error:
            message = f"fold {fold_number}: {type(error).__name__}: {error}"
            error_messages.append(message)
            fold_row = {
                "model": model_name,
                "strategy": strategy_code,
                "fold": fold_number,
                "train_rows": len(training_indices),
                "gaming_validation_rows": len(validation_indices),
                "training_r2": np.nan,
                "validation_r2": np.nan,
                "mae": np.nan,
                "mse": np.nan,
                "rmse": np.nan,
                "fit_seconds": fit_seconds,
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }
            strategy_fold_rows.append(fold_row)
            fold_rows.append(fold_row)
            print(
                f"[{model_name} | 전략 {strategy_code}] "
                f"fold {fold_number}/{total_folds} 실패: {message}",
                flush=True,
            )

        oof_rows.extend(strategy_oof_rows)
        strategy_oof_rows.clear()
        save_progress(comparison_rows, fold_rows, oof_rows)

    successful_folds = [
        row for row in strategy_fold_rows if row["status"] == "success"
    ]
    complete = len(successful_folds) == total_folds
    summary = {
        "model": model_name,
        "strategy": strategy_code,
        "strategy_description": strategy_description,
        "training_r2_mean": np.nan,
        "validation_r2_mean": np.nan,
        "mae": np.nan,
        "mse": np.nan,
        "rmse": np.nan,
        "validation_r2_std": np.nan,
        "pooled_oof_r2": np.nan,
        "training_time_seconds": total_fit_seconds,
        "successful_folds": len(successful_folds),
        "total_folds": total_folds,
        "status": "success" if complete else "partial_failure",
        "error": " | ".join(error_messages),
    }

    if complete:
        matching_oof = [
            row
            for row in oof_rows
            if row["model"] == model_name and row["strategy"] == strategy_code
        ]
        expected_validation_rows = {
            int(index)
            for fold in folds
            for index in fold["gaming_validation_indices"]
        }
        actual_validation_rows = {
            int(row["development_row"]) for row in matching_oof
        }
        if (
            len(matching_oof) != len(expected_validation_rows)
            or actual_validation_rows != expected_validation_rows
        ):
            summary["status"] = "partial_failure"
            summary["error"] = (
                "Pooled OOF 검증 행이 개발 데이터의 게이밍 표본과 일치하지 않습니다."
            )
        else:
            y_true = np.asarray(
                [row["actual_price"] for row in matching_oof], dtype=float
            )
            y_pred = np.asarray(
                [row["predicted_price"] for row in matching_oof], dtype=float
            )
            validation_r2_values = [
                float(row["validation_r2"]) for row in successful_folds
            ]
            summary.update(
                {
                    "training_r2_mean": float(
                        np.mean([row["training_r2"] for row in successful_folds])
                    ),
                    "validation_r2_mean": float(np.mean(validation_r2_values)),
                    "mae": float(mean_absolute_error(y_true, y_pred)),
                    "mse": float(mean_squared_error(y_true, y_pred)),
                    "rmse": float(
                        np.sqrt(mean_squared_error(y_true, y_pred))
                    ),
                    "validation_r2_std": float(
                        np.std(validation_r2_values, ddof=0)
                    ),
                    "pooled_oof_r2": float(r2_score(y_true, y_pred)),
                }
            )

    comparison_rows.append(summary)
    save_progress(comparison_rows, fold_rows, oof_rows)
    print(
        f"[{model_name} | 전략 {strategy_code}] "
        f"완료: {summary['status']} "
        f"({summary['successful_folds']}/{total_folds} folds)",
        flush=True,
    )


def _save_figure(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def create_development_plots(
    development: pd.DataFrame,
) -> list[str]:
    """독립 시험 파일은 사용하지 않고 개발 데이터 EDA 그래프만 만듭니다."""
    errors = []
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    try:
        plt.figure(figsize=(10, 6))
        sns.histplot(data=development, x=TARGET_COLUMN, bins=30, kde=True)
        plt.title("Development Price Distribution")
        plt.xlabel("Price (source unit unverified)")
        plt.ylabel("Number of Laptops")
        _save_figure("development_price_histogram.png")
    except Exception as error:
        plt.close("all")
        errors.append(
            f"development_price_histogram.png: {type(error).__name__}: {error}"
        )

    try:
        gpu_order = (
            development.groupby("gpu_model", dropna=False)[TARGET_COLUMN]
            .median()
            .sort_values()
            .index.tolist()
        )
        width = max(14, len(gpu_order) * 0.45)
        plt.figure(figsize=(width, 8))
        sns.boxplot(
            data=development,
            x="gpu_model",
            y=TARGET_COLUMN,
            order=gpu_order,
            showfliers=False,
        )
        plt.title("Development Price by GPU Model")
        plt.xlabel("GPU Model (missing values remain Unknown)")
        plt.ylabel("Price (source unit unverified)")
        plt.xticks(rotation=75, ha="right")
        _save_figure("development_gpu_price_boxplot.png")
    except Exception as error:
        plt.close("all")
        errors.append(
            f"development_gpu_price_boxplot.png: {type(error).__name__}: {error}"
        )

    try:
        brand_order = (
            development.groupby("Brand", dropna=False)[TARGET_COLUMN]
            .median()
            .sort_values()
            .index.tolist()
        )
        plt.figure(figsize=(16, 8))
        sns.boxplot(
            data=development,
            x="Brand",
            y=TARGET_COLUMN,
            order=brand_order,
            showfliers=False,
        )
        plt.title("Development Price Distribution by Brand")
        plt.xlabel("Brand")
        plt.ylabel("Price (source unit unverified)")
        plt.xticks(rotation=60, ha="right")
        _save_figure("development_brand_price_distribution.png")
    except Exception as error:
        plt.close("all")
        errors.append(
            f"development_brand_price_distribution.png: "
            f"{type(error).__name__}: {error}"
        )

    try:
        correlation_columns = [
            column
            for column in (*NUMERIC_COLUMNS, TARGET_COLUMN)
            if column in development.columns
        ]
        correlation = development[correlation_columns].corr(numeric_only=True)
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            correlation,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
        )
        plt.title("Development Numeric Feature Correlations")
        _save_figure("development_numeric_correlation_heatmap.png")
    except Exception as error:
        plt.close("all")
        errors.append(
            f"development_numeric_correlation_heatmap.png: "
            f"{type(error).__name__}: {error}"
        )

    return errors


def create_model_comparison_plots(
    comparison: pd.DataFrame,
) -> list[str]:
    """교차검증 결과 그래프를 저장합니다."""
    errors = []
    successful = comparison[comparison["status"] == "success"].copy()

    try:
        if successful.empty:
            raise ValueError("비교할 모델 결과가 없습니다.")
        plt.figure(figsize=(17, 8))
        sns.barplot(
            data=successful,
            x="model",
            y="validation_r2_mean",
            hue="strategy",
            errorbar=None,
        )
        plt.title("Gaming Validation R² by Model and Training Strategy")
        plt.xlabel("Regression Model")
        plt.ylabel("Mean Gaming Validation R²")
        plt.xticks(rotation=35, ha="right")
        _save_figure("baseline_cv_r2_comparison.png")
    except Exception as error:
        plt.close("all")
        errors.append(
            f"baseline_cv_r2_comparison.png: {type(error).__name__}: {error}"
        )

    try:
        if successful.empty:
            raise ValueError("비교할 모델 결과가 없습니다.")
        plot_data = successful.melt(
            id_vars=["model", "strategy"],
            value_vars=["training_r2_mean", "validation_r2_mean"],
            var_name="score_type",
            value_name="r2",
        )
        plot_data["score_type"] = plot_data["score_type"].map(
            {
                "training_r2_mean": "Training R²",
                "validation_r2_mean": "Gaming Validation R²",
            }
        )
        plot_data["model_strategy"] = (
            plot_data["model"] + "\nStrategy " + plot_data["strategy"]
        )
        plt.figure(figsize=(19, 9))
        sns.barplot(
            data=plot_data,
            x="model_strategy",
            y="r2",
            hue="score_type",
            errorbar=None,
        )
        plt.title("Training R² vs Gaming Validation R²")
        plt.xlabel("Regression Model and Training Strategy")
        plt.ylabel("R² (not classification accuracy)")
        plt.xticks(rotation=70, ha="right")
        _save_figure("baseline_train_vs_validation_r2.png")
    except Exception as error:
        plt.close("all")
        errors.append(
            f"baseline_train_vs_validation_r2.png: "
            f"{type(error).__name__}: {error}"
        )

    return errors


def write_baseline_report(
    development: pd.DataFrame,
    groups: np.ndarray,
    folds: list[dict[str, object]],
    comparison: pd.DataFrame,
    plot_errors: list[str],
) -> None:
    gaming_count = int(development["is_gaming"].sum())
    lines = [
        "LaptopWorth 기본 회귀 모델 비교 보고서",
        "=" * 44,
        f"입력 파일: {DEVELOPMENT_CSV.relative_to(PROJECT_ROOT)}",
        f"개발 데이터 행 수: {len(development)}",
        f"개발 데이터 제품·사양 그룹 수: {len(np.unique(groups))}",
        f"개발 데이터 게이밍 노트북 수: {gaming_count}",
        "검증 방법: GroupKFold(n_splits=5), 그룹 단위로 fold 분리",
        "독립 시험 데이터 파일은 열거나 평가하지 않았습니다.",
        "",
        "학습 전략",
        "- A: 각 fold의 비검증 개발 행 전체로 학습하고, 검증 fold의 게이밍 행으로 검증",
        "- B: 각 fold의 비검증 개발 행 중 게이밍 행만으로 학습하고, 같은 게이밍 행으로 검증",
        "- 두 전략은 동일한 5개 fold와 동일한 게이밍 검증 행을 공유합니다.",
        "- 각 검증 fold의 모든 그룹은 해당 fold의 학습에서 제외했습니다.",
        f"- 게이밍 검증 행 수(fold별): "
        f"{', '.join(str(len(fold['gaming_validation_indices'])) for fold in folds)}",
        "",
        "전처리와 입력 변수",
        "- 수치형 변수는 중앙값 SimpleImputer를 사용하고, 선형·KNN 모델은 StandardScaler를 추가했습니다.",
        "- 범주형 변수는 최빈값 SimpleImputer와 OneHotEncoder(handle_unknown='ignore')를 사용했습니다.",
        "- 전처리기는 각 fold Pipeline 안에서 학습 fold에만 fit했습니다.",
        "- 모델 입력에서 Final Price, Laptop 원문, 행 번호, 그룹 ID 및 분리 변수를 제외했습니다.",
        "- 그룹 ID 구성과 교차검증 그룹에는 가격을 사용하지 않았습니다.",
        "- 부스팅·트리 계열은 메모리 규모를 고려해 순차 실행하고 밀집 입력으로 처리했습니다.",
        "- Random Forest와 Extra Trees는 n_estimators=100, n_jobs=1로 실행했습니다.",
        "- 난수 시드는 지원되는 모델에서 42로 고정했습니다.",
        "",
        "평가 지표",
        "- 학습 R²와 게이밍 검증 R²는 fold별로 구분했습니다.",
        "- MAE, MSE, RMSE 및 Pooled OOF R²는 모든 게이밍 OOF 예측을 모아 계산했습니다.",
        "- 검증 R² 표준편차는 fold 검증 R²의 모집단 표준편차(ddof=0)입니다.",
        "- R²는 회귀의 결정계수이며 분류 정확도가 아닙니다.",
        "- 학습 시간은 각 fold Pipeline의 fit 시간 합계입니다.",
        "- 실패한 모델·fold는 오류 원인과 함께 CSV에 기록했습니다.",
        "- 하이퍼파라미터 튜닝이나 최종 모델 확정은 수행하지 않았습니다.",
        "",
        "모델별 집계 결과",
        comparison.to_string(index=False),
        "",
        "그래프 저장 오류",
    ]
    lines.extend(plot_errors if plot_errors else ["- 없음"])
    lines.extend(
        [
            "",
            "그래프는 모두 개발 데이터만 사용했으며 가격 단위는 출처 확인 전까지 미확정입니다.",
            "OOF 예측에는 개발 행별 실제 가격이 포함되므로 baseline_oof_predictions.csv는 Git에서 제외됩니다.",
        ]
    )
    (RESULTS_DIR / "baseline_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8-sig"
    )


def main() -> None:
    if not DEVELOPMENT_CSV.is_file():
        raise FileNotFoundError(
            f"개발 데이터 파일을 찾을 수 없습니다: {DEVELOPMENT_CSV}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    development = pd.read_csv(DEVELOPMENT_CSV, encoding="utf-8-sig")
    if TARGET_COLUMN not in development.columns:
        raise ValueError(f"예측 대상 컬럼이 없습니다: {TARGET_COLUMN}")
    if "is_gaming" not in development.columns:
        raise ValueError("개발 데이터에 is_gaming 컬럼이 없습니다.")

    # target 결측을 조용히 제거하지 않고, 있으면 원인을 명확히 알립니다.
    target = pd.to_numeric(development[TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        raise ValueError(
            f"{TARGET_COLUMN}에 결측 또는 숫자로 바꿀 수 없는 값이 "
            f"{int(target.isna().sum())}개 있습니다."
        )

    forbidden = {
        column.casefold()
        for column in EXCLUDED_COLUMNS
    }
    feature_columns = [
        column
        for column in development.columns
        if column.casefold() not in forbidden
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
        raise ValueError("is_gaming에 결측값이 있습니다.")
    gaming_mask = gaming_values.astype(bool).to_numpy()
    if not gaming_mask.any():
        raise ValueError("개발 데이터에서 게이밍 검증 표본을 찾지 못했습니다.")

    groups = make_group_ids(development)
    if len(np.unique(groups)) < N_SPLITS:
        raise ValueError(
            f"GroupKFold({N_SPLITS})에 필요한 그룹 수가 부족합니다: "
            f"{len(np.unique(groups))}"
        )
    folds = make_fold_plan(model_features, gaming_mask, groups)
    if any(len(fold["gaming_validation_indices"]) == 0 for fold in folds):
        raise ValueError(
            "하나 이상의 fold에 게이밍 검증 표본이 없습니다. "
            "GroupKFold를 유지한 채 입력 그룹 구성을 검토해야 합니다."
        )

    # 범주형·수치형 분류는 알려진 전처리 스키마로 고정합니다.
    numeric_columns = [
        column for column in NUMERIC_COLUMNS if column in model_features.columns
    ]
    categorical_columns = [
        column
        for column in CATEGORICAL_COLUMNS
        if column in model_features.columns
    ]

    print(
        f"개발 데이터 {len(development)}행, "
        f"게이밍 표본 {int(gaming_mask.sum())}행, "
        f"제품·사양 그룹 {len(np.unique(groups))}개",
        flush=True,
    )
    print("Ridge Pipeline 사전 검증 시작", flush=True)
    run_ridge_smoke_test(
        folds[0],
        model_features,
        target,
        numeric_columns,
        categorical_columns,
    )
    print("Ridge Pipeline 사전 검증 통과", flush=True)

    plot_errors = create_development_plots(development)
    for error in plot_errors:
        print(f"그래프 생성 오류: {error}", flush=True)

    comparison_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    oof_rows: list[dict[str, object]] = []
    save_progress(comparison_rows, fold_rows, oof_rows)

    model_specs = build_model_specs()
    total_runs = len(model_specs) * len(STRATEGIES)
    for run_number, model_spec in enumerate(model_specs, start=1):
        for strategy_code, strategy_description in STRATEGIES:
            print(
                f"\n모델 진행 {run_number}/{len(model_specs)} "
                f"({strategy_code}: {strategy_description})",
                flush=True,
            )
            run_model_strategy(
                model_spec,
                strategy_code,
                strategy_description,
                folds,
                model_features,
                target,
                gaming_mask,
                comparison_rows,
                fold_rows,
                oof_rows,
            )

    comparison = pd.DataFrame(comparison_rows, columns=COMPARISON_COLUMNS)
    comparison_plot_errors = create_model_comparison_plots(comparison)
    plot_errors.extend(comparison_plot_errors)
    write_baseline_report(
        development,
        groups,
        folds,
        comparison,
        plot_errors,
    )
    print("\n전체 비교 완료", flush=True)
    print(f"비교 요약: {RESULTS_DIR / 'baseline_model_comparison.csv'}")
    print(f"fold 결과: {RESULTS_DIR / 'baseline_fold_results.csv'}")
    print(f"OOF 예측: {RESULTS_DIR / 'baseline_oof_predictions.csv'}")
    print(f"보고서: {RESULTS_DIR / 'baseline_report.txt'}")
    print(f"그래프: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
