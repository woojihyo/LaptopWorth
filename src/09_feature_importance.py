"""최종 모델 해석과 개발 데이터 GroupKFold 특성 중요도 분석을 수행합니다."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "src"
DEVELOPMENT_CSV = PROJECT_ROOT / "data" / "processed" / "development.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "laptopworth_model.joblib"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
RESULTS_DIR = PROJECT_ROOT / "results"
BEST_PARAMS_PATH = RESULTS_DIR / "best_params.json"
BASELINE_OOF_PATH = RESULTS_DIR / "baseline_oof_predictions.csv"
BASELINE_FOLD_RESULTS_PATH = RESULTS_DIR / "baseline_fold_results.csv"
TUNING_FOLD_RESULTS_PATH = RESULTS_DIR / "tuning_fold_results.csv"
FIGURES_DIR = RESULTS_DIR / "figures" / "feature_importance"
SMOKE_DIR = RESULTS_DIR / "feature_importance_smoke_test"
CHECKPOINT_ROOT = RESULTS_DIR / ".feature_importance_checkpoints"

TARGET_COLUMN = "Final Price"
N_SPLITS = 5
N_REPEATS = 30
RANDOM_STATE = 42
ENSEMBLE_WEIGHTS = {"ridge": 0.5, "gradient_boosting": 0.5}
WRITE_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 1.0
EXPECTED_DEVELOPMENT_ROWS = 1736
EXPECTED_GAMING_ROWS = 450
ANALYSIS_VERSION = 1

GROUP_DEFINITIONS = {
    "CPU": ["cpu_family", "cpu_model", "cpu_generation", "cpu_suffix"],
    "GPU": ["gpu_model", "gpu_family", "gpu_generation"],
    "RAM": ["RAM"],
    "Storage": ["Storage", "Storage type"],
    "Display": ["Screen", "Touch"],
    "Brand": ["Brand"],
    "Model": ["Model"],
    "Status": ["Status"],
    "Gaming": ["is_gaming"],
    "Brand + Model": ["Brand", "Model"],
    "CPU + GPU": [
        "cpu_family",
        "cpu_model",
        "cpu_generation",
        "cpu_suffix",
        "gpu_model",
        "gpu_family",
        "gpu_generation",
    ],
    "CPU + GPU + RAM": [
        "cpu_family",
        "cpu_model",
        "cpu_generation",
        "cpu_suffix",
        "gpu_model",
        "gpu_family",
        "gpu_generation",
        "RAM",
    ],
}
BASE_GROUP_NAMES = [
    "CPU",
    "GPU",
    "RAM",
    "Storage",
    "Display",
    "Brand",
    "Model",
    "Status",
    "Gaming",
]
ADDITIONAL_GROUP_NAMES = [
    "Brand + Model",
    "CPU + GPU",
    "CPU + GPU + RAM",
]
MODEL_NAMES = ["Ridge", "Gradient Boosting", "Ensemble"]
IMPORTANCE_METRICS = {
    "r2_decrease": "permuted R² decrease (baseline − permuted)",
    "mae_increase": "permuted MAE increase (permuted − baseline)",
    "rmse_increase": "permuted RMSE increase (permuted − baseline)",
}

BASELINE_COLUMNS = [
    "fold",
    "model",
    "training_rows",
    "gaming_validation_rows",
    "training_groups",
    "validation_groups",
    "baseline_r2",
    "baseline_mae",
    "baseline_rmse",
    "fit_seconds",
    "validation_r2_defined",
]
RAW_IMPORTANCE_COLUMNS = [
    "fold",
    "model",
    "input_feature",
    "feature_group",
    "repeat",
    "random_seed",
    "baseline_r2",
    "permuted_r2",
    "r2_decrease",
    "baseline_mae",
    "permuted_mae",
    "mae_increase",
    "baseline_rmse",
    "permuted_rmse",
    "rmse_increase",
    "constant_on_validation",
]
RAW_GROUP_COLUMNS = [
    "fold",
    "model",
    "group_name",
    "group_type",
    "input_columns",
    "repeat",
    "random_seed",
    "baseline_r2",
    "permuted_r2",
    "r2_decrease",
    "baseline_mae",
    "permuted_mae",
    "mae_increase",
    "baseline_rmse",
    "permuted_rmse",
    "rmse_increase",
    "constant_on_validation",
]
SUMMARY_COLUMNS = [
    "scope",
    "aggregation",
    "fold",
    "model",
    "feature",
    "feature_group",
    "group_type",
    "input_columns",
    "repeat_count",
    "r2_decrease_mean",
    "r2_decrease_std",
    "r2_decrease_median",
    "mae_increase_mean",
    "mae_increase_std",
    "mae_increase_median",
    "rmse_increase_mean",
    "rmse_increase_std",
    "rmse_increase_median",
    "negative_r2_count",
    "negative_r2_fraction",
    "constant_on_validation",
]
STABILITY_COLUMNS = [
    "scope",
    "aggregation",
    "fold",
    "model",
    "feature",
    "feature_group",
    "group_type",
    "input_columns",
    "mean_r2_decrease",
    "mean_rank",
    "rank_std_across_folds",
    "top3_fold_count",
    "top5_fold_count",
    "fold_rank",
    "top3_in_fold",
    "top5_in_fold",
    "negative_repeat_count",
    "total_repeat_count",
    "constant_on_validation",
    "ranking_tie_note",
]
CORRELATION_COLUMNS = [
    "analysis",
    "scope",
    "fold",
    "fold_left",
    "fold_right",
    "model_left",
    "model_right",
    "feature_count",
    "spearman_rho",
    "defined",
    "notes",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_atomically(path: Path, writer, *, suffix: str = ".tmp") -> None:
    """완성한 임시 파일을 교체하고 OneDrive 잠금은 지수형으로 재시도합니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(WRITE_ATTEMPTS):
        temporary_path = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.stem}.",
                suffix=suffix,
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


def write_json(path: Path, value: dict) -> None:
    serialized = json.dumps(
        json_safe(value),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    write_atomically(
        path,
        lambda temporary_path: temporary_path.write_text(
            serialized + "\n",
            encoding="utf-8-sig",
        ),
    )


def write_csv(path: Path, dataframe: pd.DataFrame) -> None:
    write_atomically(
        path,
        lambda temporary_path: dataframe.to_csv(
            temporary_path,
            index=False,
            encoding="utf-8-sig",
        ),
    )


def save_figure_atomically(path: Path, figure) -> None:
    write_atomically(
        path,
        lambda temporary_path: figure.savefig(
            temporary_path,
            format="png",
            dpi=300,
            bbox_inches="tight",
        ),
        suffix=".png",
    )


def load_baseline_helpers():
    if str(SOURCE_DIR) not in sys.path:
        sys.path.insert(0, str(SOURCE_DIR))
    baseline_path = SOURCE_DIR / "03_baseline_models.py"
    spec = importlib.util.spec_from_file_location(
        "laptopworth_baseline_for_importance",
        baseline_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"baseline helper를 읽을 수 없습니다: {baseline_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_price_service():
    if str(SOURCE_DIR) not in sys.path:
        sys.path.insert(0, str(SOURCE_DIR))
    import price_service

    return price_service


def get_source_hashes() -> dict[str, str]:
    sources = {
        "development_csv": DEVELOPMENT_CSV,
        "final_model": MODEL_PATH,
        "model_metadata": MODEL_METADATA_PATH,
        "best_params": BEST_PARAMS_PATH,
        "baseline_oof": BASELINE_OOF_PATH,
        "baseline_fold_results": BASELINE_FOLD_RESULTS_PATH,
        "tuning_fold_results": TUNING_FOLD_RESULTS_PATH,
        "baseline_comparison": RESULTS_DIR / "baseline_model_comparison.csv",
        "analysis_script": Path(__file__).resolve(),
        "feature_engineering": SOURCE_DIR / "features.py",
        "preprocessing": SOURCE_DIR / "02_preprocess.py",
        "baseline_helpers": SOURCE_DIR / "03_baseline_models.py",
        "tuning_helpers": SOURCE_DIR / "04_model_tuning.py",
        "final_training": SOURCE_DIR / "05_train_final_model.py",
        "price_service": SOURCE_DIR / "price_service.py",
    }
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "분석에 필요한 파일이 없습니다:\n" + "\n".join(missing)
        )
    return {name: sha256_file(path) for name, path in sources.items()}


def analysis_configuration(
    numeric_columns: list[str],
    categorical_columns: list[str],
    model_parameters: dict,
) -> dict:
    return {
        "analysis_version": ANALYSIS_VERSION,
        "development_csv": str(DEVELOPMENT_CSV.relative_to(PROJECT_ROOT)),
        "target_column": TARGET_COLUMN,
        "training_strategy": "A: all non-validation development rows",
        "cv": {
            "class": "GroupKFold",
            "n_splits": N_SPLITS,
            "validation_rows": "gaming rows only",
            "grouping_helper": "03_baseline_models.make_group_ids",
            "fold_helper": "03_baseline_models.make_fold_plan",
        },
        "permutation": {
            "repeats_per_feature_or_group": N_REPEATS,
            "random_state": RANDOM_STATE,
            "permutation_scope": "raw original input columns",
            "same_permutation_for_models": True,
            "group_columns": GROUP_DEFINITIONS,
            "metrics": IMPORTANCE_METRICS,
        },
        "input_features": [*numeric_columns, *categorical_columns],
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "final_parameters": model_parameters,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "model_names": MODEL_NAMES,
        "independent_test_data_used": False,
    }


def make_run_fingerprint(source_hashes: dict[str, str], config: dict) -> str:
    canonical = json.dumps(
        {"source_hashes": source_hashes, "configuration": config},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_prior_fold_results(
    folds: list[dict],
    groups: np.ndarray,
    ridge_parameters: dict,
) -> dict:
    """기존 OOF 개발 행·fold 배정과 현재 재생성한 GroupKFold를 대조합니다."""
    for path in (
        BASELINE_OOF_PATH,
        BASELINE_FOLD_RESULTS_PATH,
        TUNING_FOLD_RESULTS_PATH,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"기존 CV 결과를 대조할 파일이 없습니다: {path}"
            )

    prior_oof = pd.read_csv(
        BASELINE_OOF_PATH,
        usecols=["model", "strategy", "fold", "development_row"],
        encoding="utf-8-sig",
    )
    prior_oof = prior_oof.loc[
        prior_oof["model"].eq("Ridge Regression")
        & prior_oof["strategy"].eq("A")
    ].copy()
    prior_oof["development_row"] = pd.to_numeric(
        prior_oof["development_row"],
        errors="raise",
    ).astype(int)
    if len(prior_oof) != EXPECTED_GAMING_ROWS:
        raise ValueError(
            "기존 Ridge 전략 A OOF 행 수가 예상한 게이밍 개발 행 수와 다릅니다."
        )
    if prior_oof["development_row"].duplicated().any():
        raise ValueError("기존 OOF에 중복 개발 행이 있습니다.")

    expected_fold_by_row = {
        int(row_index): int(fold["fold"])
        for fold in folds
        for row_index in fold["gaming_validation_indices"]
    }
    prior_fold_by_row = dict(
        zip(prior_oof["development_row"], prior_oof["fold"].astype(int))
    )
    if prior_fold_by_row != expected_fold_by_row:
        mismatches = [
            row
            for row, expected_fold in expected_fold_by_row.items()
            if prior_fold_by_row.get(row) != expected_fold
        ]
        raise ValueError(
            "기존 baseline OOF와 현재 GroupKFold의 행별 fold 배정이 다릅니다. "
            f"첫 불일치 행: {mismatches[:10]}"
        )

    prior_baseline_folds = pd.read_csv(
        BASELINE_FOLD_RESULTS_PATH,
        usecols=[
            "model",
            "strategy",
            "fold",
            "train_rows",
            "gaming_validation_rows",
            "status",
        ],
        encoding="utf-8-sig",
    )
    prior_baseline_folds = prior_baseline_folds.loc[
        prior_baseline_folds["model"].eq("Ridge Regression")
        & prior_baseline_folds["strategy"].eq("A")
    ].copy()
    if len(prior_baseline_folds) != N_SPLITS:
        raise ValueError("기존 baseline fold 결과가 5개가 아닙니다.")
    if not prior_baseline_folds["status"].eq("success").all():
        raise ValueError("기존 baseline Ridge 전략 A에 실패한 fold가 있습니다.")

    prior_tuning_folds = pd.read_csv(
        TUNING_FOLD_RESULTS_PATH,
        usecols=[
            "phase",
            "model",
            "strategy",
            "params_json",
            "fold",
            "train_rows",
            "gaming_validation_rows",
            "status",
        ],
        encoding="utf-8-sig",
    )
    prior_tuning_folds = prior_tuning_folds.loc[
        prior_tuning_folds["phase"].eq("general")
        & prior_tuning_folds["model"].eq("Ridge Regression")
        & prior_tuning_folds["strategy"].eq("A")
    ].copy()
    prior_tuning_folds = prior_tuning_folds.loc[
        prior_tuning_folds["params_json"].map(
            lambda value: json.loads(value) == ridge_parameters
        )
    ].copy()
    if len(prior_tuning_folds) != N_SPLITS:
        raise ValueError("기존 튜닝 Ridge 전략 A fold 결과가 5개가 아닙니다.")
    if not prior_tuning_folds["status"].eq("success").all():
        raise ValueError("기존 튜닝 Ridge 전략 A에 실패한 fold가 있습니다.")

    actual_fold_description = []
    for fold in folds:
        fold_number = int(fold["fold"])
        train_rows = int(len(fold["train_indices"]))
        validation_rows = int(len(fold["gaming_validation_indices"]))
        expected_groups = int(
            len(set(groups[fold["train_indices"]]))
        )
        matched_baseline = prior_baseline_folds.loc[
            prior_baseline_folds["fold"] == fold_number
        ]
        matched_tuning = prior_tuning_folds.loc[
            prior_tuning_folds["fold"] == fold_number
        ]
        if len(matched_baseline) != 1 or len(matched_tuning) != 1:
            raise ValueError(
                f"기존 fold 결과에서 Fold {fold_number}를 하나로 찾지 못했습니다."
            )
        if (
            int(matched_baseline.iloc[0]["train_rows"]) != train_rows
            or int(matched_baseline.iloc[0]["gaming_validation_rows"])
            != validation_rows
            or int(matched_tuning.iloc[0]["train_rows"]) != train_rows
            or int(matched_tuning.iloc[0]["gaming_validation_rows"])
            != validation_rows
        ):
            raise ValueError(
                f"기존 baseline/tuning과 Fold {fold_number} 표본 수가 다릅니다."
            )
        actual_fold_description.append(
            {
                "fold": fold_number,
                "training_rows": train_rows,
                "gaming_validation_rows": validation_rows,
                "training_group_count": expected_groups,
                "matches_baseline_oof": True,
                "matches_baseline_fold_counts": True,
                "matches_tuning_fold_counts": True,
            }
        )
    return {
        "validated_against_existing_baseline_oof": True,
        "validated_against_existing_baseline_and_tuning_fold_counts": True,
        "folds": actual_fold_description,
    }


def validate_final_parameters(
    artifact: dict,
    model_metadata: dict,
    best_params: dict,
) -> dict:
    final_parameters = model_metadata["parameters"]
    ridge_parameters = final_parameters["Ridge Regression"]
    gb_parameters = final_parameters["Gradient Boosting Regressor"]
    weights = final_parameters["ensemble_weights"]

    if artifact["training_strategy"] != "A":
        raise ValueError("저장된 최종 모델의 학습 전략이 A가 아닙니다.")
    if artifact["parameters"] != {
        "Ridge Regression": ridge_parameters,
        "Gradient Boosting Regressor": gb_parameters,
    }:
        raise ValueError("Joblib과 모델 메타데이터의 최종 파라미터가 다릅니다.")
    if weights != ENSEMBLE_WEIGHTS or artifact["weights"] != ENSEMBLE_WEIGHTS:
        raise ValueError("확정된 50:50 앙상블 가중치가 일치하지 않습니다.")

    selected = best_params["ensemble_oof_selection"]["A"]
    if selected["ridge_params"] != ridge_parameters:
        raise ValueError("best_params.json의 Ridge 최종 설정과 다릅니다.")
    if selected["nonlinear_params"] != gb_parameters:
        raise ValueError(
            "best_params.json의 Gradient Boosting 최종 설정과 다릅니다."
        )
    if float(selected["best_ridge_weight"]) != ENSEMBLE_WEIGHTS["ridge"]:
        raise ValueError("best_params.json의 앙상블 가중치와 다릅니다.")
    return {
        "Ridge Regression": ridge_parameters,
        "Gradient Boosting Regressor": gb_parameters,
    }


def prepare_data_and_models():
    if not DEVELOPMENT_CSV.is_file():
        raise FileNotFoundError(f"개발 데이터를 찾을 수 없습니다: {DEVELOPMENT_CSV}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"최종 모델이 없습니다: {MODEL_PATH}")

    data_hash_before = sha256_file(DEVELOPMENT_CSV)
    model_hash_before = sha256_file(MODEL_PATH)
    model_metadata = json.loads(
        MODEL_METADATA_PATH.read_text(encoding="utf-8-sig")
    )
    best_params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8-sig"))

    baseline_helpers = load_baseline_helpers()
    price_service = load_price_service()
    artifact = price_service.load_model()
    final_parameters = validate_final_parameters(
        artifact, model_metadata, best_params
    )
    numeric_columns = list(baseline_helpers.NUMERIC_COLUMNS)
    categorical_columns = list(baseline_helpers.CATEGORICAL_COLUMNS)
    model_input_columns = numeric_columns + categorical_columns

    if artifact["model_input_columns"] != model_input_columns:
        raise ValueError("최종 모델과 baseline Pipeline의 특성 순서가 다릅니다.")
    if model_metadata["model_input_columns"] != model_input_columns:
        raise ValueError("모델 메타데이터의 입력 특성 순서가 다릅니다.")
    if model_metadata.get("training_data_sha256") != data_hash_before:
        raise ValueError(
            "development.csv의 SHA-256이 최종 모델 메타데이터와 다릅니다."
        )

    development = pd.read_csv(DEVELOPMENT_CSV, encoding="utf-8-sig")
    if len(development) != EXPECTED_DEVELOPMENT_ROWS:
        raise ValueError(
            f"예상한 개발 데이터는 {EXPECTED_DEVELOPMENT_ROWS}행이지만 "
            f"{len(development)}행입니다."
        )
    required = [TARGET_COLUMN, *model_input_columns]
    missing_columns = [column for column in required if column not in development]
    if missing_columns:
        raise ValueError(
            "development.csv에 필수 열이 없습니다: "
            + ", ".join(missing_columns)
        )

    features = development[model_input_columns].copy()
    for column in numeric_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    target = pd.to_numeric(development[TARGET_COLUMN], errors="coerce")
    target_values = target.to_numpy(dtype=float)
    if not np.isfinite(target_values).all():
        raise ValueError(
            "개발 데이터의 예측 대상에 결측 또는 유한하지 않은 값이 있습니다. "
            "행을 자동으로 제거하지 않습니다."
        )

    gaming_values = development["is_gaming"]
    if gaming_values.isna().any():
        raise ValueError("development.csv의 is_gaming에 결측값이 있습니다.")
    normalized_gaming = gaming_values.astype(str).str.strip().str.casefold()
    if not set(normalized_gaming.unique()).issubset({"true", "false"}):
        raise ValueError("is_gaming 열에는 True/False만 허용됩니다.")
    gaming_mask = normalized_gaming.eq("true").to_numpy(dtype=bool)
    if int(gaming_mask.sum()) != EXPECTED_GAMING_ROWS:
        raise ValueError(
            f"예상한 게이밍 개발 행은 {EXPECTED_GAMING_ROWS}개지만 "
            f"{int(gaming_mask.sum())}개입니다."
        )

    groups = baseline_helpers.make_group_ids(development)
    if len(groups) != len(development):
        raise AssertionError("그룹 ID 수가 개발 데이터 행 수와 다릅니다.")
    folds = baseline_helpers.make_fold_plan(features, gaming_mask, groups)
    if len(folds) != N_SPLITS:
        raise AssertionError("baseline helper가 5개 fold를 만들지 않았습니다.")

    fold_descriptions = []
    for fold in folds:
        train_indices = fold["train_indices"]
        validation_indices = fold["gaming_validation_indices"]
        if not len(validation_indices):
            raise ValueError(f"Fold {fold['fold']}의 게이밍 검증 행이 없습니다.")
        training_groups = set(groups[train_indices])
        validation_groups = set(groups[validation_indices])
        if not training_groups.isdisjoint(validation_groups):
            raise AssertionError(f"Fold {fold['fold']}의 그룹이 겹칩니다.")
        fold_descriptions.append(
            {
                "fold": int(fold["fold"]),
                "training_rows": int(len(train_indices)),
                "gaming_validation_rows": int(len(validation_indices)),
                "training_group_count": int(len(training_groups)),
                "validation_group_count": int(len(validation_groups)),
            }
        )

    observed_validation_rows = [
        int(index)
        for fold in folds
        for index in fold["gaming_validation_indices"]
    ]
    if (
        len(observed_validation_rows) != int(gaming_mask.sum())
        or len(set(observed_validation_rows)) != int(gaming_mask.sum())
        or set(observed_validation_rows) != set(np.flatnonzero(gaming_mask))
    ):
        raise AssertionError(
            "GroupKFold 검증에서 모든 게이밍 행이 정확히 한 번 포함되지 않았습니다."
        )

    prior_fold_validation = validate_prior_fold_results(
        folds,
        groups,
        model_metadata["parameters"]["Ridge Regression"],
    )
    fold_plan_digest_material = [
        {
            "fold": int(fold["fold"]),
            "training_indices": np.asarray(
                fold["train_indices"], dtype=np.int64
            ).tolist(),
            "gaming_validation_indices": np.asarray(
                fold["gaming_validation_indices"], dtype=np.int64
            ).tolist(),
        }
        for fold in folds
    ]
    fold_plan_signature = hashlib.sha256(
        json.dumps(
            fold_plan_digest_material,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    source_hashes = get_source_hashes()
    config = analysis_configuration(
        numeric_columns,
        categorical_columns,
        final_parameters,
    )
    config["fold_plan_signature"] = fold_plan_signature
    fingerprint = make_run_fingerprint(source_hashes, config)
    return {
        "development": development,
        "features": features,
        "target": target,
        "gaming_mask": gaming_mask,
        "groups": groups,
        "folds": folds,
        "fold_descriptions": fold_descriptions,
        "prior_fold_validation": prior_fold_validation,
        "fold_plan_signature": fold_plan_signature,
        "baseline_helpers": baseline_helpers,
        "artifact": artifact,
        "model_metadata": model_metadata,
        "best_params": best_params,
        "price_service": price_service,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "model_input_columns": model_input_columns,
        "final_parameters": final_parameters,
        "source_hashes": source_hashes,
        "configuration": config,
        "fingerprint": fingerprint,
        "data_hash_before": data_hash_before,
        "model_hash_before": model_hash_before,
        "group_count": int(len(np.unique(groups))),
    }


def encoded_feature_source_map(
    pipeline,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[list[str], dict[str, str]]:
    """Pipeline가 출력하는 각 열을 원래 16개 입력 중 하나에 연결합니다."""
    preprocessor = pipeline.named_steps["preprocessor"]
    encoded_names = list(preprocessor.get_feature_names_out())
    mapping = {}

    numeric_transformer = preprocessor.named_transformers_["numeric"]
    transformed_numeric_names = list(
        numeric_transformer.get_feature_names_out(numeric_columns)
    )
    for column, transformed_name in zip(
        numeric_columns,
        transformed_numeric_names,
    ):
        mapping[f"numeric__{transformed_name}"] = column

    categorical_transformer = preprocessor.named_transformers_["categorical"]
    encoder = categorical_transformer.named_steps["onehot"]
    transformed_categorical_names = list(
        encoder.get_feature_names_out(categorical_columns)
    )
    categorical_offset = 0
    for column, categories in zip(
        categorical_columns,
        encoder.categories_,
    ):
        output_count = len(categories)
        if encoder.drop is not None:
            raise ValueError(
                "예상하지 못한 OneHotEncoder drop 설정 때문에 입력 매핑을 "
                "안전하게 추출할 수 없습니다."
            )
        column_names = transformed_categorical_names[
            categorical_offset : categorical_offset + output_count
        ]
        for transformed_name in column_names:
            mapping[f"categorical__{transformed_name}"] = column
        categorical_offset += output_count
    if categorical_offset != len(transformed_categorical_names):
        raise ValueError(
            "OneHotEncoder의 출력 특성 수와 학습 범주 수가 다릅니다."
        )

    missing = [name for name in encoded_names if name not in mapping]
    extra = [name for name in mapping if name not in set(encoded_names)]
    if missing or extra:
        raise ValueError(
            "전처리 특성과 원래 입력의 정확한 대응 관계를 복원하지 못했습니다. "
            f"매핑 누락={missing[:5]}, 초과={extra[:5]}"
        )
    if len(encoded_names) != len(mapping):
        raise ValueError("전처리 특성 이름의 대응 관계가 일대일이 아닙니다.")
    return encoded_names, mapping


def feature_group_for_column(column: str) -> str:
    for group_name in BASE_GROUP_NAMES:
        if column in GROUP_DEFINITIONS[group_name]:
            return group_name
    raise ValueError(f"특성 그룹이 정의되지 않았습니다: {column}")


def analyze_saved_ridge(
    pipeline,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    encoded_names, mapping = encoded_feature_source_map(
        pipeline, numeric_columns, categorical_columns
    )
    regressor = pipeline.named_steps["regressor"]
    coefficients = np.asarray(regressor.coef_, dtype=float).reshape(-1)
    if len(coefficients) != len(encoded_names):
        raise ValueError("Ridge 계수와 전처리 특성 개수가 다릅니다.")
    if not np.isfinite(coefficients).all():
        raise ValueError("저장된 Ridge 모델에 유한하지 않은 계수가 있습니다.")

    coefficient_frame = pd.DataFrame(
        {
            "encoded_feature": encoded_names,
            "original_input_feature": [mapping[name] for name in encoded_names],
            "feature_group": [
                feature_group_for_column(mapping[name]) for name in encoded_names
            ],
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients),
            "coefficient_sign": np.where(
                coefficients > 0,
                "positive",
                np.where(coefficients < 0, "negative", "zero"),
            ),
        }
    )
    coefficient_frame["absolute_rank"] = coefficient_frame[
        "absolute_coefficient"
    ].rank(method="min", ascending=False).astype(int)
    coefficient_frame["positive_rank"] = np.nan
    positive = coefficient_frame["coefficient"] > 0
    coefficient_frame.loc[positive, "positive_rank"] = (
        coefficient_frame.loc[positive, "coefficient"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    coefficient_frame["negative_rank"] = np.nan
    negative = coefficient_frame["coefficient"] < 0
    coefficient_frame.loc[negative, "negative_rank"] = (
        coefficient_frame.loc[negative, "coefficient"]
        .rank(method="min", ascending=True)
        .astype(int)
    )

    summary_rows = []
    for feature in [*numeric_columns, *categorical_columns]:
        values = coefficient_frame.loc[
            coefficient_frame["original_input_feature"] == feature,
            "coefficient",
        ].to_numpy(dtype=float)
        if not len(values):
            raise ValueError(f"Ridge 계수 매핑에서 특성이 빠졌습니다: {feature}")
        absolute_values = np.abs(values)
        summary_rows.append(
            {
                "original_input_feature": feature,
                "feature_group": feature_group_for_column(feature),
                "encoded_feature_count": int(len(values)),
                "coefficient_abs_sum": float(absolute_values.sum()),
                "coefficient_abs_mean": float(absolute_values.mean()),
                "coefficient_abs_max": float(absolute_values.max()),
                "coefficient_l2_norm": float(np.linalg.norm(values, ord=2)),
                "coefficient_signed_sum": float(values.sum()),
            }
        )
    summary_frame = pd.DataFrame(summary_rows)
    preprocessor = pipeline.named_steps["preprocessor"]
    numeric_pipeline = preprocessor.named_transformers_["numeric"]
    categorical_pipeline = preprocessor.named_transformers_["categorical"]
    encoder = categorical_pipeline.named_steps["onehot"]
    description = {
        "encoded_feature_count": len(encoded_names),
        "numeric_scaling": (
            "SimpleImputer(strategy=median) followed by StandardScaler; "
            "Ridge coefficients are expressed per standardized input unit."
        ),
        "categorical_encoding": (
            "SimpleImputer(strategy=most_frequent) followed by "
            "OneHotEncoder(handle_unknown=ignore)."
        ),
        "numeric_imputer": numeric_pipeline.named_steps["imputer"].strategy,
        "numeric_scaler": type(numeric_pipeline.named_steps["scaler"]).__name__,
        "categorical_imputer": categorical_pipeline.named_steps[
            "imputer"
        ].strategy,
        "categorical_encoder": type(encoder).__name__,
        "categorical_handle_unknown": encoder.handle_unknown,
        "coefficient_interpretation": (
            "Associational model coefficients, not causal effects. Absolute "
            "sum alone is not used as a unique importance measure because "
            "high-cardinality inputs can produce more encoded columns."
        ),
    }
    return coefficient_frame, summary_frame, description


def analyze_saved_gradient_boosting(
    pipeline,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    encoded_names, mapping = encoded_feature_source_map(
        pipeline, numeric_columns, categorical_columns
    )
    regressor = pipeline.named_steps["regressor"]
    importances = np.asarray(regressor.feature_importances_, dtype=float).reshape(-1)
    if len(importances) != len(encoded_names):
        raise ValueError(
            "Gradient Boosting 중요도와 전처리 특성 개수가 다릅니다."
        )
    if not np.isfinite(importances).all() or (importances < 0).any():
        raise ValueError("내장 Gradient Boosting 중요도에 잘못된 값이 있습니다.")
    importance_sum = float(importances.sum())
    if not np.isclose(importance_sum, 1.0, atol=1e-8, rtol=0.0):
        raise ValueError(
            f"Gradient Boosting 중요도 합계가 1이 아닙니다: {importance_sum}"
        )

    encoded_frame = pd.DataFrame(
        {
            "encoded_feature": encoded_names,
            "original_input_feature": [mapping[name] for name in encoded_names],
            "feature_group": [
                feature_group_for_column(mapping[name]) for name in encoded_names
            ],
            "impurity_importance": importances,
        }
    )
    encoded_frame["importance_rank"] = encoded_frame[
        "impurity_importance"
    ].rank(method="min", ascending=False).astype(int)

    original_rows = []
    for feature in [*numeric_columns, *categorical_columns]:
        values = encoded_frame.loc[
            encoded_frame["original_input_feature"] == feature,
            "impurity_importance",
        ].to_numpy(dtype=float)
        original_rows.append(
            {
                "aggregation_level": "original_input_feature",
                "feature": feature,
                "feature_group": feature_group_for_column(feature),
                "encoded_feature_count": int(len(values)),
                "importance_sum": float(values.sum()),
                "importance_mean": float(values.mean()) if len(values) else 0.0,
                "importance_max": float(values.max()) if len(values) else 0.0,
                "importance_l2_norm": float(np.linalg.norm(values, ord=2)),
            }
        )
    for group_name in BASE_GROUP_NAMES + ADDITIONAL_GROUP_NAMES:
        if group_name in BASE_GROUP_NAMES:
            mask = encoded_frame["feature_group"].eq(group_name)
        else:
            source_columns = set(GROUP_DEFINITIONS[group_name])
            mask = encoded_frame["original_input_feature"].isin(source_columns)
        values = encoded_frame.loc[
            mask,
            "impurity_importance",
        ].to_numpy(dtype=float)
        original_rows.append(
            {
                "aggregation_level": (
                    "base_group"
                    if group_name in BASE_GROUP_NAMES
                    else "additional_composite_group"
                ),
                "feature": group_name,
                "feature_group": group_name,
                "encoded_feature_count": int(len(values)),
                "importance_sum": float(values.sum()),
                "importance_mean": float(values.mean()) if len(values) else 0.0,
                "importance_max": float(values.max()) if len(values) else 0.0,
                "importance_l2_norm": float(np.linalg.norm(values, ord=2)),
            }
        )
    summary_frame = pd.DataFrame(original_rows)
    original_total = float(
        summary_frame.loc[
            summary_frame["aggregation_level"] == "original_input_feature",
            "importance_sum",
        ].sum()
    )
    if not np.isclose(original_total, importance_sum, atol=1e-8, rtol=0.0):
        raise ValueError("원래 입력 특성 기준 집계의 합계가 일치하지 않습니다.")
    description = {
        "encoded_feature_count": len(encoded_names),
        "importance_sum": importance_sum,
        "importance_sum_normalized_to_one": bool(
            np.isclose(importance_sum, 1.0, atol=1e-8, rtol=0.0)
        ),
        "method": "Gradient Boosting impurity-based feature_importances_",
        "limitation": (
            "Impurity-based importance can be affected by category counts, "
            "feature cardinality, and the encoded feature structure."
        ),
    }
    return encoded_frame, summary_frame, description


def build_cv_pipelines(context: dict) -> dict[str, object]:
    helpers = context["baseline_helpers"]
    ridge_parameters = context["final_parameters"]["Ridge Regression"]
    gb_parameters = context["final_parameters"]["Gradient Boosting Regressor"]
    ridge = helpers.make_model_pipeline(
        Ridge(**ridge_parameters),
        context["numeric_columns"],
        context["categorical_columns"],
        scale_numeric=True,
        dense=False,
    )
    gradient_boosting = helpers.make_model_pipeline(
        GradientBoostingRegressor(**gb_parameters),
        context["numeric_columns"],
        context["categorical_columns"],
        scale_numeric=False,
        dense=True,
    )
    return {
        "Ridge": ridge,
        "Gradient Boosting": gradient_boosting,
    }


def fit_cv_models(context: dict, fold: dict) -> tuple[dict, dict[str, float]]:
    train_indices = fold["train_indices"]
    features = context["features"]
    target = context["target"]
    pipelines = build_cv_pipelines(context)
    fit_seconds = {}
    for model_name, pipeline in pipelines.items():
        started = time.perf_counter()
        pipeline.fit(
            features.iloc[train_indices],
            target.iloc[train_indices],
        )
        fit_seconds[model_name] = time.perf_counter() - started
    return pipelines, fit_seconds


def metric_values(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if not np.isfinite(predicted).all():
        raise ValueError("교차검증 임시 모델이 유한하지 않은 예측을 반환했습니다.")
    r2_defined = len(actual) >= 2 and np.unique(actual).size >= 2
    r2_value = (
        float(r2_score(actual, predicted))
        if r2_defined
        else None
    )
    mse = float(mean_squared_error(actual, predicted))
    return {
        "r2": r2_value,
        "r2_defined": bool(r2_defined),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mse)),
    }


def ensemble_prediction(
    ridge_prediction: np.ndarray,
    gradient_boosting_prediction: np.ndarray,
) -> np.ndarray:
    return (
        ENSEMBLE_WEIGHTS["ridge"] * ridge_prediction
        + ENSEMBLE_WEIGHTS["gradient_boosting"]
        * gradient_boosting_prediction
    )


def make_seed(fold_number: int, scope_number: int, feature_number: int) -> int:
    seed = (
        RANDOM_STATE * 1_000_003
        + fold_number * 10_007
        + scope_number * 1_009
        + feature_number * 37
    )
    return int(seed % (2**32))


def is_constant_on_validation(frame: pd.DataFrame, columns: list[str]) -> bool:
    if len(frame) <= 1:
        return True
    return len(frame[columns].drop_duplicates()) <= 1


def append_permutation_metrics(
    output: list[dict],
    *,
    fold_number: int,
    feature_name: str,
    feature_group: str,
    group_type: str | None,
    input_columns: list[str],
    repeat_number: int,
    random_seed: int,
    base_metrics: dict[str, dict],
    permuted_metrics: dict[str, dict],
    constant: bool,
) -> None:
    for model_name in MODEL_NAMES:
        baseline = base_metrics[model_name]
        permuted = permuted_metrics[model_name]
        r2_decrease = (
            baseline["r2"] - permuted["r2"]
            if baseline["r2"] is not None
            and permuted["r2"] is not None
            else None
        )
        record = {
            "fold": fold_number,
            "model": model_name,
            "repeat": repeat_number,
            "random_seed": random_seed,
            "baseline_r2": baseline["r2"],
            "permuted_r2": permuted["r2"],
            "r2_decrease": r2_decrease,
            "baseline_mae": baseline["mae"],
            "permuted_mae": permuted["mae"],
            "mae_increase": permuted["mae"] - baseline["mae"],
            "baseline_rmse": baseline["rmse"],
            "permuted_rmse": permuted["rmse"],
            "rmse_increase": permuted["rmse"] - baseline["rmse"],
            "constant_on_validation": bool(constant),
        }
        if group_type is None:
            output.append(
                {
                    **record,
                    "input_feature": feature_name,
                    "feature_group": feature_group,
                }
            )
        else:
            output.append(
                {
                    **record,
                    "group_name": feature_name,
                    "group_type": group_type,
                    "input_columns": "|".join(input_columns),
                }
            )


def calculate_fold_result(
    context: dict,
    fold: dict,
    *,
    repeats: int = N_REPEATS,
    scopes: list[str] | None = None,
) -> dict:
    """한 fold를 학습하고 원래 열에 같은 행 순열을 적용해 중요도를 계산합니다."""
    fold_number = int(fold["fold"])
    train_indices = np.asarray(fold["train_indices"], dtype=int)
    validation_indices = np.asarray(
        fold["gaming_validation_indices"],
        dtype=int,
    )
    features = context["features"]
    target = context["target"]
    groups = context["groups"]
    training_group_ids = set(groups[train_indices])
    validation_group_ids = set(groups[validation_indices])
    if not training_group_ids.isdisjoint(validation_group_ids):
        raise AssertionError(f"Fold {fold_number}에서 그룹 누수가 발견됐습니다.")
    if not len(validation_indices):
        raise ValueError(f"Fold {fold_number}의 게이밍 검증 행이 없습니다.")

    print(
        f"[Fold {fold_number}/{N_SPLITS}] fitting temporary Strategy A models "
        f"(train={len(train_indices)}, gaming validation={len(validation_indices)})",
        flush=True,
    )
    pipelines, fit_seconds = fit_cv_models(context, fold)
    validation_features = features.iloc[validation_indices].copy()
    actual = target.iloc[validation_indices].to_numpy(dtype=float)
    ridge_baseline_prediction = pipelines["Ridge"].predict(validation_features)
    gb_baseline_prediction = pipelines["Gradient Boosting"].predict(
        validation_features
    )
    baseline_predictions = {
        "Ridge": ridge_baseline_prediction,
        "Gradient Boosting": gb_baseline_prediction,
        "Ensemble": ensemble_prediction(
            ridge_baseline_prediction,
            gb_baseline_prediction,
        ),
    }
    base_metrics = {
        model_name: metric_values(actual, prediction)
        for model_name, prediction in baseline_predictions.items()
    }
    baseline_rows = []
    for model_name in MODEL_NAMES:
        metrics = base_metrics[model_name]
        baseline_rows.append(
            {
                "fold": fold_number,
                "model": model_name,
                "training_rows": int(len(train_indices)),
                "gaming_validation_rows": int(len(validation_indices)),
                "training_groups": int(len(training_group_ids)),
                "validation_groups": int(len(validation_group_ids)),
                "baseline_r2": metrics["r2"],
                "baseline_mae": metrics["mae"],
                "baseline_rmse": metrics["rmse"],
                "fit_seconds": (
                    fit_seconds.get(model_name, np.nan)
                    if model_name != "Ensemble"
                    else fit_seconds["Ridge"] + fit_seconds["Gradient Boosting"]
                ),
                "validation_r2_defined": metrics["r2_defined"],
            }
        )

    requested_scopes = scopes or ["individual", "group"]
    individual_rows = []
    grouped_rows = []
    scope_ids = {"individual": 1, "group": 2}
    if "individual" in requested_scopes:
        individual_features = context["model_input_columns"]
        for feature_number, feature in enumerate(individual_features):
            seed = make_seed(fold_number, scope_ids["individual"], feature_number)
            rng = np.random.default_rng(seed)
            constant = is_constant_on_validation(validation_features, [feature])
            print(
                f"[Fold {fold_number}/{N_SPLITS}] individual feature "
                f"{feature_number + 1}/{len(individual_features)}: {feature}",
                flush=True,
            )
            for repeat in range(1, repeats + 1):
                permutation = rng.permutation(len(validation_features))
                permuted_features = validation_features.copy()
                permuted_features[feature] = validation_features[
                    feature
                ].to_numpy()[permutation]
                ridge_prediction = pipelines["Ridge"].predict(permuted_features)
                gb_prediction = pipelines["Gradient Boosting"].predict(
                    permuted_features
                )
                predictions = {
                    "Ridge": ridge_prediction,
                    "Gradient Boosting": gb_prediction,
                    "Ensemble": ensemble_prediction(
                        ridge_prediction,
                        gb_prediction,
                    ),
                }
                permuted_metrics = {
                    model_name: metric_values(actual, prediction)
                    for model_name, prediction in predictions.items()
                }
                append_permutation_metrics(
                    individual_rows,
                    fold_number=fold_number,
                    feature_name=feature,
                    feature_group=feature_group_for_column(feature),
                    group_type=None,
                    input_columns=[feature],
                    repeat_number=repeat,
                    random_seed=seed,
                    base_metrics=base_metrics,
                    permuted_metrics=permuted_metrics,
                    constant=constant,
                )
                if repeat % 10 == 0:
                    print(
                        f"  repeats {repeat}/{repeats}",
                        flush=True,
                    )

    if "group" in requested_scopes:
        for group_number, (group_name, columns) in enumerate(
            GROUP_DEFINITIONS.items()
        ):
            seed = make_seed(fold_number, scope_ids["group"], group_number)
            rng = np.random.default_rng(seed)
            constant = is_constant_on_validation(validation_features, columns)
            group_type = (
                "base"
                if group_name in BASE_GROUP_NAMES
                else "additional_composite"
            )
            print(
                f"[Fold {fold_number}/{N_SPLITS}] group {group_number + 1}/"
                f"{len(GROUP_DEFINITIONS)}: {group_name} ({group_type})",
                flush=True,
            )
            for repeat in range(1, repeats + 1):
                permutation = rng.permutation(len(validation_features))
                permuted_features = validation_features.copy()
                permuted_features.loc[:, columns] = validation_features[
                    columns
                ].to_numpy()[permutation, :]
                ridge_prediction = pipelines["Ridge"].predict(permuted_features)
                gb_prediction = pipelines["Gradient Boosting"].predict(
                    permuted_features
                )
                predictions = {
                    "Ridge": ridge_prediction,
                    "Gradient Boosting": gb_prediction,
                    "Ensemble": ensemble_prediction(
                        ridge_prediction,
                        gb_prediction,
                    ),
                }
                permuted_metrics = {
                    model_name: metric_values(actual, prediction)
                    for model_name, prediction in predictions.items()
                }
                append_permutation_metrics(
                    grouped_rows,
                    fold_number=fold_number,
                    feature_name=group_name,
                    feature_group=group_name,
                    group_type=group_type,
                    input_columns=columns,
                    repeat_number=repeat,
                    random_seed=seed,
                    base_metrics=base_metrics,
                    permuted_metrics=permuted_metrics,
                    constant=constant,
                )
                if repeat % 10 == 0:
                    print(
                        f"  repeats {repeat}/{repeats}",
                        flush=True,
                    )

    return {
        "fold": fold_number,
        "status": "complete",
        "baseline_rows": baseline_rows,
        "individual_rows": individual_rows,
        "grouped_rows": grouped_rows,
        "record_counts": {
            "baseline": len(baseline_rows),
            "individual": len(individual_rows),
            "grouped": len(grouped_rows),
        },
    }


def expected_fold_record_counts(repeats: int = N_REPEATS) -> dict[str, int]:
    return {
        "baseline": len(MODEL_NAMES),
        "individual": (
            len(MODEL_NAMES)
            * 16
            * repeats
            if repeats
            else 0
        ),
        "grouped": len(MODEL_NAMES) * len(GROUP_DEFINITIONS) * repeats,
    }


def fold_result_is_complete(
    fold_result: dict,
    fold_number: int,
    repeats: int = N_REPEATS,
) -> bool:
    return (
        fold_result.get("status") == "complete"
        and fold_result.get("fold") == fold_number
        and fold_result.get("record_counts")
        == expected_fold_record_counts(repeats)
        and len(fold_result.get("baseline_rows", []))
        == expected_fold_record_counts(repeats)["baseline"]
        and len(fold_result.get("individual_rows", []))
        == expected_fold_record_counts(repeats)["individual"]
        and len(fold_result.get("grouped_rows", []))
        == expected_fold_record_counts(repeats)["grouped"]
    )


def load_fold_checkpoint(
    path: Path,
    fingerprint: str,
    fold_number: int,
) -> dict | None:
    if not path.is_file():
        return None
    try:
        checkpoint = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        print(
            f"WARNING: checkpoint JSON is invalid; Fold {fold_number} will be recomputed.",
            flush=True,
        )
        return None
    if checkpoint.get("run_fingerprint") != fingerprint:
        print(
            f"WARNING: Fold {fold_number} checkpoint fingerprint differs; "
            "the fold will be recomputed.",
            flush=True,
        )
        return None
    result = checkpoint.get("fold_result")
    if not isinstance(result, dict) or not fold_result_is_complete(
        result, fold_number
    ):
        print(
            f"WARNING: Fold {fold_number} checkpoint is incomplete; "
            "the fold will be recomputed.",
            flush=True,
        )
        return None
    return result


def save_fold_checkpoint(
    path: Path,
    fingerprint: str,
    fold_result: dict,
) -> None:
    write_json(
        path,
        {
            "run_fingerprint": fingerprint,
            "saved_at": datetime.now().astimezone().isoformat(),
            "fold_result": fold_result,
        },
    )


def summarize_importance(raw: pd.DataFrame, scope: str) -> pd.DataFrame:
    if scope == "individual":
        feature_column = "input_feature"
        group_column = "feature_group"
        group_type = None
        columns_column = None
    elif scope == "group":
        feature_column = "group_name"
        group_column = "group_name"
        group_type = "group_type"
        columns_column = "input_columns"
    else:
        raise ValueError(f"지원하지 않는 중요도 범위입니다: {scope}")

    summary_rows = []
    aggregations = [
        ("fold", ["fold", "model", feature_column]),
        ("overall", ["model", feature_column]),
    ]
    for aggregation, grouping_columns in aggregations:
        for key, block in raw.groupby(grouping_columns, sort=True, dropna=False):
            if not isinstance(key, tuple):
                key = (key,)
            values = dict(zip(grouping_columns, key))
            summary_row = {
                "scope": scope,
                "aggregation": aggregation,
                "fold": values.get("fold"),
                "model": values["model"],
                "feature": values[feature_column],
                "feature_group": (
                    values[feature_column]
                    if scope == "group"
                    else block[group_column].iloc[0]
                ),
                "group_type": (
                    block[group_type].iloc[0]
                    if group_type is not None
                    else None
                ),
                "input_columns": (
                    block[columns_column].iloc[0]
                    if columns_column is not None
                    else values[feature_column]
                ),
                "repeat_count": int(len(block)),
                "negative_r2_count": int(
                    pd.to_numeric(block["r2_decrease"], errors="coerce")
                    .lt(0)
                    .sum()
                ),
                "negative_r2_fraction": float(
                    pd.to_numeric(block["r2_decrease"], errors="coerce")
                    .lt(0)
                    .mean()
                ),
                "constant_on_validation": bool(
                    block["constant_on_validation"].astype(bool).all()
                ),
            }
            for metric in (
                "r2_decrease",
                "mae_increase",
                "rmse_increase",
            ):
                series = pd.to_numeric(block[metric], errors="coerce").dropna()
                summary_row[f"{metric}_mean"] = (
                    float(series.mean()) if not series.empty else np.nan
                )
                summary_row[f"{metric}_std"] = (
                    float(series.std(ddof=1))
                    if len(series) > 1
                    else (0.0 if len(series) == 1 else np.nan)
                )
                summary_row[f"{metric}_median"] = (
                    float(series.median()) if not series.empty else np.nan
                )
            summary_rows.append(summary_row)
    if not summary_rows:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    result = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    result["fold"] = result["fold"].where(
        result["fold"].notna(),
        np.nan,
    )
    return result.sort_values(
        ["scope", "aggregation", "model", "feature", "fold"],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)


def _ordered_top_features(block: pd.DataFrame, count: int) -> list[str]:
    eligible = block.loc[~block["constant_on_validation"].astype(bool)].copy()
    eligible["mean_r2_decrease"] = pd.to_numeric(
        eligible["mean_r2_decrease"],
        errors="coerce",
    )
    eligible = eligible.dropna(subset=["mean_r2_decrease"])
    return (
        eligible.sort_values(
            ["mean_r2_decrease", "feature"],
            ascending=[False, True],
            kind="stable",
        )["feature"]
        .head(count)
        .astype(str)
        .tolist()
    )


def build_stability_table(
    individual_raw: pd.DataFrame,
    grouped_raw: pd.DataFrame,
) -> pd.DataFrame:
    output_rows = []
    for scope, raw, feature_column in (
        ("individual", individual_raw, "input_feature"),
        ("group", grouped_raw, "group_name"),
    ):
        fold_means = (
            raw.groupby(["fold", "model", feature_column], sort=True)
            .agg(
                mean_r2_decrease=("r2_decrease", "mean"),
                constant_on_validation=("constant_on_validation", "all"),
                negative_repeat_count=(
                    "r2_decrease",
                    lambda values: int(pd.to_numeric(values).lt(0).sum()),
                ),
                total_repeat_count=("r2_decrease", "size"),
            )
            .reset_index()
            .rename(columns={feature_column: "feature"})
        )
        if scope == "individual":
            fold_means["feature_group"] = fold_means["feature"].map(
                feature_group_for_column
            )
            fold_means["group_type"] = None
            fold_means["input_columns"] = fold_means["feature"]
        else:
            fold_means["feature_group"] = fold_means["feature"]
            group_types = (
                raw[["group_name", "group_type", "input_columns"]]
                .drop_duplicates("group_name")
                .set_index("group_name")
            )
            fold_means["group_type"] = fold_means["feature"].map(
                group_types["group_type"]
            )
            fold_means["input_columns"] = fold_means["feature"].map(
                group_types["input_columns"]
            )

        fold_means["fold_rank"] = np.nan
        fold_means["top3_in_fold"] = False
        fold_means["top5_in_fold"] = False
        for (fold_number, model_name), indices in fold_means.groupby(
            ["fold", "model"]
        ).groups.items():
            block = fold_means.loc[indices].copy()
            eligible = block.loc[
                ~block["constant_on_validation"].astype(bool)
            ]
            ranks = eligible["mean_r2_decrease"].rank(
                method="average",
                ascending=False,
            )
            fold_means.loc[ranks.index, "fold_rank"] = ranks
            top3 = _ordered_top_features(block, 3)
            top5 = _ordered_top_features(block, 5)
            fold_means.loc[
                fold_means.index.isin(block.index)
                & fold_means["feature"].isin(top3)
                & fold_means["model"].eq(model_name)
                & fold_means["fold"].eq(fold_number),
                "top3_in_fold",
            ] = True
            fold_means.loc[
                fold_means.index.isin(block.index)
                & fold_means["feature"].isin(top5)
                & fold_means["model"].eq(model_name)
                & fold_means["fold"].eq(fold_number),
                "top5_in_fold",
            ] = True

        for (model_name, feature), block in fold_means.groupby(
            ["model", "feature"],
            sort=True,
        ):
            ranked = block["fold_rank"].dropna()
            overall_r2 = float(block["mean_r2_decrease"].mean())
            output_rows.append(
                {
                    "scope": scope,
                    "aggregation": "overall",
                    "fold": "all",
                    "model": model_name,
                    "feature": feature,
                    "feature_group": block["feature_group"].iloc[0],
                    "group_type": block["group_type"].iloc[0],
                    "input_columns": block["input_columns"].iloc[0],
                    "mean_r2_decrease": overall_r2,
                    "mean_rank": (
                        float(ranked.mean()) if len(ranked) else np.nan
                    ),
                    "rank_std_across_folds": (
                        float(ranked.std(ddof=1))
                        if len(ranked) > 1
                        else (0.0 if len(ranked) == 1 else np.nan)
                    ),
                    "top3_fold_count": int(block["top3_in_fold"].sum()),
                    "top5_fold_count": int(block["top5_in_fold"].sum()),
                    "fold_rank": np.nan,
                    "top3_in_fold": False,
                    "top5_in_fold": False,
                    "negative_repeat_count": int(
                        block["negative_repeat_count"].sum()
                    ),
                    "total_repeat_count": int(
                        block["total_repeat_count"].sum()
                    ),
                    "constant_on_validation": bool(
                        block["constant_on_validation"].all()
                    ),
                    "ranking_tie_note": (
                        "Average ranks for ties; top-k ties broken by feature name."
                    ),
                }
            )
        for row in fold_means.to_dict(orient="records"):
            output_rows.append(
                {
                    "scope": scope,
                    "aggregation": "fold",
                    "fold": int(row["fold"]),
                    "model": row["model"],
                    "feature": row["feature"],
                    "feature_group": row["feature_group"],
                    "group_type": row["group_type"],
                    "input_columns": row["input_columns"],
                    "mean_r2_decrease": float(row["mean_r2_decrease"]),
                    "mean_rank": float(row["fold_rank"])
                    if pd.notna(row["fold_rank"])
                    else np.nan,
                    "rank_std_across_folds": np.nan,
                    "top3_fold_count": int(bool(row["top3_in_fold"])),
                    "top5_fold_count": int(bool(row["top5_in_fold"])),
                    "fold_rank": (
                        float(row["fold_rank"])
                        if pd.notna(row["fold_rank"])
                        else np.nan
                    ),
                    "top3_in_fold": bool(row["top3_in_fold"]),
                    "top5_in_fold": bool(row["top5_in_fold"]),
                    "negative_repeat_count": int(row["negative_repeat_count"]),
                    "total_repeat_count": int(row["total_repeat_count"]),
                    "constant_on_validation": bool(
                        row["constant_on_validation"]
                    ),
                    "ranking_tie_note": (
                        "Average ranks for ties; top-k ties broken by feature name."
                    ),
                }
            )
    stability = pd.DataFrame(output_rows, columns=STABILITY_COLUMNS)
    stability["_aggregation_order"] = stability["aggregation"].map(
        {"overall": 0, "fold": 1}
    )
    stability["_fold_order"] = pd.to_numeric(stability["fold"], errors="coerce")
    return (
        stability.sort_values(
            [
                "scope",
                "_aggregation_order",
                "model",
                "feature",
                "_fold_order",
            ],
            kind="stable",
        )
        .drop(columns=["_aggregation_order", "_fold_order"])
        .reset_index(drop=True)
    )


def safe_spearman(left: pd.Series, right: pd.Series) -> tuple[float | None, str]:
    pair = pd.DataFrame(
        {
            "left": pd.to_numeric(left, errors="coerce"),
            "right": pd.to_numeric(right, errors="coerce"),
        }
    ).dropna()
    if len(pair) < 2:
        return None, "Fewer than two paired features."
    left_ranks = pair["left"].rank(method="average")
    right_ranks = pair["right"].rank(method="average")
    if left_ranks.nunique() < 2 or right_ranks.nunique() < 2:
        return None, "A rank vector is constant; Spearman rho is undefined."
    value = left_ranks.corr(right_ranks, method="pearson")
    if pd.isna(value):
        return None, "Spearman rho is undefined."
    return float(value), ""


def build_rank_correlations(
    ridge_feature_summary: pd.DataFrame,
    gb_feature_summary: pd.DataFrame,
    individual_raw: pd.DataFrame,
    grouped_raw: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add_correlation(
        *,
        analysis: str,
        scope: str,
        fold: object = None,
        fold_left: object = None,
        fold_right: object = None,
        model_left: str = "",
        model_right: str = "",
        left_values: pd.Series,
        right_values: pd.Series,
        notes: str = "",
    ) -> None:
        rho, undefined_note = safe_spearman(left_values, right_values)
        rows.append(
            {
                "analysis": analysis,
                "scope": scope,
                "fold": fold,
                "fold_left": fold_left,
                "fold_right": fold_right,
                "model_left": model_left,
                "model_right": model_right,
                "feature_count": int(
                    pd.DataFrame(
                        {
                            "left": pd.to_numeric(left_values, errors="coerce"),
                            "right": pd.to_numeric(right_values, errors="coerce"),
                        }
                    ).dropna().shape[0]
                ),
                "spearman_rho": rho,
                "defined": rho is not None,
                "notes": notes or undefined_note,
            }
        )

    for scope, raw, feature_col in (
        ("individual", individual_raw, "input_feature"),
        ("group", grouped_raw, "group_name"),
    ):
        fold_means = (
            raw.groupby(["fold", "model", feature_col], sort=True)
            .agg(
                r2_decrease=("r2_decrease", "mean"),
                constant_on_validation=("constant_on_validation", "all"),
            )
            .reset_index()
        )
        for model in MODEL_NAMES:
            model_block = fold_means.loc[fold_means["model"] == model]
            folds = sorted(model_block["fold"].unique().tolist())
            for fold_left, fold_right in combinations(folds, 2):
                left_fold = model_block.loc[
                    model_block["fold"] == fold_left
                ].set_index(feature_col)
                right_fold = model_block.loc[
                    model_block["fold"] == fold_right
                ].set_index(feature_col)
                common = left_fold.index.intersection(right_fold.index)
                common = common[
                    ~left_fold.loc[common, "constant_on_validation"].astype(bool)
                    & ~right_fold.loc[
                        common, "constant_on_validation"
                    ].astype(bool)
                ]
                add_correlation(
                    analysis="fold_to_fold_rank",
                    scope=scope,
                    fold_left=int(fold_left),
                    fold_right=int(fold_right),
                    model_left=model,
                    model_right=model,
                    left_values=left_fold.loc[common, "r2_decrease"],
                    right_values=right_fold.loc[common, "r2_decrease"],
                    notes=(
                        "Spearman correlation of 30-repeat mean R² decreases; "
                        "technical stability measure, not a confidence interval."
                    ),
                )

        overall = (
            raw.groupby(["model", feature_col], sort=True)
            .agg(
                r2_decrease=("r2_decrease", "mean"),
                constant_on_validation=("constant_on_validation", "all"),
            )
            .reset_index()
        )
        overall = (
            overall.loc[~overall["constant_on_validation"].astype(bool)]
            .pivot(
                index=feature_col,
                columns="model",
                values="r2_decrease",
            )
        )
        for model_left, model_right in combinations(MODEL_NAMES, 2):
            if model_left in overall and model_right in overall:
                add_correlation(
                    analysis="model_to_model_permutation_rank",
                    scope=scope,
                    model_left=model_left,
                    model_right=model_right,
                    left_values=overall[model_left],
                    right_values=overall[model_right],
                    notes=(
                        "Spearman correlation across original inputs or groups "
                        "using mean R² decrease."
                    ),
                )

    individual_group_means = (
        individual_raw.loc[
            ~individual_raw["constant_on_validation"].astype(bool)
        ].groupby(
            ["model", "feature_group", "input_feature"],
            sort=True,
        )["r2_decrease"]
        .mean()
        .reset_index()
        .groupby(["model", "feature_group"])["r2_decrease"]
        .mean()
    )
    grouped_base = (
        grouped_raw.loc[
            grouped_raw["group_type"].eq("base")
            & ~grouped_raw["constant_on_validation"].astype(bool)
        ]
        .groupby(["model", "group_name"])["r2_decrease"]
        .mean()
    )
    for model in MODEL_NAMES:
        left = individual_group_means.loc[model]
        right = grouped_base.loc[model]
        common = left.index.intersection(right.index)
        add_correlation(
            analysis="individual_vs_group_permutation_rank",
            scope="base_groups",
            model_left="Mean of individual input importances by base group",
            model_right=model,
            left_values=left.reindex(common),
            right_values=right.reindex(common),
            notes=(
                "Descriptive ranking only: mean member-level permutation "
                "importance is not equivalent to jointly permuting a group."
            ),
        )

    ridge_coefficients = ridge_feature_summary.set_index(
        "original_input_feature"
    )
    ridge_pi = (
        individual_raw.loc[
            individual_raw["model"].eq("Ridge")
            & ~individual_raw["constant_on_validation"].astype(bool)
        ]
        .groupby("input_feature")["r2_decrease"]
        .mean()
    )
    common = ridge_pi.index.intersection(ridge_coefficients.index)
    for coefficient_metric in (
        "coefficient_abs_sum",
        "coefficient_abs_mean",
        "coefficient_l2_norm",
        "coefficient_abs_max",
    ):
        add_correlation(
            analysis="ridge_coefficient_vs_ridge_permutation_rank",
            scope="individual",
            model_left=coefficient_metric,
            model_right="Ridge permutation mean R² decrease",
            left_values=ridge_coefficients.loc[
                common, coefficient_metric
            ],
            right_values=ridge_pi.reindex(common),
            notes=(
                "Ranks compare distinct, non-causal summaries; Ridge numeric "
                "coefficients are scaled and categorical columns are one-hot."
            ),
        )

    gb_original = gb_feature_summary.loc[
        gb_feature_summary["aggregation_level"] == "original_input_feature"
    ].set_index("feature")
    gb_pi = (
        individual_raw.loc[
            individual_raw["model"].eq("Gradient Boosting")
            & ~individual_raw["constant_on_validation"].astype(bool)
        ]
        .groupby("input_feature")["r2_decrease"]
        .mean()
    )
    common = gb_pi.index.intersection(gb_original.index)
    add_correlation(
        analysis="gradient_boosting_impurity_vs_permutation_rank",
        scope="individual",
        model_left="Gradient Boosting impurity importance",
        model_right="Gradient Boosting permutation mean R² decrease",
        left_values=gb_original.loc[common, "importance_sum"],
        right_values=gb_pi.reindex(common),
        notes=(
            "Impurity-based and permutation importance are different measures "
            "and are compared by rank only."
        ),
    )

    return pd.DataFrame(rows, columns=CORRELATION_COLUMNS)


def requested_result_paths() -> list[Path]:
    csv_names = [
        "ridge_coefficients.csv",
        "ridge_feature_summary.csv",
        "gradient_boosting_importance.csv",
        "gradient_boosting_feature_summary.csv",
        "feature_importance_cv_baseline.csv",
        "permutation_importance_raw.csv",
        "permutation_importance_summary.csv",
        "grouped_permutation_importance_raw.csv",
        "grouped_permutation_importance_summary.csv",
        "feature_importance_stability.csv",
        "feature_importance_rank_correlation.csv",
    ]
    figure_names = [
        "01_ridge_signed_coefficients.png",
        "02_ridge_original_feature_importance.png",
        "03_gradient_boosting_encoded_importance.png",
        "04_gradient_boosting_original_importance.png",
        "05_permutation_importance_comparison.png",
        "06_grouped_permutation_importance.png",
        "07_ensemble_group_importance_variability.png",
        "08_fold_importance_heatmap.png",
        "09_model_rank_correlation.png",
        "10_importance_top5_frequency.png",
    ]
    return (
        [RESULTS_DIR / name for name in csv_names]
        + [
            RESULTS_DIR / "feature_importance_report.txt",
            RESULTS_DIR / "feature_importance_metadata.json",
        ]
        + [FIGURES_DIR / name for name in figure_names]
    )


def initialize_formal_run(context: dict, started_at: str) -> tuple[Path, dict]:
    metadata_path = RESULTS_DIR / "feature_importance_metadata.json"
    outputs = requested_result_paths()
    existing_metadata = None
    superseded_metadata = None
    if metadata_path.is_file():
        existing_metadata = json.loads(
            metadata_path.read_text(encoding="utf-8-sig")
        )
        if existing_metadata.get("run_fingerprint") != context["fingerprint"]:
            conflicting = [
                str(path)
                for path in outputs
                if path != metadata_path and path.exists()
            ]
            if existing_metadata.get("status") != "running" or conflicting:
                raise ValueError(
                    "기존 feature importance 결과와 실행 지문이 다릅니다. "
                    "완료된 결과 또는 CSV/그래프가 있어 덮어쓰지 않습니다."
                )
            superseded_metadata = existing_metadata
            existing_metadata = None
    else:
        conflicting = [
            str(path)
            for path in outputs
            if path != metadata_path and path.exists()
        ]
        if conflicting:
            raise FileExistsError(
                "실행 지문 메타데이터 없이 기존 특성 중요도 결과가 있어 "
                "덮어쓰지 않습니다:\n" + "\n".join(conflicting)
            )

    checkpoint_dir = CHECKPOINT_ROOT / context["fingerprint"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if superseded_metadata is not None:
        write_json(
            checkpoint_dir / "superseded_previous_run.json",
            {
                "note": (
                    "이전 실행은 결과 집계 도중 종료됐으며, 분석 코드 지문이 "
                    "달라 fold 체크포인트를 재사용하지 않고 새로 계산합니다."
                ),
                "previous_metadata": superseded_metadata,
                "archived_at": datetime.now().astimezone().isoformat(),
            },
        )
    if existing_metadata:
        run_metadata = existing_metadata
        run_metadata["status"] = "running"
        run_metadata["resumed_at"] = datetime.now().astimezone().isoformat()
    else:
        run_metadata = {
            "analysis_version": ANALYSIS_VERSION,
            "run_fingerprint": context["fingerprint"],
            "status": "running",
            "started_at": started_at,
            "source_sha256": context["source_hashes"],
            "configuration": context["configuration"],
            "model_file_sha256_before": context["model_hash_before"],
            "development_csv_sha256_before": context["data_hash_before"],
            "development_rows": int(len(context["development"])),
            "gaming_development_rows": int(context["gaming_mask"].sum()),
            "group_count": context["group_count"],
            "fold_plan_signature": context["fold_plan_signature"],
            "prior_fold_validation": context["prior_fold_validation"],
            "folds": context["fold_descriptions"],
            "library_versions": {
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
            "warnings": [],
            "checkpoint_directory": str(
                checkpoint_dir.relative_to(PROJECT_ROOT)
            ),
        }
        if superseded_metadata is not None:
            run_metadata["superseded_previous_run"] = {
                "run_fingerprint": superseded_metadata.get("run_fingerprint"),
                "status": superseded_metadata.get("status"),
                "completed_folds": superseded_metadata.get(
                    "completed_folds",
                    [],
                ),
                "checkpoint_reuse": False,
            }
    write_json(metadata_path, run_metadata)
    write_json(
        checkpoint_dir / "manifest.json",
        {
            "run_fingerprint": context["fingerprint"],
            "status": "running",
            "completed_folds": [],
            "updated_at": datetime.now().astimezone().isoformat(),
        },
    )
    return checkpoint_dir, run_metadata


def run_checkpointed_folds(
    context: dict,
    checkpoint_dir: Path,
    run_metadata: dict,
    metadata_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_baseline_rows = []
    all_individual_rows = []
    all_group_rows = []
    completed_folds = []
    manifest_path = checkpoint_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if manifest.get("run_fingerprint") != context["fingerprint"]:
            raise ValueError("중간 저장 manifest의 실행 지문이 다릅니다.")
    else:
        manifest = {
            "run_fingerprint": context["fingerprint"],
            "status": "running",
            "completed_folds": [],
        }

    for fold in context["folds"]:
        fold_number = int(fold["fold"])
        checkpoint_path = checkpoint_dir / f"fold_{fold_number}.json"
        result = load_fold_checkpoint(
            checkpoint_path,
            context["fingerprint"],
            fold_number,
        )
        if result is None:
            result = calculate_fold_result(context, fold)
            if not fold_result_is_complete(result, fold_number):
                raise AssertionError(
                    f"Fold {fold_number}의 중요도 결과 행 수가 불완전합니다."
                )
            save_fold_checkpoint(
                checkpoint_path,
                context["fingerprint"],
                result,
            )
            print(
                f"[Fold {fold_number}/{N_SPLITS}] complete checkpoint saved: "
                f"{checkpoint_path}",
                flush=True,
            )
        else:
            print(
                f"[Fold {fold_number}/{N_SPLITS}] reusing completed checkpoint",
                flush=True,
            )

        completed_folds.append(fold_number)
        manifest["completed_folds"] = completed_folds
        manifest["updated_at"] = datetime.now().astimezone().isoformat()
        write_json(manifest_path, manifest)
        run_metadata["completed_folds"] = completed_folds
        run_metadata["status"] = "running"
        write_json(metadata_path, run_metadata)
        all_baseline_rows.extend(result["baseline_rows"])
        all_individual_rows.extend(result["individual_rows"])
        all_group_rows.extend(result["grouped_rows"])

    if completed_folds != list(range(1, N_SPLITS + 1)):
        raise AssertionError("모든 GroupKFold fold가 완료되지 않았습니다.")
    manifest["status"] = "complete"
    manifest["updated_at"] = datetime.now().astimezone().isoformat()
    write_json(manifest_path, manifest)

    baseline_frame = pd.DataFrame(
        all_baseline_rows,
        columns=BASELINE_COLUMNS,
    ).sort_values(["fold", "model"], kind="stable")
    individual_frame = pd.DataFrame(
        all_individual_rows,
        columns=RAW_IMPORTANCE_COLUMNS,
    ).sort_values(
        ["fold", "input_feature", "repeat", "model"],
        kind="stable",
    )
    grouped_frame = pd.DataFrame(
        all_group_rows,
        columns=RAW_GROUP_COLUMNS,
    ).sort_values(
        ["fold", "group_name", "repeat", "model"],
        kind="stable",
    )
    expected_baseline_rows = N_SPLITS * len(MODEL_NAMES)
    expected_individual_rows = (
        N_SPLITS
        * len(context["model_input_columns"])
        * N_REPEATS
        * len(MODEL_NAMES)
    )
    expected_group_rows = (
        N_SPLITS
        * len(GROUP_DEFINITIONS)
        * N_REPEATS
        * len(MODEL_NAMES)
    )
    if (
        len(baseline_frame) != expected_baseline_rows
        or len(individual_frame) != expected_individual_rows
        or len(grouped_frame) != expected_group_rows
    ):
        raise AssertionError(
            "최종 집계 행 수가 설정한 fold·특성·반복 횟수와 다릅니다."
        )
    return baseline_frame, individual_frame, grouped_frame


def run_smoke_test(context: dict) -> dict:
    """한 fold·한 순열만 별도 경로에서 실행해 연결부를 확인합니다."""
    smoke_started_clock = time.perf_counter()
    model_hash_before = context["model_hash_before"]
    ridge_coefficients, ridge_summary, ridge_description = analyze_saved_ridge(
        context["artifact"]["ridge_pipeline"],
        context["numeric_columns"],
        context["categorical_columns"],
    )
    gb_importances, gb_summary, gb_description = (
        analyze_saved_gradient_boosting(
            context["artifact"]["gradient_boosting_pipeline"],
            context["numeric_columns"],
            context["categorical_columns"],
        )
    )
    if len(ridge_coefficients) != len(gb_importances):
        raise AssertionError("저장된 두 Pipeline의 전처리 특성 수가 다릅니다.")

    fold = context["folds"][0]
    pipelines, fit_seconds = fit_cv_models(context, fold)
    validation_indices = np.asarray(
        fold["gaming_validation_indices"],
        dtype=int,
    )
    validation_features = context["features"].iloc[validation_indices].copy()
    actual = context["target"].iloc[validation_indices].to_numpy(dtype=float)
    base_ridge = pipelines["Ridge"].predict(validation_features)
    base_gb = pipelines["Gradient Boosting"].predict(validation_features)
    base_predictions = {
        "Ridge": base_ridge,
        "Gradient Boosting": base_gb,
        "Ensemble": ensemble_prediction(base_ridge, base_gb),
    }
    base_metrics = {
        model: metric_values(actual, prediction)
        for model, prediction in base_predictions.items()
    }

    smoke_cases = []
    for scope, columns, scope_number in (
        ("individual", ["RAM"], 1),
        ("group", GROUP_DEFINITIONS["CPU"], 2),
    ):
        seed = make_seed(int(fold["fold"]), scope_number, 0)
        permutation = np.random.default_rng(seed).permutation(
            len(validation_features)
        )
        changed = validation_features.copy()
        changed.loc[:, columns] = validation_features[columns].to_numpy()[
            permutation, :
        ]
        permuted_ridge = pipelines["Ridge"].predict(changed)
        permuted_gb = pipelines["Gradient Boosting"].predict(changed)
        permuted_predictions = {
            "Ridge": permuted_ridge,
            "Gradient Boosting": permuted_gb,
            "Ensemble": ensemble_prediction(permuted_ridge, permuted_gb),
        }
        permuted_metrics = {
            model: metric_values(actual, prediction)
            for model, prediction in permuted_predictions.items()
        }
        for model in MODEL_NAMES:
            base = base_metrics[model]
            permuted = permuted_metrics[model]
            smoke_cases.append(
                {
                    "scope": scope,
                    "columns": columns,
                    "model": model,
                    "seed": seed,
                    "baseline_r2": base["r2"],
                    "permuted_r2": permuted["r2"],
                    "r2_decrease": (
                        base["r2"] - permuted["r2"]
                        if base["r2"] is not None
                        and permuted["r2"] is not None
                        else None
                    ),
                    "mae_increase": permuted["mae"] - base["mae"],
                    "rmse_increase": permuted["rmse"] - base["rmse"],
                }
            )

    downstream_fold = calculate_fold_result(
        context,
        fold,
        repeats=1,
    )
    smoke_baseline = pd.DataFrame(
        downstream_fold["baseline_rows"],
        columns=BASELINE_COLUMNS,
    )
    smoke_individual_raw = pd.DataFrame(
        downstream_fold["individual_rows"],
        columns=RAW_IMPORTANCE_COLUMNS,
    )
    smoke_grouped_raw = pd.DataFrame(
        downstream_fold["grouped_rows"],
        columns=RAW_GROUP_COLUMNS,
    )
    smoke_individual_summary = summarize_importance(
        smoke_individual_raw,
        "individual",
    )
    smoke_grouped_summary = summarize_importance(
        smoke_grouped_raw,
        "group",
    )
    smoke_stability = build_stability_table(
        smoke_individual_raw,
        smoke_grouped_raw,
    )
    smoke_correlations = build_rank_correlations(
        ridge_summary,
        gb_summary,
        smoke_individual_raw,
        smoke_grouped_raw,
    )
    smoke_negative_analysis = pd.concat(
        [
            smoke_individual_summary.loc[
                smoke_individual_summary["aggregation"].eq("overall")
            ],
            smoke_grouped_summary.loc[
                smoke_grouped_summary["aggregation"].eq("overall")
            ],
        ],
        ignore_index=True,
    ).rename(columns={"negative_r2_count": "negative_repeat_count"})
    original_figures_dir = FIGURES_DIR
    smoke_figures_dir = SMOKE_DIR / "figures"
    try:
        globals()["FIGURES_DIR"] = smoke_figures_dir
        smoke_figure_names = create_visualizations(
            ridge_coefficients,
            ridge_summary,
            gb_importances,
            gb_summary,
            smoke_individual_summary,
            smoke_grouped_summary,
            smoke_individual_raw,
            smoke_grouped_raw,
            smoke_stability,
            smoke_correlations,
        )
    finally:
        globals()["FIGURES_DIR"] = original_figures_dir

    model_hash_after = sha256_file(MODEL_PATH)
    data_hash_after = sha256_file(DEVELOPMENT_CSV)
    if model_hash_before != model_hash_after:
        raise AssertionError("소규모 검사 중 최종 모델 파일이 변경됐습니다.")
    if context["data_hash_before"] != data_hash_after:
        raise AssertionError("소규모 검사 중 development.csv가 변경됐습니다.")
    smoke_report_text = build_report(
        context,
        ridge_coefficients,
        ridge_summary,
        ridge_description,
        gb_importances,
        gb_summary,
        gb_description,
        smoke_baseline,
        smoke_individual_summary,
        smoke_grouped_summary,
        smoke_stability,
        smoke_correlations,
        smoke_negative_analysis,
        ["Smoke-test report only; not formal analysis results."],
        time.perf_counter() - smoke_started_clock,
        model_hash_after,
        data_hash_after,
        smoke_figure_names,
    )

    report = {
        "status": "smoke_test_only_not_formal_results",
        "created_at": datetime.now().astimezone().isoformat(),
        "development_rows": len(context["development"]),
        "gaming_development_rows": int(context["gaming_mask"].sum()),
        "folds_executed": [int(fold["fold"])],
        "repeats_per_scope": 1,
        "formal_repeat_count": N_REPEATS,
        "saved_final_model_analysis": {
            "ridge_encoded_features": len(ridge_coefficients),
            "ridge_original_features": len(ridge_summary),
            "ridge_transform_description": ridge_description,
            "gradient_boosting_encoded_features": len(gb_importances),
            "gradient_boosting_importance_sum": float(
                gb_importances["impurity_importance"].sum()
            ),
            "gradient_boosting_description": gb_description,
        },
        "temporary_cv_models": {
            "strategy": "A",
            "training_rows": len(fold["train_indices"]),
            "gaming_validation_rows": len(fold["gaming_validation_indices"]),
            "fit_seconds": fit_seconds,
            "baseline_metrics": base_metrics,
            "permutation_checks": smoke_cases,
            "downstream_aggregation_rows": {
                "baseline": len(smoke_baseline),
                "individual_raw": len(smoke_individual_raw),
                "grouped_raw": len(smoke_grouped_raw),
                "individual_summary": len(smoke_individual_summary),
                "grouped_summary": len(smoke_grouped_summary),
                "stability": len(smoke_stability),
                "rank_correlations": len(smoke_correlations),
            },
            "report_rendered_lines": len(smoke_report_text.splitlines()),
            "downstream_smoke_figures": smoke_figure_names,
        },
        "prior_fold_validation": context["prior_fold_validation"],
        "independent_test_data_used": False,
        "model_sha256_before": model_hash_before,
        "model_sha256_after": model_hash_after,
        "development_sha256_before": context["data_hash_before"],
        "development_sha256_after": data_hash_after,
        "passed": True,
        "note": (
            "이 파일은 함수 연결과 한 번의 순열만 검사한 별도 smoke test입니다. "
            "정식 5-fold × 30-repeat 결과가 아니며 정식 CSV·보고서와 혼합하지 않습니다."
        ),
    }
    report_path = SMOKE_DIR / "smoke_test_report.json"
    write_json(report_path, report)
    print(
        f"Smoke test passed (separate output): {report_path}",
        flush=True,
    )
    return report


def _save_and_close(figure, filename: str) -> None:
    save_figure_atomically(FIGURES_DIR / filename, figure)
    plt.close(figure)


def _plot_signed_importance(
    axis,
    labels: list[str],
    values: np.ndarray,
    *,
    color: str,
    xlabel: str,
) -> None:
    y = np.arange(len(labels))
    bars = axis.barh(y, values, color=color, alpha=0.88)
    for bar, value in zip(bars, values):
        bar.set_color("#2c7fb8" if value >= 0 else "#d95f0e")
    axis.set_yticks(y)
    axis.set_yticklabels(labels, fontsize=8)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel(xlabel)
    axis.grid(axis="x", linestyle=":", alpha=0.4)


def _fold_mean_statistics(
    summary: pd.DataFrame,
    scope: str,
) -> pd.DataFrame:
    fold_rows = summary.loc[
        summary["scope"].eq(scope) & summary["aggregation"].eq("fold")
    ].copy()
    return (
        fold_rows.groupby(["model", "feature"], sort=True)["r2_decrease_mean"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_fold_r2_decrease",
                "std": "std_across_fold_means",
            }
        )
    )


def _plot_model_comparison(
    axis,
    statistics: pd.DataFrame,
    selected_features: list[str],
    *,
    title: str,
    xlabel: str,
) -> None:
    models = MODEL_NAMES
    y = np.arange(len(selected_features))
    width = 0.24
    offsets = np.linspace(
        -width * (len(models) - 1) / 2,
        width * (len(models) - 1) / 2,
        len(models),
    )
    for model, offset in zip(models, offsets):
        block = (
            statistics.loc[
                statistics["model"].eq(model)
                & statistics["feature"].isin(selected_features)
            ]
            .set_index("feature")
            .reindex(selected_features)
        )
        means = block["mean_fold_r2_decrease"].fillna(0).to_numpy(dtype=float)
        errors = block["std_across_fold_means"].fillna(0).to_numpy(dtype=float)
        axis.barh(
            y + offset,
            means,
            height=width * 0.9,
            xerr=errors,
            capsize=2,
            label=model,
            alpha=0.88,
        )
    axis.set_yticks(y)
    axis.set_yticklabels(selected_features, fontsize=8)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.grid(axis="x", linestyle=":", alpha=0.4)
    axis.legend(fontsize=8, loc="best")


def create_visualizations(
    ridge_coefficients: pd.DataFrame,
    ridge_summary: pd.DataFrame,
    gb_importances: pd.DataFrame,
    gb_summary: pd.DataFrame,
    individual_summary: pd.DataFrame,
    grouped_summary: pd.DataFrame,
    individual_raw: pd.DataFrame,
    grouped_raw: pd.DataFrame,
    stability: pd.DataFrame,
    correlations: pd.DataFrame,
) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_names = []

    top_coefficients = ridge_coefficients.nlargest(
        30,
        "absolute_coefficient",
    ).sort_values("coefficient")
    figure, axis = plt.subplots(
        figsize=(12, max(7, len(top_coefficients) * 0.28))
    )
    _plot_signed_importance(
        axis,
        top_coefficients["encoded_feature"].astype(str).tolist(),
        top_coefficients["coefficient"].to_numpy(dtype=float),
        color="#2c7fb8",
        xlabel="Ridge coefficient (target units per transformed input unit)",
    )
    axis.set_title("Ridge Signed Coefficients (Top 30 by Absolute Value)")
    axis.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#2c7fb8", label="Positive"),
            plt.Rectangle((0, 0), 1, 1, color="#d95f0e", label="Negative"),
        ],
        loc="lower right",
    )
    name = "01_ridge_signed_coefficients.png"
    _save_and_close(figure, name)
    output_names.append(name)

    ridge_plot = ridge_summary.sort_values(
        "coefficient_l2_norm",
        ascending=True,
    )
    figure, axis = plt.subplots(figsize=(11, 8))
    axis.barh(
        ridge_plot["original_input_feature"],
        ridge_plot["coefficient_l2_norm"],
        color="#4575b4",
    )
    axis.set_title("Ridge Coefficient Magnitude by Original Input")
    axis.set_xlabel("L2 norm of encoded coefficients (target units)")
    axis.set_ylabel("Original input feature")
    axis.grid(axis="x", linestyle=":", alpha=0.4)
    name = "02_ridge_original_feature_importance.png"
    _save_and_close(figure, name)
    output_names.append(name)

    gb_top = gb_importances.nlargest(30, "impurity_importance").sort_values(
        "impurity_importance",
        ascending=True,
    )
    figure, axis = plt.subplots(figsize=(12, max(7, len(gb_top) * 0.28)))
    axis.barh(
        gb_top["encoded_feature"],
        gb_top["impurity_importance"],
        color="#1a9850",
    )
    axis.set_title("Gradient Boosting Impurity Importance (Top 30 Encoded Features)")
    axis.set_xlabel("Normalized impurity-based importance")
    axis.set_ylabel("One-hot / numeric transformed feature")
    axis.grid(axis="x", linestyle=":", alpha=0.4)
    name = "03_gradient_boosting_encoded_importance.png"
    _save_and_close(figure, name)
    output_names.append(name)

    gb_original = gb_summary.loc[
        gb_summary["aggregation_level"].eq("original_input_feature")
    ].sort_values("importance_sum", ascending=True)
    figure, axis = plt.subplots(figsize=(11, 8))
    axis.barh(
        gb_original["feature"],
        gb_original["importance_sum"],
        color="#66bd63",
    )
    axis.set_title("Gradient Boosting Impurity Importance by Original Input")
    axis.set_xlabel("Sum of encoded impurity importance")
    axis.set_ylabel("Original input feature")
    axis.grid(axis="x", linestyle=":", alpha=0.4)
    name = "04_gradient_boosting_original_importance.png"
    _save_and_close(figure, name)
    output_names.append(name)

    individual_statistics = _fold_mean_statistics(
        individual_summary,
        "individual",
    )
    feature_means = (
        individual_statistics.groupby("feature")["mean_fold_r2_decrease"]
        .max()
        .sort_values(ascending=False)
    )
    top_features = feature_means.head(12).index.astype(str).tolist()
    figure, axis = plt.subplots(figsize=(13, 8))
    _plot_model_comparison(
        axis,
        individual_statistics,
        top_features,
        title="Raw-Input Permutation Importance (Top Features)",
        xlabel=(
            "R² decrease (baseline − permuted), mean ± SD across 5 fold means"
        ),
    )
    axis.invert_yaxis()
    name = "05_permutation_importance_comparison.png"
    _save_and_close(figure, name)
    output_names.append(name)

    grouped_statistics = _fold_mean_statistics(grouped_summary, "group")
    group_means = (
        grouped_statistics.groupby("feature")["mean_fold_r2_decrease"]
        .max()
        .sort_values(ascending=False)
    )
    top_groups = group_means.index.astype(str).tolist()
    figure, axis = plt.subplots(figsize=(13, 9))
    _plot_model_comparison(
        axis,
        grouped_statistics,
        top_groups,
        title="Grouped Raw-Input Permutation Importance",
        xlabel=(
            "R² decrease (baseline − permuted), mean ± SD across 5 fold means"
        ),
    )
    axis.invert_yaxis()
    name = "06_grouped_permutation_importance.png"
    _save_and_close(figure, name)
    output_names.append(name)

    ensemble_groups = grouped_raw.loc[
        grouped_raw["model"].eq("Ensemble")
    ].copy()
    group_order = (
        ensemble_groups.groupby("group_name")["r2_decrease"]
        .median()
        .sort_values()
        .index.tolist()
    )
    figure, axis = plt.subplots(figsize=(13, 9))
    sns.boxplot(
        data=ensemble_groups,
        x="r2_decrease",
        y="group_name",
        order=group_order,
        showfliers=False,
        color="#80cdc1",
        ax=axis,
    )
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_title(
        "Ensemble Group Permutation Variability (5 Folds × 30 Repeats)"
    )
    axis.set_xlabel("R² decrease (baseline − permuted; negative values retained)")
    axis.set_ylabel("Input group")
    axis.grid(axis="x", linestyle=":", alpha=0.4)
    name = "07_ensemble_group_importance_variability.png"
    _save_and_close(figure, name)
    output_names.append(name)

    fold_means = (
        individual_raw.groupby(
            ["fold", "model", "input_feature"],
            sort=True,
        )["r2_decrease"]
        .mean()
        .reset_index()
    )
    feature_order = (
        individual_raw.groupby("input_feature")["r2_decrease"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    max_abs = float(
        np.nanmax(np.abs(fold_means["r2_decrease"].to_numpy(dtype=float)))
    )
    max_abs = max(max_abs, 1e-12)
    figure, axes = plt.subplots(
        1,
        len(MODEL_NAMES),
        figsize=(18, max(7, len(feature_order) * 0.32)),
        sharey=True,
    )
    for axis, model in zip(axes, MODEL_NAMES):
        matrix = (
            fold_means.loc[fold_means["model"].eq(model)]
            .pivot(index="input_feature", columns="fold", values="r2_decrease")
            .reindex(feature_order)
        )
        sns.heatmap(
            matrix,
            cmap="vlag",
            center=0,
            vmin=-max_abs,
            vmax=max_abs,
            ax=axis,
            cbar=axis is axes[-1],
            cbar_kws={"label": "Mean R² decrease"},
        )
        axis.set_title(model)
        axis.set_xlabel("GroupKFold fold")
        axis.set_ylabel("Original input feature" if axis is axes[0] else "")
    figure.suptitle("Fold-Level Raw-Feature Importance Stability", y=1.01)
    name = "08_fold_importance_heatmap.png"
    _save_and_close(figure, name)
    output_names.append(name)

    figure, axes = plt.subplots(1, 2, figsize=(13, 6))
    for axis, scope in zip(axes, ("individual", "group")):
        matrix = pd.DataFrame(
            np.eye(len(MODEL_NAMES)),
            index=MODEL_NAMES,
            columns=MODEL_NAMES,
        )
        model_corr = correlations.loc[
            correlations["analysis"].eq("model_to_model_permutation_rank")
            & correlations["scope"].eq(scope)
        ]
        for row in model_corr.itertuples(index=False):
            if row.defined:
                matrix.loc[row.model_left, row.model_right] = row.spearman_rho
                matrix.loc[row.model_right, row.model_left] = row.spearman_rho
        sns.heatmap(
            matrix,
            vmin=-1,
            vmax=1,
            center=0,
            annot=True,
            fmt=".2f",
            cmap="vlag",
            square=True,
            ax=axis,
        )
        axis.set_title(
            "Individual inputs" if scope == "individual" else "Input groups"
        )
    figure.suptitle("Spearman Correlation of Permutation-Importance Ranks")
    name = "09_model_rank_correlation.png"
    _save_and_close(figure, name)
    output_names.append(name)

    overall_stability = stability.loc[
        stability["aggregation"].eq("overall")
    ].copy()
    figure, axes = plt.subplots(1, 2, figsize=(15, 9))
    for axis, scope in zip(axes, ("individual", "group")):
        plot_data = overall_stability.loc[
            overall_stability["scope"].eq(scope)
            & overall_stability["top5_fold_count"].gt(0)
        ].copy()
        plot_data = plot_data.sort_values(
            ["top5_fold_count", "feature"],
            ascending=[True, True],
            kind="stable",
        )
        if plot_data.empty:
            axis.text(0.5, 0.5, "No defined rankings", ha="center", va="center")
        else:
            sns.barplot(
                data=plot_data,
                x="top5_fold_count",
                y="feature",
                hue="model",
                order=plot_data["feature"].drop_duplicates().tolist(),
                ax=axis,
            )
        axis.set_title(
            "Individual inputs" if scope == "individual" else "Input groups"
        )
        axis.set_xlabel("Number of folds ranked in the top 5 (out of 5)")
        axis.set_ylabel("Feature / group")
        axis.set_xlim(0, N_SPLITS)
    figure.suptitle("Top-5 Importance Rank Frequency Across Folds")
    name = "10_importance_top5_frequency.png"
    _save_and_close(figure, name)
    output_names.append(name)

    return output_names


def _top_values(
    frame: pd.DataFrame,
    *,
    scope: str,
    model: str,
    metric: str = "r2_decrease_mean",
    count: int = 5,
) -> pd.DataFrame:
    selected = frame.loc[
        frame["scope"].eq(scope)
        & frame["aggregation"].eq("overall")
        & frame["model"].eq(model)
        & ~frame["constant_on_validation"].astype(bool)
    ]
    return selected.sort_values(
        [metric, "feature"],
        ascending=[False, True],
        kind="stable",
    ).head(count)


def _format_top_table(
    frame: pd.DataFrame,
    metric: str,
) -> list[str]:
    if frame.empty:
        return ["- 정의 가능한 항목 없음"]
    return [
        f"- {row.feature}: {float(getattr(row, metric)):.6f}"
        for row in frame.itertuples(index=False)
    ]


def build_report(
    context: dict,
    ridge_coefficients: pd.DataFrame,
    ridge_summary: pd.DataFrame,
    ridge_description: dict,
    gb_importances: pd.DataFrame,
    gb_summary: pd.DataFrame,
    gb_description: dict,
    baseline: pd.DataFrame,
    individual_summary: pd.DataFrame,
    grouped_summary: pd.DataFrame,
    stability: pd.DataFrame,
    correlations: pd.DataFrame,
    negative_analysis: pd.DataFrame,
    warnings: list[str],
    runtime_seconds: float,
    model_hash_after: str,
    data_hash_after: str,
    figure_names: list[str],
) -> str:
    lines = [
        "LaptopWorth 특성 중요도 심화 분석 보고서",
        "=" * 58,
        f"작성 시각: {datetime.now().astimezone().isoformat()}",
        "",
        "1. 목적과 데이터 범위",
        "- 목표: 최종 저장 모델의 계수·내장 중요도를 설명하고, 개발 데이터의 "
        "GroupKFold 검증에서 원래 입력 열을 섞는 Permutation Importance를 분석합니다.",
        f"- 사용 데이터: {DEVELOPMENT_CSV.relative_to(PROJECT_ROOT)} "
        f"({len(context['development'])}행; 게이밍 {int(context['gaming_mask'].sum())}행)",
        "- 독립 시험 데이터는 열거나 사용하지 않았고, 시험 평가를 반복하지 않았습니다.",
        "- 저장된 최종 모델은 분석만 했으며 재학습·변경하지 않았습니다. "
        "교차검증용 임시 모델은 각 fold 학습 데이터에서만 새로 학습했습니다.",
        "- 중요도와 계수는 연관성 있는 모델 설명값이며 인과효과가 아닙니다.",
        "",
        "2. 데이터 분할과 재현성",
        "- GroupKFold(n_splits=5) 분할은 기존 baseline helper의 "
        "make_group_ids와 make_fold_plan을 그대로 재사용했습니다.",
        "- 기존 baseline OOF의 Ridge 전략 A 행별 fold 배정, baseline/tuning "
        "fold 표본 수와 일치함을 코드로 확인했습니다.",
        "- Group ID는 Brand, Model, CPU family/model, RAM, Storage, "
        "Storage type, GPU model, Screen, Touch로 구성되며 가격과 Status는 "
        "그룹 생성에 사용하지 않습니다.",
        "- 전략 A: fold 검증 그룹을 제외한 나머지 개발 데이터 전체로 학습하고 "
        "게이밍 검증 행에서만 점수를 계산했습니다.",
        f"- 전체 개발 그룹 수: {context['group_count']}",
        "- Fold별 학습/검증 수: "
        + "; ".join(
            f"F{row['fold']}={row['training_rows']}/{row['gaming_validation_rows']}"
            for row in context["prior_fold_validation"]["folds"]
        ),
        f"- Fold plan SHA-256: {context['fold_plan_signature']}",
        f"- 고정 난수 시드: {RANDOM_STATE}; 특성/그룹별 반복: {N_REPEATS}",
        "- 동일 fold·특성·반복에 같은 행 순열을 Ridge, Gradient Boosting, "
        "앙상블에 적용했습니다.",
        "",
        "3. 확정 모델 설정 (변경하지 않음)",
        "- 최종 저장 모델: Ridge Regression + Gradient Boosting Regressor, "
        "50:50, 학습 전략 A.",
        f"- Ridge: {json.dumps(context['final_parameters']['Ridge Regression'], ensure_ascii=False)}",
        "- Gradient Boosting: "
        + json.dumps(
            context["final_parameters"]["Gradient Boosting Regressor"],
            ensure_ascii=False,
        ),
        "- 설정은 model_metadata.json, best_params.json, Joblib 아티팩트의 "
        "세 곳에서 대조했습니다.",
        "",
        "4. 저장된 최종 Ridge Pipeline 계수 분석",
        f"- 전처리 후 인코딩 특성 수: {ridge_description['encoded_feature_count']}",
        f"- 수치형: {ridge_description['numeric_scaling']}",
        f"- 범주형: {ridge_description['categorical_encoding']}",
        "- 각 인코딩 특성은 원 입력 16개 중 하나와 정확히 연결되어 "
        "ridge_coefficients.csv에 기록되어 있습니다.",
        "- 입력 특성별 합계·평균·최댓값·L2 norm 및 인코딩 수는 "
        "ridge_feature_summary.csv에 기록했습니다.",
        "- 인코딩 수가 많은 범주형 변수는 절댓값 합계만으로 중요도를 판단하지 "
        "않았습니다. 계수 부호와 크기 역시 인과관계로 해석하지 않습니다.",
        "양의 계수 상위 20개:",
    ]
    positive = ridge_coefficients.loc[
        ridge_coefficients["coefficient"] > 0
    ].nlargest(20, "coefficient")
    lines.extend(
        f"- {row.encoded_feature}: +{row.coefficient:.6f}"
        for row in positive.itertuples(index=False)
    )
    lines.append("음의 계수 상위 20개:")
    negative = ridge_coefficients.loc[
        ridge_coefficients["coefficient"] < 0
    ].nsmallest(20, "coefficient")
    lines.extend(
        f"- {row.encoded_feature}: {row.coefficient:.6f}"
        for row in negative.itertuples(index=False)
    )
    lines.append("절댓값 기준 상위 30개는 ridge_coefficients.csv의 absolute_rank로 확인할 수 있습니다.")
    lines.append("원래 입력 특성별 Ridge 계수 L2 norm 상위 10개:")
    ridge_original_top = ridge_summary.nlargest(10, "coefficient_l2_norm")
    lines.extend(
        f"- {row.original_input_feature}: {row.coefficient_l2_norm:.6f}"
        for row in ridge_original_top.itertuples(index=False)
    )
    lines.extend(
        [
            "",
            "5. 저장된 최종 Gradient Boosting 내장 중요도",
            f"- 중요도 합계: {gb_description['importance_sum']:.12f}",
            f"- 정규화(합계 1) 검사: "
            f"{gb_description['importance_sum_normalized_to_one']}",
            f"- 방법 및 한계: {gb_description['method']}; "
            f"{gb_description['limitation']}",
            "- 인코딩 특성, 원 입력 16개, 기본 입력 그룹, 추가 결합 그룹별 결과를 "
            "gradient_boosting_importance.csv 및 "
            "gradient_boosting_feature_summary.csv에 저장했습니다.",
            "- Ridge 계수 절댓값과 트리 중요도를 직접 수치 비교하지 않았습니다.",
            "내장 중요도 상위 10개 원 입력:",
        ]
    )
    gb_original = gb_summary.loc[
        gb_summary["aggregation_level"].eq("original_input_feature")
    ].nlargest(10, "importance_sum")
    lines.extend(
        f"- {row.feature}: {row.importance_sum:.6f}"
        for row in gb_original.itertuples(index=False)
    )
    lines.append("내장 중요도 상위 10개 인코딩 특성:")
    lines.extend(
        f"- {row.encoded_feature}: {row.impurity_importance:.6f}"
        for row in gb_importances.nlargest(
            10,
            "impurity_importance",
        ).itertuples(index=False)
    )

    baseline_summary = (
        baseline.groupby("model", sort=False)
        .agg(
            r2_mean=("baseline_r2", "mean"),
            r2_std=("baseline_r2", "std"),
            mae_mean=("baseline_mae", "mean"),
            rmse_mean=("baseline_rmse", "mean"),
        )
        .reset_index()
    )
    lines.extend(
        [
            "",
            "6. 개발 데이터 GroupKFold Permutation Importance",
            "- 각 fold에서 두 임시 Pipeline을 전략 A로 학습한 뒤, "
            "게이밍 검증 행에서 Ridge·Gradient Boosting·직접 계산한 50:50 "
            "앙상블의 기본 R², MAE, RMSE를 기록했습니다.",
            "- 순열은 전처리 이전의 원 입력 열에 적용했습니다. "
            "앙상블 중요도는 섞은 입력의 두 예측을 50:50으로 결합한 뒤 "
            "지표 변화로 직접 계산했습니다.",
            "- 중요도 정의: R² 감소 = 기준 R² − 순열 R²; MAE/RMSE 증가 = "
            "순열 지표 − 기준 지표. 음수 결과를 그대로 보존했습니다.",
            "- Fold별 기본 점수 (평균 ± fold 표준편차; 신뢰구간이 아님):",
        ]
    )
    for row in baseline_summary.itertuples(index=False):
        lines.append(
            f"- {row.model}: R² {row.r2_mean:.6f} ± {row.r2_std:.6f}; "
            f"MAE {row.mae_mean:.3f}; RMSE {row.rmse_mean:.3f}"
        )
    lines.append("개별 입력 Permutation Importance R² 감소 상위 5개:")
    for model in MODEL_NAMES:
        lines.append(f"{model}:")
        lines.extend(
            _format_top_table(
                _top_values(
                    individual_summary,
                    scope="individual",
                    model=model,
                    count=5,
                ),
                "r2_decrease_mean",
            )
        )

    lines.append("상위 순위의 fold 안정성 (top-5 등장 / 5 folds):")
    stability_overall = stability.loc[
        stability["aggregation"].eq("overall")
    ]
    for scope in ("individual", "group"):
        for model in MODEL_NAMES:
            top_stable = (
                stability_overall.loc[
                    stability_overall["scope"].eq(scope)
                    & stability_overall["model"].eq(model)
                    & ~stability_overall["constant_on_validation"].astype(bool)
                ]
                .sort_values(
                    ["mean_rank", "feature"],
                    ascending=[True, True],
                    kind="stable",
                )
                .head(5)
            )
            labels = ", ".join(
                f"{row.feature} ({int(row.top5_fold_count)}/5)"
                for row in top_stable.itertuples(index=False)
            )
            lines.append(f"- {scope} / {model}: {labels or 'N/A'}")
    lines.append("모델 간 순열 중요도 순위 상관 (5 folds 집계):")
    model_correlations = correlations.loc[
        correlations["analysis"].eq("model_to_model_permutation_rank")
    ]
    for row in model_correlations.itertuples(index=False):
        rho_text = (
            f"{row.spearman_rho:.4f}"
            if row.defined
            else "undefined"
        )
        lines.append(
            f"- {row.scope}: {row.model_left} vs {row.model_right}, "
            f"Spearman rho={rho_text}"
        )
    lines.append("Coefficient / built-in vs permutation rank comparison:")
    external_correlations = correlations.loc[
        correlations["analysis"].isin(
            [
                "ridge_coefficient_vs_ridge_permutation_rank",
                "gradient_boosting_impurity_vs_permutation_rank",
            ]
        )
    ]
    for row in external_correlations.itertuples(index=False):
        rho_text = (
            f"{row.spearman_rho:.4f}"
            if row.defined
            else "undefined"
        )
        lines.append(
            f"- {row.model_left} vs {row.model_right}: "
            f"Spearman rho={rho_text}"
        )
    lines.append("그룹 Permutation Importance R² 감소 상위 5개:")
    for model in MODEL_NAMES:
        lines.append(f"{model}:")
        lines.extend(
            _format_top_table(
                _top_values(
                    grouped_summary,
                    scope="group",
                    model=model,
                    count=5,
                ),
                "r2_decrease_mean",
            )
        )

    lines.extend(
        [
            "",
            "7. Fold 간 안정성, 순위 상관 및 음수 중요도",
            "- feature_importance_stability.csv에는 fold별 평균 순위, fold 간 "
            "평균 순위와 표준편차, 상위 3/5 fold 등장 횟수, 반복별 음수 횟수를 "
            "저장했습니다. 동점 순위는 평균 순위, top-k 경계 동점은 특성명 "
            "사전순으로 정했습니다.",
            "- feature_importance_rank_correlation.csv에는 fold 간, 모델 간, "
            "계수/내장 중요도 대 순열 중요도의 Spearman 순위 상관을 기록했습니다. "
            "상수 순위 벡터 등 정의되지 않는 경우는 비워 두고 사유를 기입했습니다.",
            "- 상위 3/5 빈도와 순위 상관은 fold 간 기술적 안정성 지표입니다. "
            "독립 표본 기반 통계적 신뢰구간이나 유의성 검정으로 해석하지 않습니다.",
            "- 개별 열 순위와 그룹 순위는 서로 다른 순열 실험입니다. 그룹 내 열을 "
            "함께 섞으면 관계를 보존하지만, 다른 그룹과의 관계는 깨져 실제로 "
            "관측되지 않은 사양 조합이 생길 수 있습니다.",
            "- 개별 순열 결과를 그룹별 평균으로 묶은 순위와 그룹 동시 순열은 "
            "동일한 추정량이 아니며, 상관 분석은 기술적 비교로만 제시했습니다.",
            "- 음수 중요도는 값이 0보다 작아도 삭제·절삭하지 않았습니다. "
            "상관된 입력, 표본 변동, 순열로 인한 사양 조합 변화 등으로 "
            "순열 점수가 우연히 개선될 수 있습니다.",
        ]
    )
    negative_summary = negative_analysis.sort_values(
        ["negative_repeat_count", "feature"],
        ascending=[False, True],
        kind="stable",
    )
    lines.append("음수 R² 감소가 가장 자주 관찰된 입력/그룹 (모델별):")
    for model in MODEL_NAMES:
        rows = negative_summary.loc[
            negative_summary["model"].eq(model)
        ].head(5)
        lines.append(f"{model}:")
        if rows.empty or int(rows["negative_repeat_count"].sum()) == 0:
            lines.append("- 음수 반복 결과 없음")
        else:
            lines.extend(
                f"- {row.feature}: {int(row.negative_repeat_count)}/"
                f"{int(row.repeat_count)} ({row.negative_r2_fraction:.1%})"
                for row in rows.itertuples(index=False)
                if int(row.negative_repeat_count) > 0
            )

    gaming_constant = bool(
        individual_summary.loc[
            individual_summary["feature"].eq("is_gaming")
            & individual_summary["aggregation"].eq("overall"),
            "constant_on_validation",
        ].all()
    )
    lines.extend(
        [
            "",
            "8. 특수 상황, 한계 및 활용",
            f"- is_gaming은 게이밍 검증 표본에서 상수(True)이며 모든 fold에서 "
            f"상수로 확인됨: {gaming_constant}. 따라서 그 Permutation "
            "Importance는 평가 구조상 해석 불가이며 순위 계산에서 제외했습니다.",
            "- 최종 Ridge 계수와 Gradient Boosting 내장 중요도는 개발 데이터 "
            "전체로 학습된 저장 모델에서 추출한 설명값입니다. 학습 자료에 대한 "
            "기술적 설명이며 외부 일반화의 독립 검증이 아닙니다.",
            "- GroupKFold Permutation Importance는 각 fold 임시 모델의 게이밍 "
            "검증 행만 사용한 개발 데이터 교차검증 분석입니다.",
            "- 상관된 CPU/GPU·브랜드·모델 특성은 중요도를 나누거나 대체할 수 "
            "있습니다. 순열은 상관 구조를 깨뜨릴 수 있으므로 중요도는 "
            "모델·데이터·분할에 종속됩니다.",
            "- 결과는 연구 보고서에서 모델 동작의 기술적 설명, fold 간 안정성 "
            "비교, 데이터 수집 우선순위 논의에 활용할 수 있습니다. 제품 구매 "
            "추천이나 인과적 사양 효과의 근거로 단독 사용하지 마세요.",
            "- 모든 시각화는 300 DPI로 저장했습니다. 그래프 5–6의 오차 막대는 "
            "5개 fold 평균 중요도 사이의 표준편차입니다. 독립 신뢰구간이 아닙니다.",
            "",
            "9. 경고 및 실패",
            *(
                [f"- {warning}" for warning in warnings]
                if warnings
                else ["- 실패한 fold 또는 처리 중 오류가 없습니다."]
            ),
            "",
            "10. 실행 시간과 무결성",
            f"- 전체 실행 시간: {runtime_seconds:.2f}초 "
            f"({runtime_seconds / 60.0:.2f}분)",
            f"- 최종 모델 SHA-256 검사 전: {context['model_hash_before']}",
            f"- 최종 모델 SHA-256 검사 후: {model_hash_after}",
            f"- 모델 변경 없음: "
            f"{context['model_hash_before'] == model_hash_after}",
            f"- 개발 데이터 SHA-256 검사 전: {context['data_hash_before']}",
            f"- 개발 데이터 SHA-256 검사 후: {data_hash_after}",
            f"- 개발 데이터 변경 없음: "
            f"{context['data_hash_before'] == data_hash_after}",
            "- 시험 데이터는 읽지 않았고 기존 독립 평가 파일을 수정하지 않았습니다.",
            "",
            "생성된 그래프:",
            *[f"- results/figures/feature_importance/{name}" for name in figure_names],
        ]
    )
    return "\n".join(lines) + "\n"


def run_formal_analysis(
    context: dict,
    started_clock: float,
    started_at: str,
) -> dict:
    metadata_path = RESULTS_DIR / "feature_importance_metadata.json"
    checkpoint_dir, run_metadata = initialize_formal_run(
        context,
        started_at,
    )

    print("Analyzing the saved final Ridge and Gradient Boosting pipelines.", flush=True)
    ridge_coefficients, ridge_summary, ridge_description = analyze_saved_ridge(
        context["artifact"]["ridge_pipeline"],
        context["numeric_columns"],
        context["categorical_columns"],
    )
    gb_importances, gb_summary, gb_description = (
        analyze_saved_gradient_boosting(
            context["artifact"]["gradient_boosting_pipeline"],
            context["numeric_columns"],
            context["categorical_columns"],
        )
    )
    if len(ridge_coefficients) != len(gb_importances):
        raise AssertionError("두 최종 Pipeline의 변환 특성 수가 다릅니다.")

    baseline, individual_raw, grouped_raw = run_checkpointed_folds(
        context,
        checkpoint_dir,
        run_metadata,
        metadata_path,
    )
    individual_summary = summarize_importance(individual_raw, "individual")
    grouped_summary = summarize_importance(grouped_raw, "group")
    stability = build_stability_table(individual_raw, grouped_raw)
    correlations = build_rank_correlations(
        ridge_summary,
        gb_summary,
        individual_raw,
        grouped_raw,
    )

    gaming_constant_rows = individual_raw.loc[
        individual_raw["input_feature"].eq("is_gaming")
    ]
    if not gaming_constant_rows["constant_on_validation"].astype(bool).all():
        raise AssertionError(
            "is_gaming이 게이밍 검증 데이터에서 상수로 확인되지 않았습니다."
        )
    gaming_group_rows = grouped_raw.loc[
        grouped_raw["group_name"].eq("Gaming")
    ]
    if not gaming_group_rows["constant_on_validation"].astype(bool).all():
        raise AssertionError(
            "Gaming 그룹이 게이밍 검증 데이터에서 상수로 확인되지 않았습니다."
        )

    negative_analysis = pd.concat(
        [
            individual_summary.loc[
                individual_summary["aggregation"].eq("overall")
            ],
            grouped_summary.loc[
                grouped_summary["aggregation"].eq("overall")
            ],
        ],
        ignore_index=True,
    ).rename(columns={"negative_r2_count": "negative_repeat_count"})

    warnings = [
        "is_gaming is constant on all gaming validation folds; its permutation importance is not interpretable.",
        "Permutation can break relationships between features and create unrealistic specifications.",
        "Fold and repeat standard deviations are descriptive variability, not independent-sample confidence intervals.",
    ]
    undefined_correlations = int((~correlations["defined"].astype(bool)).sum())
    if undefined_correlations:
        warnings.append(
            f"{undefined_correlations} Spearman correlations were undefined because of too few pairs or constant ranks; reasons are in the correlation CSV."
        )
    negative_repeat_total = int(negative_analysis["negative_repeat_count"].sum())
    if negative_repeat_total:
        warnings.append(
            f"Negative R²-decrease results were retained in {negative_repeat_total} feature/model repeat summaries."
        )
    run_metadata["warnings"] = warnings

    print("Writing formal CSV summaries and ten 300-DPI figures.", flush=True)
    figure_names = create_visualizations(
        ridge_coefficients,
        ridge_summary,
        gb_importances,
        gb_summary,
        individual_summary,
        grouped_summary,
        individual_raw,
        grouped_raw,
        stability,
        correlations,
    )

    output_frames = {
        "ridge_coefficients.csv": ridge_coefficients,
        "ridge_feature_summary.csv": ridge_summary,
        "gradient_boosting_importance.csv": gb_importances,
        "gradient_boosting_feature_summary.csv": gb_summary,
        "feature_importance_cv_baseline.csv": baseline,
        "permutation_importance_raw.csv": individual_raw,
        "permutation_importance_summary.csv": individual_summary,
        "grouped_permutation_importance_raw.csv": grouped_raw,
        "grouped_permutation_importance_summary.csv": grouped_summary,
        "feature_importance_stability.csv": stability,
        "feature_importance_rank_correlation.csv": correlations,
    }
    for filename, frame in output_frames.items():
        write_csv(RESULTS_DIR / filename, frame)

    model_hash_after = sha256_file(MODEL_PATH)
    data_hash_after = sha256_file(DEVELOPMENT_CSV)
    if model_hash_after != context["model_hash_before"]:
        raise AssertionError(
            "최종 모델 파일 SHA-256이 분석 중 변경됐습니다."
        )
    if data_hash_after != context["data_hash_before"]:
        raise AssertionError(
            "development.csv SHA-256이 분석 중 변경됐습니다."
        )
    runtime_seconds = time.perf_counter() - started_clock

    report_text = build_report(
        context,
        ridge_coefficients,
        ridge_summary,
        ridge_description,
        gb_importances,
        gb_summary,
        gb_description,
        baseline,
        individual_summary,
        grouped_summary,
        stability,
        correlations,
        negative_analysis,
        warnings,
        runtime_seconds,
        model_hash_after,
        data_hash_after,
        figure_names,
    )
    report_path = RESULTS_DIR / "feature_importance_report.txt"
    write_atomically(
        report_path,
        lambda temporary_path: temporary_path.write_text(
            report_text,
            encoding="utf-8-sig",
        ),
    )

    run_metadata.update(
        {
            "status": "completed",
            "finished_at": datetime.now().astimezone().isoformat(),
            "runtime_seconds": runtime_seconds,
            "model_file_sha256_after": model_hash_after,
            "development_csv_sha256_after": data_hash_after,
            "model_unchanged": model_hash_after
            == context["model_hash_before"],
            "development_data_unchanged": data_hash_after
            == context["data_hash_before"],
            "saved_final_pipeline_analysis": {
                "ridge_encoded_feature_count": ridge_description[
                    "encoded_feature_count"
                ],
                "gradient_boosting_encoded_feature_count": gb_description[
                    "encoded_feature_count"
                ],
                "gradient_boosting_importance_sum": gb_description[
                    "importance_sum"
                ],
                "ridge_preprocessing": ridge_description,
                "gradient_boosting_preprocessing": {
                    "numeric": "SimpleImputer(strategy=median); no scaling",
                    "categorical": (
                        "SimpleImputer(strategy=most_frequent) and "
                        "OneHotEncoder(handle_unknown=ignore)"
                    ),
                    **gb_description,
                },
            },
            "cv_results": {
                "baseline_rows": len(baseline),
                "individual_permutation_rows": len(individual_raw),
                "grouped_permutation_rows": len(grouped_raw),
                "summary_individual_rows": len(individual_summary),
                "summary_grouped_rows": len(grouped_summary),
                "stability_rows": len(stability),
                "rank_correlation_rows": len(correlations),
                "fold_completion_order": list(range(1, N_SPLITS + 1)),
            },
            "figures": [
                str((FIGURES_DIR / name).relative_to(PROJECT_ROOT))
                for name in figure_names
            ],
            "output_files": [
                str(path.relative_to(PROJECT_ROOT))
                for path in requested_result_paths()
            ],
            "warnings": warnings,
        }
    )
    write_json(metadata_path, run_metadata)

    print(
        f"Completed: {len(individual_raw):,} individual and "
        f"{len(grouped_raw):,} grouped permutation records.",
        flush=True,
    )
    print(
        f"Runtime: {runtime_seconds:.1f}s; model unchanged="
        f"{model_hash_after == context['model_hash_before']}",
        flush=True,
    )
    print(f"Report: {report_path}", flush=True)
    return {
        "metadata": run_metadata,
        "report_path": report_path,
        "runtime_seconds": runtime_seconds,
        "individual_summary": individual_summary,
        "grouped_summary": grouped_summary,
        "baseline": baseline,
        "ridge_coefficients": ridge_coefficients,
        "gb_summary": gb_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "최종 모델 설명과 development.csv의 GroupKFold "
            "Permutation Importance 분석"
        )
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="1개 fold의 작은 연결 검사를 별도 폴더에 실행하고 종료합니다.",
    )
    args = parser.parse_args()

    started_clock = time.perf_counter()
    started_at = datetime.now().astimezone().isoformat()
    context = prepare_data_and_models()
    if args.smoke_test:
        run_smoke_test(context)
        return
    run_formal_analysis(context, started_clock, started_at)


if __name__ == "__main__":
    main()
