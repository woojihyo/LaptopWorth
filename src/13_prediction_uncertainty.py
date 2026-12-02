"""STEP 12-6: OOF 참고 범위와 중첩 그룹 calibration 불확실성 분석."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from research_common import (
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    RESULTS_DIR,
    build_models,
    create_stage_metadata,
    load_context,
    locked_hashes,
    mark_completed,
    mark_failed,
    sha256_file,
    smoke_directory,
    write_csv,
    write_json,
    write_text,
)


SCRIPT_PATH = Path(__file__).resolve()
STAGE = "uncertainty"
OOF_PATH = RESULTS_DIR / "residual_oof_predictions.csv"
RESIDUAL_METADATA = RESULTS_DIR / "residual_analysis_metadata.json"
TARGET_COVERAGES = [0.80, 0.90, 0.95]
OUTPUTS = [
    RESULTS_DIR / "uncertainty_predictions.csv",
    RESULTS_DIR / "uncertainty_coverage_summary.csv",
    RESULTS_DIR / "uncertainty_subgroup_metrics.csv",
    RESULTS_DIR / "uncertainty_calibration.csv",
    RESULTS_DIR / "uncertainty_report.txt",
    RESULTS_DIR / "figures" / STAGE / "uncertainty_coverage.png",
    RESULTS_DIR / "figures" / STAGE / "uncertainty_width.png",
    RESULTS_DIR / "figures" / STAGE / "uncertainty_price_band_coverage.png",
]
METADATA_PATH = RESULTS_DIR / "uncertainty_metadata.json"
MODEL_COLUMNS = {
    "Ridge": ("ridge_prediction", "residual_ridge"),
    "Gradient Boosting": ("gradient_boosting_prediction", "residual_gradient_boosting"),
    "Ensemble": ("ensemble_prediction", "residual_ensemble"),
}
MIN_BIN_ROWS = 30
MIN_BIN_GROUPS = 10


def finite_sample_quantile(scores: np.ndarray, coverage: float) -> tuple[float, int, int]:
    finite_scores = np.asarray(scores, dtype=float)
    finite_scores = finite_scores[np.isfinite(finite_scores)]
    n = len(finite_scores)
    rank = int(math.ceil((n + 1) * coverage))
    if n == 0 or rank > n:
        return float("inf"), n, rank
    return float(np.sort(finite_scores)[rank - 1]), n, rank


def validate_oof(context: dict) -> pd.DataFrame:
    if not OOF_PATH.is_file() or not RESIDUAL_METADATA.is_file():
        raise FileNotFoundError("검증된 residual OOF 결과와 metadata가 필요합니다.")
    metadata = json.loads(RESIDUAL_METADATA.read_text(encoding="utf-8-sig"))
    if metadata.get("status") != "completed":
        raise ValueError("residual OOF 분석이 완료 상태가 아닙니다.")
    configuration = metadata.get("configuration", {})
    if (
        configuration.get("strategy") != "A"
        or configuration.get("folds") != 5
        or configuration.get("independent_test_data_used") is not False
    ):
        raise ValueError("residual OOF의 전략/Fold/데이터 범위가 예상과 다릅니다.")
    source_hash = metadata.get("development_csv_sha256_after")
    if source_hash != sha256_file(
        PROJECT_ROOT / "data" / "processed" / "development.csv"
    ):
        raise ValueError("residual OOF와 현재 development.csv 지문이 다릅니다.")
    oof = pd.read_csv(OOF_PATH, encoding="utf-8-sig")
    required = {
        "development_row", "fold", "actual_price", "group_id",
        *[column for pair in MODEL_COLUMNS.values() for column in pair],
    }
    if not required.issubset(oof.columns):
        raise ValueError("residual OOF 필수 열이 없습니다.")
    row_indices = oof["development_row"].astype(int).to_numpy()
    expected = np.flatnonzero(context["gaming"])
    if len(row_indices) != 450 or len(set(row_indices)) != 450:
        raise ValueError("OOF gamer 행이 450개 또는 고유 행 기준과 일치하지 않습니다.")
    if set(row_indices) != set(expected.tolist()):
        raise ValueError("OOF 행 ID가 현재 개발 데이터 gaming 행과 일치하지 않습니다.")
    indexed = oof.set_index("development_row").loc[expected].reset_index()
    expected_folds = {}
    for fold in context["folds"]:
        for index in fold["gaming_validation_indices"]:
            expected_folds[int(index)] = int(fold["fold"])
    observed_folds = indexed["fold"].astype(int).to_numpy()
    wanted_folds = np.asarray([expected_folds[int(index)] for index in expected])
    if not np.array_equal(observed_folds, wanted_folds):
        raise ValueError("OOF Fold 배정이 기존 GroupKFold와 다릅니다.")
    actual = context["target"].iloc[expected].to_numpy(dtype=float)
    if not np.allclose(indexed["actual_price"].to_numpy(dtype=float), actual):
        raise ValueError("OOF 실제 가격이 개발 데이터와 불일치합니다.")
    if not np.array_equal(
        indexed["group_id"].to_numpy(), context["groups"][expected]
    ):
        raise ValueError("OOF group_id가 기존 그룹 생성 규칙과 불일치합니다.")
    for prediction_column, _ in MODEL_COLUMNS.values():
        if not np.isfinite(indexed[prediction_column].to_numpy(dtype=float)).all():
            raise ValueError(f"{prediction_column}에 비유한 예측이 있습니다.")
    return indexed


def calibration_price_bins(
    calibration: pd.DataFrame, prediction_column: str, scores: np.ndarray
) -> tuple[np.ndarray, list[dict]]:
    predictions = calibration[prediction_column].to_numpy(dtype=float)
    unique_edges = np.unique(np.quantile(predictions, np.linspace(0, 1, 6)))
    if len(unique_edges) < 3:
        return np.full(len(predictions), -1, dtype=int), []
    bins = np.searchsorted(unique_edges[1:-1], predictions, side="right")
    descriptions = []
    for bin_id in np.unique(bins):
        mask = bins == bin_id
        group_count = calibration.loc[mask, "group_id"].nunique()
        descriptions.append(
            {
                "bin_id": int(bin_id),
                "lower": float(unique_edges[bin_id]),
                "upper": float(unique_edges[bin_id + 1]),
                "rows": int(mask.sum()),
                "groups": int(group_count),
                "scores": scores[mask],
            }
        )
    return bins, descriptions


def score_interval_rows(
    fold: int,
    method: str,
    model: str,
    target_coverage: float,
    valid: pd.DataFrame,
    prediction_column: str,
    quantile: float,
    calibration_n: int,
    calibration_groups: int,
    rank: int,
    fallback: bool = False,
    bin_id: int | None = None,
) -> list[dict]:
    predictions = valid[prediction_column].to_numpy(dtype=float)
    actual = valid["actual_price"].to_numpy(dtype=float)
    lower = predictions - quantile
    upper = predictions + quantile
    covered = (actual >= lower) & (actual <= upper)
    width = upper - lower
    rows = []
    for position, (_, item) in enumerate(valid.iterrows()):
        rows.append(
            {
                "fold": fold,
                "development_row": int(item["development_row"]),
                "group_id": item["group_id"],
                "model": model,
                "method": method,
                "target_coverage": target_coverage,
                "actual_price": actual[position],
                "predicted_price": predictions[position],
                "lower_bound": lower[position],
                "upper_bound": upper[position],
                "interval_width": width[position],
                "covered": bool(covered[position]),
                "coverage_delta": float(covered[position]) - target_coverage,
                "calibration_rows": calibration_n,
                "calibration_groups": calibration_groups,
                "finite_sample_rank": rank,
                "fallback_to_global": fallback,
                "prediction_bin": bin_id,
                "interval_unbounded": not np.isfinite(quantile),
                "evaluation_basis": (
                    "nested disjoint group calibration; empirical reference"
                    if method.startswith(("A_", "B_", "C_"))
                    else "nested group calibration; outer groups untouched"
                ),
            }
        )
    return rows


def compute_empirical_methods(
    outer_fold: int,
    oof: pd.DataFrame,
    target_coverage: float,
) -> tuple[list[dict], list[dict]]:
    valid = oof[oof["fold"].astype(int) == outer_fold].copy()
    calibration = oof[oof["fold"].astype(int) != outer_fold].copy()
    predictions_out = []
    calibration_out = []
    for model, (prediction_column, residual_column) in MODEL_COLUMNS.items():
        abs_scores = np.abs(calibration[residual_column].to_numpy(dtype=float))
        global_q, n, rank = finite_sample_quantile(abs_scores, target_coverage)
        group_count = int(calibration["group_id"].nunique())
        calibration_out.append(
            {
                "fold": outer_fold,
                "model": model,
                "method": "A_global_other_folds",
                "target_coverage": target_coverage,
                "calibration_rows": n,
                "calibration_groups": group_count,
                "finite_sample_rank": rank,
                "quantile": global_q,
                "fallback_to_global": False,
                "interpretation": "Empirical cross-fitted reference; no exact conformal guarantee.",
            }
        )
        predictions_out.extend(
            score_interval_rows(
                outer_fold, "A_global_other_folds", model, target_coverage,
                valid, prediction_column, global_q, n, group_count, rank,
            )
        )

        model_scores = np.abs(calibration[residual_column].to_numpy(dtype=float))
        _, bin_descriptions = calibration_price_bins(
            calibration, prediction_column, model_scores
        )
        valid_pred = valid[prediction_column].to_numpy(dtype=float)
        valid_bins = (
            np.searchsorted(
                np.unique(np.quantile(
                    calibration[prediction_column].to_numpy(dtype=float),
                    np.linspace(0, 1, 6),
                ))[1:-1],
                valid_pred,
                side="right",
            )
            if len(np.unique(np.quantile(
                calibration[prediction_column].to_numpy(dtype=float),
                np.linspace(0, 1, 6),
            ))) >= 3
            else np.full(len(valid), -1, dtype=int)
        )
        descriptions = {entry["bin_id"]: entry for entry in bin_descriptions}
        if not descriptions:
            fallback_q, fallback_n, fallback_rank = finite_sample_quantile(
                model_scores, target_coverage
            )
            calibration_out.append(
                {
                    "fold": outer_fold,
                    "model": model,
                    "method": "B_predicted_price_band",
                    "target_coverage": target_coverage,
                    "bin_id": -1,
                    "calibration_rows": fallback_n,
                    "calibration_groups": group_count,
                    "finite_sample_rank": fallback_rank,
                    "quantile": fallback_q,
                    "fallback_to_global": True,
                    "interpretation": "Insufficient distinct predicted-price bands; use global residual reference.",
                }
            )
        for bin_id, entry in descriptions.items():
            stable = (
                entry["rows"] >= MIN_BIN_ROWS
                and entry["groups"] >= MIN_BIN_GROUPS
            )
            q, count, bin_rank = finite_sample_quantile(
                entry["scores"] if stable else model_scores, target_coverage
            )
            fallback = not stable
            calibration_out.append(
                {
                    "fold": outer_fold,
                    "model": model,
                    "method": "B_predicted_price_band",
                    "target_coverage": target_coverage,
                    "bin_id": bin_id,
                    "calibration_rows": count,
                    "calibration_groups": entry["groups"] if stable else group_count,
                    "finite_sample_rank": bin_rank,
                    "quantile": q,
                    "fallback_to_global": fallback,
                    "interpretation": (
                        "Calibration-only predicted-price bins; sparse bins fall back to global residuals."
                    ),
                }
            )
        for bin_id in np.unique(valid_bins):
            valid_mask = valid_bins == bin_id
            entry = descriptions.get(int(bin_id))
            stable = bool(
                entry
                and entry["rows"] >= MIN_BIN_ROWS
                and entry["groups"] >= MIN_BIN_GROUPS
            )
            scores = entry["scores"] if stable else model_scores
            q, count, bin_rank = finite_sample_quantile(scores, target_coverage)
            if entry is None and descriptions:
                calibration_out.append(
                    {
                        "fold": outer_fold,
                        "model": model,
                        "method": "B_predicted_price_band",
                        "target_coverage": target_coverage,
                        "bin_id": int(bin_id),
                        "calibration_rows": count,
                        "calibration_groups": group_count,
                        "finite_sample_rank": bin_rank,
                        "quantile": q,
                        "fallback_to_global": True,
                        "interpretation": "Validation prediction has no calibration bin; use global residual reference.",
                    }
                )
            predictions_out.extend(
                score_interval_rows(
                    outer_fold,
                    "B_predicted_price_band",
                    model,
                    target_coverage,
                    valid.loc[valid_mask],
                    prediction_column,
                    q,
                    count,
                    entry["groups"] if stable and entry else group_count,
                    bin_rank,
                    fallback=not stable,
                    bin_id=int(bin_id),
                )
            )

        predicted_abs = np.maximum(
            np.abs(calibration[prediction_column].to_numpy(dtype=float)), 1e-9
        )
        normalized_scores = model_scores / predicted_abs
        relative_q, n_relative, relative_rank = finite_sample_quantile(
            normalized_scores, target_coverage
        )
        valid_abs_prediction = np.maximum(np.abs(valid[prediction_column].to_numpy(dtype=float)), 1e-9)
        relative_width = relative_q * valid_abs_prediction
        predictions_out.extend(
            score_interval_rows(
                outer_fold, "C_relative_residual", model, target_coverage, valid,
                prediction_column, 0.0, n_relative, group_count, relative_rank,
            )
        )
        # Replace symmetric absolute-width bounds with a prediction-scaled relative interval.
        start = len(predictions_out) - len(valid)
        for offset, position in enumerate(range(len(valid))):
            row = predictions_out[start + offset]
            row["lower_bound"] = valid[prediction_column].iloc[position] - relative_width[position]
            row["upper_bound"] = valid[prediction_column].iloc[position] + relative_width[position]
            row["interval_width"] = 2 * relative_width[position]
            row["covered"] = bool(
                valid["actual_price"].iloc[position] >= row["lower_bound"]
                and valid["actual_price"].iloc[position] <= row["upper_bound"]
            )
            row["coverage_delta"] = float(row["covered"]) - target_coverage
            row["interval_unbounded"] = not np.isfinite(relative_q)
        calibration_out.append(
            {
                "fold": outer_fold,
                "model": model,
                "method": "C_relative_residual",
                "target_coverage": target_coverage,
                "calibration_rows": n_relative,
                "calibration_groups": group_count,
                "finite_sample_rank": relative_rank,
                "quantile": relative_q,
                "fallback_to_global": False,
                "interpretation": "Absolute residual divided by absolute predicted value; empirical reference only.",
            }
        )
    return predictions_out, calibration_out


def compute_conformal(
    context: dict, fold: dict, target_coverage: float
) -> tuple[list[dict], list[dict]]:
    outer_train = np.asarray(fold["train_indices"], dtype=int)
    valid_indices = np.asarray(fold["gaming_validation_indices"], dtype=int)
    groups = context["groups"]
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=4200 + int(fold["fold"])
    )
    relative_train, relative_cal = next(
        splitter.split(outer_train, groups=groups[outer_train])
    )
    model_indices = outer_train[relative_train]
    calibration_indices = outer_train[relative_cal]
    model_group_ids = set(groups[model_indices])
    calibration_group_ids = set(groups[calibration_indices])
    validation_group_ids = set(groups[valid_indices])
    if (
        model_group_ids & calibration_group_ids
        or model_group_ids & validation_group_ids
        or calibration_group_ids & validation_group_ids
    ):
        raise ValueError("Conformal model/calibration/outer validation 그룹이 겹칩니다.")
    cal_gaming = calibration_indices[context["gaming"][calibration_indices]]
    if len(cal_gaming) == 0:
        raise ValueError(f"Fold {fold['fold']} calibration gamer 표본이 없습니다.")
    valid_frame = pd.DataFrame(
        {
            "development_row": valid_indices,
            "group_id": groups[valid_indices],
            "actual_price": context["target"].iloc[valid_indices].to_numpy(dtype=float),
        }
    )
    models = build_models(FEATURE_COLUMNS)
    fitted = {}
    calibration_predictions = {}
    validation_predictions = {}
    for model_name, pipeline in models.items():
        pipeline.fit(
            context["features"].iloc[model_indices],
            context["target"].iloc[model_indices],
        )
        fitted[model_name] = pipeline
        calibration_predictions[model_name] = pipeline.predict(
            context["features"].iloc[cal_gaming]
        )
        validation_predictions[model_name] = pipeline.predict(
            context["features"].iloc[valid_indices]
        )
    calibration_predictions["Ensemble"] = (
        0.5 * calibration_predictions["Ridge"]
        + 0.5 * calibration_predictions["Gradient Boosting"]
    )
    validation_predictions["Ensemble"] = (
        0.5 * validation_predictions["Ridge"]
        + 0.5 * validation_predictions["Gradient Boosting"]
    )
    cal_actual = context["target"].iloc[cal_gaming].to_numpy(dtype=float)
    cal_groups = groups[cal_gaming]
    rows, calibration_rows = [], []
    for model_name in MODEL_COLUMNS:
        scores = np.abs(cal_actual - calibration_predictions[model_name])
        per_group = pd.DataFrame({"group": cal_groups, "score": scores}).groupby(
            "group", sort=False
        )["score"].max()
        for mode, calibration_scores in (
            ("D_row_split_conformal", scores),
            ("D_group_max_split_conformal", per_group.to_numpy(dtype=float)),
        ):
            quantile, count, rank = finite_sample_quantile(
                calibration_scores, target_coverage
            )
            calibration_rows.append(
                {
                    "fold": int(fold["fold"]),
                    "model": model_name,
                    "method": mode,
                    "target_coverage": target_coverage,
                    "calibration_rows": len(scores),
                    "calibration_groups": int(per_group.size),
                    "score_count_for_quantile": count,
                    "finite_sample_rank": rank,
                    "quantile": quantile,
                    "fallback_to_global": False,
                    "interpretation": (
                        "Row-exchangeability split conformal; dependence weakens row-level guarantee."
                        if mode == "D_row_split_conformal"
                        else "Group score=max absolute residual; group exchangeability required."
                    ),
                }
            )
            prediction_column = "ensemble_prediction"
            if model_name == "Ridge":
                prediction_column = "ridge_prediction"
            elif model_name == "Gradient Boosting":
                prediction_column = "gradient_boosting_prediction"
            valid_frame[prediction_column] = validation_predictions[model_name]
            rows.extend(
                score_interval_rows(
                    int(fold["fold"]), mode, model_name, target_coverage,
                    valid_frame, prediction_column, quantile, len(scores),
                    int(per_group.size), rank,
                )
            )
    return rows, calibration_rows


def fit_nested_fold(context: dict, fold: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """한 외부 Fold 안에서 학습/캘리브레이션 그룹을 분리하고 예측을 한 번 계산합니다."""
    outer_train = np.asarray(fold["train_indices"], dtype=int)
    valid_indices = np.asarray(fold["gaming_validation_indices"], dtype=int)
    groups = context["groups"]
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=4200 + int(fold["fold"])
    )
    relative_train, relative_cal = next(
        splitter.split(outer_train, groups=groups[outer_train])
    )
    model_indices = outer_train[relative_train]
    calibration_indices = outer_train[relative_cal]
    model_group_ids = set(groups[model_indices])
    calibration_group_ids = set(groups[calibration_indices])
    validation_group_ids = set(groups[valid_indices])
    overlaps = {
        "model_calibration": len(model_group_ids & calibration_group_ids),
        "model_validation": len(model_group_ids & validation_group_ids),
        "calibration_validation": len(calibration_group_ids & validation_group_ids),
    }
    if any(overlaps.values()):
        raise ValueError(f"Conformal group 분할이 겹칩니다: {overlaps}")
    cal_gaming = calibration_indices[context["gaming"][calibration_indices]]
    if len(cal_gaming) == 0:
        raise ValueError(f"Fold {fold['fold']} calibration gamer 표본이 없습니다.")

    calibration = pd.DataFrame(
        {
            "development_row": cal_gaming,
            "group_id": groups[cal_gaming],
            "actual_price": context["target"].iloc[cal_gaming].to_numpy(dtype=float),
        }
    )
    valid = pd.DataFrame(
        {
            "development_row": valid_indices,
            "group_id": groups[valid_indices],
            "actual_price": context["target"].iloc[valid_indices].to_numpy(dtype=float),
        }
    )
    model_predictions = {}
    calibration_predictions = {}
    validation_predictions = {}
    for model_name, pipeline in build_models(FEATURE_COLUMNS).items():
        pipeline.fit(
            context["features"].iloc[model_indices],
            context["target"].iloc[model_indices],
        )
        calibration_predictions[model_name] = pipeline.predict(
            context["features"].iloc[cal_gaming]
        )
        validation_predictions[model_name] = pipeline.predict(
            context["features"].iloc[valid_indices]
        )
    model_predictions["Ridge"] = (
        calibration_predictions["Ridge"],
        validation_predictions["Ridge"],
    )
    model_predictions["Gradient Boosting"] = (
        calibration_predictions["Gradient Boosting"],
        validation_predictions["Gradient Boosting"],
    )
    model_predictions["Ensemble"] = (
        0.5 * calibration_predictions["Ridge"]
        + 0.5 * calibration_predictions["Gradient Boosting"],
        0.5 * validation_predictions["Ridge"]
        + 0.5 * validation_predictions["Gradient Boosting"],
    )
    prediction_columns = {
        "Ridge": "ridge_prediction",
        "Gradient Boosting": "gradient_boosting_prediction",
        "Ensemble": "ensemble_prediction",
    }
    for model_name, column in prediction_columns.items():
        calibration[column], valid[column] = model_predictions[model_name]
        if (
            not np.isfinite(calibration[column].to_numpy(dtype=float)).all()
            or not np.isfinite(valid[column].to_numpy(dtype=float)).all()
        ):
            raise ValueError(f"{model_name} 중첩 calibration/validation 예측이 비유한 값입니다.")
    details = {
        "fold": int(fold["fold"]),
        "model_train_rows": len(model_indices),
        "model_train_groups": len(model_group_ids),
        "calibration_gaming_rows": len(cal_gaming),
        "calibration_groups": int(calibration["group_id"].nunique()),
        "outer_validation_rows": len(valid_indices),
        "outer_validation_groups": int(valid["group_id"].nunique()),
        **{f"{name}_group_overlap": value for name, value in overlaps.items()},
    }
    return calibration, valid, details


def compute_nested_interval_methods(
    outer_fold: int,
    calibration: pd.DataFrame,
    valid: pd.DataFrame,
    target_coverage: float,
) -> tuple[list[dict], list[dict]]:
    predictions_out, calibration_out = [], []
    model_prediction_columns = {
        "Ridge": "ridge_prediction",
        "Gradient Boosting": "gradient_boosting_prediction",
        "Ensemble": "ensemble_prediction",
    }
    for model_name, prediction_column in model_prediction_columns.items():
        cal_prediction = calibration[prediction_column].to_numpy(dtype=float)
        valid_prediction = valid[prediction_column].to_numpy(dtype=float)
        scores = np.abs(
            calibration["actual_price"].to_numpy(dtype=float) - cal_prediction
        )
        total_groups = int(calibration["group_id"].nunique())

        # A: 전체 calibration 잔차 분위수. D_row와 score가 같은 기준선입니다.
        global_q, global_n, global_rank = finite_sample_quantile(
            scores, target_coverage
        )
        calibration_out.append(
            {
                "fold": outer_fold,
                "model": model_name,
                "method": "A_global_calibration_residual",
                "target_coverage": target_coverage,
                "calibration_rows": global_n,
                "calibration_groups": total_groups,
                "score_count_for_quantile": global_n,
                "finite_sample_rank": global_rank,
                "quantile": global_q,
                "fallback_to_global": False,
                "interpretation": (
                    "Nested calibration absolute residual; row-wise score matches D_row split conformal."
                ),
            }
        )
        predictions_out.extend(
            score_interval_rows(
                outer_fold, "A_global_calibration_residual", model_name,
                target_coverage, valid, prediction_column, global_q, global_n,
                total_groups, global_rank,
            )
        )

        # B: 예측가격 구간은 calibration 예측만으로 경계를 만들며 작은 bin은 global fallback.
        edges = np.unique(np.quantile(cal_prediction, np.linspace(0, 1, 6)))
        if len(edges) >= 3:
            calibration_bins = np.searchsorted(edges[1:-1], cal_prediction, side="right")
            validation_bins = np.searchsorted(edges[1:-1], valid_prediction, side="right")
        else:
            calibration_bins = np.full(len(calibration), -1, dtype=int)
            validation_bins = np.full(len(valid), -1, dtype=int)
        descriptions = {}
        for bin_id in np.unique(calibration_bins):
            mask = calibration_bins == bin_id
            descriptions[int(bin_id)] = {
                "scores": scores[mask],
                "rows": int(mask.sum()),
                "groups": int(calibration.loc[mask, "group_id"].nunique()),
            }
        for bin_id in np.unique(validation_bins):
            entry = descriptions.get(int(bin_id))
            stable = bool(
                entry is not None
                and entry["rows"] >= MIN_BIN_ROWS
                and entry["groups"] >= MIN_BIN_GROUPS
            )
            chosen_scores = entry["scores"] if stable and entry else scores
            quantile, score_count, rank = finite_sample_quantile(
                chosen_scores, target_coverage
            )
            calibration_count = entry["rows"] if stable and entry else len(calibration)
            bin_groups = entry["groups"] if stable and entry else total_groups
            calibration_out.append(
                {
                    "fold": outer_fold,
                    "model": model_name,
                    "method": "B_predicted_price_band",
                    "target_coverage": target_coverage,
                    "bin_id": int(bin_id),
                    "calibration_rows": calibration_count,
                    "calibration_groups": bin_groups,
                    "score_count_for_quantile": score_count,
                    "finite_sample_rank": rank,
                    "quantile": quantile,
                    "fallback_to_global": not stable,
                    "interpretation": (
                        "Calibration-prediction price band; sparse/unsupported band uses global calibration scores."
                    ),
                }
            )
            predictions_out.extend(
                score_interval_rows(
                    outer_fold, "B_predicted_price_band", model_name,
                    target_coverage, valid.loc[validation_bins == bin_id],
                    prediction_column, quantile, calibration_count, bin_groups,
                    rank, fallback=not stable, bin_id=int(bin_id),
                )
            )

        # C: 잔차를 예측 가격 절댓값으로 나눈 정규화 score를 사용합니다.
        normalized_scores = scores / np.maximum(np.abs(cal_prediction), 1e-9)
        relative_q, relative_n, relative_rank = finite_sample_quantile(
            normalized_scores, target_coverage
        )
        widths = relative_q * np.maximum(np.abs(valid_prediction), 1e-9)
        relative_rows = []
        for position, (_, item) in enumerate(valid.iterrows()):
            lower = float(valid_prediction[position] - widths[position])
            upper = float(valid_prediction[position] + widths[position])
            covered = bool(lower <= float(item["actual_price"]) <= upper)
            relative_rows.append(
                {
                    "fold": outer_fold,
                    "development_row": int(item["development_row"]),
                    "group_id": item["group_id"],
                    "model": model_name,
                    "method": "C_relative_residual",
                    "target_coverage": target_coverage,
                    "actual_price": float(item["actual_price"]),
                    "predicted_price": float(valid_prediction[position]),
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "interval_width": upper - lower,
                    "covered": covered,
                    "coverage_delta": float(covered) - target_coverage,
                    "calibration_rows": relative_n,
                    "calibration_groups": total_groups,
                    "finite_sample_rank": relative_rank,
                    "fallback_to_global": False,
                    "prediction_bin": None,
                    "interval_unbounded": not np.isfinite(relative_q),
                    "evaluation_basis": "nested disjoint group calibration; normalized empirical score",
                }
            )
        predictions_out.extend(relative_rows)
        calibration_out.append(
            {
                "fold": outer_fold,
                "model": model_name,
                "method": "C_relative_residual",
                "target_coverage": target_coverage,
                "calibration_rows": relative_n,
                "calibration_groups": total_groups,
                "score_count_for_quantile": relative_n,
                "finite_sample_rank": relative_rank,
                "quantile": relative_q,
                "fallback_to_global": False,
                "interpretation": "Absolute residual / absolute predicted price; nested calibration scale.",
            }
        )

        # D: 표준 row split conformal 및 group maximum score를 각각 계산합니다.
        group_scores = pd.DataFrame(
            {"group": calibration["group_id"].to_numpy(), "score": scores}
        ).groupby("group", sort=False)["score"].max()
        for method, quantile_scores in (
            ("D_row_split_conformal", scores),
            ("D_group_max_split_conformal", group_scores.to_numpy(dtype=float)),
        ):
            quantile, score_count, rank = finite_sample_quantile(
                quantile_scores, target_coverage
            )
            calibration_out.append(
                {
                    "fold": outer_fold,
                    "model": model_name,
                    "method": method,
                    "target_coverage": target_coverage,
                    "calibration_rows": len(calibration),
                    "calibration_groups": int(group_scores.size),
                    "score_count_for_quantile": score_count,
                    "finite_sample_rank": rank,
                    "quantile": quantile,
                    "fallback_to_global": False,
                    "interpretation": (
                        "Row exchangeability required; within-group dependence weakens row-level guarantee."
                        if method == "D_row_split_conformal"
                        else "Score=max gaming-row absolute residual within group; group exchangeability required."
                    ),
                }
            )
            predictions_out.extend(
                score_interval_rows(
                    outer_fold, method, model_name, target_coverage, valid,
                    prediction_column, quantile, len(calibration),
                    int(group_scores.size), rank,
                )
            )
    return predictions_out, calibration_out


def compute_full_oof_reference(oof: pd.DataFrame) -> pd.DataFrame:
    records = []
    for model, (_, residual_column) in MODEL_COLUMNS.items():
        scores = np.abs(oof[residual_column].to_numpy(dtype=float))
        for level in TARGET_COVERAGES:
            quantile, n, rank = finite_sample_quantile(scores, level)
            records.append(
                {
                    "fold": "all",
                    "model": model,
                    "method": "A_full_OOF_descriptive_only",
                    "target_coverage": level,
                    "calibration_rows": n,
                    "calibration_groups": int(oof["group_id"].nunique()),
                    "finite_sample_rank": rank,
                    "quantile": quantile,
                    "fallback_to_global": False,
                    "interpretation": (
                        "For saved-model empirical reference only. The same OOF residuals determine the range; "
                        "the resulting OOF coverage is not independent validation."
                    ),
                }
            )
    return pd.DataFrame(records)


def summarize_predictions(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = predictions.groupby(
        ["method", "model", "target_coverage"], dropna=False
    ).agg(
        rows=("covered", "size"),
        unique_groups=("group_id", "nunique"),
        coverage=("covered", "mean"),
        mean_width=("interval_width", "mean"),
        median_width=("interval_width", "median"),
        unbounded_rows=("interval_unbounded", "sum"),
        calibration_rows_mean=("calibration_rows", "mean"),
        calibration_groups_mean=("calibration_groups", "mean"),
        global_fallback_rows=("fallback_to_global", "sum"),
    ).reset_index()
    group_coverage = (
        predictions.groupby(
            ["method", "model", "target_coverage", "group_id"], dropna=False
        )["covered"]
        .all()
        .groupby(level=[0, 1, 2])
        .mean()
        .rename("group_all_rows_coverage")
        .reset_index()
    )
    grouped = grouped.merge(
        group_coverage,
        on=["method", "model", "target_coverage"],
        how="left",
        validate="one_to_one",
    )
    grouped["coverage_minus_target"] = grouped["coverage"] - grouped["target_coverage"]
    subgroup_frames = []
    price_bins = pd.qcut(
        predictions["actual_price"], q=5, duplicates="drop"
    ).astype(str)
    work = predictions.copy()
    work["actual_price_band"] = price_bins.to_numpy()
    for subgroup, column in (
        ("actual_price_band", "actual_price_band"),
        ("GPU", "gpu_model"),
        ("training_frequency_band", "training_gpu_frequency_band"),
    ):
        if column not in work:
            if subgroup == "training_frequency_band":
                work[column] = "not_available"
            else:
                work[column] = "Unknown"
        for (method, model, target, value), part in work.groupby(
            ["method", "model", "target_coverage", column], dropna=False
        ):
            group_coverage = part.groupby("group_id")["covered"].all().mean()
            subgroup_frames.append(
                {
                    "subgroup_type": subgroup,
                    "subgroup": str(value),
                    "method": method,
                    "model": model,
                    "target_coverage": target,
                    "rows": len(part),
                    "groups": int(part["group_id"].nunique()),
                    "row_coverage": float(part["covered"].mean()),
                    "group_all_rows_coverage": float(group_coverage),
                    "mean_interval_width": float(part["interval_width"].mean()),
                    "coverage_minus_target": float(part["covered"].mean() - target),
                    "sparse_group_warning": bool(part["group_id"].nunique() < 10),
                }
            )
    return grouped, pd.DataFrame(subgroup_frames)


def make_figures(summary: pd.DataFrame, subgroup: pd.DataFrame, directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    figures = []
    focus = summary[summary["model"] == "Ensemble"]
    fig, axis = plt.subplots(figsize=(11, 6))
    for method, part in focus.groupby("method"):
        axis.plot(part["target_coverage"] * 100, part["coverage"] * 100, marker="o", label=method)
    axis.plot([75, 100], [75, 100], "k--", label="Ideal target")
    axis.set(title="Observed OOF Fold Coverage (Ensemble)", xlabel="Target coverage (%)", ylabel="Observed row coverage (%)")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    path = directory / "uncertainty_coverage.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)

    fig, axis = plt.subplots(figsize=(11, 6))
    for method, part in focus.groupby("method"):
        axis.plot(part["target_coverage"] * 100, part["mean_width"], marker="o", label=method)
    axis.set(title="Mean Prediction Interval Width (Ensemble)", xlabel="Target coverage (%)", ylabel="Width (source price units unconfirmed)")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    path = directory / "uncertainty_width.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)

    price = subgroup[
        (subgroup["subgroup_type"] == "actual_price_band")
        & (subgroup["model"] == "Ensemble")
        & (subgroup["target_coverage"] == 0.90)
    ]
    fig, axis = plt.subplots(figsize=(12, 6))
    for method, part in price.groupby("method"):
        part = part.sort_values("subgroup")
        axis.plot(part["subgroup"], part["row_coverage"] * 100, marker="o", label=method)
    axis.set(title="90% Target Interval Coverage by Actual-price Band (Ensemble)", xlabel="Actual-price quantile band", ylabel="Observed row coverage (%)")
    axis.tick_params(axis="x", rotation=25)
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    path = directory / "uncertainty_price_band_coverage.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)
    return figures


def run(smoke_test: bool = False) -> dict:
    context = load_context()
    oof = validate_oof(context)
    started = time.perf_counter()
    before = locked_hashes()
    config = {
        "target_coverages": TARGET_COVERAGES,
        "empirical_methods": [
            "A_global_calibration_residual",
            "B_predicted_price_band",
            "C_relative_residual",
        ],
        "final_model_reference": "A_full_OOF_descriptive_only",
        "conformal": "nested GroupShuffleSplit inside each external GroupKFold training partition",
        "nested_model_training_group_share": 0.80,
        "calibration_group_split_seed": "4200 + outer fold number",
        "group_score": "max calibration absolute residual per product group",
        "calibration_gaming_only": True,
        "minimum_predicted_price_bin_rows": MIN_BIN_ROWS,
        "minimum_predicted_price_bin_groups": MIN_BIN_GROUPS,
        "folds": 1 if smoke_test else 5,
        "oof_sha256": sha256_file(OOF_PATH),
        "residual_metadata_sha256": sha256_file(RESIDUAL_METADATA),
    }
    if smoke_test:
        smoke_dir = smoke_directory(STAGE, SCRIPT_PATH)
        outputs = [smoke_dir / "predictions.csv", smoke_dir / "metadata.json"]
        metadata_path = outputs[1]
    else:
        outputs = OUTPUTS
        metadata_path = METADATA_PATH
    run_fingerprint, meta = create_stage_metadata(
        metadata_path, outputs, STAGE, config, SCRIPT_PATH
    )
    # OOF files and their producing metadata are separate fingerprinted inputs.
    meta["oof_input_sha256"] = sha256_file(OOF_PATH)
    meta["residual_metadata_sha256"] = sha256_file(RESIDUAL_METADATA)
    meta["integrity_before"] = before
    checkpoint_dir = RESULTS_DIR / ".overnight_checkpoints" / STAGE / run_fingerprint
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    try:
        prediction_parts, calibration_parts = [], [compute_full_oof_reference(oof)]
        fold_split_details = []
        fold_limit = 1 if smoke_test else 5
        levels = config["target_coverages"]
        for fold in context["folds"][:fold_limit]:
            pred_checkpoint = checkpoint_dir / f"fold_{fold['fold']}_predictions.csv"
            cal_checkpoint = checkpoint_dir / f"fold_{fold['fold']}_calibration.csv"
            split_path = checkpoint_dir / f"fold_{fold['fold']}_split.json"
            if (
                pred_checkpoint.exists()
                and cal_checkpoint.exists()
                and split_path.exists()
            ):
                prediction_parts.append(pd.read_csv(pred_checkpoint, encoding="utf-8-sig"))
                calibration_parts.append(pd.read_csv(cal_checkpoint, encoding="utf-8-sig"))
                fold_split_details.append(
                    json.loads(split_path.read_text(encoding="utf-8-sig"))
                )
                print(f"[uncertainty] Fold {fold['fold']} 체크포인트 재사용", flush=True)
                continue
            calibration_frame, valid_frame, split_info = fit_nested_fold(
                context, fold
            )
            fold_split_details.append(split_info)
            fold_predictions, fold_calibration = [], []
            for coverage in levels:
                print(
                    f"[uncertainty] Fold {fold['fold']}, target coverage {coverage:.0%}",
                    flush=True,
                )
                interval_rows, calibration_rows = compute_nested_interval_methods(
                    int(fold["fold"]),
                    calibration_frame,
                    valid_frame,
                    coverage,
                )
                fold_predictions.extend(interval_rows)
                fold_calibration.extend(calibration_rows)
            pred_frame = pd.DataFrame(fold_predictions)
            cal_frame = pd.DataFrame(fold_calibration)
            write_csv(pred_checkpoint, pred_frame)
            write_csv(cal_checkpoint, cal_frame)
            write_json(
                checkpoint_dir / f"fold_{fold['fold']}_split.json",
                split_info,
            )
            prediction_parts.append(pred_frame)
            calibration_parts.append(cal_frame)
        predictions = pd.concat(prediction_parts, ignore_index=True)
        # Attach outer-fold input features and training-only GPU counts for subgroup summaries.
        row_features = oof[
            ["development_row", "gpu_model", "fold"]
        ].copy()
        predictions = predictions.merge(
            row_features, on=["development_row", "fold"], how="left", validate="many_to_one"
        )
        frequency = {}
        for fold in context["folds"]:
            train_indices = np.asarray(fold["train_indices"], dtype=int)
            train_gpu_counts = (
                context["features"].iloc[train_indices]["gpu_model"]
                .fillna("Unknown").astype(str).value_counts()
            )
            for index in fold["gaming_validation_indices"]:
                gpu = str(context["features"].iloc[index]["gpu_model"])
                frequency[int(index)] = int(train_gpu_counts.get(gpu, 0))
        predictions["training_gpu_frequency"] = predictions["development_row"].astype(int).map(frequency)
        predictions["training_gpu_frequency_band"] = pd.cut(
            predictions["training_gpu_frequency"],
            bins=[-1, 0, 4, 9, 19, np.inf],
            labels=["0", "1-4", "5-9", "10-19", "20+"],
        ).astype(str)
        summary, subgroup = summarize_predictions(predictions)
        calibration = pd.concat(calibration_parts, ignore_index=True)
        meta["fold_group_split_details"] = fold_split_details
        if smoke_test:
            write_csv(outputs[0], predictions)
            write_csv(smoke_dir / "coverage_smoke.csv", summary)
            write_json(
                smoke_dir / "smoke_report.json",
                {
                    "status": "passed",
                    "prediction_rows": len(predictions),
                    "calibration_rows": len(calibration),
                    "strict_group_split_checked": True,
                    "formal_outputs_untouched": True,
                },
            )
            make_figures(summary, subgroup, smoke_dir / "figures")
        else:
            write_csv(OUTPUTS[0], predictions)
            write_csv(OUTPUTS[1], summary)
            write_csv(OUTPUTS[2], subgroup)
            write_csv(OUTPUTS[3], calibration)
            figures = make_figures(summary, subgroup, RESULTS_DIR / "figures" / STAGE)
            report = [
                "STEP 12-6 예측 불확실성 분석 보고서",
                "=" * 48,
                "A-C와 D는 각 외부 Fold 학습 그룹 안에서 모델 학습 그룹과 gaming calibration 그룹을 따로 분리해 평가했습니다.",
                "따라서 A-C calibration target은 해당 Fold 모델 fitting에 포함되지 않습니다.",
                "각 Fold의 임시 보정 모델은 외부 학습 그룹의 80%로 fit했으며, 나머지 20% 그룹 중 gaming 행만 calibration 점수 계산에 사용했습니다. 저장된 최종 모델을 재학습하거나 교체하지 않았습니다.",
                "A nested global residual은 D_row와 score가 같으며, 행 단위 교환가능성이 있으면 같은 split-conformal 기준입니다.",
                "B는 calibration 예측 가격 구간 내 잔차를 사용한 경험적 조건부 범위이며 희소 bin은 전체 calibration 잔차로 fallback합니다.",
                "C는 예측 가격 절댓값으로 정규화한 잔차 score를 사용합니다. 그룹 내 의존성 때문에 행 단위 coverage 보장은 단정하지 않습니다.",
                "추가로 전체 OOF 절대잔차 분위수는 저장된 최종 모델에 대한 참고 범위만 제공합니다. 같은 OOF 잔차로 coverage를 계산한 값은 독립 검증이 아닙니다.",
                "외부 검증 그룹은 각 모델 fitting 및 calibration에서 모두 제외했습니다. calibration 자체는 gaming 행만 점수화했습니다.",
                "D_row는 유한표본 순위 ceil((n+1)*coverage) 사용; rank>n이면 무한 구간으로 기록했습니다.",
                "D_group은 calibration 제품 그룹별 최대 절대 잔차를 score로 사용합니다. 그룹 교환가능성이 필요하며 행 단위 보장을 주장하지 않습니다.",
                "행 coverage와 그룹 내 모든 행을 포함한 group coverage를 별도 보고합니다.",
                "B의 예측가격 구간은 bin마다 최소 30행과 10개 그룹을 요구하며 부족하면 global calibration reference로 fallback합니다.",
                "coverage는 OOF 평가 결과이며 독립 시험 데이터 평가는 하지 않았습니다. 최종 모델 단독으로 엄밀한 conformal 보장을 주장하지 않습니다.",
                "통화 단위는 확인되지 않았으며 서비스에는 통합하지 않았습니다.",
                f"OOF prediction interval 행 수: {len(predictions)}",
                "상세 결과의 covered=False 행이 해당 방법/목표 수준의 구간 밖 사례입니다.",
            ]
            ensemble_summary = summary[summary["model"] == "Ensemble"]
            report.extend(
                (
                    f"- {row.method}, target={row.target_coverage:.0%}: "
                    f"row coverage={row.coverage:.3%}; "
                    f"group all-row coverage={row.group_all_rows_coverage:.3%}; "
                    f"mean width={row.mean_width:.4g}"
                )
                for row in ensemble_summary.itertuples(index=False)
            )
            write_text(OUTPUTS[4], "\n".join(report) + "\n")
            meta["figures"] = [
                str(path.relative_to(PROJECT_ROOT)) for path in figures
            ]
            meta["oof_rows"] = len(oof)
            meta["interval_rows"] = len(predictions)
            meta["calibration_rows"] = len(calibration)
        mark_completed(metadata_path, meta, started)
        print(f"[uncertainty] 완료: {len(predictions)} interval rows", flush=True)
        return meta
    except BaseException as error:
        mark_failed(metadata_path, meta, error)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    run(smoke_test=args.smoke_test)


if __name__ == "__main__":
    main()
