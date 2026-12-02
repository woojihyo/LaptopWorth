"""STEP 12-5: 확정 하이퍼파라미터를 고정한 특성 제거 교차검증."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research_common import (
    CPU_COLUMNS,
    DISPLAY_COLUMNS,
    FEATURE_COLUMNS,
    GPU_COLUMNS,
    PROJECT_ROOT,
    RESULTS_DIR,
    STORAGE_COLUMNS,
    build_models,
    create_stage_metadata,
    load_context,
    locked_hashes,
    mark_completed,
    mark_failed,
    metrics,
    sha256_file,
    smoke_directory,
    write_csv,
    write_json,
    write_text,
)


SCRIPT_PATH = Path(__file__).resolve()
STAGE = "ablation"
OUTPUTS = [
    RESULTS_DIR / "ablation_raw.csv",
    RESULTS_DIR / "ablation_summary.csv",
    RESULTS_DIR / "ablation_fold_comparison.csv",
    RESULTS_DIR / "ablation_report.txt",
    RESULTS_DIR / "figures" / STAGE / "ablation_metric_change.png",
]
METADATA_PATH = RESULTS_DIR / "ablation_metadata.json"


def build_conditions() -> list[tuple[str, list[str], str]]:
    conditions = [
        ("baseline_16_features", FEATURE_COLUMNS.copy(), "기준선"),
        ("remove_CPU_all", [c for c in FEATURE_COLUMNS if c not in CPU_COLUMNS], "CPU 특성 전체 제거"),
        ("remove_GPU_all", [c for c in FEATURE_COLUMNS if c not in GPU_COLUMNS], "GPU 특성 전체 제거"),
        ("remove_RAM", [c for c in FEATURE_COLUMNS if c != "RAM"], "RAM 제거"),
        ("remove_storage", [c for c in FEATURE_COLUMNS if c not in STORAGE_COLUMNS], "저장장치 특성 제거"),
        ("remove_display", [c for c in FEATURE_COLUMNS if c not in DISPLAY_COLUMNS], "디스플레이 특성 제거"),
        ("remove_Brand", [c for c in FEATURE_COLUMNS if c != "Brand"], "Brand 제거"),
        ("remove_Model", [c for c in FEATURE_COLUMNS if c != "Model"], "Model 제거"),
        ("remove_Brand_Model", [c for c in FEATURE_COLUMNS if c not in {"Brand", "Model"}], "Brand와 Model 제거"),
        ("remove_Status", [c for c in FEATURE_COLUMNS if c != "Status"], "Status 제거"),
        ("remove_is_gaming", [c for c in FEATURE_COLUMNS if c != "is_gaming"], "is_gaming 제거"),
        ("remove_CPU_GPU", [c for c in FEATURE_COLUMNS if c not in set(CPU_COLUMNS + GPU_COLUMNS)], "CPU와 GPU 특성 제거"),
        ("remove_CPU_GPU_RAM", [c for c in FEATURE_COLUMNS if c not in set(CPU_COLUMNS + GPU_COLUMNS + ["RAM"])], "CPU, GPU, RAM 제거"),
        ("CPU_model_only", [c for c in FEATURE_COLUMNS if c not in set(CPU_COLUMNS) or c == "cpu_model"], "CPU model만 유지"),
        ("GPU_model_only", [c for c in FEATURE_COLUMNS if c not in set(GPU_COLUMNS) or c == "gpu_model"], "GPU model만 유지"),
        ("core_hardware_only", ["cpu_model", "gpu_model", "RAM"], "CPU model, GPU model, RAM만 사용"),
        ("core_hardware_plus_storage", ["cpu_model", "gpu_model", "RAM", *STORAGE_COLUMNS], "핵심 하드웨어와 저장장치만 사용"),
    ]
    for name, columns, _ in conditions:
        if not columns or len(columns) != len(set(columns)):
            raise ValueError(f"특성 제거 조건이 잘못되었습니다: {name}")
    return conditions


def fit_condition(context: dict, fold: dict, features: list[str], strategy: str) -> list[dict]:
    train_indices = np.asarray(fold["train_indices"], dtype=int)
    validation_indices = np.asarray(fold["gaming_validation_indices"], dtype=int)
    if strategy == "B":
        train_indices = train_indices[context["gaming"][train_indices]]
    training_groups = set(context["groups"][train_indices])
    validation_groups = set(context["groups"][validation_indices])
    if training_groups & validation_groups:
        raise ValueError("ablation 학습 및 검증 그룹이 겹칩니다.")
    fitted = {}
    predictions = {}
    times = {}
    for model_name, pipeline in build_models(features).items():
        started = time.perf_counter()
        pipeline.fit(
            context["features"].iloc[train_indices][features],
            context["target"].iloc[train_indices],
        )
        times[model_name] = time.perf_counter() - started
        fitted[model_name] = pipeline
        predictions[model_name] = pipeline.predict(
            context["features"].iloc[validation_indices][features]
        )
        if not np.isfinite(predictions[model_name]).all():
            raise ValueError(f"{model_name} ablation 예측에 비유한 값이 있습니다.")
    predictions["Ensemble"] = (
        0.5 * predictions["Ridge"] + 0.5 * predictions["Gradient Boosting"]
    )
    times["Ensemble"] = times["Ridge"] + times["Gradient Boosting"]
    actual = context["target"].iloc[validation_indices].to_numpy(dtype=float)
    rows = []
    for model_name, prediction in predictions.items():
        score = metrics(actual, prediction)
        rows.append(
            {
                "condition": "",
                "strategy": strategy,
                "fold": int(fold["fold"]),
                "model": model_name,
                "feature_count": len(features),
                "features": "|".join(features),
                "train_rows": len(train_indices),
                "train_groups": len(training_groups),
                "validation_rows": len(validation_indices),
                "r2": score["r2"],
                "r2_defined": score["r2_defined"],
                "mae": score["mae"],
                "rmse": score["rmse"],
                "fit_seconds": times[model_name],
            }
        )
    return rows


def compare_to_baseline(raw: pd.DataFrame) -> pd.DataFrame:
    baseline = raw[raw["condition"] == "baseline_16_features"].set_index(
        ["strategy", "fold", "model"]
    )
    rows = []
    for _, row in raw[raw["condition"] != "baseline_16_features"].iterrows():
        key = (row["strategy"], row["fold"], row["model"])
        if key not in baseline.index:
            raise ValueError(f"같은 Fold 기준선이 없습니다: {key}")
        base = baseline.loc[key]
        rows.append(
            {
                "condition": row["condition"],
                "strategy": row["strategy"],
                "fold": int(row["fold"]),
                "model": row["model"],
                "baseline_r2": base["r2"],
                "ablation_r2": row["r2"],
                "delta_r2": row["r2"] - base["r2"],
                "baseline_mae": base["mae"],
                "ablation_mae": row["mae"],
                "delta_mae": row["mae"] - base["mae"],
                "baseline_rmse": base["rmse"],
                "ablation_rmse": row["rmse"],
                "delta_rmse": row["rmse"] - base["rmse"],
                "feature_count": row["feature_count"],
            }
        )
    return pd.DataFrame(rows)


def make_summary(raw: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    metrics_summary = raw.groupby(["condition", "strategy", "model"], dropna=False).agg(
        folds=("fold", "nunique"),
        feature_count=("feature_count", "first"),
        r2_mean=("r2", "mean"),
        r2_std=("r2", "std"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
        rmse_mean=("rmse", "mean"),
        rmse_std=("rmse", "std"),
        fit_seconds_mean=("fit_seconds", "mean"),
    ).reset_index()
    delta = comparison.groupby(["condition", "strategy", "model"], dropna=False).agg(
        delta_r2_mean=("delta_r2", "mean"),
        delta_r2_std=("delta_r2", "std"),
        delta_mae_mean=("delta_mae", "mean"),
        delta_mae_std=("delta_mae", "std"),
        delta_rmse_mean=("delta_rmse", "mean"),
        delta_rmse_std=("delta_rmse", "std"),
    ).reset_index()
    return metrics_summary.merge(delta, on=["condition", "strategy", "model"], how="left")


def compare_importance(summary: pd.DataFrame) -> dict:
    ridge_path = RESULTS_DIR / "ridge_feature_summary.csv"
    gb_path = RESULTS_DIR / "gradient_boosting_feature_summary.csv"
    output = {"available": False, "note": "", "group_comparison": []}
    if not ridge_path.is_file() or not gb_path.is_file():
        output["note"] = "기존 중요도 집계 파일을 찾지 못해 순위 비교를 생략했습니다."
        return output
    ridge = pd.read_csv(ridge_path, encoding="utf-8-sig")
    gradient = pd.read_csv(gb_path, encoding="utf-8-sig")
    ridge_group = (
        ridge.groupby("feature_group")["coefficient_abs_sum"]
        .sum()
        .to_dict()
    )
    gb_original = gradient[
        gradient["aggregation_level"] == "original_input_feature"
    ]
    gb_group = gb_original.groupby("feature_group")["importance_sum"].sum().to_dict()
    group_condition = {
        "CPU": "remove_CPU_all",
        "GPU": "remove_GPU_all",
        "RAM": "remove_RAM",
        "Storage": "remove_storage",
        "Display": "remove_display",
        "Brand": "remove_Brand",
        "Model": "remove_Model",
        "Status": "remove_Status",
        "Gaming": "remove_is_gaming",
    }
    component_rows = summary[
        (summary["strategy"] == "A")
        & summary["condition"].isin(group_condition.values())
        & summary["model"].isin(["Ridge", "Gradient Boosting", "Ensemble"])
    ]
    for group, condition in group_condition.items():
        match = component_rows[component_rows["condition"] == condition]
        for model in ("Ridge", "Gradient Boosting", "Ensemble"):
            model_row = match[match["model"] == model]
            output["group_comparison"].append(
                {
                    "feature_group": group,
                    "condition": condition,
                    "model": model,
                    "ablation_delta_r2": (
                        float(model_row["delta_r2_mean"].iloc[0])
                        if not model_row.empty else None
                    ),
                    "ridge_abs_coefficient_sum": ridge_group.get(group),
                    "gradient_boosting_impurity_sum": gb_group.get(group),
                }
            )
    output["available"] = True
    output["ridge_columns"] = ridge.columns.tolist()
    output["gradient_boosting_columns"] = gradient.columns.tolist()
    output["ablation_conditions"] = summary["condition"].nunique()
    output["feature_group_comparison"] = output["group_comparison"]
    output["interpretation"] = (
        "중요도는 제거 실험의 대체물이 아니며, 서로 다른 모델/요약 지표를 직접 동일시하지 않습니다."
    )
    return output


def plot_results(comparison: pd.DataFrame, path: Path) -> None:
    ensemble = comparison[
        (comparison["model"] == "Ensemble") & (comparison["strategy"] == "A")
    ]
    grouped = ensemble.groupby("condition")["delta_r2"].agg(["mean", "std"]).sort_values("mean")
    fig, axis = plt.subplots(figsize=(11, 7))
    y = np.arange(len(grouped))
    axis.errorbar(grouped["mean"], y, xerr=grouped["std"].fillna(0), fmt="o", capsize=3)
    axis.axvline(0, color="black", linewidth=1)
    axis.set_yticks(y, grouped.index)
    axis.set(
        title="Ensemble R² Change After Feature Ablation (Strategy A)",
        xlabel="Ablation R² - 16-feature baseline R²",
        ylabel="Ablation condition",
    )
    axis.grid(axis="x", alpha=0.25)
    fig.text(0.01, 0.01, "Error bars show fold-to-fold standard deviation; not confidence intervals.", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run(smoke_test: bool = False) -> dict:
    context = load_context()
    started = time.perf_counter()
    before = locked_hashes()
    conditions = build_conditions()
    config = {
        "conditions": [(name, features) for name, features, _ in conditions],
        "strategy": "A",
        "extra_strategy_B": ["baseline_16_features", "remove_is_gaming"],
        "folds": 1 if smoke_test else 5,
        "parameters_fixed": True,
        "feature_importance_sha256": {
            str(path.relative_to(PROJECT_ROOT)): (
                sha256_file(path) if path.is_file() else None
            )
            for path in (
                RESULTS_DIR / "ridge_feature_summary.csv",
                RESULTS_DIR / "gradient_boosting_feature_summary.csv",
            )
        },
    }
    if smoke_test:
        smoke_dir = smoke_directory(STAGE, SCRIPT_PATH)
        output_paths = [smoke_dir / "ablation_smoke.csv", smoke_dir / "metadata.json"]
        metadata_path = smoke_dir / "metadata.json"
    else:
        output_paths = OUTPUTS
        metadata_path = METADATA_PATH
    run_fingerprint, meta = create_stage_metadata(
        metadata_path, output_paths, STAGE, config, SCRIPT_PATH
    )
    meta["integrity_before"] = before
    checkpoint_dir = RESULTS_DIR / ".overnight_checkpoints" / STAGE / run_fingerprint
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    try:
        raw_parts = []
        fold_limit = 1 if smoke_test else 5
        for fold in context["folds"][:fold_limit]:
            checkpoint = checkpoint_dir / f"fold_{fold['fold']}.csv"
            if checkpoint.exists():
                saved = pd.read_csv(checkpoint, encoding="utf-8-sig")
                if saved.empty or int(saved["fold"].iloc[0]) != int(fold["fold"]):
                    raise ValueError(f"Fold {fold['fold']} checkpoint invalid")
                raw_parts.append(saved)
                print(f"[ablation] Fold {fold['fold']} 체크포인트 재사용", flush=True)
                continue
            fold_rows = []
            selected_conditions = conditions
            if smoke_test:
                selected_conditions = [
                    conditions[0], conditions[1], conditions[10], conditions[15]
                ]
            for name, feature_columns, _ in selected_conditions:
                print(
                    f"[ablation] Fold {fold['fold']}, {name} "
                    f"({len(feature_columns)} features)",
                    flush=True,
                )
                for row in fit_condition(context, fold, feature_columns, "A"):
                    row["condition"] = name
                    fold_rows.append(row)
            if not smoke_test:
                for name, strategy in (
                    ("baseline_16_features", "B"),
                    ("remove_is_gaming", "B"),
                ):
                    features = (
                        FEATURE_COLUMNS
                        if name == "baseline_16_features"
                        else [c for c in FEATURE_COLUMNS if c != "is_gaming"]
                    )
                    for row in fit_condition(context, fold, list(features), strategy):
                        row["condition"] = name
                        fold_rows.append(row)
            fold_frame = pd.DataFrame(fold_rows)
            write_csv(checkpoint, fold_frame)
            raw_parts.append(fold_frame)
        raw = pd.concat(raw_parts, ignore_index=True)
        comparison = compare_to_baseline(raw)
        summary = make_summary(raw, comparison)
        importance_comparison = compare_importance(summary)
        if smoke_test:
            write_csv(output_paths[0], raw)
            write_json(
                smoke_dir / "smoke_report.json",
                {
                    "status": "passed",
                    "raw_rows": len(raw),
                    "comparison_rows": len(comparison),
                    "formal_outputs_untouched": True,
                },
            )
        else:
            write_csv(OUTPUTS[0], raw)
            write_csv(OUTPUTS[1], summary)
            write_csv(OUTPUTS[2], comparison)
            plot_results(comparison, OUTPUTS[4])
            report = [
                "STEP 12-5 특성 제거 실험 보고서",
                "=" * 48,
                "기준선은 기존 16개 특성입니다. 제거 시 Pipeline에서 해당 열을 실제로 제외했습니다.",
                "기존 GroupKFold 5개와 전략 A를 사용했습니다. Ridge/GB 파라미터 및 앙상블 50:50 고정.",
                "각 Fold의 delta는 ablation - 기준선입니다. R² 음수/MAE·RMSE 양수는 성능 악화를 뜻합니다.",
                "평균과 표준편차는 Fold 간 기술 통계이며 신뢰구간이 아닙니다.",
                "전략 B에서 is_gaming은 모든 학습/검증 입력에서 상수(True)이며 제거 효과를 별도로 비교했습니다.",
                "특성 제거 결과는 관찰적 성능 차이이며 인과적 효과로 해석하지 않습니다.",
                "기존 최종 모델을 수정하거나 대체 모델을 선택하지 않았습니다.",
                f"기준선과 비교된 행: {len(comparison)}",
                f"특성 중요도 파일 비교: {importance_comparison}",
                "주요 앙상블 전략 A 제거 효과 (Fold 평균 delta R²):",
            ]
            ranked = (
                comparison[
                    (comparison["model"] == "Ensemble")
                    & (comparison["strategy"] == "A")
                ]
                .groupby("condition")["delta_r2"]
                .mean()
                .sort_values()
            )
            report.extend(f"- {name}: {value:.6f}" for name, value in ranked.items())
            write_text(OUTPUTS[3], "\n".join(report) + "\n")
            meta["importance_comparison"] = importance_comparison
            meta["figures"] = [str(OUTPUTS[4].relative_to(PROJECT_ROOT))]
        meta["raw_rows"] = len(raw)
        meta["comparison_rows"] = len(comparison)
        mark_completed(metadata_path, meta, started)
        print(f"[ablation] 완료: {len(raw)} 성능 행", flush=True)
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
