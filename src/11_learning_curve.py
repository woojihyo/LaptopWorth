"""STEP 12-4: 개발 데이터 그룹 기반 학습 곡선 분석."""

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
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    RESULTS_DIR,
    build_models,
    create_stage_metadata,
    load_context,
    locked_hashes,
    mark_completed,
    mark_failed,
    metrics,
    smoke_directory,
    write_csv,
    write_json,
    write_text,
)


SCRIPT_PATH = Path(__file__).resolve()
STAGE = "learning_curve"
FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
REPEAT_SEEDS = [42, 31415, 27182]
OUTPUTS = [
    RESULTS_DIR / "learning_curve_raw.csv",
    RESULTS_DIR / "learning_curve_summary.csv",
    RESULTS_DIR / "learning_curve_report.txt",
    RESULTS_DIR / "figures" / STAGE / "learning_curve_metrics.png",
    RESULTS_DIR / "figures" / STAGE / "learning_curve_fit_time.png",
]
METADATA_PATH = RESULTS_DIR / "learning_curve_metadata.json"


def choose_training_rows(
    train_indices: np.ndarray,
    gaming: np.ndarray,
    groups: np.ndarray,
    fraction: float,
    seed: int,
    strategy: str,
) -> tuple[np.ndarray, int]:
    eligible = train_indices if strategy == "A" else train_indices[gaming[train_indices]]
    eligible_groups = np.unique(groups[eligible])
    count = max(1, int(np.ceil(len(eligible_groups) * fraction)))
    if fraction == 1.0:
        selected_groups = eligible_groups
    else:
        rng = np.random.default_rng(seed)
        selected_groups = rng.permutation(eligible_groups)[:count]
    chosen = eligible[np.isin(groups[eligible], selected_groups)]
    return chosen, len(np.unique(groups[chosen]))


def evaluate_one(
    context: dict,
    fold: dict,
    fraction: float,
    repeat_seed: int,
    repeat_index: int,
    strategy: str,
) -> list[dict]:
    train_indices = np.asarray(fold["train_indices"], dtype=int)
    validation_indices = np.asarray(fold["gaming_validation_indices"], dtype=int)
    groups = context["groups"]
    gaming = context["gaming"]
    train_groups = set(groups[train_indices])
    validation_groups = set(groups[validation_indices])
    if train_groups & validation_groups:
        raise ValueError(f"Fold {fold['fold']} 학습·검증 그룹이 겹칩니다.")

    seed = repeat_seed + int(fold["fold"]) * 100_000 + int(round(fraction * 1000))
    selected, selected_group_count = choose_training_rows(
        train_indices, gaming, groups, fraction, seed, strategy
    )
    train_gaming_indices = selected[gaming[selected]]
    if len(selected) == 0:
        raise ValueError("학습 그룹 부분집합이 비었습니다.")
    if set(groups[selected]) & validation_groups:
        raise ValueError("그룹 선택 후 검증 그룹이 학습에 유입되었습니다.")

    models = build_models(FEATURE_COLUMNS)
    fitted = {}
    predictions = {}
    fitting_times = {}
    for name, pipeline in models.items():
        started = time.perf_counter()
        pipeline.fit(
            context["features"].iloc[selected],
            context["target"].iloc[selected],
        )
        fitting_times[name] = time.perf_counter() - started
        fitted[name] = pipeline
        predictions[name] = pipeline.predict(
            context["features"].iloc[validation_indices]
        )
        if not np.isfinite(predictions[name]).all():
            raise ValueError(f"{name}에서 유한하지 않은 예측값이 발생했습니다.")

    ensemble_prediction = (
        0.5 * predictions["Ridge"] + 0.5 * predictions["Gradient Boosting"]
    )
    predictions["Ensemble"] = ensemble_prediction
    fitting_times["Ensemble"] = fitting_times["Ridge"] + fitting_times["Gradient Boosting"]
    training_predictions = {
        name: model.predict(context["features"].iloc[train_gaming_indices])
        for name, model in fitted.items()
    } if len(train_gaming_indices) else {}
    if training_predictions:
        training_predictions["Ensemble"] = (
            0.5 * training_predictions["Ridge"]
            + 0.5 * training_predictions["Gradient Boosting"]
        )
    rows = []
    actual_validation = context["target"].iloc[validation_indices].to_numpy(dtype=float)
    for model_name, prediction in predictions.items():
        train_prediction = training_predictions.get(model_name)
        train_metrics = (
            metrics(
                context["target"].iloc[train_gaming_indices].to_numpy(dtype=float),
                train_prediction,
            )
            if train_prediction is not None
            else {"r2": None, "r2_defined": False, "mae": None, "rmse": None}
        )
        validation_metrics = metrics(actual_validation, prediction)
        rows.append(
            {
                "fold": int(fold["fold"]),
                "strategy": strategy,
                "training_group_fraction": fraction,
                "repeat": repeat_index,
                "repeat_seed": repeat_seed,
                "sampling_seed": seed,
                "model": model_name,
                "fit_rows": len(selected),
                "fit_unique_groups": selected_group_count,
                "training_gaming_rows": len(train_gaming_indices),
                "training_gaming_groups": int(
                    np.unique(groups[train_gaming_indices]).size
                ),
                "gaming_validation_rows": len(validation_indices),
                "training_r2": train_metrics["r2"],
                "training_r2_defined": train_metrics["r2_defined"],
                "training_mae": train_metrics["mae"],
                "training_rmse": train_metrics["rmse"],
                "validation_r2": validation_metrics["r2"],
                "validation_r2_defined": validation_metrics["r2_defined"],
                "validation_mae": validation_metrics["mae"],
                "validation_rmse": validation_metrics["rmse"],
                "fit_seconds": fitting_times[model_name],
                "notes": (
                    "100% data fit is run once because all three selections are identical."
                    if fraction == 1.0
                    else ""
                ),
            }
        )
    return rows


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    value_columns = [
        "fit_rows",
        "fit_unique_groups",
        "training_gaming_rows",
        "training_gaming_groups",
        "training_r2",
        "training_mae",
        "training_rmse",
        "validation_r2",
        "validation_mae",
        "validation_rmse",
        "fit_seconds",
    ]
    grouped = raw.groupby(
        ["fold", "strategy", "training_group_fraction", "model"],
        dropna=False,
        sort=True,
    )[value_columns].agg(["mean", "std", "count"])
    grouped.columns = [f"{column}_{stat}" for column, stat in grouped.columns]
    grouped = grouped.reset_index()
    grouped["repeat_count"] = raw.groupby(
        ["fold", "strategy", "training_group_fraction", "model"], dropna=False
    ).size().to_numpy()
    return grouped


def generate_figures(raw: pd.DataFrame, output_directory: Path) -> list[Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    output_paths = []
    colors = {"Ridge": "#1769aa", "Gradient Boosting": "#ef6c00", "Ensemble": "#2e7d32"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for strategy in ("A", "B"):
        for model in ("Ridge", "Gradient Boosting", "Ensemble"):
            subset = raw[(raw["strategy"] == strategy) & (raw["model"] == model)]
            summary = subset.groupby("training_group_fraction").agg(
                r2=("validation_r2", "mean"),
                r2_std=("validation_r2", "std"),
                mae=("validation_mae", "mean"),
                mae_std=("validation_mae", "std"),
            )
            label = f"{model} (Strategy {strategy})"
            x = summary.index.to_numpy(dtype=float) * 100
            axes[0].errorbar(
                x, summary["r2"], yerr=summary["r2_std"].fillna(0),
                marker="o", capsize=3, color=colors[model], linestyle="-" if strategy == "A" else "--",
                label=label,
            )
            axes[1].errorbar(
                x, summary["mae"], yerr=summary["mae_std"].fillna(0),
                marker="o", capsize=3, color=colors[model], linestyle="-" if strategy == "A" else "--",
                label=label,
            )
    axes[0].set(title="Gaming Validation R² vs Training Group Fraction", xlabel="Training groups selected (%)", ylabel="R²")
    axes[1].set(title="Gaming Validation MAE vs Training Group Fraction", xlabel="Training groups selected (%)", ylabel="MAE (source price units unconfirmed)")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    fig.suptitle("Error bars: standard deviation across folds and sampling repeats; not confidence intervals")
    fig.tight_layout()
    path = output_directory / "learning_curve_metrics.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    output_paths.append(path)

    fit_summary = raw.groupby(["training_group_fraction", "strategy", "model"])[
        "fit_seconds"
    ].agg(["mean", "std"]).reset_index()
    fig, axis = plt.subplots(figsize=(9, 5))
    for (strategy, model), subset in fit_summary.groupby(["strategy", "model"]):
        axis.errorbar(
            subset["training_group_fraction"] * 100,
            subset["mean"],
            yerr=subset["std"].fillna(0),
            marker="o",
            capsize=3,
            label=f"{model} (Strategy {strategy})",
        )
    axis.set(
        title="Model Fit Time vs Training Group Fraction",
        xlabel="Training groups selected (%)",
        ylabel="Fit time (seconds; mean ± SD across folds/repeats)",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    path = output_directory / "learning_curve_fit_time.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    output_paths.append(path)
    return output_paths


def run(smoke_test: bool = False) -> dict:
    context = load_context()
    started_at = time.perf_counter()
    before = locked_hashes()
    config = {
        "fractions": [0.1, 1.0] if smoke_test else FRACTIONS,
        "repeats_per_fraction": 1 if smoke_test else 3,
        "seeds": REPEAT_SEEDS,
        "folds": 1 if smoke_test else 5,
        "strategies": ["A", "B"],
        "models": ["Ridge", "Gradient Boosting", "Ensemble"],
        "100_percent_fit_once": True,
    }
    if smoke_test:
        smoke_dir = smoke_directory(STAGE, SCRIPT_PATH)
        output_paths = [
            smoke_dir / "learning_curve_smoke.csv",
            smoke_dir / "learning_curve_smoke.json",
        ]
        metadata_path = smoke_dir / "metadata.json"
    else:
        output_paths = OUTPUTS
        metadata_path = METADATA_PATH

    run_fingerprint, meta = create_stage_metadata(
        metadata_path, output_paths, STAGE, config, SCRIPT_PATH
    )
    meta["integrity_before"] = before
    checkpoint_dir = (
        RESULTS_DIR / ".overnight_checkpoints" / STAGE / run_fingerprint
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    try:
        raw_parts = []
        fold_limit = 1 if smoke_test else len(context["folds"])
        fractions = config["fractions"]
        repeats = [42] if smoke_test else REPEAT_SEEDS
        for fold in context["folds"][:fold_limit]:
            checkpoint = checkpoint_dir / f"fold_{fold['fold']}.csv"
            if checkpoint.exists():
                saved = pd.read_csv(checkpoint, encoding="utf-8-sig")
                if saved.empty or int(saved["fold"].iloc[0]) != int(fold["fold"]):
                    raise ValueError(f"Fold {fold['fold']} 체크포인트가 유효하지 않습니다.")
                raw_parts.append(saved)
                print(f"[learning curve] Fold {fold['fold']} 체크포인트 재사용", flush=True)
                continue
            fold_rows = []
            for fraction in fractions:
                # 100%에서는 subset이 seed와 무관하므로 동일 적합을 한 번만 수행합니다.
                seeds = [repeats[0]] if fraction == 1.0 else repeats
                for repeat_index, seed in enumerate(seeds, start=1):
                    for strategy in ("A", "B"):
                        print(
                            f"[learning curve] Fold {fold['fold']}, "
                            f"{fraction:.0%}, repeat {repeat_index}, strategy {strategy}",
                            flush=True,
                        )
                        fold_rows.extend(
                            evaluate_one(
                                context, fold, fraction, seed, repeat_index, strategy
                            )
                        )
            fold_frame = pd.DataFrame(fold_rows)
            write_csv(checkpoint, fold_frame)
            raw_parts.append(fold_frame)
        raw = pd.concat(raw_parts, ignore_index=True)
        summary = summarize(raw)
        report_lines = [
            "STEP 12-4 학습 곡선 분석",
            "=" * 48,
            f"실행 구분: {'소규모 검사' if smoke_test else '정식 분석'}",
            f"사용 데이터: 개발 데이터 {len(context['development'])}행, gaming {int(context['gaming'].sum())}행",
            f"Fold 수: {fold_limit}; GroupKFold 그룹 기준: 기존 03_baseline_models 재사용",
            "그룹 단위 부분집합 선택; 검증 그룹은 모든 부분집합에서 제외.",
            "100% 학습 비율은 세 seed에서 같은 행이므로 Fold·전략별 1회만 적합.",
            "전략 A는 Fold 학습 데이터 전체, B는 gaming 학습 데이터만 사용.",
            "학습 성능은 선택된 학습 부분집합 안의 gaming 행으로 계산.",
            "오차 막대는 Fold 및 부분집합 반복 간 표준편차이며 신뢰구간이 아닙니다.",
            "학습 곡선을 근거로 최종 모델을 변경하지 않습니다.",
            f"기록된 성능 행: {len(raw)}",
        ]
        if not raw.empty:
            for strategy in raw["strategy"].unique():
                selected = raw[
                    (raw["strategy"] == strategy)
                    & (raw["model"] == "Ensemble")
                    & (raw["training_group_fraction"] == raw["training_group_fraction"].max())
                ]
                if not selected.empty:
                    report_lines.append(
                        f"전략 {strategy} 100% ensemble validation R² 평균: "
                        f"{selected['validation_r2'].mean():.6f}"
                    )

        if smoke_test:
            write_csv(output_paths[0], raw)
            write_json(
                output_paths[1],
                {
                    "status": "passed",
                    "run_fingerprint": run_fingerprint,
                    "raw_rows": len(raw),
                    "all_prediction_values_finite": True,
                    "outputs_are_smoke_only": True,
                },
            )
            generate_figures(raw, smoke_dir / "figures")
        else:
            write_csv(OUTPUTS[0], raw)
            write_csv(OUTPUTS[1], summary)
            write_text(OUTPUTS[2], "\n".join(report_lines) + "\n")
            figure_paths = generate_figures(raw, RESULTS_DIR / "figures" / STAGE)
            meta["figures"] = [
                str(path.relative_to(PROJECT_ROOT)) for path in figure_paths
            ]
        meta["raw_rows"] = len(raw)
        meta["summary_rows"] = len(summary)
        meta["run_fingerprint"] = run_fingerprint
        mark_completed(metadata_path, meta, started_at)
        print(f"[learning curve] 완료: {len(raw)}행", flush=True)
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
