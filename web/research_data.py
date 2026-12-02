"""Read-only, allow-listed aggregate research results for the research page."""

from __future__ import annotations

import html
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
AGGREGATE_CSV_ALLOWLIST = {
    "baseline_model_comparison.csv",
    "ensemble_comparison.csv",
    "grouped_permutation_importance_summary.csv",
    "residual_price_bin_metrics.csv",
    "learning_curve_summary.csv",
    "ablation_summary.csv",
    "unsupervised_cluster_profiles.csv",
    "unsupervised_pca_summary.csv",
    "unsupervised_anomaly_summary.csv",
    "nested_cv_results.csv",
}
AGGREGATE_JSON_ALLOWLIST = {"final_evaluation.json"}
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


def _read_csv(filename: str) -> pd.DataFrame:
    if filename not in AGGREGATE_CSV_ALLOWLIST:
        raise ValueError("허용되지 않은 연구 결과 파일입니다.")
    path = RESULTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError("필수 집계 연구 결과가 준비되지 않았습니다.")
    return pd.read_csv(path, encoding="utf-8-sig")


def _read_json(filename: str) -> dict:
    if filename not in AGGREGATE_JSON_ALLOWLIST:
        raise ValueError("허용되지 않은 연구 결과 파일입니다.")
    path = RESULTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError("검증된 집계 평가 결과가 준비되지 않았습니다.")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("집계 평가 결과 형식이 올바르지 않습니다.")
    return value


def _read_model_metadata() -> dict:
    if not MODEL_METADATA_PATH.is_file():
        raise FileNotFoundError("기존 모델 요약 정보가 준비되지 않았습니다.")
    value = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or not isinstance(value.get("parameters"), dict):
        raise ValueError("모델 요약 정보의 형식이 올바르지 않습니다.")
    return value


def _number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _format_chart_value(value: float, unit: str) -> str:
    if unit == "€*":
        sign = "−" if value < 0 else ""
        return f"{sign}€{abs(value):,.2f}*"
    return f"{value:.4g}{unit}"


def _bar_chart(
    title: str,
    labels: list[str],
    values: list[float],
    *,
    unit: str = "",
    zero_center: bool = False,
) -> str:
    width = 860
    row_height = 30
    height = max(190, 84 + len(labels) * row_height)
    left = 300
    right = 95
    plot_width = width - left - right
    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values:
        return _empty_chart(title)
    lower = min(0.0, min(finite_values)) if zero_center else 0.0
    upper = max(0.0, max(finite_values)) if zero_center else max(finite_values)
    if math.isclose(lower, upper):
        upper = lower + 1.0
    span = upper - lower
    zero_x = left + (0.0 - lower) / span * plot_width
    parts = [
        _svg_start(title, width, height),
        f'<line x1="{zero_x:.1f}" y1="48" x2="{zero_x:.1f}" y2="{height-28}" class="axis"/>',
    ]
    for index, (label, value) in enumerate(zip(labels, values)):
        y = 60 + index * row_height
        value_x = left + (value - lower) / span * plot_width
        bar_x = min(zero_x, value_x) if zero_center else left
        bar_width = abs(value_x - zero_x) if zero_center else max(1.0, value_x - left)
        fill = "positive" if value >= 0 else "negative"
        formatted_value = html.escape(_format_chart_value(value, unit))
        parts.append(
            f'<text x="{left-12}" y="{y+5}" text-anchor="end" class="label">{html.escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{y-11}" width="{bar_width:.1f}" height="17" rx="4" class="{fill}"><title>{html.escape(label)}: {formatted_value}</title></rect>'
        )
        text_x = min(width - 6, max(left + 8, value_x + 8))
        parts.append(
            f'<text x="{text_x:.1f}" y="{y+5}" class="value">{formatted_value}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _line_chart(
    title: str,
    labels: list[str],
    series: list[dict],
    *,
    unit: str = "",
) -> str:
    width, height = 860, 310
    left, top, right, bottom = 70, 30, 25, 82
    plot_width = width - left - right
    plot_height = height - top - bottom
    all_values = [
        _number(value)
        for item in series
        for value in item["values"]
        if _number(value) is not None
    ]
    if not all_values or not labels:
        return _empty_chart(title)
    minimum = min(0.0, min(all_values))
    maximum = max(all_values)
    if math.isclose(minimum, maximum):
        maximum = minimum + 1.0
    span = maximum - minimum
    colors = ("accent", "positive", "negative", "violet")
    parts = [
        _svg_start(title, width, height),
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_height}" class="axis"/>',
        f'<line x1="{left}" y1="{top+plot_height}" x2="{width-right}" y2="{top+plot_height}" class="axis"/>',
    ]
    for index, label in enumerate(labels):
        x = left if len(labels) == 1 else left + index * plot_width / (len(labels) - 1)
        parts.append(
            f'<text x="{x:.1f}" y="{top+plot_height+22}" text-anchor="middle" class="small">{html.escape(label)}</text>'
        )
    for series_index, item in enumerate(series):
        points = []
        color = colors[series_index % len(colors)]
        for index, value in enumerate(item["values"]):
            number = _number(value)
            if number is None:
                continue
            x = left if len(labels) == 1 else left + index * plot_width / (len(labels) - 1)
            y = top + (maximum - number) / span * plot_height
            points.append((x, y, number))
        if not points:
            continue
        point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)
        parts.append(
            f'<polyline points="{point_text}" class="{color}"/>'
        )
        for x, y, number in points:
            formatted_value = html.escape(_format_chart_value(number, unit))
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="{color}"><title>{html.escape(item["label"])}: {formatted_value}</title></circle>'
            )
    legend_y = height - 18
    for index, item in enumerate(series):
        color = colors[index % len(colors)]
        x = left + index * 190
        parts.append(
            f'<circle cx="{x}" cy="{legend_y-4}" r="4" class="{color}"/><text x="{x+10}" y="{legend_y}" class="small">{html.escape(item["label"])}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _svg_start(title: str, width: int, height: int) -> str:
    return (
        f'<svg class="research-chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{html.escape(title, quote=True)}" xmlns="http://www.w3.org/2000/svg">'
        f'<title>{html.escape(title)}</title>'
    )


def _empty_chart(title: str) -> str:
    return (
        f'<svg class="research-chart" viewBox="0 0 640 100" role="img" '
        f'aria-label="{html.escape(title, quote=True)}" xmlns="http://www.w3.org/2000/svg">'
        f'<title>{html.escape(title)}</title>'
        '<text x="20" y="52" fill="#4b4b50">집계 자료가 없어 차트를 표시할 수 없습니다.</text></svg>'
    )


def _format_price_bin_label(label: str) -> str:
    return re.sub(
        r"(?<![A-Za-z0-9])\d+(?:\.\d+)?",
        lambda match: f"€{float(match.group()):,.2f}*",
        label,
    )


def _chart(title: str, svg: str, note: str) -> dict:
    return {"title": title, "svg": svg, "note": note}


@lru_cache(maxsize=1)
def get_research_bundle() -> dict:
    baseline = _read_csv("baseline_model_comparison.csv")
    ensemble = _read_csv("ensemble_comparison.csv")
    importance = _read_csv("grouped_permutation_importance_summary.csv")
    residuals = _read_csv("residual_price_bin_metrics.csv")
    learning = _read_csv("learning_curve_summary.csv")
    ablation = _read_csv("ablation_summary.csv")
    clusters = _read_csv("unsupervised_cluster_profiles.csv")
    pca = _read_csv("unsupervised_pca_summary.csv")
    anomalies = _read_csv("unsupervised_anomaly_summary.csv")
    nested = _read_csv("nested_cv_results.csv")
    final = _read_json("final_evaluation.json")
    model_metadata = _read_model_metadata()

    strategy_a = baseline.loc[baseline["strategy"].eq("A")]
    model_scores = (
        strategy_a.groupby("model", as_index=False)["validation_r2_mean"]
        .mean()
        .sort_values("validation_r2_mean", ascending=False)
    )
    best_ensemble = ensemble.loc[
        pd.to_numeric(ensemble["mean_validation_r2"], errors="coerce").idxmax()
    ]
    single_scores = strategy_a.set_index("model")["validation_r2_mean"]
    comparison_labels = ["Ridge", "Gradient Boosting", "Ensemble candidate"]
    comparison_values = [
        float(single_scores["Ridge Regression"]),
        float(single_scores["Gradient Boosting Regressor"]),
        float(best_ensemble["mean_validation_r2"]),
    ]

    ensemble_importance = importance.loc[
        importance["model"].eq("Ensemble")
        & importance["aggregation"].eq("overall")
    ].sort_values("r2_decrease_mean", ascending=False).head(10)
    top_features = [
        {
            "name": str(row.feature_group),
            "r2_decrease_mean": float(row.r2_decrease_mean),
        }
        for row in ensemble_importance.head(5).itertuples()
    ]
    ensemble_residuals = residuals.loc[
        residuals["model"].eq("Ensemble")
        & residuals["price_basis"].eq("predicted_price")
    ].sort_values("bin_index")
    ensemble_learning = learning.loc[
        learning["strategy"].eq("A") & learning["model"].eq("Ensemble")
    ].groupby("training_group_fraction", as_index=False)[
        "validation_mae_mean"
    ].mean().sort_values("training_group_fraction")
    ensemble_ablation = ablation.loc[
        ablation["strategy"].eq("A")
        & ablation["model"].eq("Ensemble")
        & ~ablation["condition"].eq("baseline_16_features")
    ].sort_values("delta_mae_mean", key=lambda series: series.abs(), ascending=False).head(12)
    cluster_profile = clusters.loc[
        clusters["dataset_scope"].eq("all_gaming_rows")
        & clusters["feature_set"].eq("A_all_valid_specifications")
    ].sort_values("cluster_id")
    pca_scope = pca.loc[
        pca["dataset_scope"].eq("all_gaming_rows")
        & pca["feature_set"].eq("A_all_valid_specifications")
    ].sort_values("component")
    pca_scope = pca_scope.loc[pca_scope["component"].le(10)]
    anomaly_scope = anomalies.loc[
        anomalies["dataset_scope"].eq("all_gaming_rows")
        & anomalies["feature_set"].eq("A_all_valid_specifications")
    ].sort_values("contamination_setting")
    nested_summary = nested.loc[
        nested["record_type"].eq("summary")
        & nested["model"].eq("Ridge + Gradient Boosting Regressor")
    ]
    if len(nested_summary) != 1:
        raise ValueError("Nested CV 집계 요약이 하나가 아닙니다.")

    charts = [
        _chart(
            "알고리즘 9종의 일반 교차검증 R² (전략 A)",
            _bar_chart(
                "일반 교차검증 R²",
                model_scores["model"].astype(str).tolist(),
                model_scores["validation_r2_mean"].astype(float).tolist(),
                zero_center=True,
            ),
            "GroupKFold 기반 개발 데이터 교차검증 평균입니다. 독립 시험 성능이나 정확도 백분율이 아닙니다.",
        ),
        _chart(
            "단일 모델과 앙상블 후보 비교",
            _bar_chart(
                "모델 비교 일반 CV R²",
                comparison_labels,
                comparison_values,
            ),
            "교차검증 결과에서 비교 성능이 가장 높았던 앙상블 후보입니다. 모델 선택 과정과 독립 시험 결과를 구분해 해석합니다.",
        ),
        _chart(
            "Permutation Importance: 상위 특성 그룹",
            _bar_chart(
                "Ensemble R² 감소량",
                ensemble_importance["feature_group"].astype(str).tolist(),
                ensemble_importance["r2_decrease_mean"].astype(float).tolist(),
                zero_center=True,
            ),
            "집계된 그룹 permutation importance이며 인과적 영향이나 개별 예측 설명이 아닙니다.",
        ),
        _chart(
            "예측 가격 구간별 OOF MAE",
            _bar_chart(
                "OOF 가격 구간별 MAE",
                [
                    _format_price_bin_label(label)
                    for label in ensemble_residuals["bin_label"].astype(str)
                ],
                ensemble_residuals["mae"].astype(float).tolist(),
                unit="€*",
            ),
            "Ensemble OOF 예측값 기준 가격 구간별 오차입니다. 가격은 EUR 추정*이며 원본 통화는 확인되지 않았습니다.",
        ),
        _chart(
            "학습 그룹 비율과 검증 MAE",
            _line_chart(
                "학습 곡선",
                [
                    f"{value:.0%}"
                    for value in ensemble_learning[
                        "training_group_fraction"
                    ].astype(float)
                ],
                [
                    {
                        "label": "Ensemble validation MAE",
                        "values": ensemble_learning[
                            "validation_mae_mean"
                        ].astype(float).tolist(),
                    }
                ],
                unit="€*",
            ),
            "전략 A의 외부 GroupKFold 검증에서 요약한 MAE입니다. 모델을 변경하기 위한 재학습 결과가 아닙니다.",
        ),
        _chart(
            "특성 제거에 따른 MAE 변화",
            _bar_chart(
                "기준선 대비 MAE 변화",
                ensemble_ablation["condition"].astype(str).tolist(),
                ensemble_ablation["delta_mae_mean"].astype(float).tolist(),
                unit="",
                zero_center=True,
            ),
            "0보다 큰 변화는 기준선보다 MAE 증가, 0보다 작은 변화는 감소를 뜻합니다.",
        ),
        _chart(
            "K-Means 선택 군집의 관측 가격 중앙값 (EUR 추정*)",
            _bar_chart(
                "군집별 가격 중앙값 (EUR 추정*)",
                [
                    f"Cluster {int(row.cluster_id)} (n={int(row.sample_count)})"
                    for row in cluster_profile.itertuples()
                ],
                cluster_profile["price_median"].astype(float).tolist(),
                unit="€*",
            ),
            "전체 게이밍 관측 행, 특성 구성 A의 선택된 군집입니다. 군집은 게임 성능 등급이 아닙니다.",
        ),
        _chart(
            "PCA 누적 설명 분산",
            _line_chart(
                "PCA 누적 설명 분산",
                [f"PC{int(value)}" for value in pca_scope["component"]],
                [
                    {
                        "label": "Cumulative variance",
                        "values": pca_scope[
                            "cumulative_explained_variance_ratio"
                        ].astype(float).tolist(),
                    }
                ],
                unit="",
            ),
            "전체 게이밍 행의 사양 특성 PCA 요약입니다. 가격은 PCA 입력에 포함되지 않았습니다.",
        ),
        _chart(
            "Isolation Forest 설정별 OOF MAE 비교",
            _line_chart(
                "정상/특이 사양의 OOF MAE",
                [
                    f"{float(value):.1%}"
                    for value in anomaly_scope["contamination_setting"]
                ],
                [
                    {
                        "label": "Normal MAE",
                        "values": anomaly_scope["normal_oof_mae"].astype(float).tolist(),
                    },
                    {
                        "label": "Flagged MAE",
                        "values": anomaly_scope["outlier_oof_mae"].astype(float).tolist(),
                    },
                ],
                unit="€*",
            ),
            "탐색적 연관성 비교입니다. contamination은 설정값이며 시장의 이상 상품 비율이나 인과관계를 뜻하지 않습니다.",
        ),
    ]

    test_metrics = final.get("test_metrics", {})
    if not isinstance(test_metrics, dict):
        raise ValueError("독립 시험 집계 지표 구조가 올바르지 않습니다.")
    parameters = model_metadata["parameters"]
    ridge = parameters["Ridge Regression"]
    boosting = parameters["Gradient Boosting Regressor"]
    weights = parameters["ensemble_weights"]
    cards = {
        "r2": _number(test_metrics.get("r2")),
        "mae": _number(test_metrics.get("mae")),
        "rmse": _number(test_metrics.get("rmse")),
        "test_gaming_rows": int(final.get("gaming_test_rows_evaluated", 0)),
        "source_rows": 2160,
        "algorithm_count": int(strategy_a["model"].nunique()),
        "development_rows": 1736,
        "gaming_development_rows": 450,
        "recommendation_groups": 372,
        "general_cv_r2": float(ensemble["mean_validation_r2"].max()),
        "nested_cv_r2": float(nested_summary.iloc[0]["outer_validation_r2"]),
        "price_unit": "EUR 추정* · 원본 통화 미확인",
        "observation_period": "정확한 가격 관측 시점 미확인",
        "ridge_alpha": float(ridge["alpha"]),
        "boosting_estimators": int(boosting["n_estimators"]),
        "boosting_learning_rate": float(boosting["learning_rate"]),
        "ridge_weight": float(weights["ridge"]),
        "boosting_weight": float(weights["gradient_boosting"]),
    }
    return {
        "cards": cards,
        "charts": charts,
        "top_features": top_features,
        "evaluation_label": (
            "사양 기반 게이밍 노트북 가격 예측 연구의 결과를 요약합니다. "
            "독립 시험 지표는 이전에 별도로 계산된 집계 결과입니다."
        ),
        "limitation": (
            "가격은 EUR 추정*이며 원본 통화와 정확한 관측 시점은 확인되지 않았습니다. "
            "환율 변환을 하지 않았으며 R²는 예측 정확도 백분율이 아닙니다."
        ),
    }
