"""STEP 14: 게이밍 노트북 사양의 비지도 학습 탐색 분석."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import tempfile
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import price_service
import recommendation_service
import research_common
import uncertainty_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures" / "unsupervised"
DEVELOPMENT_PATH = PROJECT_ROOT / "data" / "processed" / "development.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "laptopworth_model.joblib"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
CATALOG_PATH = PROJECT_ROOT / "models" / "recommendation_catalog.csv"
VALUE_METADATA_PATH = RESULTS_DIR / "value_recommendation_metadata.json"
OOF_PATH = RESULTS_DIR / "residual_oof_predictions.csv"
TARGET_COLUMN = "Final Price"

NUMERIC_COLUMNS = ["RAM", "Storage", "Screen"]
FEATURE_SETS = {
    "A_all_valid_specifications": [
        "RAM",
        "Storage",
        "Screen",
        "cpu_family",
        "cpu_model",
        "cpu_generation",
        "cpu_suffix",
        "gpu_model",
        "gpu_family",
        "gpu_generation",
        "Status",
        "Brand",
        "Model",
        "Storage type",
        "Touch",
    ],
    "B_core_specifications": [
        "RAM",
        "Storage",
        "Screen",
        "Brand",
        "Model",
        "cpu_model",
        "gpu_model",
        "Status",
        "Storage type",
        "Touch",
    ],
}
K_VALUES = tuple(range(2, 11))
STABILITY_SEEDS = (42, 123, 2026)
N_INIT = 20
CONTAMINATION_LEVELS = (0.01, 0.025, 0.05, 0.10)
ISOLATION_FOREST_TREES = 200
ISOLATION_FOREST_SEED = 42
SELECTION_MIN_CLUSTER_FRACTION = 0.02
SELECTION_MIN_CLUSTER_ABSOLUTE = 5
SILHOUETTE_TIE_TOLERANCE = 0.01

OUTPUT_PATHS = {
    "cluster_comparison": RESULTS_DIR / "unsupervised_cluster_comparison.csv",
    "cluster_stability": RESULTS_DIR / "unsupervised_cluster_stability.csv",
    "cluster_profiles": RESULTS_DIR / "unsupervised_cluster_profiles.csv",
    "cluster_assignments": RESULTS_DIR / "unsupervised_cluster_assignments.csv",
    "pca_summary": RESULTS_DIR / "unsupervised_pca_summary.csv",
    "pca_loadings": RESULTS_DIR / "unsupervised_pca_loadings.csv",
    "anomaly_summary": RESULTS_DIR / "unsupervised_anomaly_summary.csv",
    "anomaly_scores": RESULTS_DIR / "unsupervised_anomaly_scores.csv",
    "anomaly_cases": RESULTS_DIR / "unsupervised_anomaly_cases.csv",
    "report": RESULTS_DIR / "unsupervised_analysis_report.txt",
    "metadata": RESULTS_DIR / "unsupervised_analysis_metadata.json",
}


def _figure_paths(figure_dir: Path = FIGURES_DIR) -> list[Path]:
    paths = [figure_dir / "01_kmeans_selection_metrics.png"]
    number = 2
    for scope in ("all_gaming_rows", "unique_specifications"):
        for feature_set in FEATURE_SETS:
            paths.extend(
                [
                    figure_dir / f"{number:02d}_pca_scree_{scope}_{feature_set}.png",
                    figure_dir / f"{number + 1:02d}_pca_clusters_{scope}_{feature_set}.png",
                    figure_dir / f"{number + 2:02d}_pca_prices_{scope}_{feature_set}.png",
                    figure_dir / f"{number + 3:02d}_pca_oof_residuals_{scope}_{feature_set}.png",
                ]
            )
            number += 4
    for scope in ("all_gaming_rows", "unique_specifications"):
        for feature_set in FEATURE_SETS:
            paths.append(
                figure_dir
                / f"{number:02d}_anomaly_vs_residual_{scope}_{feature_set}.png"
            )
            number += 1
    return paths


def _normalized_paths(paths: list[Path]) -> set[Path]:
    return {path.resolve(strict=False) for path in paths}


def _path_list(paths: set[Path]) -> str:
    if not paths:
        return "  (없음)"
    return "\n".join(f"  - {path}" for path in sorted(paths, key=str))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _locked_hashes() -> dict[str, str]:
    return {
        "data/processed/development.csv": _sha256_file(DEVELOPMENT_PATH),
        "models/laptopworth_model.joblib": _sha256_file(MODEL_PATH),
    }


def _source_hashes(context: dict) -> dict[str, str]:
    hashes = dict(context["source_sha256"])
    for path in (CATALOG_PATH, VALUE_METADATA_PATH, Path(__file__).resolve()):
        hashes[path.relative_to(PROJECT_ROOT).as_posix()] = _sha256_file(path)
    return hashes


def _check_output_collisions() -> None:
    existing_results = [
        path for path in OUTPUT_PATHS.values() if path.exists()
    ]
    if existing_results:
        raise FileExistsError(
            "기존 분석 표/보고서/메타데이터를 덮어쓰지 않도록 실행을 중단했습니다:\n"
            + _path_list(_normalized_paths(existing_results))
        )
    if FIGURES_DIR.exists():
        known_figures = _normalized_paths(_figure_paths())
        unexpected = [
            path
            for path in FIGURES_DIR.iterdir()
            if path.resolve(strict=False) not in known_figures
        ]
        if unexpected:
            raise FileExistsError(
                "예상 목록에 없는 그래프 파일/폴더가 있어 안전하게 재사용할 수 없습니다:\n"
                + _path_list(_normalized_paths(unexpected))
            )
    stale_staging = []
    for parent in {RESULTS_DIR, FIGURES_DIR.parent}:
        if parent.exists():
            stale_staging.extend(
                path
                for path in parent.iterdir()
                if path.name.startswith(
                    ("step14_unsupervised_graphs_", "step14_graph_smoke_")
                )
            )
    if stale_staging:
        raise FileExistsError(
            "이전 실행의 임시 그래프 디렉터리가 남아 있어 자동 정리하지 않았습니다. "
            "내용 확인 후 별도 조치가 필요합니다:\n"
            + _path_list(_normalized_paths(stale_staging))
        )


def _verify_catalog_linkage(
    development: pd.DataFrame,
    gaming_mask: np.ndarray,
    oof: pd.DataFrame,
    catalog: pd.DataFrame,
) -> pd.DataFrame:
    gaming = development.loc[gaming_mask].copy()
    gaming["development_row"] = gaming.index.astype(int)
    gaming["specification_key"] = gaming.apply(
        price_service.specification_combination_key, axis=1
    )
    expected_keys = set(gaming["specification_key"])
    if catalog["specification_key"].duplicated().any():
        raise ValueError("추천 카탈로그에 중복 specification_key가 있습니다.")
    if set(catalog["specification_key"]) != expected_keys or len(catalog) != 372:
        raise ValueError(
            "개발 데이터의 고유 사양과 추천 카탈로그 372개 그룹이 일치하지 않습니다."
        )
    row_to_catalog_key = {}
    for row in catalog.itertuples(index=False):
        row_ids = json.loads(row.development_row_ids)
        for row_id in row_ids:
            if int(row_id) in row_to_catalog_key:
                raise ValueError("카탈로그의 development_row 연결이 중복됩니다.")
            row_to_catalog_key[int(row_id)] = row.specification_key
    expected_row_keys = dict(
        zip(
            gaming["development_row"].astype(int),
            gaming["specification_key"].astype(str),
        )
    )
    if row_to_catalog_key != expected_row_keys:
        raise ValueError(
            "추천 카탈로그 development_row와 development.csv 사양 키 연결이 다릅니다."
        )
    if len(row_to_catalog_key) != 450 or len(oof) != 450:
        raise ValueError("추천 카탈로그/OOF 연결 행 수가 450개가 아닙니다.")

    oof_fields = [
        "development_row",
        "fold",
        "group_id",
        "ensemble_prediction",
        "absolute_error_ensemble",
    ]
    joined = gaming.merge(
        oof[oof_fields],
        on="development_row",
        how="left",
        validate="one_to_one",
    )
    if joined["ensemble_prediction"].isna().any():
        raise ValueError("게이밍 개발 행 일부가 OOF 예측과 연결되지 않습니다.")
    if not np.allclose(
        joined["Final Price"].to_numpy(dtype=float),
        oof.set_index("development_row")
        .loc[joined["development_row"], "actual_price"]
        .to_numpy(dtype=float),
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("OOF 실제 가격이 개발 행 번호를 기준으로 일치하지 않습니다.")
    joined["specification_key"] = joined["specification_key"].astype(str)
    return joined.sort_values("development_row", kind="stable").reset_index(drop=True)


def _collapse_specifications(row_data: pd.DataFrame) -> pd.DataFrame:
    records = []
    for key, group in row_data.groupby("specification_key", sort=True):
        group_ids = group["group_id"].astype(int).unique()
        if len(group_ids) != 1:
            raise ValueError(
                f"동일 사양 {key}가 여러 기존 group_id에 연결되었습니다."
            )
        first = group.iloc[0]
        record = {
            column: first[column]
            for column in price_service.MODEL_INPUT_COLUMNS
        }
        record.update(
            {
                TARGET_COLUMN: float(group[TARGET_COLUMN].median()),
                "ensemble_prediction": float(group["ensemble_prediction"].median()),
                "absolute_error_ensemble": float(
                    group["absolute_error_ensemble"].median()
                ),
                "development_row": int(group["development_row"].min()),
                "development_row_ids": json.dumps(
                    group["development_row"].astype(int).tolist(),
                    separators=(",", ":"),
                ),
                "source_observation_count": int(len(group)),
                "group_id": int(group_ids[0]),
                "fold": int(group["fold"].iloc[0]),
                "specification_key": str(key),
            }
        )
        records.append(record)
    collapsed = pd.DataFrame(records).sort_values(
        "specification_key", kind="stable"
    ).reset_index(drop=True)
    if int(collapsed["source_observation_count"].sum()) != len(row_data):
        raise ValueError("중복 통합 후 원본 관측 행 수가 보존되지 않았습니다.")
    return collapsed


def _analysis_scopes(row_data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    observations = row_data.copy()
    observations["source_observation_count"] = 1
    observations["development_row_ids"] = observations["development_row"].map(
        lambda value: json.dumps([int(value)], separators=(",", ":"))
    )
    unique_specs = _collapse_specifications(row_data)
    return {
        "all_gaming_rows": observations,
        "unique_specifications": unique_specs,
    }


def _build_preprocessor(
    frame: pd.DataFrame, feature_columns: list[str]
) -> tuple[np.ndarray, np.ndarray, dict]:
    if TARGET_COLUMN in feature_columns or "is_gaming" in feature_columns:
        raise ValueError("가격 타깃 또는 상수 is_gaming이 비지도 입력에 포함됐습니다.")
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise ValueError("비지도 입력 특성이 없습니다: " + ", ".join(missing))
    numeric = [column for column in feature_columns if column in NUMERIC_COLUMNS]
    categorical = [column for column in feature_columns if column not in NUMERIC_COLUMNS]
    if not numeric or not categorical:
        raise ValueError("비지도 특성 구성에 수치형/범주형 입력이 모두 필요합니다.")
    transformer = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant", fill_value="__MISSING__"
                            ),
                        ),
                        (
                            "one_hot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )
    matrix = transformer.fit_transform(frame[feature_columns])
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("비지도 전처리 결과가 2차원 유한 행렬이 아닙니다.")
    encoded_names = transformer.get_feature_names_out()
    if len(encoded_names) != matrix.shape[1]:
        raise ValueError("원-핫 인코딩 특성명과 행렬 열 개수가 다릅니다.")
    categorical_width = len(
        transformer.named_transformers_["categorical"]
        .named_steps["one_hot"]
        .get_feature_names_out(categorical)
    )
    details = {
        "input_feature_count": len(feature_columns),
        "numeric_input_columns": numeric,
        "categorical_input_columns": categorical,
        "numeric_scaled_columns": numeric,
        "categorical_encoded_feature_count": int(categorical_width),
        "transformed_feature_count": int(matrix.shape[1]),
        "encoded_feature_names": encoded_names.astype(str),
    }
    return matrix, encoded_names.astype(str), details


def _cluster_metrics(matrix: np.ndarray, labels: np.ndarray) -> tuple[float | None, float | None]:
    n_labels = int(np.unique(labels).size)
    if n_labels < 2 or n_labels >= len(labels):
        return None, None
    return (
        float(silhouette_score(matrix, labels)),
        float(davies_bouldin_score(matrix, labels)),
    )


def _select_cluster_count(metrics: pd.DataFrame, sample_count: int) -> int:
    minimum_size = max(
        SELECTION_MIN_CLUSTER_ABSOLUTE,
        int(math.ceil(SELECTION_MIN_CLUSTER_FRACTION * sample_count)),
    )
    eligible = metrics[
        metrics["minimum_cluster_size"].ge(minimum_size)
        & metrics["silhouette_score"].notna()
    ]
    if eligible.empty:
        raise ValueError(
            f"군집 선택 기준(minimum cluster size >= {minimum_size})을 "
            "만족하는 k가 없습니다."
        )
    best_score = float(eligible["silhouette_score"].max())
    near_best = eligible[
        eligible["silhouette_score"].ge(best_score - SILHOUETTE_TIE_TOLERANCE)
    ].sort_values(["k", "davies_bouldin_index"], kind="stable")
    return int(near_best.iloc[0]["k"])


def _top_categories(values: pd.Series, limit: int = 5) -> str:
    counts = values.fillna("(missing)").astype(str).value_counts().head(limit)
    return json.dumps(
        {str(key): int(value) for key, value in counts.items()},
        ensure_ascii=False,
        sort_keys=True,
    )


def _cluster_profiles(
    assigned: pd.DataFrame, dataset_scope: str, feature_set: str, selected_k: int
) -> list[dict]:
    records = []
    for cluster_id, group in assigned.groupby("cluster_id", sort=True):
        prices = group[TARGET_COLUMN].to_numpy(dtype=float)
        residuals = group["absolute_error_ensemble"].to_numpy(dtype=float)
        records.append(
            {
                "dataset_scope": dataset_scope,
                "feature_set": feature_set,
                "selected_k": selected_k,
                "cluster_id": int(cluster_id),
                "sample_count": int(len(group)),
                "unique_specification_count": int(
                    group["specification_key"].nunique()
                ),
                "source_observation_count_sum": int(
                    group["source_observation_count"].sum()
                ),
                "RAM_median": float(group["RAM"].median()),
                "RAM_q25": float(group["RAM"].quantile(0.25)),
                "RAM_q75": float(group["RAM"].quantile(0.75)),
                "Storage_median": float(group["Storage"].median()),
                "Storage_q25": float(group["Storage"].quantile(0.25)),
                "Storage_q75": float(group["Storage"].quantile(0.75)),
                "Screen_median": float(group["Screen"].median()),
                "Screen_q25": float(group["Screen"].quantile(0.25)),
                "Screen_q75": float(group["Screen"].quantile(0.75)),
                "price_mean": float(np.mean(prices)),
                "price_median": float(np.median(prices)),
                "price_q25": float(np.quantile(prices, 0.25)),
                "price_q75": float(np.quantile(prices, 0.75)),
                "oof_absolute_error_mean": float(np.mean(residuals)),
                "oof_absolute_error_median": float(np.median(residuals)),
                "oof_absolute_error_q90": float(np.quantile(residuals, 0.90)),
                "top_cpu_models": _top_categories(group["cpu_model"]),
                "top_gpu_models": _top_categories(group["gpu_model"]),
                "top_gpu_families": _top_categories(group["gpu_family"]),
                "top_brands": _top_categories(group["Brand"]),
                "top_product_families": _top_categories(group["Model"]),
                "price_unit": "unconfirmed original dataset units",
            }
        )
    return records


def _make_assignment_frame(
    frame: pd.DataFrame,
    labels: np.ndarray,
    dataset_scope: str,
    feature_set: str,
    selected_k: int,
) -> pd.DataFrame:
    assigned = frame.copy()
    assigned["dataset_scope"] = dataset_scope
    assigned["feature_set"] = feature_set
    assigned["selected_k"] = selected_k
    assigned["cluster_id"] = labels.astype(int)
    return assigned


def _kmeans_and_pca(
    scopes: dict[str, pd.DataFrame],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict,
]:
    comparison_rows = []
    stability_rows = []
    profile_rows = []
    assignment_frames = []
    pca_summary_rows = []
    pca_loading_rows = []
    mode_state = {}

    for dataset_scope, frame in scopes.items():
        for feature_set, feature_columns in FEATURE_SETS.items():
            print(
                f"[unsupervised] K-Means {dataset_scope}, {feature_set}",
                flush=True,
            )
            matrix, encoded_names, prep_details = _build_preprocessor(
                frame, feature_columns
            )
            if len(frame) <= max(K_VALUES):
                raise ValueError("K-Means 표본 수가 후보 k보다 적습니다.")
            metric_by_k = []
            labels_by_k = {}
            for k in K_VALUES:
                estimator = KMeans(
                    n_clusters=k,
                    random_state=42,
                    n_init=N_INIT,
                    algorithm="lloyd",
                )
                labels = estimator.fit_predict(matrix)
                unique_labels, counts = np.unique(labels, return_counts=True)
                silhouette, db_index = _cluster_metrics(matrix, labels)
                row = {
                    "dataset_scope": dataset_scope,
                    "feature_set": feature_set,
                    "sample_count": int(len(frame)),
                    "encoded_feature_count": int(matrix.shape[1]),
                    "k": k,
                    "inertia": float(estimator.inertia_),
                    "silhouette_score": silhouette,
                    "davies_bouldin_index": db_index,
                    "minimum_cluster_size": int(counts.min()),
                    "maximum_cluster_size": int(counts.max()),
                    "observed_cluster_count": int(len(unique_labels)),
                    "minimum_cluster_fraction": float(counts.min() / len(frame)),
                    "selection_minimum_cluster_size": max(
                        SELECTION_MIN_CLUSTER_ABSOLUTE,
                        int(math.ceil(SELECTION_MIN_CLUSTER_FRACTION * len(frame))),
                    ),
                    "selection_eligible": bool(
                        counts.min()
                        >= max(
                            SELECTION_MIN_CLUSTER_ABSOLUTE,
                            int(
                                math.ceil(
                                    SELECTION_MIN_CLUSTER_FRACTION * len(frame)
                                )
                            ),
                        )
                        and silhouette is not None
                    ),
                }
                metric_by_k.append(row)
                labels_by_k[k] = labels
            mode_metrics = pd.DataFrame(metric_by_k)
            selected_k = _select_cluster_count(mode_metrics, len(frame))
            base_labels = labels_by_k[selected_k]
            mode_metrics["selected_k"] = mode_metrics["k"].eq(selected_k)
            comparison_rows.extend(mode_metrics.to_dict(orient="records"))

            for seed in STABILITY_SEEDS[1:]:
                estimator = KMeans(
                    n_clusters=selected_k,
                    random_state=seed,
                    n_init=N_INIT,
                    algorithm="lloyd",
                )
                alternate_labels = estimator.fit_predict(matrix)
                stability_rows.append(
                    {
                        "dataset_scope": dataset_scope,
                        "feature_set": feature_set,
                        "selected_k": selected_k,
                        "comparison": "seed_vs_seed_42",
                        "reference_seed": 42,
                        "random_seed": seed,
                        "adjusted_rand_index": float(
                            adjusted_rand_score(base_labels, alternate_labels)
                        ),
                        "note": "ARI는 군집 라벨 번호 순서에 불변입니다.",
                    }
                )

            assigned = _make_assignment_frame(
                frame, base_labels, dataset_scope, feature_set, selected_k
            )
            assignment_frames.append(assigned)
            profile_rows.extend(
                _cluster_profiles(assigned, dataset_scope, feature_set, selected_k)
            )

            pca_model = PCA(n_components=min(matrix.shape), svd_solver="full")
            pca_coordinates = pca_model.fit_transform(matrix)
            explained = pca_model.explained_variance_ratio_
            cumulative = np.cumsum(explained)
            first_two = float(explained[:2].sum())
            for component_index, (ratio, cumulative_ratio) in enumerate(
                zip(explained, cumulative), start=1
            ):
                pca_summary_rows.append(
                    {
                        "dataset_scope": dataset_scope,
                        "feature_set": feature_set,
                        "component": component_index,
                        "explained_variance_ratio": float(ratio),
                        "cumulative_explained_variance_ratio": float(
                            cumulative_ratio
                        ),
                        "PC1_explained_variance_ratio": float(explained[0]),
                        "PC2_explained_variance_ratio": float(explained[1]),
                        "first_two_cumulative_explained_variance_ratio": first_two,
                        "component_count": int(len(explained)),
                        "encoded_feature_count": int(matrix.shape[1]),
                    }
                )
            for feature_index, feature_name in enumerate(encoded_names):
                pca_loading_rows.append(
                    {
                        "dataset_scope": dataset_scope,
                        "feature_set": feature_set,
                        "encoded_feature": str(feature_name),
                        "PC1_loading": float(pca_model.components_[0, feature_index]),
                        "PC1_absolute_loading": float(
                            abs(pca_model.components_[0, feature_index])
                        ),
                        "PC2_loading": float(pca_model.components_[1, feature_index]),
                        "PC2_absolute_loading": float(
                            abs(pca_model.components_[1, feature_index])
                        ),
                    }
                )
            mode_state[(dataset_scope, feature_set)] = {
                "frame": frame,
                "matrix": matrix,
                "encoded_names": encoded_names,
                "prep_details": prep_details,
                "selected_k": selected_k,
                "labels": base_labels,
                "pca_coordinates": pca_coordinates[:, :2],
                "pca_explained": explained,
                "pca_cumulative": cumulative,
                "pca_components": pca_model.components_[:2],
                "metrics": mode_metrics,
            }
    return (
        pd.DataFrame(comparison_rows),
        pd.DataFrame(stability_rows),
        pd.DataFrame(profile_rows),
        pd.concat(assignment_frames, ignore_index=True),
        pd.DataFrame(pca_summary_rows),
        pd.DataFrame(pca_loading_rows),
        mode_state,
    )


def _compare_duplicate_influence(
    mode_state: dict, stability: pd.DataFrame
) -> pd.DataFrame:
    extra_rows = []
    for feature_set in FEATURE_SETS:
        row_mode = mode_state[("all_gaming_rows", feature_set)]
        unique_mode = mode_state[("unique_specifications", feature_set)]
        row_labels = pd.DataFrame(
            {
                "specification_key": row_mode["frame"]["specification_key"].astype(str),
                "cluster_id": row_mode["labels"].astype(int),
            }
        )
        labels_per_spec = row_labels.groupby("specification_key")[
            "cluster_id"
        ].nunique()
        if not labels_per_spec.eq(1).all():
            raise ValueError("동일 사양의 반복 행이 K-Means에서 서로 다른 군집에 배정됐습니다.")
        row_labels = row_labels.drop_duplicates("specification_key").set_index(
            "specification_key"
        )
        unique_keys = unique_mode["frame"]["specification_key"].astype(str)
        ordered_row_labels = row_labels.loc[unique_keys, "cluster_id"].to_numpy()
        ari = float(
            adjusted_rand_score(ordered_row_labels, unique_mode["labels"])
        )
        extra_rows.append(
            {
                "dataset_scope": "row_vs_unique_specification",
                "feature_set": feature_set,
                "selected_k": unique_mode["selected_k"],
                "comparison": "duplicate_weighting_effect",
                "reference_seed": 42,
                "random_seed": 42,
                "adjusted_rand_index": ari,
                "note": (
                    "행 단위와 중복 통합 군집의 specification_key 기준 ARI; "
                    "양쪽 k가 다를 수 있습니다."
                ),
            }
        )
    return pd.concat([stability, pd.DataFrame(extra_rows)], ignore_index=True)


def _error_metrics(values: pd.Series) -> dict:
    finite = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(finite) == 0:
        return {
            "sample_count": 0,
            "mae": None,
            "rmse": None,
            "median_absolute_error": None,
        }
    return {
        "sample_count": int(len(finite)),
        "mae": float(np.mean(np.abs(finite))),
        "rmse": float(np.sqrt(np.mean(np.square(finite)))),
        "median_absolute_error": float(np.median(np.abs(finite))),
    }


def _spearman_or_none(left: pd.Series, right: pd.Series) -> float | None:
    x = pd.to_numeric(left, errors="coerce")
    y = pd.to_numeric(right, errors="coerce")
    valid = x.notna() & y.notna()
    if int(valid.sum()) < 2 or x.loc[valid].nunique() < 2 or y.loc[valid].nunique() < 2:
        return None
    value = x.loc[valid].corr(y.loc[valid], method="spearman")
    return float(value) if pd.notna(value) else None


def _isolation_forest_analysis(
    scopes: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    summary_rows = []
    score_frames = []
    case_frames = []
    state = {}
    for dataset_scope, frame in scopes.items():
        for feature_set, feature_columns in FEATURE_SETS.items():
            print(
                f"[unsupervised] Isolation Forest {dataset_scope}, {feature_set}",
                flush=True,
            )
            matrix, _, prep_details = _build_preprocessor(frame, feature_columns)
            scored = frame.copy()
            score_by_contamination = {}
            for contamination in CONTAMINATION_LEVELS:
                estimator = IsolationForest(
                    n_estimators=ISOLATION_FOREST_TREES,
                    contamination=contamination,
                    random_state=ISOLATION_FOREST_SEED,
                    n_jobs=1,
                )
                labels = estimator.fit_predict(matrix)
                scores = -estimator.score_samples(matrix)
                if not np.isfinite(scores).all():
                    raise ValueError("Isolation Forest가 유한하지 않은 이상 점수를 냈습니다.")
                anomaly_mask = labels == -1
                normal_errors = _error_metrics(
                    frame.loc[~anomaly_mask, "absolute_error_ensemble"]
                )
                anomaly_errors = _error_metrics(
                    frame.loc[anomaly_mask, "absolute_error_ensemble"]
                )
                spearman = _spearman_or_none(
                    pd.Series(scores),
                    frame["absolute_error_ensemble"].reset_index(drop=True),
                )
                summary_rows.append(
                    {
                        "dataset_scope": dataset_scope,
                        "feature_set": feature_set,
                        "contamination_setting": contamination,
                        "sample_count": int(len(frame)),
                        "outlier_count": int(anomaly_mask.sum()),
                        "outlier_fraction": float(anomaly_mask.mean()),
                        "normal_count": int((~anomaly_mask).sum()),
                        "normal_oof_mae": normal_errors["mae"],
                        "normal_oof_rmse": normal_errors["rmse"],
                        "normal_oof_absolute_error_median": normal_errors[
                            "median_absolute_error"
                        ],
                        "outlier_oof_mae": anomaly_errors["mae"],
                        "outlier_oof_rmse": anomaly_errors["rmse"],
                        "outlier_oof_absolute_error_median": anomaly_errors[
                            "median_absolute_error"
                        ],
                        "anomaly_score_oof_error_spearman": spearman,
                        "spearman_defined": spearman is not None,
                        "n_estimators": ISOLATION_FOREST_TREES,
                        "random_state": ISOLATION_FOREST_SEED,
                        "note": (
                            "탐색적 OOF 오차 연관성; contamination은 설정값이며 "
                            "실제 시장의 이상 비율이 아닙니다."
                        ),
                    }
                )
                score_column = (
                    f"anomaly_label_contamination_{str(contamination).replace('.', '_')}"
                )
                scored[score_column] = labels.astype(int)
                scored["anomaly_score"] = scores
                score_by_contamination[contamination] = {
                    "labels": labels,
                    "scores": scores,
                }
            scored["dataset_scope"] = dataset_scope
            scored["feature_set"] = feature_set
            scored["transformed_feature_count"] = prep_details[
                "transformed_feature_count"
            ]
            score_frames.append(scored)
            state[(dataset_scope, feature_set)] = {
                "frame": scored,
                "prep_details": prep_details,
                "score_by_contamination": score_by_contamination,
            }
            chosen = score_by_contamination[0.05]
            case_source = frame.copy()
            case_source["anomaly_score"] = chosen["scores"]
            case_source["anomaly_label"] = chosen["labels"]
            case_source = case_source.sort_values(
                ["anomaly_label", "anomaly_score"],
                ascending=[True, False],
                kind="stable",
            ).head(15)
            case_source["dataset_scope"] = dataset_scope
            case_source["feature_set"] = feature_set
            case_source["contamination_setting"] = 0.05
            case_source["case_rank"] = np.arange(1, len(case_source) + 1)
            case_source["interpretation"] = (
                "Isolation Forest가 특이하다고 점수화한 사양이며 오류 판정은 아닙니다."
            )
            case_frames.append(case_source)
    return (
        pd.DataFrame(summary_rows),
        pd.concat(score_frames, ignore_index=True),
        pd.concat(case_frames, ignore_index=True),
        state,
    )


def _plot_kmeans_metrics(comparison: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for axis, ((scope, feature_set), block) in zip(
        axes.flat,
        comparison.groupby(["dataset_scope", "feature_set"], sort=False),
    ):
        block = block.sort_values("k")
        axis.plot(
            block["k"],
            block["silhouette_score"],
            marker="o",
            color="tab:blue",
            label="Silhouette (higher is better)",
        )
        axis.set_xlabel("Number of clusters (k)")
        axis.set_ylabel("Silhouette score")
        axis.set_title(f"{scope} | {feature_set}")
        axis.grid(alpha=0.25)
        secondary = axis.twinx()
        secondary.plot(
            block["k"],
            block["davies_bouldin_index"],
            marker="s",
            linestyle="--",
            color="tab:orange",
            label="Davies-Bouldin (lower is better)",
        )
        secondary.set_ylabel("Davies-Bouldin index")
        handles, labels = axis.get_legend_handles_labels()
        other_handles, other_labels = secondary.get_legend_handles_labels()
        axis.legend(handles + other_handles, labels + other_labels, fontsize=8)
    fig.suptitle("K-Means cluster-count comparison (price excluded from fitting)")
    fig.tight_layout()
    research_common.atomic_write(
        path, lambda temporary: fig.savefig(temporary, format="png", dpi=300, bbox_inches="tight")
    )
    plt.close(fig)


def _plot_pca_views(
    state: dict, figures: list[Path], figure_dir: Path
) -> None:
    number = 2
    for (scope, feature_set), item in state.items():
        coordinates = item["pca_coordinates"]
        frame = item["frame"]
        labels = item["labels"]
        explained = item["pca_explained"]
        cumulative = item["pca_cumulative"]

        fig, axis = plt.subplots(figsize=(9, 6))
        axis.plot(
            np.arange(1, len(explained) + 1),
            explained,
            marker=".",
            label="Per-component variance",
        )
        axis.plot(
            np.arange(1, len(cumulative) + 1),
            cumulative,
            marker=".",
            label="Cumulative variance",
        )
        axis.set(
            title=f"PCA scree plot | {scope} | {feature_set}",
            xlabel="Principal component",
            ylabel="Explained variance ratio",
        )
        axis.legend()
        axis.grid(alpha=0.25)
        path = figure_dir / f"{number:02d}_pca_scree_{scope}_{feature_set}.png"
        research_common.atomic_write(
            path,
            lambda temporary, figure=fig: figure.savefig(
                temporary, format="png", dpi=300, bbox_inches="tight"
            ),
        )
        plt.close(fig)
        figures.append(path)
        number += 1

        plots = (
            ("clusters", labels, "K-Means cluster"),
            ("prices", frame[TARGET_COLUMN].to_numpy(dtype=float), "Source price units (unconfirmed)"),
            (
                "oof_residuals",
                frame["absolute_error_ensemble"].to_numpy(dtype=float),
                "OOF absolute residual (source units)",
            ),
        )
        for suffix, color_values, color_label in plots:
            fig, axis = plt.subplots(figsize=(9, 7))
            scatter = axis.scatter(
                coordinates[:, 0],
                coordinates[:, 1],
                c=color_values,
                cmap="tab10" if suffix == "clusters" else "viridis",
                s=28,
                alpha=0.78,
                edgecolors="none",
            )
            colorbar = fig.colorbar(scatter, ax=axis)
            colorbar.set_label(color_label)
            axis.set(
                title=f"PCA 2D view | {scope} | {feature_set} | {suffix}",
                xlabel=f"PC1 ({item['pca_explained'][0] * 100:.1f}% variance)",
                ylabel=f"PC2 ({item['pca_explained'][1] * 100:.1f}% variance)",
            )
            axis.grid(alpha=0.15)
            path = figure_dir / (
                f"{number:02d}_pca_{suffix}_{scope}_{feature_set}.png"
            )
            research_common.atomic_write(
                path,
                lambda temporary, figure=fig: figure.savefig(
                    temporary, format="png", dpi=300, bbox_inches="tight"
                ),
            )
            plt.close(fig)
            figures.append(path)
            number += 1


def _plot_anomaly_associations(
    anomaly_state: dict, figures: list[Path], figure_dir: Path, start_number: int
) -> None:
    number = start_number
    for (scope, feature_set), item in anomaly_state.items():
        frame = item["frame"]
        fig, axis = plt.subplots(figsize=(9, 7))
        labels = frame["anomaly_label_contamination_0_05"].to_numpy(dtype=int)
        for label, name, color in (
            (1, "Not flagged at 5%", "tab:blue"),
            (-1, "Flagged at 5%", "tab:red"),
        ):
            mask = labels == label
            axis.scatter(
                frame.loc[mask, "anomaly_score"],
                frame.loc[mask, "absolute_error_ensemble"],
                s=30,
                alpha=0.72,
                label=name,
                color=color,
            )
        axis.set(
            title=f"Isolation Forest score vs OOF error | {scope} | {feature_set}",
            xlabel="Anomaly score (-score_samples; higher is more unusual)",
            ylabel="OOF absolute residual (source units)",
        )
        axis.legend()
        axis.grid(alpha=0.2)
        path = figure_dir / f"{number:02d}_anomaly_vs_residual_{scope}_{feature_set}.png"
        research_common.atomic_write(
            path,
            lambda temporary, figure=fig: figure.savefig(
                temporary, format="png", dpi=300, bbox_inches="tight"
            ),
        )
        plt.close(fig)
        figures.append(path)
        number += 1


def _make_figures(
    comparison: pd.DataFrame,
    pca_state: dict,
    anomaly_state: dict,
    figure_dir: Path = FIGURES_DIR,
) -> list[Path]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    first = figure_dir / "01_kmeans_selection_metrics.png"
    _plot_kmeans_metrics(comparison, first)
    figures.append(first)
    _plot_pca_views(pca_state, figures, figure_dir)
    _plot_anomaly_associations(
        anomaly_state,
        figures,
        figure_dir,
        start_number=2 + 4 * len(pca_state),
    )
    expected_paths = _figure_paths(figure_dir)
    expected = _normalized_paths(expected_paths)
    actual = _normalized_paths(figures)
    duplicate_expected = len(expected_paths) != len(expected)
    duplicate_actual = len(figures) != len(actual)
    if expected != actual or duplicate_expected or duplicate_actual:
        missing = expected - actual
        additional = actual - expected
        raise ValueError(
            "생성된 비지도 학습 그래프 경로 집합이 예상과 다릅니다.\n"
            f"기준 디렉터리: {figure_dir.resolve(strict=False)}\n"
            f"경로 정규화: Path.resolve(strict=False)\n"
            f"예상 경로 수: {len(expected_paths)}"
            f"{' (중복 경로 있음)' if duplicate_expected else ''}\n"
            f"실제 경로 수: {len(figures)}"
            f"{' (중복 경로 있음)' if duplicate_actual else ''}\n"
            "예상 경로:\n"
            + _path_list(expected)
            + "\n실제 경로:\n"
            + _path_list(actual)
            + "\n누락 경로:\n"
            + _path_list(missing)
            + "\n추가 경로:\n"
            + _path_list(additional)
        )
    return figures


def _png_resolution_dpi(path: Path) -> tuple[float, float] | None:
    with path.open("rb") as image_file:
        if image_file.read(8) != b"\x89PNG\r\n\x1a\n":
            return None
        while True:
            length_bytes = image_file.read(4)
            if not length_bytes:
                return None
            length = struct.unpack(">I", length_bytes)[0]
            chunk_type = image_file.read(4)
            chunk_data = image_file.read(length)
            image_file.read(4)
            if len(chunk_data) != length:
                return None
            if chunk_type == b"pHYs" and length == 9:
                pixels_per_meter_x, pixels_per_meter_y, unit = struct.unpack(
                    ">IIB", chunk_data
                )
                if unit != 1:
                    return None
                return (
                    pixels_per_meter_x * 0.0254,
                    pixels_per_meter_y * 0.0254,
                )
            if chunk_type == b"IEND":
                return None


def _render_and_publish_figures(
    comparison: pd.DataFrame,
    pca_state: dict,
    anomaly_state: dict,
    figure_dir: Path = FIGURES_DIR,
) -> list[Path]:
    expected_paths = _figure_paths(figure_dir)
    figure_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="step14_unsupervised_graphs_", dir=figure_dir.parent
    ) as temporary_directory:
        staging_dir = Path(temporary_directory)
        staged_paths = _make_figures(
            comparison, pca_state, anomaly_state, figure_dir=staging_dir
        )
        staged_by_name = {path.name: path for path in staged_paths}
        expected_by_name = {path.name: path for path in expected_paths}
        if staged_by_name.keys() != expected_by_name.keys():
            raise ValueError(
                "임시 그래프와 최종 그래프의 파일명 집합이 다릅니다.\n"
                "예상 파일명:\n"
                + _path_list({Path(name) for name in expected_by_name})
                + "\n실제 파일명:\n"
                + _path_list({Path(name) for name in staged_by_name})
            )

        mismatches = []
        for name, target in expected_by_name.items():
            staged = staged_by_name[name]
            if target.exists():
                expected_hash = _sha256_file(staged)
                existing_hash = _sha256_file(target)
                if existing_hash != expected_hash:
                    mismatches.append(
                        f"{target}\n"
                        f"    기존 SHA-256: {existing_hash}\n"
                        f"    새 렌더 SHA-256: {expected_hash}"
                    )
        if mismatches:
            raise FileExistsError(
                "기존 그래프가 현재 분석에서 다시 렌더링한 그래프와 달라 "
                "기존 파일을 보존하고 저장을 중단했습니다:\n"
                + "\n".join(mismatches)
            )

        figure_dir.mkdir(parents=True, exist_ok=True)
        created_count = 0
        reused_count = 0
        for name, target in expected_by_name.items():
            if target.exists():
                reused_count += 1
                continue
            staged = staged_by_name[name]
            research_common.atomic_write(
                target,
                lambda temporary, source=staged: temporary.write_bytes(
                    source.read_bytes()
                ),
            )
            created_count += 1
        print(
            f"[unsupervised] 그래프 저장: 신규 {created_count}개, "
            f"내용 일치로 재사용 {reused_count}개",
            flush=True,
        )
    return expected_paths


def _format_metric(value: object, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "정의되지 않음"
    return f"{float(value):.{digits}f}"


def _build_report(
    row_data: pd.DataFrame,
    scopes: dict[str, pd.DataFrame],
    comparison: pd.DataFrame,
    stability: pd.DataFrame,
    profiles: pd.DataFrame,
    pca_summary: pd.DataFrame,
    anomaly_summary: pd.DataFrame,
    prep_details: dict,
    runtime_seconds: float,
) -> str:
    lines = [
        "STEP 14 게이밍 노트북 비지도 학습 탐색 분석",
        "=" * 68,
        "목적: 지도 가격 예측 모델을 변경하지 않고 게이밍 사양 구조와 특이 사양을 탐색합니다.",
        "강의 연계: 9장 비지도 학습의 K-Means 군집화, PCA 차원 축소, Isolation Forest 이상탐지를 적용했습니다.",
        "데이터: development.csv의 gaming 450행, 정확한 행 ID로 연결한 residual OOF 450행.",
        f"중복 통합: {len(scopes['unique_specifications'])}개 specification_key; 반복 관측 영향 비교를 위해 행 단위 결과도 별도 유지했습니다.",
        f"추천 카탈로그 대응: {row_data['specification_key'].nunique()}개 키가 기존 추천 카탈로그와 정확히 일치했습니다.",
        "가격은 전처리·K-Means·PCA·Isolation Forest 입력에서 제외했습니다. 군집/이상 점수를 계산한 뒤 가격과 OOF 오차를 프로파일에 연결했습니다.",
        "",
        "분석 특성 및 전처리:",
        "- 구성 A: 15개 입력 특성 중 is_gaming을 제외한 사양 전체; 수치형 RAM/Storage/Screen, 나머지 범주형.",
        "- 구성 B: Brand, Model, cpu_model, gpu_model, RAM, Storage, Storage type, Screen, Touch, Status. cpu_family/generation/suffix 및 gpu_family/generation은 모델명에서 파생된 중복 의미를 줄이기 위해 제외했습니다.",
        "- 수치형은 중앙값 대체와 StandardScaler, 범주형은 명시적 결측 범주 대체와 OneHotEncoder(handle_unknown='ignore')를 사용했습니다.",
        "- 원-핫 열 수가 늘면 범주형 축이 유클리드 거리에 기여하는 방식이 바뀝니다. 수치형 표준화는 단위 차이를 줄이지만 특성 간 독립성이나 성능 점수를 뜻하지 않습니다.",
    ]
    for mode_name, details in sorted(prep_details.items()):
        lines.append(
            f"- {mode_name}: 원 입력 {details['input_feature_count']}개, "
            f"수치형 {len(details['numeric_input_columns'])}개, "
            f"범주형 {len(details['categorical_input_columns'])}개, "
            f"원-핫 생성 열 {details['categorical_encoded_feature_count']}개, "
            f"변환 후 전체 열 {details['transformed_feature_count']}개."
        )
    lines.extend(
        [
            "",
            "K-Means 군집 수 비교 및 선택 기준:",
            f"- k={min(K_VALUES)}~{max(K_VALUES)}, random_state=42, n_init={N_INIT}. 각 k의 inertia, silhouette, Davies-Bouldin, 최소 군집 크기를 저장했습니다.",
            f"- 우선 최소 군집 크기 max({SELECTION_MIN_CLUSTER_ABSOLUTE}, ceil({SELECTION_MIN_CLUSTER_FRACTION:.0%} × 표본 수)) 조건을 충족한 k만 고려했습니다.",
            f"- 적격 k 중 silhouette 최고값에서 {SILHOUETTE_TIE_TOLERANCE:.2f} 이내인 후보가 여러 개면 더 작은 k, 그다음 낮은 Davies-Bouldin을 선택했습니다. 가격은 선택 기준에 쓰지 않았습니다.",
            "",
            "선택된 군집 결과:",
        ]
    )
    selected = comparison[comparison["selected_k"]]
    for row in selected.itertuples(index=False):
        lines.append(
            f"- {row.dataset_scope}/{row.feature_set}: k={row.k}, "
            f"silhouette={_format_metric(row.silhouette_score)}, "
            f"Davies-Bouldin={_format_metric(row.davies_bouldin_index)}, "
            f"최소 군집={row.minimum_cluster_size}/{row.sample_count}"
        )
    lines.extend(["", "군집별 실제 관측 가격 중앙값 및 사양 대표 범주:"])
    for row in profiles.itertuples(index=False):
        lines.append(
            f"- {row.dataset_scope}/{row.feature_set}/cluster {row.cluster_id}: "
            f"n={row.sample_count}, 고유 사양={row.unique_specification_count}, "
            f"RAM 중앙값={row.RAM_median:g}, Storage 중앙값={row.Storage_median:g}, "
            f"Screen 중앙값={row.Screen_median:g}, "
            f"가격 중앙값={row.price_median:.4g} (통화 미확인), "
            f"OOF 절대잔차 중앙값={row.oof_absolute_error_median:.4g}"
        )
    lines.extend(["", "군집 안정성 및 중복 관측 영향:"])
    for row in stability.itertuples(index=False):
        lines.append(
            f"- {row.dataset_scope}/{row.feature_set}, {row.comparison}, "
            f"seed={row.random_seed}: ARI={_format_metric(row.adjusted_rand_index)}"
        )
    lines.extend(["", "PCA 설명력:"])
    for (scope, feature_set), group in pca_summary.groupby(
        ["dataset_scope", "feature_set"], sort=True
    ):
        first_two = float(group["first_two_cumulative_explained_variance_ratio"].iloc[0])
        lines.append(
            f"- {scope}/{feature_set}: PC1={group['PC1_explained_variance_ratio'].iloc[0]:.3%}, "
            f"PC2={group['PC2_explained_variance_ratio'].iloc[0]:.3%}, "
            f"첫 2개 누적={first_two:.3%}"
        )
    lines.extend(
        [
            "- PCA의 2차원 그림은 전체 변동의 일부만 표현합니다. 낮은 설명력 또는 시각적 겹침을 군집 분리나 성능 등급으로 과장하지 않습니다.",
            "",
            "Isolation Forest 및 OOF 오차의 탐색적 비교:",
        ]
    )
    for row in anomaly_summary.itertuples(index=False):
        lines.append(
            f"- {row.dataset_scope}/{row.feature_set}, contamination={row.contamination_setting:.1%}: "
            f"flagged={row.outlier_count}/{row.sample_count} ({row.outlier_fraction:.2%}), "
            f"정상 OOF MAE={_format_metric(row.normal_oof_mae)}, "
            f"특이 OOF MAE={_format_metric(row.outlier_oof_mae)}, "
            f"score-residual Spearman={_format_metric(row.anomaly_score_oof_error_spearman)}"
        )
    lines.extend(
        [
            "",
            "해석 한계:",
            "- Isolation Forest 점수는 가격을 보지 않은 사양 공간에서 상대적으로 특이한 조합을 표시합니다. 특이값은 데이터 오류나 허위 상품을 뜻하지 않으며 삭제하지 않았습니다.",
            "- contamination 값은 알고리즘의 판정 경계 설정입니다. 판정 비율을 실제 시장의 이상 상품 비율로 해석할 수 없습니다.",
            "- OOF 절대잔차와 이상 점수 비교는 개발 OOF 자료의 탐색적 연관성일 뿐, 인과관계 또는 독립적인 이상탐지 성능 평가가 아닙니다.",
            "- 비지도 학습 입력에서 가격과 OOF 잔차를 제외했습니다. 가격은 군집 생성 후 군집별 설명에만 사용했습니다.",
            "- CPU/GPU 이름이나 군집을 실제 게임 성능 등급으로 해석하지 않았고, 임의의 성능 점수를 만들지 않았습니다.",
            "- 가격 통화와 데이터 관측 시점은 확인되지 않았습니다.",
            "- 기존 최종 모델, 하이퍼파라미터, 앙상블 가중치, 개발 데이터, 서비스 및 기존 결과 파일을 변경하지 않았습니다. 독립 시험 데이터는 사용하지 않았습니다.",
            f"- 실행 시간: {runtime_seconds:.3f}초.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_new_text(path: Path, text: str) -> None:
    price_service._write_text_atomically(path, text, allow_replace=False)


def _write_new_csv(path: Path, frame: pd.DataFrame) -> None:
    _write_new_text(path, "\ufeff" + frame.to_csv(index=False, lineterminator="\n"))


def _write_new_json(path: Path, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _write_new_text(path, text)


def _run_smoke_test() -> dict:
    started = time.perf_counter()
    hashes_before = _locked_hashes()
    formal_output_presence = {
        str(path): path.exists()
        for path in [*OUTPUT_PATHS.values(), *_figure_paths()]
    }
    context = uncertainty_service.load_validated_research_data()
    catalog = recommendation_service._load_saved_catalog()
    row_data = _verify_catalog_linkage(
        context["development"], context["gaming_mask"], context["oof"], catalog
    )
    source_sha256 = _source_hashes(context)
    if "src/17_unsupervised_analysis.py" not in source_sha256:
        raise AssertionError("Smoke test 메타데이터용 분석 코드 지문이 없습니다.")
    sampled_rows = row_data.sample(n=120, random_state=42).sort_values(
        "development_row", kind="stable"
    )
    sampled_keys = set(sampled_rows["specification_key"])
    scopes = _analysis_scopes(sampled_rows.reset_index(drop=True))
    sampled_unique = scopes["unique_specifications"]
    (
        comparison,
        stability,
        profiles,
        assignments,
        pca_summary,
        pca_loadings,
        pca_state,
    ) = _kmeans_and_pca(scopes)
    stability = _compare_duplicate_influence(pca_state, stability)
    anomaly_summary, anomaly_scores, anomaly_cases, anomaly_state = (
        _isolation_forest_analysis(scopes)
    )
    if len(anomaly_state) != len(scopes) * len(FEATURE_SETS):
        raise AssertionError("Smoke Isolation Forest 분석 구성 수가 예상과 다릅니다.")
    for (scope, feature_set), item in pca_state.items():
        if TARGET_COLUMN in item["prep_details"]["encoded_feature_names"]:
            raise AssertionError("가격이 smoke PCA/K-Means 입력에 포함됐습니다.")
    report = _build_report(
        row_data=sampled_rows,
        scopes=scopes,
        comparison=comparison,
        stability=stability,
        profiles=profiles,
        pca_summary=pca_summary,
        anomaly_summary=anomaly_summary,
        prep_details={
            f"{scope}/{feature_set}": item["prep_details"]
            for (scope, feature_set), item in pca_state.items()
        },
        runtime_seconds=time.perf_counter() - started,
    )
    if "STEP 14" not in report or len(assignments) == 0 or len(pca_loadings) == 0:
        raise AssertionError("Smoke 보고서 또는 중간 분석 결과가 비었습니다.")
    if len(anomaly_scores) != sum(len(frame) for frame in scopes.values()) * len(
        FEATURE_SETS
    ):
        raise AssertionError("Smoke 이상 점수 행 수가 데이터 크기와 다릅니다.")
    with tempfile.TemporaryDirectory(
        prefix="step14_graph_smoke_", dir=RESULTS_DIR
    ) as temporary_directory:
        smoke_root = Path(temporary_directory)
        smoke_figure_dir = smoke_root / "figures"
        smoke_figures = _render_and_publish_figures(
            comparison,
            pca_state,
            anomaly_state,
            figure_dir=smoke_figure_dir,
        )
        if len(smoke_figures) != len(_figure_paths(smoke_figure_dir)):
            raise AssertionError("Smoke 그래프 개수가 예상과 다릅니다.")
        if not all(path.is_file() and path.stat().st_size > 0 for path in smoke_figures):
            raise AssertionError("Smoke 그래프 중 누락되거나 빈 파일이 있습니다.")
        dpi_values = [_png_resolution_dpi(path) for path in smoke_figures]
        if any(
            value is None or min(value) < 299.0
            for value in dpi_values
        ):
            raise AssertionError("Smoke 그래프 해상도가 300 DPI 기준에 미달합니다.")
        first_render_hashes = {
            path.name: _sha256_file(path) for path in smoke_figures
        }
        reused_figures = _render_and_publish_figures(
            comparison,
            pca_state,
            anomaly_state,
            figure_dir=smoke_figure_dir,
        )
        second_render_hashes = {
            path.name: _sha256_file(path) for path in reused_figures
        }
        if first_render_hashes != second_render_hashes:
            raise AssertionError("내용 일치 그래프의 재사용이 파일을 변경했습니다.")
    smoke_records = []
    for (scope, feature_set), item in pca_state.items():
        selected_row = item["metrics"].loc[item["metrics"]["selected_k"]].iloc[0]
        smoke_records.append(
            {
                "scope": scope,
                "feature_set": feature_set,
                "rows": len(item["frame"]),
                "encoded_features": len(item["encoded_names"]),
                "selected_k": int(item["selected_k"]),
                "silhouette": float(selected_row["silhouette_score"]),
            }
        )
    smoke_records.append(
        {
            "check": "all_contamination_settings",
            "anomaly_summary_rows": int(len(anomaly_summary)),
            "anomaly_case_rows": int(len(anomaly_cases)),
            "stability_rows": int(len(stability)),
        }
    )
    hashes_after = _locked_hashes()
    if hashes_before != hashes_after:
        raise RuntimeError("Smoke test 실행 중 개발 데이터 또는 최종 모델 지문이 바뀌었습니다.")
    formal_output_presence_after = {
        str(path): path.exists()
        for path in [*OUTPUT_PATHS.values(), *_figure_paths()]
    }
    if formal_output_presence != formal_output_presence_after:
        raise RuntimeError("Smoke test가 정식 결과 경로를 변경했습니다.")
    if len(sampled_keys) == 0 or len(sampled_unique) == 0:
        raise AssertionError("Smoke test 사양 중복 통합 결과가 비었습니다.")
    duration = time.perf_counter() - started
    result = {
        "status": "passed",
        "smoke_sample_rows": len(sampled_rows),
        "smoke_unique_specifications": len(sampled_unique),
        "catalog_groups_checked": len(catalog),
        "source_files_hashed": len(source_sha256),
        "smoke_figures_generated": len(smoke_figures),
        "matching_existing_figures_reused": len(reused_figures),
        "expected_actual_figure_paths_match": True,
        "minimum_smoke_figure_dpi": min(
            min(value) for value in dpi_values if value is not None
        ),
        "price_excluded_from_fit": True,
        "independent_test_data_used": False,
        "model_and_development_hashes_unchanged": True,
        "runtime_seconds": duration,
        "checks": smoke_records,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def run_full_analysis() -> dict:
    started = time.perf_counter()
    started_at = datetime.now().astimezone().isoformat()
    _check_output_collisions()
    hashes_before = _locked_hashes()
    context = uncertainty_service.load_validated_research_data()
    catalog = recommendation_service._load_saved_catalog()
    row_data = _verify_catalog_linkage(
        context["development"], context["gaming_mask"], context["oof"], catalog
    )
    scopes = _analysis_scopes(row_data)
    source_sha256 = _source_hashes(context)
    print(
        "[unsupervised] 데이터 확인 완료: 450 gaming rows, "
        "372 unique specifications; price excluded from model inputs",
        flush=True,
    )

    (
        comparison,
        stability,
        profiles,
        assignments,
        pca_summary,
        pca_loadings,
        pca_state,
    ) = _kmeans_and_pca(scopes)
    stability = _compare_duplicate_influence(pca_state, stability)
    (
        anomaly_summary,
        anomaly_scores,
        anomaly_cases,
        anomaly_state,
    ) = _isolation_forest_analysis(scopes)
    runtime_seconds = time.perf_counter() - started
    report = _build_report(
        row_data,
        scopes,
        comparison,
        stability,
        profiles,
        pca_summary,
        anomaly_summary,
        {
            f"{scope}/{feature_set}": state["prep_details"]
            for (scope, feature_set), state in pca_state.items()
        },
        runtime_seconds,
    )
    if hashes_before != _locked_hashes():
        raise RuntimeError(
            "분석 계산 중 development.csv 또는 최종 모델 지문이 변경됐습니다. "
            "요청 결과는 저장하지 않았습니다."
        )

    figures = _render_and_publish_figures(comparison, pca_state, anomaly_state)
    outputs = {
        OUTPUT_PATHS["cluster_comparison"]: comparison,
        OUTPUT_PATHS["cluster_stability"]: stability,
        OUTPUT_PATHS["cluster_profiles"]: profiles,
        OUTPUT_PATHS["cluster_assignments"]: assignments,
        OUTPUT_PATHS["pca_summary"]: pca_summary,
        OUTPUT_PATHS["pca_loadings"]: pca_loadings,
        OUTPUT_PATHS["anomaly_summary"]: anomaly_summary,
        OUTPUT_PATHS["anomaly_scores"]: anomaly_scores,
        OUTPUT_PATHS["anomaly_cases"]: anomaly_cases,
    }
    for path, frame in outputs.items():
        _write_new_csv(path, frame)
    _write_new_text(OUTPUT_PATHS["report"], report)
    hashes_after = _locked_hashes()
    if hashes_before != hashes_after:
        raise RuntimeError(
            "결과 저장 후 development.csv 또는 최종 모델 지문이 변경됐습니다."
        )
    output_sha256 = {
        path.relative_to(PROJECT_ROOT).as_posix(): _sha256_file(path)
        for path in [*outputs, OUTPUT_PATHS["report"], *figures]
    }
    configuration = {
        "analysis_scope": "development gaming rows only; no independent test data",
        "gaming_observation_rows": 450,
        "unique_specification_groups": 372,
        "target_column_excluded_from_all_unsupervised_fits": True,
        "constant_is_gaming_excluded": True,
        "feature_sets": FEATURE_SETS,
        "numeric_preprocessing": "median imputation + StandardScaler",
        "categorical_preprocessing": "constant missing token + dense OneHotEncoder(handle_unknown='ignore')",
        "kmeans": {
            "k_values": list(K_VALUES),
            "random_state": 42,
            "n_init": N_INIT,
            "algorithm": "lloyd",
            "selection_minimum_cluster_size": (
                f"max({SELECTION_MIN_CLUSTER_ABSOLUTE}, "
                f"ceil({SELECTION_MIN_CLUSTER_FRACTION:.2f} * n))"
            ),
            "silhouette_tie_tolerance": SILHOUETTE_TIE_TOLERANCE,
            "stability_seeds": list(STABILITY_SEEDS),
        },
        "pca": {
            "solver": "full",
            "clustering_uses_pca_coordinates": False,
            "visualization_components": [1, 2],
        },
        "isolation_forest": {
            "contamination": list(CONTAMINATION_LEVELS),
            "n_estimators": ISOLATION_FOREST_TREES,
            "random_state": ISOLATION_FOREST_SEED,
            "anomaly_score": "-score_samples; higher values are more unusual",
        },
        "mode_preprocessing_details": {
            f"{scope}/{feature_set}": {
                key: value
                for key, value in state["prep_details"].items()
                if key != "encoded_feature_names"
            }
            for (scope, feature_set), state in pca_state.items()
        },
        "price_unit_status": "unconfirmed",
        "observation_time_status": "unknown",
    }
    fingerprint_material = json.dumps(
        {"source_sha256": source_sha256, "configuration": configuration},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    metadata = {
        "stage": "unsupervised_analysis",
        "status": "completed",
        "run_fingerprint": hashlib.sha256(fingerprint_material).hexdigest(),
        "started_at": started_at,
        "runtime_seconds": runtime_seconds,
        "configuration": configuration,
        "development_rows": int(len(context["development"])),
        "gaming_rows": int(context["gaming_mask"].sum()),
        "unique_specification_groups": int(
            row_data["specification_key"].nunique()
        ),
        "oof_rows_linked": int(len(row_data)),
        "independent_test_data_used": False,
        "external_network_access": False,
        "final_model_modified": False,
        "development_data_modified": False,
        "integrity_before": hashes_before,
        "integrity_after": hashes_after,
        "source_sha256": source_sha256,
        "output_sha256": output_sha256,
        "warnings": [
            "Price, OOF residuals and is_gaming were excluded from unsupervised model inputs.",
            "Cluster and anomaly labels are exploratory and do not indicate game performance, data error, or product authenticity.",
            "Observed price currency and collection time are unconfirmed.",
        ],
        "finished_at": datetime.now().astimezone().isoformat(),
    }
    _write_new_json(OUTPUT_PATHS["metadata"], metadata)
    print(
        f"[unsupervised] 완료: {len(comparison)} K-Means 비교 행, "
        f"{len(anomaly_scores)} 이상 점수 행, {len(figures)}개 그래프; "
        f"{runtime_seconds:.2f}s",
        flush=True,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="작은 표본으로 계산 경로만 검사하고 결과 파일은 저장하지 않습니다.",
    )
    arguments = parser.parse_args()
    if arguments.smoke_test:
        _run_smoke_test()
    else:
        run_full_analysis()


if __name__ == "__main__":
    main()
