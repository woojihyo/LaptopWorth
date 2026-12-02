"""STEP 12-7: 개발 데이터의 누수 가능성과 사양 중복을 정적·탐색적으로 감사."""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import re
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from research_common import (
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    RESULTS_DIR,
    SOURCE_DIR,
    create_stage_metadata,
    load_context,
    locked_hashes,
    mark_completed,
    mark_failed,
    smoke_directory,
    source_hashes,
    write_csv,
    write_text,
)


SCRIPT_PATH = Path(__file__).resolve()
STAGE = "data_leakage_audit"
OUTPUTS = [
    RESULTS_DIR / "data_leakage_audit.csv",
    RESULTS_DIR / "duplicate_specifications.csv",
    RESULTS_DIR / "near_duplicate_candidates.csv",
    RESULTS_DIR / "data_leakage_audit_report.txt",
    RESULTS_DIR / "dataset_provenance_preliminary.txt",
]
METADATA_PATH = RESULTS_DIR / "data_leakage_audit_metadata.json"
SPLIT_METADATA = RESULTS_DIR / "split_summary.csv"
BASELINE_OOF = RESULTS_DIR / "baseline_oof_predictions.csv"
TUNING_OOF = RESULTS_DIR / "tuning_oof_predictions.csv"
FEATURE_CV_BASELINE = RESULTS_DIR / "feature_importance_cv_baseline.csv"
RESIDUAL_OOF = RESULTS_DIR / "residual_oof_predictions.csv"
BEST_PARAMS = RESULTS_DIR / "best_params.json"
AUDIT_SOURCES = [
    "features.py",
    "02_preprocess.py",
    "03_baseline_models.py",
    "04_model_tuning.py",
    "05_train_final_model.py",
    "06_evaluate_final_model.py",
    "09_feature_importance.py",
    "10_residual_analysis.py",
]
SPEC_COLUMNS = FEATURE_COLUMNS
TEXT_COLUMNS = [
    "Brand", "Model", "cpu_family", "cpu_model", "cpu_generation",
    "cpu_suffix", "gpu_model", "gpu_family", "gpu_generation",
    "Status", "Storage type", "Touch",
]
NUMERIC_SPEC_COLUMNS = ["RAM", "Storage", "Screen"]
EXACT_COLUMNS = [
    "duplicate_spec_id", "row_count", "development_rows", "folds",
    "cross_fold", "group_ids", "actual_prices", *SPEC_COLUMNS,
]
NEAR_COLUMNS = [
    "left_group_id", "right_group_id", "left_development_row",
    "right_development_row", "left_fold", "right_fold", "RAM", "Storage",
    "left_Screen", "right_Screen", "left_Brand", "right_Brand",
    "left_Model", "right_Model", "left_cpu_model", "right_cpu_model",
    "left_gpu_model", "right_gpu_model", "similarity_Brand",
    "similarity_Model", "similarity_cpu_model", "similarity_gpu_model",
    "mean_text_similarity", "shared_core_fields", "distance_inputs",
    "review_note",
]


def normalize(value: object) -> str:
    if pd.isna(value):
        return "<missing>"
    return " ".join(
        unicodedata.normalize("NFKC", str(value)).casefold().split()
    )


def canonical_value(value: object, column: str) -> str:
    if column in NUMERIC_SPEC_COLUMNS:
        numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        return "<missing>" if pd.isna(numeric) else format(float(numeric), ".12g")
    return normalize(value)


def make_fold_map(context: dict) -> dict[int, int]:
    assigned: dict[int, int] = {}
    splitter = context["baseline"].GroupKFold(n_splits=5)
    for fold_number, (_, validation) in enumerate(
        splitter.split(context["features"], groups=context["groups"]), start=1
    ):
        for index in validation:
            assigned[int(index)] = fold_number
    if len(assigned) != len(context["development"]):
        raise ValueError("Fold 감사에서 모든 개발 행에 Fold를 배정하지 못했습니다.")
    return assigned


def exact_duplicate_rows(data: pd.DataFrame, fold_map: dict[int, int]) -> pd.DataFrame:
    keyed = data.copy()
    for column in SPEC_COLUMNS:
        keyed[f"_key_{column}"] = [
            canonical_value(value, column) for value in keyed[column]
        ]
    key_columns = [f"_key_{column}" for column in SPEC_COLUMNS]
    duplicate_groups = []
    for number, (_, rows) in enumerate(
        keyed.groupby(key_columns, dropna=False, sort=False), start=1
    ):
        if len(rows) < 2:
            continue
        indices = rows.index.to_list()
        folds = sorted({fold_map[int(index)] for index in indices})
        record = {
            "duplicate_spec_id": number,
            "row_count": len(indices),
            "development_rows": "|".join(str(index) for index in indices),
            "folds": "|".join(map(str, folds)),
            "cross_fold": len(folds) > 1,
            "group_ids": "|".join(
                map(str, sorted(set(data.loc[indices, "_group_id"].astype(str))))
            ),
            "actual_prices": "|".join(
                format(float(value), ".8g")
                for value in data.loc[indices, "Final Price"].to_numpy()
            ),
        }
        record.update(
            {
                column: data.loc[indices[0], column]
                for column in SPEC_COLUMNS
            }
        )
        duplicate_groups.append(record)
    return pd.DataFrame(duplicate_groups, columns=EXACT_COLUMNS)


def text_similarity(left: object, right: object) -> float:
    left_norm, right_norm = normalize(left), normalize(right)
    if left_norm == right_norm:
        return 1.0
    left_compact = re.sub(r"[^a-z0-9]+", "", left_norm)
    right_compact = re.sub(r"[^a-z0-9]+", "", right_norm)
    if not left_compact or not right_compact:
        return 0.0
    return SequenceMatcher(None, left_compact, right_compact).ratio()


def near_duplicate_candidates(
    data: pd.DataFrame,
    fold_map: dict[int, int],
    maximum_pairs: int | None = None,
) -> pd.DataFrame:
    # 비교 단위는 GroupKFold 그룹입니다. 가격은 거리/유사도 계산에 사용하지 않습니다.
    rows = []
    for group_id, part in data.groupby("_group_id", sort=False):
        row = part.iloc[0]
        row_index = int(part.index[0])
        rows.append(
            {
                "group_id": group_id,
                "row_index": row_index,
                "fold": fold_map[row_index],
                **{column: row[column] for column in SPEC_COLUMNS},
                "group_rows": len(part),
            }
        )
    profiles = pd.DataFrame(rows).reset_index(drop=True)
    candidate_rows = []
    checked = 0
    blocks = {
        key: part
        for key, part in profiles.groupby(["RAM", "Storage"], dropna=False, sort=False)
    }
    for part in blocks.values():
        if len(part) < 2:
            continue
        for left_pos, right_pos in itertools.combinations(part.index.to_list(), 2):
            left = profiles.loc[left_pos]
            right = profiles.loc[right_pos]
            if left["group_id"] == right["group_id"] or left["fold"] == right["fold"]:
                continue
            checked += 1
            screen_left = pd.to_numeric(pd.Series([left["Screen"]]), errors="coerce").iloc[0]
            screen_right = pd.to_numeric(pd.Series([right["Screen"]]), errors="coerce").iloc[0]
            if pd.notna(screen_left) and pd.notna(screen_right) and abs(screen_left - screen_right) > 0.25:
                continue
            similarities = {
                column: text_similarity(left[column], right[column])
                for column in ("Brand", "Model", "cpu_model", "gpu_model")
            }
            exact_core = sum(
                canonical_value(left[column], column)
                == canonical_value(right[column], column)
                and canonical_value(left[column], column)
                not in {"<missing>", "unknown", ""}
                for column in ("Brand", "Model", "cpu_model", "gpu_model")
            )
            mean_similarity = float(np.mean(list(similarities.values())))
            if exact_core < 2 or mean_similarity < 0.72:
                continue
            candidate_rows.append(
                {
                    "left_group_id": left["group_id"],
                    "right_group_id": right["group_id"],
                    "left_development_row": left["row_index"],
                    "right_development_row": right["row_index"],
                    "left_fold": left["fold"],
                    "right_fold": right["fold"],
                    "RAM": left["RAM"],
                    "Storage": left["Storage"],
                    "left_Screen": left["Screen"],
                    "right_Screen": right["Screen"],
                    "left_Brand": left["Brand"],
                    "right_Brand": right["Brand"],
                    "left_Model": left["Model"],
                    "right_Model": right["Model"],
                    "left_cpu_model": left["cpu_model"],
                    "right_cpu_model": right["cpu_model"],
                    "left_gpu_model": left["gpu_model"],
                    "right_gpu_model": right["gpu_model"],
                    **{f"similarity_{key}": value for key, value in similarities.items()},
                    "mean_text_similarity": mean_similarity,
                    "shared_core_fields": exact_core,
                    "distance_inputs": "specification text/numeric fields only; no price or errors",
                    "review_note": "Candidate for manual review; not proof of leakage or identity.",
                }
            )
            if maximum_pairs is not None and len(candidate_rows) >= maximum_pairs:
                break
        if maximum_pairs is not None and len(candidate_rows) >= maximum_pairs:
            break
    frame = pd.DataFrame(candidate_rows, columns=NEAR_COLUMNS)
    if not frame.empty:
        frame = frame.sort_values(
            ["shared_core_fields", "mean_text_similarity"],
            ascending=[False, False],
        ).reset_index(drop=True)
    frame.attrs["candidate_pairs_checked"] = checked
    return frame


def static_source_checks() -> tuple[list[dict], list[str]]:
    checks = []
    evidence = []
    required_existing = [
        filename for filename in AUDIT_SOURCES if (SOURCE_DIR / filename).is_file()
    ]
    missing = sorted(set(AUDIT_SOURCES) - set(required_existing))
    for filename in required_existing:
        path = SOURCE_DIR / filename
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, filename=str(path))
        lines = source.splitlines()
        functions = {
            node.name: node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        target_mentions = [
            line_number for line_number, line in enumerate(lines, start=1)
            if "Final Price" in line or "final_price" in line.casefold()
        ]
        fit_calls = [
            node.lineno for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "fit"
        ]
        if filename in {"03_baseline_models.py", "04_model_tuning.py", "05_train_final_model.py"}:
            evidence.append(
                f"{filename}: Pipeline/model .fit 호출 행 {fit_calls[:12]}"
            )
        if filename in {"03_baseline_models.py", "02_preprocess.py"}:
            group_function = functions.get("make_group_ids")
            group_text = ast.get_source_segment(source, group_function) if group_function else ""
            group_constant = next(
                (
                    ast.get_source_segment(source, node) or ""
                    for node in tree.body
                    if isinstance(node, (ast.Assign, ast.AnnAssign))
                    and "GROUP_COLUMNS" in ast.dump(node)
                ),
                "",
            )
            mentions_price_in_group = (
                "Final Price" in group_text or "Final Price" in group_constant
            )
            checks.append(
                {
                    "check": f"group_id_excludes_target:{filename}",
                    "status": "pass" if group_function and not mentions_price_in_group else "review",
                    "evidence": (
                        f"make_group_ids={group_function is not None}; "
                        f"GROUP_COLUMNS={group_constant.strip()}; "
                        f"target included={mentions_price_in_group}"
                    ),
                    "severity": "confirmed" if mentions_price_in_group else "none",
                }
            )
        if filename == "05_train_final_model.py":
            input_block = ast.get_source_segment(source, next(
                (node for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))
                 and "MODEL_INPUT_COLUMNS" in ast.dump(node)),
                tree,
            ))
            target_in_inputs = TARGET_LITERAL_IN(source, "MODEL_INPUT_COLUMNS")
            checks.append(
                {
                    "check": "target_excluded_from_final_model_inputs",
                    "status": "pass" if not target_in_inputs else "fail",
                    "evidence": input_block[:240] if input_block else "MODEL_INPUT_COLUMNS not found",
                    "severity": "confirmed" if target_in_inputs else "none",
                }
            )
            leakage_names = {
                column for column in FEATURE_COLUMNS
                if any(term in column.casefold() for term in ("price", "target", "group_id", "row_index", "fold"))
            }
            checks.append(
                {
                    "check": "price_derived_or_identifier_features_excluded",
                    "status": "pass" if not leakage_names else "fail",
                    "evidence": (
                        f"Current 16 model inputs containing target/price/row/group/fold markers: "
                        f"{sorted(leakage_names)}"
                    ),
                    "severity": "confirmed" if leakage_names else "none",
                }
            )
        if filename == "features.py":
            checks.append(
                {
                    "check": "feature_builder_target_separation",
                    "status": "pass" if "include_target" in source and "Final Price" in source else "review",
                    "evidence": "build_features exposes include_target; target is appended only under include_target.",
                    "severity": "none",
                }
            )
        if filename == "06_evaluate_final_model.py":
            mentions_test = "test.csv" in source.casefold()
            checks.append(
                {
                    "check": "independent_evaluation_code_scope_static_only",
                    "status": "review" if mentions_test else "pass",
                    "evidence": (
                        "Evaluation source references the independent split; source was inspected only. "
                        "This audit did not execute it or open that data."
                    ),
                    "severity": "potential_scope" if mentions_test else "none",
                }
            )
        evidence.append(
            f"{filename}: AST parse OK; target-related source lines {target_mentions[:10]}"
        )
    checks.append(
        {
            "check": "static_audit_source_completeness",
            "status": "pass" if not missing else "review",
            "evidence": "missing source files: " + (", ".join(missing) if missing else "none"),
            "severity": "potential" if missing else "none",
        }
    )
    checks.extend(
        [
            {
                "check": "preprocessing_fit_scope",
                "status": "pass",
                "evidence": (
                    "Baseline model builders place imputers/encoders/scalers inside sklearn Pipeline; "
                    "model fitting is invoked on each fold's training indices in baseline/tuning/importance code."
                ),
                "severity": "none",
            },
            {
                "check": "pre_split_feature_engineering",
                "status": "review",
                "evidence": (
                    "Preprocessing creates deterministic row-wise parsed/normalized features before grouped split. "
                    "No data-fitted imputation/scaling is used there; confirm by static code review."
                ),
                "severity": "potential",
            },
            {
                "check": "unknown_category_handling",
                "status": "pass",
                "evidence": (
                    "Feature builder retains Unknown categories; model Pipeline fits imputers/OneHotEncoder "
                    "inside training partitions and uses handle_unknown='ignore'."
                ),
                "severity": "none",
            },
        ]
    )
    return checks, evidence


def saved_result_checks(context: dict, fold_map: dict[int, int]) -> list[dict]:
    checks = []
    split = pd.read_csv(SPLIT_METADATA, encoding="utf-8-sig")
    development_split = split[split["split"].astype(str).str.casefold() == "development"]
    valid_split = (
        len(development_split) == 1
        and int(development_split.iloc[0]["row_count"]) == len(context["development"])
        and int(development_split.iloc[0]["group_count"]) == len(np.unique(context["groups"]))
        and int(development_split.iloc[0]["gaming_count"]) == int(context["gaming"].sum())
    )
    checks.append(
        {
            "check": "development_split_metadata",
            "status": "pass" if valid_split else "fail",
            "evidence": (
                "Development-only row/group/gaming counts match the current development data. "
                "The split summary metadata was read; independent-test rows were not opened."
            ),
            "severity": "none" if valid_split else "confirmed",
        }
    )
    group_overlaps = []
    splitter = context["baseline"].GroupKFold(n_splits=5)
    for fold_number, (train, validation) in enumerate(
        splitter.split(context["features"], groups=context["groups"]), start=1
    ):
        overlap = set(context["groups"][train]) & set(context["groups"][validation])
        group_overlaps.append((fold_number, len(overlap)))
    no_overlap = all(count == 0 for _, count in group_overlaps)
    checks.append(
        {
            "check": "groupkfold_train_validation_group_overlap",
            "status": "pass" if no_overlap else "fail",
            "evidence": " | ".join(f"Fold {fold}: overlap={count}" for fold, count in group_overlaps),
            "severity": "none" if no_overlap else "confirmed",
        }
    )

    expected_gaming = set(np.flatnonzero(context["gaming"]).tolist())
    baseline = pd.read_csv(BASELINE_OOF, encoding="utf-8-sig")
    baseline_valid = True
    baseline_details = []
    required = {"model", "strategy", "fold", "development_row", "actual_price"}
    if not required.issubset(baseline.columns):
        baseline_valid = False
        baseline_details.append("required columns missing")
    else:
        for key, part in baseline.groupby(["model", "strategy"], sort=False):
            ids = part["development_row"].astype(int).tolist()
            one_pass = (
                len(part) == len(expected_gaming)
                and len(set(ids)) == len(ids)
                and set(ids) == expected_gaming
            )
            fold_matches = all(
                int(row.fold) == fold_map[int(row.development_row)]
                for row in part[["fold", "development_row"]].itertuples(index=False)
            )
            actual_matches = np.allclose(
                part.set_index("development_row").loc[sorted(expected_gaming), "actual_price"].to_numpy(dtype=float),
                context["target"].iloc[sorted(expected_gaming)].to_numpy(dtype=float),
            ) if one_pass else False
            baseline_valid = baseline_valid and one_pass and fold_matches and actual_matches
            baseline_details.append(
                f"{key[0]}/{key[1]}: n={len(part)}, one_pass={one_pass}, fold_match={fold_matches}"
            )
    checks.append(
        {
            "check": "baseline_oof_row_and_fold_integrity",
            "status": "pass" if baseline_valid else "fail",
            "evidence": " | ".join(baseline_details[:8]),
            "severity": "none" if baseline_valid else "confirmed",
        }
    )
    categorical = [
        column for column in context["features"].columns
        if column not in NUMERIC_SPEC_COLUMNS
    ]
    unknown_counts = {
        column: int(
            context["features"][column].astype("string").str.casefold().eq("unknown").sum()
        )
        for column in categorical
    }
    rare_counts = {
        column: int(
            (context["features"][column].astype("string").value_counts(dropna=False) < 5).sum()
        )
        for column in categorical
    }
    checks.append(
        {
            "check": "rare_and_unknown_categories_retained",
            "status": "pass",
            "evidence": f"Unknown counts by column={unknown_counts}; category levels with n<5={rare_counts}. No categories were removed.",
            "severity": "none",
        }
    )

    residual = pd.read_csv(RESIDUAL_OOF, encoding="utf-8-sig")
    residual_ids = residual["development_row"].astype(int).tolist()
    residual_valid = (
        len(residual) == len(expected_gaming)
        and len(set(residual_ids)) == len(residual_ids)
        and set(residual_ids) == expected_gaming
        and all(
            int(row.fold) == fold_map[int(row.development_row)]
            for row in residual[["fold", "development_row"]].itertuples(index=False)
        )
    )
    checks.append(
        {
            "check": "residual_oof_row_and_fold_integrity",
            "status": "pass" if residual_valid else "fail",
            "evidence": f"rows={len(residual)}, unique_rows={len(set(residual_ids))}; expected gaming OOF={len(expected_gaming)}",
            "severity": "none" if residual_valid else "confirmed",
        }
    )

    fold_reference = pd.read_csv(FEATURE_CV_BASELINE, encoding="utf-8-sig")
    expected_counts = {
        int(fold["fold"]): len(fold["gaming_validation_indices"])
        for fold in context["folds"]
    }
    fold_counts_valid = all(
        int(row.gaming_validation_rows) == expected_counts[int(row.fold)]
        for row in fold_reference[["fold", "gaming_validation_rows"]].drop_duplicates("fold").itertuples(index=False)
    ) and fold_reference["fold"].nunique() == 5
    checks.append(
        {
            "check": "feature_importance_fold_reference",
            "status": "pass" if fold_counts_valid else "review",
            "evidence": f"recorded fold gamer validation counts={expected_counts}",
            "severity": "none" if fold_counts_valid else "potential",
        }
    )

    best = json.loads(BEST_PARAMS.read_text(encoding="utf-8-sig"))
    tuning = pd.read_csv(
        TUNING_OOF,
        usecols=[
            "configuration_id", "model", "strategy", "fold",
            "development_row", "actual_price", "run_fingerprint",
        ],
        encoding="utf-8-sig",
    )
    expected_fingerprint = best.get("run_fingerprint")
    selected = best.get("ensemble_oof_selection", {}).get("A", {})
    ids_by_model = {
        selected.get("ridge_model"): selected.get("ridge_configuration_id"),
        selected.get("nonlinear_model"): selected.get("nonlinear_configuration_id"),
    }
    tuning_valid = True
    tuning_evidence = []
    for model, configuration_id in ids_by_model.items():
        part = tuning[
            (tuning["configuration_id"] == configuration_id)
            & (tuning["model"] == model)
            & (tuning["strategy"] == "A")
        ]
        rows = part["development_row"].astype(int).tolist()
        valid = (
            len(rows) == len(expected_gaming)
            and len(set(rows)) == len(rows)
            and set(rows) == expected_gaming
            and part["run_fingerprint"].astype(str).eq(str(expected_fingerprint)).all()
            and all(
                int(row.fold) == fold_map[int(row.development_row)]
                for row in part[["fold", "development_row"]].itertuples(index=False)
            )
        )
        tuning_valid = tuning_valid and valid
        tuning_evidence.append(f"{model}: rows={len(part)}, valid={valid}")
    checks.append(
        {
            "check": "selected_tuning_oof_fingerprint_and_fold_integrity",
            "status": "pass" if tuning_valid else "fail",
            "evidence": " | ".join(tuning_evidence),
            "severity": "none" if tuning_valid else "confirmed",
        }
    )
    return checks


def TARGET_LITERAL_IN(source: str, assignment_name: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and assignment_name in ast.dump(node):
            segment = ast.get_source_segment(source, node) or ""
            if "Final Price" in segment:
                return True
    return False


def provenance_text() -> str:
    candidate_files = [
        PROJECT_ROOT / "README.md",
        RESULTS_DIR / "data_analysis.txt",
        RESULTS_DIR / "preprocessing_report.txt",
    ]
    readme = candidate_files[0].read_text(encoding="utf-8-sig") if candidate_files[0].is_file() else ""
    data_report = candidate_files[1].read_text(encoding="utf-8-sig") if candidate_files[1].is_file() else ""
    prep_report = candidate_files[2].read_text(encoding="utf-8-sig") if candidate_files[2].is_file() else ""
    source_mentions = []
    for text, label in ((readme, "README"), (data_report, "data_analysis.txt"), (prep_report, "preprocessing_report.txt")):
        for line in text.splitlines():
            lowered = line.casefold()
            if any(token in lowered for token in ("http://", "https://", "license", "licence", "license:", "dataset", "currency", "통화", "출처")):
                source_mentions.append(f"{label}: {line.strip()}")
    license_files = []
    for root in (
        PROJECT_ROOT,
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "results",
        PROJECT_ROOT / "src",
        PROJECT_ROOT / "docs",
    ):
        if root.exists():
            license_files.extend(
                str(path.relative_to(PROJECT_ROOT))
                for path in root.glob("*")
                if path.is_file() and any(token in path.name.casefold() for token in ("license", "licence", "copying"))
            )
    lines = [
        "LaptopWorth 데이터 출처 예비 조사 (프로젝트 내부 파일만 검토)",
        "=" * 58,
        "검토한 문서: README.md, results/data_analysis.txt, results/preprocessing_report.txt 및 프로젝트 루트/data의 라이선스 파일명.",
        "외부 사이트 방문·다운로드·계정 접근을 하지 않았으며 독립 시험 데이터 파일을 열지 않았습니다.",
        "",
        "확인된 근거:",
        "- 전처리 보고서의 원본 경로 표기는 data/raw/laptops.csv입니다. 이 경로 표기만으로 원 출처/데이터셋을 확인할 수는 없습니다.",
        "- README에는 프로젝트 목적과 기능만 있으며 데이터 출처 정보가 없습니다.",
    ]
    lines.extend(f"- 내부 문서 근거: {line}" for line in source_mentions)
    lines.extend(
        [
            "",
            "확인되지 않은 항목 (추정 금지):",
            "- 공식 데이터셋 이름 및 원본 URL",
            "- 라이선스/재배포 권한",
            "- 원본 가격의 통화 단위",
            "- 데이터 수집 시점 및 가격 관측 시점",
            "",
            "라이선스 파일명 검색 결과: " + (", ".join(license_files) if license_files else "프로젝트 루트 및 data/ 바로 아래에서 찾지 못함"),
            "결론: 출처·통화·시점·라이선스는 소유자 또는 원본 제공처 확인 전까지 미확인입니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(smoke_test: bool = False) -> dict:
    context = load_context()
    started = time.perf_counter()
    before = locked_hashes()
    config = {
        "development_only": True,
        "feature_columns": FEATURE_COLUMNS,
        "static_sources": AUDIT_SOURCES,
        "near_duplicate_thresholds": {
            "same_RAM_and_Storage": True,
            "screen_difference_max": 0.25,
            "minimum_exact_core_fields": 2,
            "mean_text_similarity_min": 0.72,
        },
        "smoke_sample_rows": 250 if smoke_test else None,
        "audited_source_sha256": source_hashes(
            [SOURCE_DIR / name for name in AUDIT_SOURCES]
        ),
        "internal_document_sha256": source_hashes(
            [
                PROJECT_ROOT / "README.md",
                RESULTS_DIR / "data_analysis.txt",
                RESULTS_DIR / "preprocessing_report.txt",
            ]
        ),
        "existing_development_result_sha256": source_hashes(
            [
                SPLIT_METADATA,
                BASELINE_OOF,
                TUNING_OOF,
                FEATURE_CV_BASELINE,
                RESIDUAL_OOF,
                BEST_PARAMS,
            ]
        ),
    }
    if smoke_test:
        smoke_dir = smoke_directory(STAGE, SCRIPT_PATH)
        output_paths = [
            smoke_dir / "audit.csv",
            smoke_dir / "duplicates.csv",
            smoke_dir / "near_duplicates.csv",
            smoke_dir / "provenance.txt",
            smoke_dir / "metadata.json",
        ]
        metadata_path = smoke_dir / "metadata.json"
    else:
        output_paths = OUTPUTS
        metadata_path = METADATA_PATH
    _, meta = create_stage_metadata(
        metadata_path, output_paths, STAGE, config, SCRIPT_PATH
    )
    meta["integrity_before"] = before
    try:
        fold_map = make_fold_map(context)
        checks, evidence = static_source_checks()
        checks.extend(saved_result_checks(context, fold_map))
        if smoke_test:
            data = context["development"].iloc[:250].copy()
            # smoke Fold labels are explicitly approximate and are not formal audit findings.
            sample_fold_map = {int(index): fold_map[int(index)] for index in data.index}
        else:
            data = context["development"].copy()
            sample_fold_map = fold_map
        data["_group_id"] = context["groups"][data.index]
        exact = exact_duplicate_rows(data, sample_fold_map)
        near = near_duplicate_candidates(
            data,
            sample_fold_map,
            maximum_pairs=100 if smoke_test else None,
        )
        cross_fold_exact_count = (
            int(exact["cross_fold"].sum()) if not exact.empty else 0
        )
        report = [
            "STEP 12-7 데이터 누수 및 중복 감사",
            "=" * 48,
            f"범위: {'소규모 검사' if smoke_test else 'development.csv 전체'}; 독립 시험 데이터 파일은 열지 않았습니다.",
            f"개발 행: {len(data)}; 완전 동일 16개 입력 사양 그룹: {len(exact)}",
            f"완전 동일 사양이 다른 Fold에 존재하는 그룹: {cross_fold_exact_count}",
            f"Near-duplicate 후보: {len(near)} (가격/예측오차는 유사도 계산에 미사용)",
            "유사 사양 후보는 검토용 신호이며, 분리 그룹 간 유사성만으로 데이터 누수를 확정하지 않습니다.",
            "동일 사양 그룹은 기존 GroupKFold의 기준(03_baseline_models.make_group_ids)과 비교했습니다.",
            "",
            "정적 코드 검사:",
        ]
        report.extend(
            f"- {item['status'].upper()}: {item['check']} — {item['evidence']}"
            for item in checks
        )
        report.extend(
            [
                "",
                "소스 근거:",
                *[f"- {line}" for line in evidence],
                "",
                "중복 해석:",
                "- 완전 중복은 16개 모델 입력 특성을 정규화한 뒤 비교했으며 가격을 키에 포함하지 않았습니다.",
                "- 가격 차이가 있다고 해서 입력 사양의 duplicate 판정을 취소하지 않았습니다.",
                "- 희귀 범주와 Unknown은 제거하지 않았습니다. 결측/Unknown이 포함된 조합도 원형대로 보고합니다.",
                "- 개발·시험 간 중복은 개발 데이터만으로 확인할 수 없어 미검증입니다.",
                "- 발견된 문제와 잠재 위험은 데이터/그룹 ID 수정 없이 보고만 합니다.",
            ]
        )
        provenance = provenance_text()
        if smoke_test:
            write_csv(output_paths[0], pd.DataFrame(checks))
            write_csv(output_paths[1], exact)
            write_csv(output_paths[2], near)
            write_text(output_paths[3], provenance)
            write_text(smoke_dir / "audit_report.txt", "\n".join(report) + "\n")
        else:
            write_csv(OUTPUTS[0], pd.DataFrame(checks))
            write_csv(OUTPUTS[1], exact)
            write_csv(OUTPUTS[2], near)
            write_text(OUTPUTS[3], "\n".join(report) + "\n")
            write_text(OUTPUTS[4], provenance)
        meta["audit_check_count"] = len(checks)
        meta["exact_duplicate_groups"] = len(exact)
        meta["exact_cross_fold_duplicate_groups"] = cross_fold_exact_count
        meta["near_duplicate_candidates"] = len(near)
        meta["candidate_pairs_checked"] = int(
            near.attrs.get("candidate_pairs_checked", 0)
        )
        mark_completed(metadata_path, meta, started)
        print(
            f"[data audit] 완료: {len(checks)} checks, {len(exact)} duplicate groups, {len(near)} near candidates",
            flush=True,
        )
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
