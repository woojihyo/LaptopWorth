"""기초 특성을 만들고 제품 그룹 단위로 개발·시험 데이터를 분리합니다."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from features import (
    UNKNOWN,
    build_features,
    gaming_rules_as_lines,
    matched_gaming_rule,
    normalize_category,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_CSV = PROJECT_ROOT / "data" / "raw" / "laptops.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
DEVELOPMENT_CSV = PROCESSED_DIR / "development.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20


def read_source_csv(path: Path) -> pd.DataFrame:
    """UTF-8 계열을 먼저 읽고, 실패하면 Windows 한글 CSV의 CP949를 시도합니다."""
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949")


def make_group_ids(
    raw_data: pd.DataFrame, features: pd.DataFrame
) -> pd.Series:
    """가격과 상태를 제외한 제품·사양 정보로 같은 제품 그룹을 만듭니다."""
    group_columns = (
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
    )
    group_material = pd.DataFrame(index=raw_data.index)
    for column in group_columns:
        values = features[column]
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
                    "<missing>" if pd.isna(value) else str(value)
                )
            )

    # Status는 그룹 기준에서 제외해 신품과 리퍼 제품을 같은 그룹에 둡니다.
    group_codes = pd.MultiIndex.from_frame(group_material).factorize(sort=True)[0]
    return pd.Series(group_codes, index=raw_data.index, name="group_id")


def make_gaming_family_counts(
    raw_data: pd.DataFrame, features: pd.DataFrame
) -> pd.DataFrame:
    brands = raw_data["Brand"].map(normalize_category).fillna("(결측)")
    models = raw_data["Model"].map(normalize_category).fillna("(결측)")
    rules = [
        matched_gaming_rule(brand, model) or "해당 없음"
        for brand, model in zip(raw_data["Brand"], raw_data["Model"])
    ]

    counts = pd.DataFrame(
        {
            "brand_normalized": brands,
            "model_normalized": models,
            "is_gaming": features["is_gaming"].to_numpy(),
            "matched_rule": rules,
        }
    )
    return (
        counts.groupby(
            ["brand_normalized", "model_normalized", "is_gaming", "matched_rule"],
            dropna=False,
            sort=True,
        )
        .size()
        .rename("row_count")
        .reset_index()
    )


def _examples(values: pd.Series) -> str:
    known = values[values.astype(str) != UNKNOWN].astype(str)
    return "; ".join(known.drop_duplicates().head(5).tolist())


def make_feature_extraction_report(features: pd.DataFrame) -> pd.DataFrame:
    descriptions = {
        "cpu_family": "Laptop 문자열에서 추출한 CPU 제품군",
        "cpu_model": "Laptop 문자열에서 추출한 CPU 세부 모델명",
        "cpu_generation": (
            "Intel 세대 또는 AMD Ryzen 모델 시리즈 표기 "
            "(아키텍처 세대와 동일하다고 보장하지 않음)"
        ),
        "cpu_suffix": "CPU 모델명에서 추출한 접미사(U, H, HS, HX 등)",
        "gpu_model": "공백·대소문자를 정규화한 GPU 모델명",
        "gpu_family": "GPU 제품군(워크스테이션 RTX A는 별도 표기)",
        "gpu_generation": "모델명 접두부로 추정 가능한 GPU 시리즈",
    }
    rows = []
    for column, description in descriptions.items():
        values = features[column].astype(str)
        unknown_count = int((values == UNKNOWN).sum())
        extracted_count = len(values) - unknown_count
        rows.append(
            {
                "feature": column,
                "description": description,
                "extracted_count": extracted_count,
                "unknown_count": unknown_count,
                "extracted_percent": (
                    extracted_count * 100 / len(values) if len(values) else 0.0
                ),
                "examples": _examples(features[column]),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    raw_data: pd.DataFrame,
    features: pd.DataFrame,
    groups: pd.Series,
    development_indices,
    test_indices,
    development_groups: pd.Series,
    test_groups: pd.Series,
) -> pd.DataFrame:
    development = features.iloc[development_indices]
    test = features.iloc[test_indices]
    total_rows = len(features)
    total_groups = int(groups.nunique())

    split_summary = pd.DataFrame(
        [
            {
                "split": "development",
                "row_count": len(development),
                "row_percent": len(development) * 100 / total_rows,
                "group_count": int(development_groups.nunique()),
                "gaming_count": int(development["is_gaming"].sum()),
            },
            {
                "split": "test",
                "row_count": len(test),
                "row_percent": len(test) * 100 / total_rows,
                "group_count": int(test_groups.nunique()),
                "gaming_count": int(test["is_gaming"].sum()),
            },
        ]
    )

    overlap_count = len(set(development_groups) & set(test_groups))
    assert overlap_count == 0, "개발 데이터와 시험 데이터의 그룹이 겹칩니다."

    lines = [
        "LaptopWorth 데이터 전처리 및 그룹 분리 보고서",
        "=" * 48,
        f"원본 파일: {SOURCE_CSV.relative_to(PROJECT_ROOT)}",
        f"원본 행 수: {len(raw_data)}",
        f"개발 데이터 행 수: {len(development)}",
        f"독립 시험 데이터 행 수: {len(test)}",
        f"전체 제품·사양 그룹 수: {total_groups}",
        f"개발 데이터 그룹 수: {development_groups.nunique()}",
        f"시험 데이터 그룹 수: {test_groups.nunique()}",
        f"개발·시험 그룹 교집합: {overlap_count}",
        f"개발 데이터 게이밍 후보 수: {int(development['is_gaming'].sum())}",
        f"시험 데이터 게이밍 후보 수: {int(test['is_gaming'].sum())}",
        f"분리 방식: GroupShuffleSplit(test_size={TEST_SIZE}, random_state={RANDOM_STATE})",
        "",
        "잠정적 게이밍 제품군 규칙",
        "브랜드와 Model 값을 유니코드 NFKC, 대소문자 무시, 연속 공백 축약 후 "
        "정확히 비교합니다. GPU는 is_gaming 판정에 사용하지 않습니다.",
        *gaming_rules_as_lines(),
        "",
        "특성 및 누수 방지",
        "- Laptop 문자열은 CPU 정보 추출에만 사용하며 모델 입력에서 제외했습니다.",
        "- 행 번호와 group_id는 모델 입력과 분리 CSV에 포함하지 않았습니다.",
        "- Final Price는 예측 대상이며 입력 특성에 포함하지 않았습니다.",
        "- 가격을 이용한 특성은 만들지 않았고, 분리 과정에도 가격을 사용하지 않았습니다.",
        "- GPU 결측은 Unknown으로 기록했으며 내장 GPU로 간주하지 않았습니다.",
        "- RTX A 등 워크스테이션 표기는 GPU 계열로만 구분하고 게임 분류에 사용하지 않았습니다.",
        "- Intel Core 세대는 10세대 이상에서 모델 번호 첫 두 자리, 이전은 첫 자리를 사용했습니다.",
        "- Intel Core Ultra는 SKU 첫 자리로 Series를 표기했습니다.",
        "- AMD Ryzen은 SKU 첫 자리로 모델 시리즈를 표기하며 CPU 아키텍처 세대로 단정하지 않습니다.",
        "- GPU 시리즈는 모델명에서 추정 가능한 접두부만 기록하며 Unknown을 허용합니다.",
        "- 범주형 인코딩, 결측값 대체, 표준화는 하지 않았습니다. 이후 교차검증 Pipeline에서 수행해야 합니다.",
        "- 가격 수준이나 결측값을 이유로 행을 삭제하지 않았습니다.",
        "- 시험 데이터의 가격 분포와 성능 지표는 계산하지 않았습니다.",
        "",
        "저장 파일",
        "- data/processed/development.csv",
        "- data/processed/test.csv",
        "- results/preprocessing_report.txt",
        "- results/gaming_family_counts.csv",
        "- results/feature_extraction_report.csv",
        "- results/split_summary.csv",
    ]
    (RESULTS_DIR / "preprocessing_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8-sig"
    )
    return split_summary


def main() -> None:
    existing_splits = [
        path for path in (DEVELOPMENT_CSV, TEST_CSV) if path.exists()
    ]
    if existing_splits:
        paths = "\n".join(str(path) for path in existing_splits)
        raise FileExistsError(
            "분리 파일이 이미 있어 덮어쓰지 않습니다. 파일을 확인한 뒤 "
            f"직접 조치해 주세요:\n{paths}"
        )
    if not SOURCE_CSV.is_file():
        raise FileNotFoundError(f"원본 CSV 파일을 찾을 수 없습니다: {SOURCE_CSV}")

    raw_data = read_source_csv(SOURCE_CSV)
    features = build_features(raw_data, include_target=True)
    groups = make_group_ids(raw_data, features)

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    development_indices, test_indices = next(
        splitter.split(features.drop(columns=["Final Price"]), groups=groups)
    )
    development_groups = groups.iloc[development_indices]
    test_groups = groups.iloc[test_indices]
    overlap_count = len(set(development_groups) & set(test_groups))
    assert overlap_count == 0, "개발 데이터와 시험 데이터의 그룹이 겹칩니다."

    development = features.iloc[development_indices].reset_index(drop=True)
    test = features.iloc[test_indices].reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    development.to_csv(DEVELOPMENT_CSV, index=False, encoding="utf-8-sig")
    test.to_csv(TEST_CSV, index=False, encoding="utf-8-sig")

    gaming_family_counts = make_gaming_family_counts(raw_data, features)
    gaming_family_counts.to_csv(
        RESULTS_DIR / "gaming_family_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )
    feature_report = make_feature_extraction_report(features)
    feature_report.to_csv(
        RESULTS_DIR / "feature_extraction_report.csv",
        index=False,
        encoding="utf-8-sig",
    )
    split_summary = write_report(
        raw_data,
        features,
        groups,
        development_indices,
        test_indices,
        development_groups,
        test_groups,
    )
    split_summary.to_csv(
        RESULTS_DIR / "split_summary.csv", index=False, encoding="utf-8-sig"
    )

    print(f"개발 데이터 행 수: {len(development)}")
    print(f"독립 시험 데이터 행 수: {len(test)}")
    print(f"개발 데이터 게이밍 후보 수: {int(development['is_gaming'].sum())}")
    print(f"시험 데이터 게이밍 후보 수: {int(test['is_gaming'].sum())}")
    print(f"개발·시험 그룹 교집합: {overlap_count}")
    print(f"결과 저장 위치: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
