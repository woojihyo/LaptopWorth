"""게이밍 노트북 CSV의 기초 분석과 데이터 품질을 확인합니다."""

from pathlib import Path
import re

import pandas as pd


# 실행 위치가 달라도 이 파일의 위치를 기준으로 프로젝트 경로를 찾습니다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "laptops.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

NAME_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:ROG|TUF|Legion|Victus|Omen|Nitro|Predator|"
    r"Alienware|Razer\s*Blade)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
GPU_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:RTX|GTX)(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])Radeon\s*RX(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])RX\s*\d{3,4}[A-Z]?(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def read_source_csv(path: Path) -> pd.DataFrame:
    """UTF-8 계열을 먼저 시도하고, Windows 한글 CSV의 CP949도 지원합니다."""
    # 원본 파일은 읽기만 하며, 인코딩 오류일 때 CP949로 다시 읽습니다.
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949")


def clean_text(series: pd.Series) -> pd.Series:
    """공백뿐인 값을 결측과 같은 표기로 다룹니다."""
    return series.fillna("").astype(str).str.strip().replace("", "(결측)")


def format_category_counts(series: pd.Series) -> list[str]:
    values = clean_text(series)
    return [f"{value}: {count}" for value, count in values.value_counts().items()]


def format_capacity_counts(series: pd.Series) -> list[str]:
    """용량 값은 원본 표기를 유지하고 숫자 순서로 출력합니다."""
    cleaned = clean_text(series)
    numeric = pd.to_numeric(cleaned.where(cleaned != "(결측)"), errors="coerce")
    lines = [
        f"{value:g}: {count}"
        for value, count in numeric.value_counts().sort_index().items()
    ]

    missing_count = int((cleaned == "(결측)").sum())
    invalid_count = int(((cleaned != "(결측)") & numeric.isna()).sum())
    if missing_count:
        lines.append(f"(결측): {missing_count}")
    if invalid_count:
        lines.append(f"(숫자로 변환할 수 없는 값): {invalid_count}")
    return lines


def product_name_duplicate_counts(
    dataframe: pd.DataFrame, column: str
) -> tuple[int, int]:
    """제품명의 대소문자와 앞뒤 공백을 무시해 중복 여부를 확인합니다."""
    names = dataframe[column].fillna("").astype(str).str.strip().str.casefold()
    valid_names = names[names != ""]
    duplicate_mask = valid_names.duplicated(keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_name_count = int(valid_names[duplicate_mask].nunique())
    return duplicate_rows, duplicate_name_count


def main() -> None:
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"원본 CSV 파일을 찾을 수 없습니다: {CSV_PATH}")

    dataframe = read_source_csv(CSV_PATH)
    row_count, column_count = dataframe.shape
    missing_counts = dataframe.isna().sum()
    missing_values = pd.DataFrame(
        {
            "column": dataframe.columns,
            "missing_count": missing_counts.to_numpy(),
            "missing_percent": (
                missing_counts.to_numpy() * 100 / row_count
                if row_count
                else [0.0] * column_count
            ),
        }
    )

    report: list[str] = []

    def add_line(text: str = "") -> None:
        report.append(text)

    add_line("LaptopWorth 데이터 기초 분석")
    add_line("=" * 32)
    add_line(f"원본 파일: {CSV_PATH.relative_to(PROJECT_ROOT)}")
    add_line(f"전체 행 수: {row_count}")
    add_line(f"전체 열 수: {column_count}")
    add_line()
    add_line("컬럼명과 자료형")
    for column, dtype in dataframe.dtypes.items():
        add_line(f"- {column}: {dtype}")

    add_line()
    add_line("컬럼별 결측값")
    for _, row in missing_values.iterrows():
        add_line(
            f"- {row['column']}: {int(row['missing_count'])}개 "
            f"({row['missing_percent']:.2f}%)"
        )

    exact_duplicate_count = int(dataframe.duplicated().sum())
    add_line()
    add_line(
        "완전히 동일한 중복 행 수 "
        f"(첫 출현 이후 중복 행 기준): {exact_duplicate_count}"
    )

    product_name_column = next(
        (
            column
            for column in ("Laptop", "Product Name", "Product", "Name")
            if column in dataframe.columns
        ),
        None,
    )
    if product_name_column:
        duplicate_rows, duplicate_name_count = product_name_duplicate_counts(
            dataframe, product_name_column
        )
        add_line(
            f"제품명 중복 ({product_name_column}, 대소문자·앞뒤 공백 무시): "
            f"{duplicate_name_count}개 제품명, 해당 행 {duplicate_rows}개"
        )
    else:
        add_line("제품명 중복 여부: 제품명 컬럼을 찾지 못해 확인할 수 없습니다.")

    add_line()
    add_line("하드웨어 및 제품 상태 분포")
    for column, label in (
        ("Brand", "브랜드별 데이터 개수"),
        ("CPU", "CPU별 데이터 개수"),
        ("GPU", "GPU별 데이터 개수"),
        ("RAM", "RAM 용량 분포 (CSV 표기값)"),
        ("Storage", "저장장치 용량 분포 (CSV 표기값)"),
        ("Status", "제품 상태별 데이터 개수"),
    ):
        add_line(f"{label}:")
        if column not in dataframe.columns:
            add_line(f"- {column} 컬럼 없음")
            continue
        counts = (
            format_capacity_counts(dataframe[column])
            if column in ("RAM", "Storage")
            else format_category_counts(dataframe[column])
        )
        add_line(f"- {'; '.join(counts) if counts else '(데이터 없음)'}")

    status_column = "Status"
    if status_column in dataframe.columns:
        statuses = clean_text(dataframe[status_column]).str.casefold()
        new_count = int((statuses == "new").sum())
        refurbished_count = int(
            statuses.isin(("refurbished", "refurb", "renewed")).sum()
        )
        add_line(f"- 신품(New) 행 수: {new_count}")
        add_line(f"- 리퍼(Refurbished) 행 수: {refurbished_count}")

    name_columns = [
        column for column in ("Laptop", "Model") if column in dataframe.columns
    ]
    # 제품군명과 GPU 규칙을 별도로 적용해 두 결과를 비교합니다.
    if name_columns:
        combined_names = (
            dataframe[name_columns].fillna("").astype(str).agg(" ".join, axis=1)
        )
        name_candidates = combined_names.str.contains(NAME_PATTERN, na=False)
    else:
        name_candidates = pd.Series(False, index=dataframe.index)

    if "GPU" in dataframe.columns:
        gpu_candidates = (
            dataframe["GPU"].fillna("").astype(str).str.contains(GPU_PATTERN, na=False)
        )
    else:
        gpu_candidates = pd.Series(False, index=dataframe.index)

    intersection = name_candidates & gpu_candidates
    name_only = name_candidates & ~gpu_candidates
    gpu_only = gpu_candidates & ~name_candidates
    any_candidate = name_candidates | gpu_candidates

    add_line()
    add_line("게이밍 노트북 후보 분류")
    add_line(
        "- 제품군명 규칙: Laptop 및 Model 컬럼에서 "
        "ROG, TUF, Legion, Victus, Omen, Nitro, Predator, "
        "Alienware, Razer Blade 이름을 대소문자 구분 없이 검색"
    )
    add_line(
        "- GPU 규칙: GPU 컬럼에서 RTX, GTX, Radeon RX 또는 "
        "RX와 모델 번호 패턴을 검색"
    )
    add_line(f"- 제품군명 후보: {int(name_candidates.sum())}개")
    add_line(f"- GPU 후보: {int(gpu_candidates.sum())}개")
    add_line(f"- 두 기준의 교집합: {int(intersection.sum())}개")
    add_line(f"- 제품군명 후보에만 해당: {int(name_only.sum())}개")
    add_line(f"- GPU 후보에만 해당: {int(gpu_only.sum())}개")
    add_line(
        "- 주의: 외장 GPU 표기만으로 게이밍 노트북이라고 확정하지 않습니다. "
        "두 기준 모두 탐색용 후보이며 수동 검증이 필요합니다."
    )

    price_column = "Final Price" if "Final Price" in dataframe.columns else None
    add_line()
    add_line("데이터 품질 및 누수 가능성 점검")
    if price_column:
        # 가격의 분포나 시각화는 만들지 않고, 결측·변환·0 이하 여부만 셉니다.
        prices = pd.to_numeric(dataframe[price_column], errors="coerce")
        missing_price_count = int(dataframe[price_column].isna().sum())
        invalid_price_count = int(
            (dataframe[price_column].notna() & prices.isna()).sum()
        )
        nonpositive_price_count = int((prices.notna() & prices.le(0)).sum())
        add_line(f"- 가격 결측값 수 ({price_column}): {missing_price_count}")
        add_line(f"- 숫자로 변환할 수 없는 가격 값 수: {invalid_price_count}")
        add_line(f"- 0 이하 가격 수: {nonpositive_price_count}")
        add_line(
            f"- {price_column} 컬럼은 예측 대상이므로 입력 특성에 포함하면 "
            "직접적인 데이터 누수입니다."
        )
    else:
        add_line("- 가격 컬럼 'Final Price'가 없어 가격 품질을 확인할 수 없습니다.")

    review_columns = [
        column
        for column in dataframe.columns
        if column.casefold() in {"laptop", "model", "product name", "name", "id"}
    ]
    if review_columns:
        add_line(
            "- 식별자·제품 설명 검토 대상: "
            f"{', '.join(review_columns)}. 제품 정체성이나 사양을 담을 수 있으므로 "
            "특성으로 사용할지 별도 검토가 필요합니다."
        )
    add_line(
        "- 가격 단위와 통화는 출처를 확인하기 전까지 확정하지 않습니다."
    )
    add_line(
        "- 결측값이나 이상치가 있더라도 이 분석 단계에서 행을 임의로 삭제하지 않습니다."
    )
    add_line(
        "- 독립 시험 데이터 분리 전이므로 가격 분포 분석과 가격 기반 시각화는 "
        "수행하지 않았습니다."
    )

    # UTF-8 BOM을 사용해 Windows 스프레드시트에서도 한글을 쉽게 확인하게 합니다.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "data_analysis.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8-sig"
    )
    missing_values.to_csv(
        RESULTS_DIR / "missing_values.csv", index=False, encoding="utf-8-sig"
    )

    gaming_candidates = dataframe.loc[any_candidate].copy()
    candidate_name_flags = name_candidates.loc[any_candidate]
    candidate_gpu_flags = gpu_candidates.loc[any_candidate]
    gaming_candidates["제품군명_후보"] = candidate_name_flags
    gaming_candidates["GPU_후보"] = candidate_gpu_flags
    gaming_candidates["후보_구분"] = "GPU 후보만"
    gaming_candidates.loc[
        candidate_name_flags & candidate_gpu_flags, "후보_구분"
    ] = "제품군명과 GPU 모두"
    gaming_candidates.loc[
        candidate_name_flags & ~candidate_gpu_flags, "후보_구분"
    ] = "제품군명 후보만"
    gaming_candidates.to_csv(
        RESULTS_DIR / "gaming_candidates.csv", index=False, encoding="utf-8-sig"
    )

    print("\n".join(report))
    print()
    print(f"분석 결과 저장 위치: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
