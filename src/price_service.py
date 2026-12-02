"""최종 Joblib 모델을 이용한 게이밍 노트북 가격 예측 서비스 함수입니다."""

import hashlib
import json
import os
import tempfile
import time
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

import features as feature_engineering


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "src"
DEVELOPMENT_CSV = PROJECT_ROOT / "data" / "processed" / "development.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "laptopworth_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
INPUT_OPTIONS_PATH = PROJECT_ROOT / "models" / "input_options.json"
GAMING_INPUT_OPTIONS_PATH = PROJECT_ROOT / "models" / "gaming_input_options.json"

TARGET_COLUMN = "Final Price"
UNKNOWN = feature_engineering.UNKNOWN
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
MODEL_INPUT_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
REQUIRED_USER_FIELDS = [
    "Brand",
    "Model",
    "CPU",
    "GPU",
    "RAM",
    "Storage",
    "Storage type",
    "Screen",
    "Touch",
    "Status",
]
WRITE_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 1.0
MODEL_FORMAT_VERSION = 1
INPUT_OPTIONS_FORMAT_VERSION = 2
GAMING_OPTIONS_FORMAT_VERSION = 2
SPECIFICATION_COMBINATION_COLUMNS = [
    "Brand",
    "Model",
    "cpu_family",
    "cpu_model",
    "cpu_generation",
    "cpu_suffix",
    "gpu_model",
    "gpu_family",
    "gpu_generation",
    "RAM",
    "Storage",
    "Storage type",
    "Screen",
    "Touch",
    "Status",
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_atomically(
    path: Path,
    text: str,
    *,
    allow_replace: bool = False,
) -> None:
    """같은 폴더의 임시 파일을 교체하고 OneDrive 권한 오류는 재시도합니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not allow_replace:
        raise FileExistsError(f"기존 파일을 덮어쓰지 않습니다: {path}")

    for attempt in range(WRITE_ATTEMPTS):
        temporary_path = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.stem}.",
                suffix=".tmp",
                dir=path.parent,
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            temporary_path.write_text(text, encoding="utf-8-sig")
            if path.exists() and not allow_replace:
                raise FileExistsError(f"저장 중 대상 파일이 생겼습니다: {path}")
            os.replace(temporary_path, path)
            return
        except PermissionError:
            if attempt + 1 == WRITE_ATTEMPTS:
                raise
            time.sleep(RETRY_DELAY_SECONDS * (attempt + 1))
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def _load_model_metadata() -> dict:
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"모델 메타데이터가 없습니다: {METADATA_PATH}")
    return json.loads(METADATA_PATH.read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=1)
def load_model() -> dict:
    """최종 앙상블과 메타데이터를 한 번만 읽어 이후 호출에서 재사용합니다."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"최종 모델 파일이 없습니다. 먼저 학습을 완료하세요: {MODEL_PATH}"
        )
    metadata = _load_model_metadata()
    if metadata.get("model_format_version") != MODEL_FORMAT_VERSION:
        raise ValueError("모델 메타데이터의 파일 형식 버전이 지원되지 않습니다.")
    if metadata.get("model_input_columns") != MODEL_INPUT_COLUMNS:
        raise ValueError(
            "저장된 모델의 입력 특성이 현재 서비스 입력 특성과 다릅니다."
        )

    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict):
        raise TypeError("Joblib 파일이 예상한 모델 아티팩트 형식이 아닙니다.")
    if artifact.get("model_format_version") != MODEL_FORMAT_VERSION:
        raise ValueError("지원하지 않는 최종 모델 파일 형식입니다.")
    if artifact.get("model_input_columns") != MODEL_INPUT_COLUMNS:
        raise ValueError(
            "Joblib 모델의 입력 특성이 현재 서비스 입력 특성과 다릅니다."
        )
    if artifact.get("target_column") != TARGET_COLUMN:
        raise ValueError("Joblib 모델의 예측 대상이 예상과 다릅니다.")
    if artifact.get("weights") != {
        "ridge": 0.5,
        "gradient_boosting": 0.5,
    }:
        raise ValueError("저장된 모델의 앙상블 가중치가 50:50이 아닙니다.")

    expected_parameters = {
        "Ridge Regression": {"alpha": 2, "random_state": 42},
        "Gradient Boosting Regressor": {
            "learning_rate": 0.15,
            "max_depth": 4,
            "min_samples_leaf": 6,
            "n_estimators": 300,
            "subsample": 0.85,
            "random_state": 42,
        },
    }
    if artifact.get("parameters") != expected_parameters:
        raise ValueError("저장된 모델 설정이 확정한 최종 설정과 다릅니다.")
    return artifact


def _boolean_mask(values: pd.Series) -> np.ndarray:
    if values.isna().any():
        raise ValueError("개발 데이터의 is_gaming에 결측값이 있습니다.")
    normalized = values.astype(str).str.strip().str.casefold()
    valid_values = {"true", "false"}
    if not set(normalized.unique()).issubset(valid_values):
        raise ValueError("개발 데이터의 is_gaming 값이 True/False가 아닙니다.")
    return normalized.eq("true").to_numpy(dtype=bool)


def _unique_strings(values: pd.Series) -> list[str]:
    unique = {
        str(value)
        for value in values.tolist()
        if not pd.isna(value)
    }
    return sorted(unique, key=str.casefold)


def cpu_input_from_features(cpu_family: object, cpu_model: object) -> str:
    """dev CSV에 저장된 CPU 파생 열로 재사용 가능한 입력 예시를 구성합니다."""
    family = str(cpu_family) if not pd.isna(cpu_family) else UNKNOWN
    model = str(cpu_model) if not pd.isna(cpu_model) else UNKNOWN
    if family == UNKNOWN or model == UNKNOWN:
        return UNKNOWN
    return f"{family} {model}"


def _cpu_features_as_processed(cpu_input: object) -> dict[str, object]:
    """기존 추출값을 CSV 재로드 시의 결측 표현과 맞춥니다."""
    extracted = feature_engineering.extract_cpu_features(cpu_input)
    if extracted["cpu_suffix"] == "None":
        extracted["cpu_suffix"] = pd.NA
    return extracted


def _gpu_input_value(gpu_input: object) -> object:
    if feature_engineering.normalize_text(gpu_input) == (
        feature_engineering.normalize_text(UNKNOWN)
    ):
        return None
    return gpu_input


def _gpu_features_as_processed(gpu_input: object) -> dict[str, str]:
    """처리 데이터의 Unknown 표기를 원본 결측값처럼 기존 함수에 전달합니다."""
    return feature_engineering.extract_gpu_features(_gpu_input_value(gpu_input))


def _build_input_options(development: pd.DataFrame) -> dict:
    required = {
        "is_gaming",
        "Brand",
        "Model",
        "Status",
        "Storage type",
        "Touch",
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
    }
    missing = sorted(required - set(development.columns))
    if missing:
        raise ValueError(
            "개발 데이터에 옵션 생성에 필요한 열이 없습니다: "
            + ", ".join(missing)
        )

    gaming_mask = _boolean_mask(development["is_gaming"])
    gaming = development.loc[gaming_mask]
    if gaming.empty:
        raise ValueError("개발 데이터에 게이밍 노트북이 없습니다.")

    product_pairs = (
        gaming[["Brand", "Model"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["Brand", "Model"], kind="stable")
    )
    brand_model_options = [
        {"brand": str(row.Brand), "model": str(row.Model)}
        for row in product_pairs.itertuples(index=False)
    ]

    cpu_mapping = (
        development[
            ["cpu_family", "cpu_model", "cpu_generation", "cpu_suffix"]
        ]
        .drop_duplicates()
        .sort_values(
            ["cpu_family", "cpu_model", "cpu_generation", "cpu_suffix"],
            kind="stable",
            na_position="last",
        )
    )
    cpu_options = []
    for row in cpu_mapping.itertuples(index=False):
        input_name = cpu_input_from_features(row.cpu_family, row.cpu_model)
        derived = _cpu_features_as_processed(input_name)
        serializable_derived = {
            column: None if pd.isna(value) else str(value)
            for column, value in derived.items()
        }
        cpu_options.append(
            {
                "cpu_input": input_name,
                **serializable_derived,
            }
        )

    gpu_options = []
    for gpu_name in _unique_strings(development["gpu_model"]):
        gpu_options.append(
            {
                "gpu_input": gpu_name,
                **_gpu_features_as_processed(gpu_name),
            }
        )

    numeric_options = {}
    numeric_ranges = {}
    for column in NUMERIC_COLUMNS:
        numeric_values = pd.to_numeric(development[column], errors="coerce")
        known_values = numeric_values.dropna()
        numeric_options[column] = sorted(
            {float(value) for value in known_values.tolist()}
        )
        if known_values.empty:
            raise ValueError(f"개발 데이터에 유효한 {column} 값이 없습니다.")
        numeric_ranges[column] = {
            "minimum": float(known_values.min()),
            "maximum": float(known_values.max()),
        }

    categorical_options = {
        column: _unique_strings(development[column])
        for column in (
            "Brand",
            "Model",
            "Status",
            "Storage type",
            "Touch",
            "cpu_family",
            "cpu_model",
            "cpu_generation",
            "cpu_suffix",
            "gpu_model",
            "gpu_family",
            "gpu_generation",
        )
    }

    return {
        "format_version": INPUT_OPTIONS_FORMAT_VERSION,
        "source_data": "data/processed/development.csv",
        "development_data_sha256": _sha256_file(DEVELOPMENT_CSV),
        "development_rows": int(len(development)),
        "gaming_development_rows": int(gaming_mask.sum()),
        "brand_model_combinations": brand_model_options,
        "numeric_options": numeric_options,
        "numeric_training_ranges": numeric_ranges,
        "categorical_options": categorical_options,
        "cpu_options": cpu_options,
        "cpu_option_note": (
            "전처리된 development.csv에는 원본 Laptop 열이 없습니다. "
            "cpu_input은 실제 학습 데이터에 보존된 cpu_family와 cpu_model을 "
            "결합한 입력 예시이며, 파생값은 기존 extract_cpu_features로 "
            "계산했습니다."
        ),
        "gpu_options": gpu_options,
        "gpu_option_note": (
            "gpu_input은 development.csv의 정규화된 gpu_model 값이며, "
            "파생값은 기존 extract_gpu_features로 계산했습니다."
        ),
        "price_unit": {
            "status": "unconfirmed",
            "unit": None,
            "note": (
                "프로젝트 README.md와 results/data_analysis.txt, "
                "최종 평가 문서에서 출처나 통화 단위를 확인할 수 없습니다. "
                "USD 또는 KRW로 추정하지 않았습니다."
            ),
        },
    }


def _specification_value_key(column: str, value: object) -> str:
    if pd.isna(value):
        return "<missing>"
    if column in NUMERIC_COLUMNS:
        return format(float(value), ".12g")
    return str(value)


def specification_combination_key(row: Mapping[str, object]) -> str:
    """사양 특성을 정해진 순서로 직렬화해 실제 관측 조합과 비교합니다."""
    values = [
        _specification_value_key(column, row[column])
        for column in SPECIFICATION_COMBINATION_COLUMNS
    ]
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))


def build_gaming_input_options(development: pd.DataFrame) -> dict:
    """게이밍 개발 행의 개별 옵션과 실제 관측된 전체 사양 조합을 만듭니다."""
    missing = [
        column
        for column in SPECIFICATION_COMBINATION_COLUMNS + ["is_gaming"]
        if column not in development.columns
    ]
    if missing:
        raise ValueError(
            "게이밍 옵션을 만들 필수 열이 없습니다: " + ", ".join(missing)
        )

    gaming_mask = _boolean_mask(development["is_gaming"])
    gaming = development.loc[gaming_mask, SPECIFICATION_COMBINATION_COLUMNS]
    if gaming.empty:
        raise ValueError("게이밍 개발 데이터가 비어 있습니다.")

    configurations = {}
    for row in gaming.to_dict(orient="records"):
        key = specification_combination_key(row)
        if key not in configurations:
            values = {}
            for column in SPECIFICATION_COMBINATION_COLUMNS:
                value = row[column]
                if pd.isna(value):
                    values[column] = None
                elif column in NUMERIC_COLUMNS:
                    values[column] = float(value)
                else:
                    values[column] = str(value)
            configurations[key] = {
                "combination_key": key,
                "values": values,
                "row_count": 0,
            }
        configurations[key]["row_count"] += 1

    product_pairs = (
        gaming[["Brand", "Model"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["Brand", "Model"], kind="stable")
    )
    brand_model_options = [
        {"brand": str(row.Brand), "model": str(row.Model)}
        for row in product_pairs.itertuples(index=False)
    ]

    cpu_mapping = (
        gaming[["cpu_family", "cpu_model", "cpu_generation", "cpu_suffix"]]
        .drop_duplicates()
        .sort_values(
            ["cpu_family", "cpu_model", "cpu_generation", "cpu_suffix"],
            kind="stable",
            na_position="last",
        )
    )
    cpu_options = []
    for row in cpu_mapping.itertuples(index=False):
        cpu_input = cpu_input_from_features(row.cpu_family, row.cpu_model)
        derived = _cpu_features_as_processed(cpu_input)
        cpu_options.append(
            {
                "cpu_input": cpu_input,
                **{
                    column: None if pd.isna(value) else str(value)
                    for column, value in derived.items()
                },
            }
        )

    gpu_options = [
        {
            "gpu_input": gpu_name,
            **_gpu_features_as_processed(gpu_name),
        }
        for gpu_name in _unique_strings(gaming["gpu_model"])
    ]
    numeric_options = {}
    numeric_ranges = {}
    for column in NUMERIC_COLUMNS:
        numeric_values = pd.to_numeric(gaming[column], errors="coerce")
        known_values = numeric_values.dropna()
        numeric_options[column] = sorted(
            {float(value) for value in known_values.tolist()}
        )
        if not known_values.empty:
            numeric_ranges[column] = {
                "minimum": float(known_values.min()),
                "maximum": float(known_values.max()),
            }

    return {
        "format_version": GAMING_OPTIONS_FORMAT_VERSION,
        "source_data": "data/processed/development.csv",
        "development_data_sha256": _sha256_file(DEVELOPMENT_CSV),
        "development_rows": int(len(development)),
        "gaming_development_rows": int(gaming_mask.sum()),
        "combination_fields": SPECIFICATION_COMBINATION_COLUMNS,
        "observed_combination_count": len(configurations),
        "brand_model_combinations": brand_model_options,
        "cpu_options": cpu_options,
        "gpu_options": gpu_options,
        "numeric_options": numeric_options,
        "numeric_training_ranges": numeric_ranges,
        "observed_combinations": sorted(
            configurations.values(),
            key=lambda row: row["combination_key"],
        ),
        "original_laptop_text_available": "Laptop" in development.columns,
        "cpu_input_note": (
            "development.csv에는 원본 Laptop 열이 없어 CPU 입력 예시는 "
            "기존 cpu_family와 cpu_model 파생값에서 구성합니다."
        ),
        "gpu_input_note": (
            "development.csv의 gpu_model은 정규화된 값입니다. "
            "원본 표기 대소문자는 보존되지 않았습니다."
        ),
        "storage_zero_semantics": "unknown; passed through without interpretation",
        "price_unit": {
            "status": "unconfirmed",
            "unit": None,
        },
    }


def save_gaming_input_options(development: pd.DataFrame | None = None) -> dict:
    """게이밍 옵션 JSON을 생성하거나 동일 데이터의 구버전을 갱신합니다."""
    if not DEVELOPMENT_CSV.is_file():
        raise FileNotFoundError(f"개발 데이터를 찾을 수 없습니다: {DEVELOPMENT_CSV}")
    current_hash = _sha256_file(DEVELOPMENT_CSV)
    if GAMING_INPUT_OPTIONS_PATH.is_file():
        current = json.loads(
            GAMING_INPUT_OPTIONS_PATH.read_text(encoding="utf-8-sig")
        )
        if current.get("development_data_sha256") != current_hash:
            raise ValueError(
                "gaming_input_options.json이 현재 development.csv와 다릅니다. "
                "파일을 직접 검토한 뒤 갱신하세요."
            )
        if current.get("format_version") == GAMING_OPTIONS_FORMAT_VERSION:
            return current

    source = development
    if source is None:
        source = pd.read_csv(DEVELOPMENT_CSV, encoding="utf-8-sig")
    options = build_gaming_input_options(source)
    _write_text_atomically(
        GAMING_INPUT_OPTIONS_PATH,
        json.dumps(options, ensure_ascii=False, indent=2) + "\n",
        allow_replace=GAMING_INPUT_OPTIONS_PATH.exists(),
    )
    return options


@lru_cache(maxsize=1)
def load_gaming_input_options() -> dict:
    return save_gaming_input_options()


def _read_or_create_input_options() -> dict:
    if not DEVELOPMENT_CSV.is_file():
        raise FileNotFoundError(
            f"입력 옵션에 사용할 개발 데이터를 찾을 수 없습니다: {DEVELOPMENT_CSV}"
        )
    current_hash = _sha256_file(DEVELOPMENT_CSV)
    if INPUT_OPTIONS_PATH.is_file():
        options = json.loads(INPUT_OPTIONS_PATH.read_text(encoding="utf-8-sig"))
        if options.get("development_data_sha256") != current_hash:
            raise ValueError(
                "input_options.json이 현재 development.csv와 일치하지 않습니다. "
                "기존 파일을 확인한 뒤 직접 갱신해 주세요."
            )
        if options.get("format_version") == INPUT_OPTIONS_FORMAT_VERSION:
            return options
        development = pd.read_csv(DEVELOPMENT_CSV, encoding="utf-8-sig")
        options = _build_input_options(development)
        _write_text_atomically(
            INPUT_OPTIONS_PATH,
            json.dumps(options, ensure_ascii=False, indent=2) + "\n",
            allow_replace=True,
        )
        return options

    development = pd.read_csv(DEVELOPMENT_CSV, encoding="utf-8-sig")
    options = _build_input_options(development)
    _write_text_atomically(
        INPUT_OPTIONS_PATH,
        json.dumps(options, ensure_ascii=False, indent=2) + "\n",
    )
    return options


@lru_cache(maxsize=1)
def load_input_options() -> dict:
    """development.csv에서 만든 선택 옵션을 한 번 읽어 재사용합니다."""
    return _read_or_create_input_options()


def _warning_record(
    code: str,
    message: str,
    *,
    field: str | None = None,
    details: dict | None = None,
    severity: str = "warning",
) -> dict:
    return {
        "code": code,
        "severity": severity,
        "field": field,
        "message_ko": message,
        "details": details or {},
    }


def _validate_user_input(
    user_input: Mapping[str, object],
) -> tuple[dict, list[dict]]:
    """검증을 수행하고 UI가 활용할 구조화 경고를 돌려줍니다."""
    if not isinstance(user_input, Mapping):
        raise TypeError("노트북 입력은 필드명과 값으로 된 딕셔너리여야 합니다.")

    warning_records = []
    missing = [field for field in REQUIRED_USER_FIELDS if field not in user_input]
    if missing:
        raise ValueError(
            "입력하지 않은 필수 항목이 있습니다: " + ", ".join(missing)
        )

    forbidden = {
        TARGET_COLUMN.casefold(),
        "final_price",
        "group_id",
        "row_number",
        "row_index",
        "development_row",
    }
    forbidden_fields = [
        str(field)
        for field in user_input
        if str(field).casefold() in forbidden
    ]
    if forbidden_fields:
        raise ValueError(
            "가격·그룹·행 번호는 입력할 수 없습니다: "
            + ", ".join(forbidden_fields)
        )
    unexpected_fields = [
        str(field)
        for field in user_input
        if field not in REQUIRED_USER_FIELDS
    ]
    if unexpected_fields:
        raise ValueError(
            "지원하지 않는 입력 항목입니다: " + ", ".join(unexpected_fields)
        )

    validated = dict(user_input)
    for column in ("Brand", "Model"):
        value = user_input[column]
        if value is None or not str(value).strip():
            raise ValueError(f"{column} 값을 비워 둘 수 없습니다.")
        validated[column] = str(value).strip()

    for column in ("Status", "Storage type", "Touch"):
        value = user_input[column]
        missing_value = (
            value is None
            or pd.isna(value)
            or not str(value).strip()
        )
        if missing_value:
            validated[column] = None
            warning_records.append(
                _warning_record(
                    "MISSING_OPTIONAL_CATEGORY",
                    f"{column}이 비어 있어 Pipeline의 기존 결측값 대체를 사용합니다.",
                    field=column,
                )
            )
        else:
            validated[column] = str(value).strip()

    for column in NUMERIC_COLUMNS:
        if isinstance(user_input[column], (bool, np.bool_)):
            raise ValueError(f"{column}은 bool이 아닌 숫자로 입력해야 합니다.")
        try:
            numeric_value = float(user_input[column])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{column}은 숫자로 입력해야 합니다.") from error
        minimum_is_zero_allowed = column == "Storage"
        invalid_minimum = (
            numeric_value < 0
            if minimum_is_zero_allowed
            else numeric_value <= 0
        )
        if not np.isfinite(numeric_value) or invalid_minimum:
            if minimum_is_zero_allowed:
                raise ValueError(
                    f"{column}은 0 이상의 유한한 숫자여야 합니다."
                )
            raise ValueError(f"{column}은 0보다 큰 유한한 숫자여야 합니다.")
        validated[column] = numeric_value

    for column in ("CPU", "GPU"):
        value = user_input[column]
        if value is not None and not str(value).strip():
            validated[column] = None
        elif value is not None:
            validated[column] = str(value).strip()

    if not feature_engineering.classify_gaming_product(
        validated["Brand"], validated["Model"]
    ):
        raise ValueError(
            "게이밍 제품군 규칙과 일치하지 않습니다. "
            "development.csv에 있는 브랜드·모델 조합을 확인하세요."
        )

    options = load_input_options()
    gaming_options = load_gaming_input_options()
    brand_key = feature_engineering.normalize_text(validated["Brand"])
    model_key = feature_engineering.normalize_text(validated["Model"])
    known_pairs = {
        (
            feature_engineering.normalize_text(pair["brand"]),
            feature_engineering.normalize_text(pair["model"]),
        )
        for pair in options["brand_model_combinations"]
    }
    if (brand_key, model_key) not in known_pairs:
        warning_records.append(
            _warning_record(
                "UNSEEN_GAMING_PRODUCT",
                "게이밍 제품군 규칙과 일치하지만 개발 데이터에서 관측되지 않은 "
                "브랜드·모델 조합입니다.",
                field="Brand/Model",
                details={"brand": brand_key, "model": model_key},
            )
        )

    category_values = options["categorical_options"]
    derived_cpu = _cpu_features_as_processed(validated["CPU"])
    derived_gpu = _gpu_features_as_processed(validated["GPU"])
    category_checks = {
        "Brand": validated["Brand"],
        "Model": validated["Model"],
        "Status": validated["Status"],
        "Storage type": validated["Storage type"],
        "Touch": validated["Touch"],
        **derived_cpu,
        **derived_gpu,
    }
    if derived_cpu["cpu_model"] == UNKNOWN:
        warning_records.append(
            _warning_record(
                "CPU_FEATURE_UNKNOWN",
                "CPU 모델을 추출하지 못했습니다. Unknown 범주로 예측합니다.",
                field="CPU",
            )
        )
    if derived_gpu["gpu_model"] == UNKNOWN:
        warning_records.append(
            _warning_record(
                "GPU_FEATURE_UNKNOWN",
                "GPU 모델을 추출하지 못했습니다. Unknown 범주로 예측합니다.",
                field="GPU",
            )
        )

    for column, value in category_checks.items():
        normalized_value = (
            feature_engineering.normalize_category(value)
            if column in {"Brand", "Model", "Status", "Storage type", "Touch"}
            else value
        )
        if pd.isna(normalized_value):
            continue
        known = category_values.get(column, [])
        if str(normalized_value) not in known:
            warning_records.append(
                _warning_record(
                    "UNSEEN_CATEGORY",
                    f"{column} 값 {normalized_value!r}은 학습 데이터에서 "
                    "확인되지 않았습니다.",
                    field=column,
                    details={"value": str(normalized_value)},
                )
            )

    for column in NUMERIC_COLUMNS:
        value = validated[column]
        limits = options["numeric_training_ranges"][column]
        if value < limits["minimum"] or value > limits["maximum"]:
            warning_records.append(
                _warning_record(
                    "OUTSIDE_TRAINING_RANGE",
                    f"{column}={value:g}은 학습 범위 "
                    f"{limits['minimum']:g}~{limits['maximum']:g}를 벗어납니다.",
                    field=column,
                    details={
                        "value": value,
                        "minimum": limits["minimum"],
                        "maximum": limits["maximum"],
                    },
                )
            )
    if validated["Storage"] == 0:
        warning_records.append(
            _warning_record(
                "STORAGE_ZERO_SEMANTICS_UNKNOWN",
                "Storage=0은 학습 데이터에 관측됐지만 의미가 확인되지 않아 "
                "그대로 전달합니다.",
                field="Storage",
                details={"value": 0},
            )
        )
    if not gaming_options["observed_combinations"]:
        raise ValueError("실제 게이밍 사양 조합 정보를 불러오지 못했습니다.")
    return validated, warning_records


def validate_user_input(user_input: Mapping[str, object]) -> dict:
    """검증 후 기존 API와 같은 dict를 돌려주고 경고는 Python warning으로 알립니다."""
    validated, warning_records = _validate_user_input(user_input)
    for warning in warning_records:
        warnings.warn(
            warning["message_ko"],
            UserWarning,
            stacklevel=2,
        )
    return validated


def _features_from_validated_input(validated: Mapping[str, object]) -> pd.DataFrame:
    raw_row = {
        # 기존 특징 함수는 원본 Laptop 열 이름으로 CPU 텍스트를 받습니다.
        "Laptop": validated.get("CPU"),
        "GPU": _gpu_input_value(validated.get("GPU")),
        "Status": validated["Status"],
        "Brand": validated["Brand"],
        "Model": validated["Model"],
        "RAM": validated["RAM"],
        "Storage": validated["Storage"],
        "Storage type": validated["Storage type"],
        "Screen": validated["Screen"],
        "Touch": validated["Touch"],
    }
    features = feature_engineering.build_features(
        pd.DataFrame([raw_row]), include_target=False
    )
    if features["is_gaming"].isna().any() or not bool(
        features["is_gaming"].iloc[0]
    ):
        raise ValueError("변환된 입력이 게이밍 노트북으로 분류되지 않았습니다.")
    missing = [column for column in MODEL_INPUT_COLUMNS if column not in features]
    if missing:
        raise ValueError(
            "기존 특성 생성 함수가 모델 입력을 만들지 못했습니다: "
            + ", ".join(missing)
        )
    model_features = features[MODEL_INPUT_COLUMNS].copy()
    # read_csv가 문자열 "None"을 결측값으로 읽으므로 학습 입력과 맞춥니다.
    model_features["cpu_suffix"] = model_features["cpu_suffix"].replace(
        "None", pd.NA
    )
    for column in NUMERIC_COLUMNS:
        model_features[column] = pd.to_numeric(
            model_features[column], errors="coerce"
        )
    return model_features


def user_input_to_model_features_with_warnings(
    user_input: Mapping[str, object],
) -> tuple[pd.DataFrame, list[dict]]:
    """입력 특성과 아직 로그로만 흘리지 않은 UI용 구조화 경고를 반환합니다."""
    validated, warning_records = _validate_user_input(user_input)
    model_features = _features_from_validated_input(validated)
    observed_keys = {
        row["combination_key"]
        for row in load_gaming_input_options()["observed_combinations"]
    }
    combination_key = specification_combination_key(model_features.iloc[0])
    if combination_key not in observed_keys:
        warning_records.append(
            _warning_record(
                "UNOBSERVED_SPECIFICATION_COMBINATION",
                "각 입력값은 개별적으로 허용되지만 이 전체 사양 조합은 "
                "게이밍 개발 데이터에서 관측되지 않았습니다.",
                field="specification",
            )
        )
    return model_features, warning_records


def user_input_to_model_features(
    user_input: Mapping[str, object],
) -> pd.DataFrame:
    """기존 호환 API: 모델 특성을 반환하고 경고를 Python warning으로 표시합니다."""
    model_features, warning_records = user_input_to_model_features_with_warnings(
        user_input
    )
    for warning in warning_records:
        warnings.warn(warning["message_ko"], UserWarning, stacklevel=2)
    return model_features


def _prediction_warning_records(
    predicted_price: float,
    input_warnings: list[dict],
) -> tuple[str, bool, list[dict]]:
    records = list(input_warnings)
    if predicted_price <= 0:
        records.append(
            _warning_record(
                "NON_POSITIVE_PREDICTION",
                "최종 예측값이 0 이하이므로 정상적인 적정 가격으로 표시하면 안 됩니다.",
                field="predicted_price",
                details={"raw_prediction": predicted_price},
                severity="error",
            )
        )
        return "invalid_price", False, records
    if records:
        return "caution", True, records
    return "valid", True, records


def predict_laptop(
    user_input: Mapping[str, object],
    *,
    include_diagnostics: bool = False,
) -> dict:
    """노트북 한 대의 두 개별 모델 예측값과 50:50 최종값을 반환합니다."""
    results = predict_laptops(
        [user_input], include_diagnostics=include_diagnostics
    )
    result = {
        "ridge_prediction": float(results.loc[0, "ridge_prediction"]),
        "gradient_boosting_prediction": float(
            results.loc[0, "gradient_boosting_prediction"]
        ),
        "predicted_price": float(results.loc[0, "predicted_price"]),
    }
    if include_diagnostics:
        result.update(
            {
                "prediction_status": results.loc[0, "prediction_status"],
                "is_valid_price": bool(results.loc[0, "is_valid_price"]),
                "warnings": results.loc[0, "warnings"],
            }
        )
    return result


def predict_laptops(
    user_inputs: Sequence[Mapping[str, object]],
    *,
    include_diagnostics: bool = False,
) -> pd.DataFrame:
    """일괄 예측; 선택적으로 구조화 경고와 유효 가격 상태를 포함합니다."""
    if isinstance(user_inputs, (str, bytes)) or not isinstance(
        user_inputs, Sequence
    ):
        raise TypeError("일괄 예측 입력은 노트북 딕셔너리의 목록이어야 합니다.")
    if not user_inputs:
        raise ValueError("일괄 예측할 노트북 입력이 없습니다.")

    feature_rows = []
    warning_rows = []
    for index, user_input in enumerate(user_inputs, start=1):
        try:
            model_features, input_warnings = (
                user_input_to_model_features_with_warnings(user_input)
            )
            feature_rows.append(model_features)
            warning_rows.append(input_warnings)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{index}번째 노트북 입력 오류: {error}") from error
    model_features = pd.concat(feature_rows, ignore_index=True)
    if list(model_features.columns) != MODEL_INPUT_COLUMNS:
        raise ValueError("생성된 모델 입력 특성 16개의 이름 또는 순서가 다릅니다.")

    artifact = load_model()
    ridge_predictions = artifact["ridge_pipeline"].predict(model_features)
    gradient_boosting_predictions = artifact[
        "gradient_boosting_pipeline"
    ].predict(model_features)
    weights = artifact["weights"]
    predictions = (
        weights["ridge"] * ridge_predictions
        + weights["gradient_boosting"] * gradient_boosting_predictions
    )
    if not (
        np.isfinite(ridge_predictions).all()
        and np.isfinite(gradient_boosting_predictions).all()
        and np.isfinite(predictions).all()
    ):
        raise ValueError("모델이 유한하지 않은 가격 예측값을 반환했습니다.")

    results = pd.DataFrame(
        {
            "ridge_prediction": ridge_predictions.astype(float),
            "gradient_boosting_prediction": gradient_boosting_predictions.astype(
                float
            ),
            "predicted_price": predictions.astype(float),
        }
    )
    if not include_diagnostics:
        for input_warnings, prediction in zip(warning_rows, predictions):
            _, _, records = _prediction_warning_records(
                float(prediction), input_warnings
            )
            for record in records:
                warnings.warn(record["message_ko"], UserWarning, stacklevel=2)
        return results

    statuses = []
    valid_prices = []
    all_warnings = []
    for input_warnings, prediction in zip(warning_rows, predictions):
        status, is_valid, records = _prediction_warning_records(
            float(prediction), input_warnings
        )
        statuses.append(status)
        valid_prices.append(is_valid)
        all_warnings.append(records)
    results["prediction_status"] = statuses
    results["is_valid_price"] = valid_prices
    results["warnings"] = all_warnings
    return results


def predict_one(user_input: Mapping[str, object], *, include_diagnostics: bool = False) -> dict:
    """단일 예측 함수의 간결한 별칭입니다."""
    return predict_laptop(user_input, include_diagnostics=include_diagnostics)


def predict_many(
    user_inputs: Sequence[Mapping[str, object]],
    *,
    include_diagnostics: bool = False,
) -> pd.DataFrame:
    """일괄 예측 함수의 간결한 별칭입니다."""
    return predict_laptops(
        user_inputs, include_diagnostics=include_diagnostics
    )

