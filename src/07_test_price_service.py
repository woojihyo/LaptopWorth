"""개발 데이터만으로 가격 예측 서비스의 입출력과 일관성을 확인합니다."""

import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import features
import price_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_CSV = PROJECT_ROOT / "data" / "processed" / "development.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "laptopworth_model.joblib"
REPORT_PATH = PROJECT_ROOT / "results" / "price_service_test_report.txt"
WRITE_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 1.0
SAMPLE_SIZE = 8


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_report_atomically(text: str) -> None:
    """같은 폴더의 임시 파일을 사용하고 OneDrive 권한 오류는 재시도합니다."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(WRITE_ATTEMPTS):
        temporary_path = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{REPORT_PATH.stem}.",
                suffix=".tmp",
                dir=REPORT_PATH.parent,
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            temporary_path.write_text(text, encoding="utf-8-sig")
            os.replace(temporary_path, REPORT_PATH)
            return
        except PermissionError:
            if attempt + 1 == WRITE_ATTEMPTS:
                raise
            time.sleep(RETRY_DELAY_SECONDS * (attempt + 1))
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def row_to_user_input(row: pd.Series) -> dict[str, object]:
    """전처리된 CPU 파생 열에서 기존 CPU 추출기가 받을 입력 예시를 만듭니다."""
    return {
        "Brand": row["Brand"],
        "Model": row["Model"],
        "CPU": price_service.cpu_input_from_features(
            row["cpu_family"], row["cpu_model"]
        ),
        "GPU": row["gpu_model"],
        "RAM": row["RAM"],
        "Storage": row["Storage"],
        "Storage type": row["Storage type"],
        "Screen": row["Screen"],
        "Touch": row["Touch"],
        "Status": row["Status"],
    }


def assert_feature_value_equal(actual: object, expected: object, column: str) -> None:
    """숫자는 허용 오차로, 범주는 같은 값인지 결측까지 비교합니다."""
    if pd.isna(actual) and pd.isna(expected):
        return
    if column in price_service.NUMERIC_COLUMNS:
        np.testing.assert_allclose(
            float(actual),
            float(expected),
            rtol=0.0,
            atol=1e-12,
            err_msg=f"{column} 특성이 기존 개발 데이터와 다릅니다.",
        )
        return
    if isinstance(actual, (bool, np.bool_)) or isinstance(
        expected, (bool, np.bool_)
    ):
        if bool(actual) != bool(expected):
            raise AssertionError(f"{column} 특성이 기존 개발 데이터와 다릅니다.")
        return
    if str(actual) != str(expected):
        raise AssertionError(f"{column} 특성이 기존 개발 데이터와 다릅니다.")


def assert_invalid_input(
    user_input: dict[str, object],
    expected_message: str,
) -> None:
    try:
        price_service.validate_user_input(user_input)
    except ValueError as error:
        if expected_message not in str(error):
            raise AssertionError(
                f"오류 메시지에 {expected_message!r}가 없습니다: {error}"
            ) from error
        return
    raise AssertionError("잘못된 입력을 거부하지 않았습니다.")


def main() -> None:
    if not DEVELOPMENT_CSV.is_file():
        raise FileNotFoundError(f"개발 데이터를 찾을 수 없습니다: {DEVELOPMENT_CSV}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"최종 모델 파일이 없습니다: {MODEL_PATH}")

    checks = []
    model_hash_before = sha256_file(MODEL_PATH)
    development = pd.read_csv(DEVELOPMENT_CSV, encoding="utf-8-sig")
    gaming_mask = price_service._boolean_mask(development["is_gaming"])
    gaming_rows = development.loc[gaming_mask].copy()
    required_sample_columns = [
        "Brand",
        "Model",
        "Status",
        "Storage type",
        "Touch",
        *price_service.NUMERIC_COLUMNS,
    ]
    usable_rows = gaming_rows.dropna(subset=required_sample_columns)
    if len(usable_rows) < SAMPLE_SIZE:
        raise ValueError(
            f"서비스 검증에 필요한 개발 데이터 표본이 부족합니다: "
            f"{len(usable_rows)}행"
        )
    sample = usable_rows.head(SAMPLE_SIZE)
    user_inputs = [row_to_user_input(row) for _, row in sample.iterrows()]

    artifact = price_service.load_model()
    if price_service.load_model() is not artifact:
        raise AssertionError("모델 캐시가 동일한 모델 객체를 재사용하지 않습니다.")
    checks.append("Joblib 모델 정상 로드 및 메모리 캐시")

    if artifact["model_input_columns"] != price_service.MODEL_INPUT_COLUMNS:
        raise AssertionError("모델 입력 특성 16개 또는 순서가 일치하지 않습니다.")
    if len(artifact["model_input_columns"]) != 16:
        raise AssertionError("모델 입력 특성 개수가 16개가 아닙니다.")
    checks.append("모델 입력 특성 16개와 순서 일치")

    input_options = price_service.load_input_options()
    if input_options["development_rows"] != len(development):
        raise AssertionError("입력 옵션의 개발 데이터 행 수가 다릅니다.")
    if input_options["price_unit"]["status"] != "unconfirmed":
        raise AssertionError("출처가 확인되지 않은 가격 단위를 임의로 지정했습니다.")
    checks.append("개발 데이터 기반 입력 옵션 및 미확인 통화 표기")

    cpu_source_columns = [
        "cpu_family",
        "cpu_model",
        "cpu_generation",
        "cpu_suffix",
    ]
    for row in development[cpu_source_columns].drop_duplicates().itertuples(
        index=False
    ):
        cpu_input = price_service.cpu_input_from_features(
            row.cpu_family, row.cpu_model
        )
        derived = features.extract_cpu_features(cpu_input)
        if derived["cpu_suffix"] == "None":
            derived["cpu_suffix"] = pd.NA
        expected = dict(zip(cpu_source_columns, row))
        for column, value in derived.items():
            assert_feature_value_equal(value, expected[column], column)

    gpu_source_columns = ["gpu_model", "gpu_family", "gpu_generation"]
    for row in development[gpu_source_columns].drop_duplicates().itertuples(
        index=False
    ):
        gpu_input = row.gpu_model
        if features.normalize_text(gpu_input) == features.normalize_text(
            features.UNKNOWN
        ):
            gpu_input = None
        derived = features.extract_gpu_features(gpu_input)
        expected = dict(zip(gpu_source_columns, row))
        for column, value in derived.items():
            assert_feature_value_equal(value, expected[column], column)
    checks.append("전체 개발 데이터의 CPU·GPU 파생 옵션 대응 관계")

    service_features = pd.concat(
        [
            price_service.user_input_to_model_features(user_input)
            for user_input in user_inputs
        ],
        ignore_index=True,
    )
    if list(service_features.columns) != price_service.MODEL_INPUT_COLUMNS:
        raise AssertionError("서비스가 생성한 특성의 이름 또는 순서가 다릅니다.")
    for sample_position, (_, source_row) in enumerate(sample.iterrows()):
        for column in price_service.MODEL_INPUT_COLUMNS:
            assert_feature_value_equal(
                service_features.iloc[sample_position][column],
                source_row[column],
                column,
            )
        expected_cpu = features.extract_cpu_features(
            user_inputs[sample_position]["CPU"]
        )
        gpu_input = user_inputs[sample_position]["GPU"]
        if features.normalize_text(gpu_input) == features.normalize_text(
            features.UNKNOWN
        ):
            gpu_input = None
        expected_gpu = features.extract_gpu_features(gpu_input)
        for column, value in {**expected_cpu, **expected_gpu}.items():
            assert_feature_value_equal(
                service_features.iloc[sample_position][column],
                value,
                column,
            )
    checks.append(
        "기존 features.py 기반 CPU·GPU 파생 특성 및 16개 입력 값 일치"
    )

    direct_ridge = artifact["ridge_pipeline"].predict(service_features)
    direct_gradient_boosting = artifact[
        "gradient_boosting_pipeline"
    ].predict(service_features)
    direct_final = (
        artifact["weights"]["ridge"] * direct_ridge
        + artifact["weights"]["gradient_boosting"] * direct_gradient_boosting
    )

    batch_results = price_service.predict_laptops(user_inputs)
    np.testing.assert_allclose(
        batch_results["ridge_prediction"].to_numpy(),
        direct_ridge,
        rtol=0.0,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        batch_results["gradient_boosting_prediction"].to_numpy(),
        direct_gradient_boosting,
        rtol=0.0,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        batch_results["predicted_price"].to_numpy(),
        direct_final,
        rtol=0.0,
        atol=1e-10,
    )
    checks.append("Pipeline 직접 예측과 서비스 일괄 예측 일치")

    single_results = [
        price_service.predict_laptop(user_input) for user_input in user_inputs
    ]
    for index, single_result in enumerate(single_results):
        for column in (
            "ridge_prediction",
            "gradient_boosting_prediction",
            "predicted_price",
        ):
            np.testing.assert_allclose(
                single_result[column],
                batch_results.loc[index, column],
                rtol=0.0,
                atol=1e-10,
            )
    checks.append("단일 예측과 일괄 예측 결과 일치")

    all_predictions = batch_results.to_numpy(dtype=float)
    if not np.isfinite(all_predictions).all():
        raise AssertionError("서비스가 유한하지 않은 가격 예측을 반환했습니다.")
    checks.append("개별 및 최종 예측값 유한성")

    invalid_ram = dict(user_inputs[0])
    invalid_ram["RAM"] = -1
    assert_invalid_input(invalid_ram, "RAM")
    invalid_product = dict(user_inputs[0])
    invalid_product["Brand"] = "HP"
    invalid_product["Model"] = "ROG"
    assert_invalid_input(invalid_product, "게이밍 제품군")
    invalid_target = dict(user_inputs[0])
    invalid_target["Final Price"] = 1000
    assert_invalid_input(invalid_target, "가격·그룹·행 번호")
    invalid_boolean = dict(user_inputs[0])
    invalid_boolean["RAM"] = True
    assert_invalid_input(invalid_boolean, "bool이 아닌 숫자")
    if 0.0 in input_options["numeric_options"]["Storage"]:
        zero_storage = dict(user_inputs[0])
        zero_storage["Storage"] = 0
        converted_zero_storage = (
            price_service.user_input_to_model_features(zero_storage)
        )
        if converted_zero_storage.loc[0, "Storage"] != 0:
            raise AssertionError("학습 데이터에 존재하는 Storage=0 입력이 변형됐습니다.")
    checks.append("잘못된 숫자·제품군·누수 입력의 한국어 오류 처리")

    model_hash_after = sha256_file(MODEL_PATH)
    if model_hash_before != model_hash_after:
        raise AssertionError("서비스 테스트 중 Joblib 모델 파일이 변경됐습니다.")
    checks.append("서비스 테스트 전후 Joblib SHA-256 동일")

    report_lines = [
        "LaptopWorth 가격 예측 서비스 기능 테스트 보고서",
        "=" * 52,
        f"검사 시각: {datetime.now().astimezone().isoformat()}",
        f"사용 데이터: {DEVELOPMENT_CSV.relative_to(PROJECT_ROOT)}",
        f"검증 표본: 게이밍 개발 데이터 {len(user_inputs)}개",
        "목적: 서비스 입출력 기능 검사 (새 모델 성능 평가가 아님)",
        "",
        "검사 결과",
        *[f"- 통과: {check}" for check in checks],
        "",
        f"모델 파일 SHA-256: {model_hash_before}",
        f"테스트 후 SHA-256: {model_hash_after}",
        "모델 파일은 변경되지 않았습니다.",
        "",
        "가격 단위",
        "프로젝트 README.md와 results/data_analysis.txt에서 출처를 확인하지 못해 "
        "통화 및 단위를 미확인으로 유지했습니다.",
        "",
        "독립 시험 데이터 test.csv는 읽거나 사용하지 않았습니다.",
    ]
    write_report_atomically("\n".join(report_lines) + "\n")

    print(f"가격 예측 서비스 검사 {len(checks)}개 통과", flush=True)
    print(f"기능 테스트 보고서: {REPORT_PATH}", flush=True)
    print(f"모델 파일 SHA-256: {model_hash_after}", flush=True)


if __name__ == "__main__":
    main()
