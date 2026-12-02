"""프로젝트 실행에 필요한 로컬 파일과 패키지를 읽기 전용으로 확인합니다."""

from __future__ import annotations

import importlib.metadata
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERIFIED_PYTHON = "3.14.10"
REQUIRED_PACKAGES = (
    "pandas",
    "numpy",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "joblib",
    "Flask",
)

UNCERTAINTY_ASSETS = (
    "data/processed/development.csv",
    "models/laptopworth_model.joblib",
    "models/model_metadata.json",
    "models/input_options.json",
    "models/gaming_input_options.json",
    "results/residual_oof_predictions.csv",
    "results/residual_analysis_metadata.json",
    "results/residual_overall_metrics.csv",
    "results/residual_frequency_metrics.csv",
    "results/residual_subgroup_metrics.csv",
    "results/uncertainty_coverage_summary.csv",
    "results/uncertainty_calibration.csv",
    "results/uncertainty_metadata.json",
    "results/data_leakage_audit_metadata.json",
    "results/dataset_provenance_preliminary.txt",
    "src/03_baseline_models.py",
    "src/features.py",
    "src/price_service.py",
    "src/uncertainty_service.py",
)

RESEARCH_CSV_ASSETS = (
    "results/baseline_model_comparison.csv",
    "results/ensemble_comparison.csv",
    "results/grouped_permutation_importance_summary.csv",
    "results/residual_price_bin_metrics.csv",
    "results/learning_curve_summary.csv",
    "results/ablation_summary.csv",
    "results/unsupervised_cluster_profiles.csv",
    "results/unsupervised_pca_summary.csv",
    "results/unsupervised_anomaly_summary.csv",
    "results/nested_cv_results.csv",
)

FEATURE_ASSETS = {
    "가격 예측": UNCERTAINTY_ASSETS,
    "가격 경쟁력 분석": UNCERTAINTY_ASSETS,
    "구매 추천": (
        *UNCERTAINTY_ASSETS,
        "models/recommendation_catalog.csv",
        "results/value_recommendation_metadata.json",
        "src/recommendation_service.py",
    ),
    "제품 비교": (
        *UNCERTAINTY_ASSETS,
        "models/recommendation_catalog.csv",
        "results/value_recommendation_metadata.json",
        "src/recommendation_service.py",
    ),
    "연구 소개": (
        *RESEARCH_CSV_ASSETS,
        "results/final_evaluation.json",
        "models/model_metadata.json",
    ),
}


def _read_pinned_requirements() -> tuple[dict[str, str], list[str]]:
    requirements_path = PROJECT_ROOT / "requirements.txt"
    if not requirements_path.is_file():
        return {}, ["requirements.txt"]

    pinned: dict[str, str] = {}
    invalid_lines: list[str] = []
    requirement_pattern = re.compile(r"^([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+-]+)$")
    for line_number, raw_line in enumerate(
        requirements_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = requirement_pattern.fullmatch(line)
        if match is None:
            invalid_lines.append(f"requirements.txt:{line_number}")
            continue
        name, version = match.groups()
        pinned[name.lower().replace("_", "-")] = version
    return pinned, invalid_lines


def _relative_path(path: str) -> str:
    return Path(path).as_posix()


def _missing_files(paths: tuple[str, ...]) -> list[str]:
    return [
        path for path in paths if not (PROJECT_ROOT / Path(path)).is_file()
    ]


def _print_package_status() -> bool:
    pinned, invalid_lines = _read_pinned_requirements()
    print("필수 패키지:")
    all_ready = not invalid_lines
    if invalid_lines:
        print("  requirements.txt 형식을 확인하세요: " + ", ".join(invalid_lines))

    for package in REQUIRED_PACKAGES:
        key = package.lower().replace("_", "-")
        expected = pinned.get(key)
        try:
            installed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            installed = None

        if installed is None:
            state = "누락"
            all_ready = False
        elif expected is None:
            state = "버전 미고정"
            all_ready = False
        elif installed != expected:
            state = f"버전 불일치 (요구 {expected})"
            all_ready = False
        else:
            state = "확인"
        shown_version = installed if installed is not None else "설치되지 않음"
        print(f"  {package}: {shown_version} - {state}")

    return all_ready


def _print_feature_status() -> dict[str, bool]:
    print("\n기능별 필수 파일:")
    readiness: dict[str, bool] = {}
    for feature, paths in FEATURE_ASSETS.items():
        missing = _missing_files(paths)
        readiness[feature] = not missing
        state = "준비됨" if not missing else "준비되지 않음"
        print(f"  {feature}: {state}")
        for path in missing:
            print(f"    누락: {_relative_path(path)}")
    return readiness


def _print_preparation_status() -> None:
    raw_path = "data/raw/laptops.csv"
    development_path = "data/processed/development.csv"
    test_path = "data/processed/test.csv"
    print("\n데이터 준비 상태 (파일 존재 여부만 확인):")
    print(
        f"  원본 CSV: {'있음' if (PROJECT_ROOT / raw_path).is_file() else '없음'}"
        f" ({raw_path})"
    )
    print(
        "  개발 데이터: "
        f"{'있음' if (PROJECT_ROOT / development_path).is_file() else '없음'}"
        f" ({development_path})"
    )
    test_exists = (PROJECT_ROOT / test_path).is_file()
    print(
        "  독립 시험 분할: "
        f"{'파일 있음' if test_exists else '파일 없음'} ({test_path}); "
        "내용은 열지 않았습니다."
    )
    reference_path = PROJECT_ROOT / "models" / "uncertainty_reference.json"
    print(
        "  불확실성 참고자료 캐시: "
        f"{'있음' if reference_path.is_file() else '없음'} "
        "(없으면 검증된 연구 산출물에서 메모리상 재구성 가능)"
    )


def _print_guidance(
    package_ready: bool, feature_ready: dict[str, bool]
) -> None:
    print("\n준비 안내:")
    if not package_ready:
        print(
            "  패키지 누락/버전 차이가 있으면 환경 소유자가 확인하세요. "
            "이 검사는 설치나 업그레이드를 수행하지 않습니다."
        )
        print("  설치가 승인된 환경에서 사용할 명령: python -m pip install -r requirements.txt")

    raw_exists = (PROJECT_ROOT / "data/raw/laptops.csv").is_file()
    development_exists = (
        PROJECT_ROOT / "data/processed/development.csv"
    ).is_file()
    if not raw_exists:
        print(
            "  데이터 사용 권한을 먼저 확인한 뒤 원본 CSV를 "
            "data/raw/laptops.csv에 직접 준비하세요. 자동 다운로드는 없습니다."
        )
    if raw_exists and not development_exists:
        print(
            "  빈 로컬 작업 사본에서 순서대로 실행: "
            "python src\\01_data_analysis.py -> python src\\02_preprocess.py"
        )

    if not all(feature_ready.values()):
        print(
            "  빈 로컬 작업 사본에서 개발 데이터 준비 후 연구·모델 단계를 "
            "순서대로 진행하세요: 03_baseline_models.py, 04_model_tuning.py, "
            "05_train_final_model.py, 08_advanced_service_test.py, "
            "09_feature_importance.py, "
            "10_residual_analysis.py, 15_run_overnight_research.py, "
            "16_test_value_recommendation.py, 17_unsupervised_analysis.py."
        )
        if not feature_ready["연구 소개"]:
            print(
                "  연구 소개에 필요한 results/final_evaluation.json이 없으면 "
                "독립 시험 평가가 별도로 필요합니다. "
                "src\\06_evaluate_final_model.py는 시험 데이터를 읽으므로 "
                "일반 서비스 준비 단계에서 실행하지 마세요."
            )
    print(
        "  기존 결과가 있는 폴더에서 재실행하지 마세요. 새롭고 비어 있는 "
        "작업 사본을 사용하고, 기존 결과는 먼저 별도로 보존하세요."
    )


def main() -> int:
    print("LaptopWorth 실행 준비 상태 검사")
    print("=" * 34)
    current_python = ".".join(str(part) for part in sys.version_info[:3])
    python_note = (
        "이번 준비 단계에서 확인한 Python"
        if current_python == VERIFIED_PYTHON
        else f"검증 기준 Python {VERIFIED_PYTHON}과 다른 미검증 버전"
    )
    print(f"Python: {current_python} ({python_note})")
    print("이 도구는 파일 존재 여부와 설치 메타데이터만 확인하며 파일을 변경하지 않습니다.")

    package_ready = _print_package_status()
    feature_ready = _print_feature_status()
    _print_preparation_status()
    _print_guidance(package_ready, feature_ready)

    all_features_ready = all(feature_ready.values())
    if package_ready and all_features_ready:
        print("\n요약: 필수 패키지와 기능별 파일이 모두 준비되어 있습니다.")
        return 0

    print("\n요약: 일부 패키지 또는 기능 자산이 준비되지 않았습니다.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
