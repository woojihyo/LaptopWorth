"""심화 연구 스크립트에서 공유하는 경로, 모델, 무결성 및 저장 도구."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "src"
RESULTS_DIR = PROJECT_ROOT / "results"
DEVELOPMENT_CSV = PROJECT_ROOT / "data" / "processed" / "development.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "laptopworth_model.joblib"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
TARGET = "Final Price"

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
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
CPU_COLUMNS = ["cpu_family", "cpu_model", "cpu_generation", "cpu_suffix"]
GPU_COLUMNS = ["gpu_model", "gpu_family", "gpu_generation"]
STORAGE_COLUMNS = ["Storage", "Storage type"]
DISPLAY_COLUMNS = ["Screen", "Touch"]
RIDGE_PARAMETERS = {"alpha": 2, "random_state": 42}
BOOSTING_PARAMETERS = {
    "learning_rate": 0.15,
    "max_depth": 4,
    "min_samples_leaf": 6,
    "n_estimators": 300,
    "subsample": 0.85,
    "random_state": 42,
}
ENSEMBLE_WEIGHTS = {"ridge": 0.5, "gradient_boosting": 0.5}
WRITE_ATTEMPTS = 5


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"모듈을 불러올 수 없습니다: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_context() -> dict[str, Any]:
    """development.csv만 읽고 기존 baseline의 그룹/Fold 생성기를 재사용합니다."""
    if not DEVELOPMENT_CSV.is_file():
        raise FileNotFoundError(f"개발 데이터를 찾을 수 없습니다: {DEVELOPMENT_CSV}")
    development = pd.read_csv(DEVELOPMENT_CSV, encoding="utf-8-sig")
    missing = [column for column in [*FEATURE_COLUMNS, TARGET] if column not in development]
    if missing:
        raise ValueError("개발 데이터 필수 열 누락: " + ", ".join(missing))

    baseline = load_module(
        "laptopworth_research_baseline", SOURCE_DIR / "03_baseline_models.py"
    )
    final_training = load_module(
        "laptopworth_research_final_training", SOURCE_DIR / "05_train_final_model.py"
    )
    if (
        final_training.RIDGE_PARAMETERS != RIDGE_PARAMETERS
        or final_training.GRADIENT_BOOSTING_PARAMETERS != BOOSTING_PARAMETERS
        or final_training.ENSEMBLE_WEIGHTS != ENSEMBLE_WEIGHTS
    ):
        raise ValueError("확정 모델 설정이 심화 분석 설정과 다릅니다.")
    model_metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8-sig"))
    if model_metadata.get("training_data_sha256") != sha256_file(DEVELOPMENT_CSV):
        raise ValueError("저장 모델 metadata와 development.csv 데이터 지문이 다릅니다.")
    parameters = model_metadata.get("parameters", {})
    if (
        parameters.get("Ridge Regression") != RIDGE_PARAMETERS
        or parameters.get("Gradient Boosting Regressor") != BOOSTING_PARAMETERS
        or parameters.get("ensemble_weights") != ENSEMBLE_WEIGHTS
        or not str(model_metadata.get("training_strategy", "")).startswith("A:")
    ):
        raise ValueError("저장 모델 metadata가 확정 파라미터/전략 A와 일치하지 않습니다.")

    gaming = parse_boolean_column(development["is_gaming"], "is_gaming")
    features = development[FEATURE_COLUMNS].copy()
    for column in NUMERIC_COLUMNS:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    target = pd.to_numeric(development[TARGET], errors="coerce")
    target_values = target.to_numpy(dtype=float)
    if not np.isfinite(target_values).all():
        raise ValueError("개발 데이터 target에 결측 또는 유한하지 않은 값이 있습니다.")
    if len(development) != 1736 or int(gaming.sum()) != 450:
        raise ValueError(
            f"예상 데이터 크기(1736행/450 gaming)와 다릅니다: "
            f"{len(development)}행/{int(gaming.sum())} gaming"
        )

    groups = baseline.make_group_ids(features)
    folds = baseline.make_fold_plan(features, gaming, groups)
    if len(folds) != 5:
        raise ValueError(f"GroupKFold가 5개가 아닙니다: {len(folds)}")
    return {
        "development": development,
        "features": features,
        "target": target,
        "gaming": gaming,
        "groups": np.asarray(groups),
        "folds": folds,
        "baseline": baseline,
        "final_training": final_training,
    }


def parse_boolean_column(values: pd.Series, name: str) -> np.ndarray:
    true_values = {"true", "1", "1.0", "yes"}
    false_values = {"false", "0", "0.0", "no"}
    parsed = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            parsed.append(bool(value))
            continue
        normalized = str(value).strip().casefold()
        if normalized in true_values:
            parsed.append(True)
        elif normalized in false_values:
            parsed.append(False)
        else:
            raise ValueError(f"{name}에서 bool로 해석할 수 없는 값: {value!r}")
    return np.asarray(parsed, dtype=bool)


def build_models(features: list[str] | None = None) -> dict[str, Any]:
    chosen = FEATURE_COLUMNS if features is None else list(features)
    unknown = [column for column in chosen if column not in FEATURE_COLUMNS]
    if unknown:
        raise ValueError("알 수 없는 모델 입력 특성: " + ", ".join(unknown))
    numeric = [column for column in NUMERIC_COLUMNS if column in chosen]
    categorical = [column for column in CATEGORICAL_COLUMNS if column in chosen]
    baseline = load_module(
        "laptopworth_research_baseline", SOURCE_DIR / "03_baseline_models.py"
    )
    ridge = baseline.make_model_pipeline(
        Ridge(**RIDGE_PARAMETERS), numeric, categorical, scale_numeric=True, dense=False
    )
    boosting = baseline.make_model_pipeline(
        GradientBoostingRegressor(**BOOSTING_PARAMETERS),
        numeric,
        categorical,
        scale_numeric=False,
        dense=True,
    )
    return {"Ridge": ridge, "Gradient Boosting": boosting}


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) != len(predicted):
        raise ValueError("실제값과 예측값의 행 수가 다릅니다.")
    if not len(actual) or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("평가 데이터가 비었거나 유한하지 않은 값을 포함합니다.")
    mse = float(mean_squared_error(actual, predicted))
    r2_defined = len(actual) >= 2 and np.var(actual) > 0
    return {
        "r2": float(r2_score(actual, predicted)) if r2_defined else None,
        "r2_defined": bool(r2_defined),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mse)),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(paths: list[Path]) -> dict[str, str]:
    return {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in paths
    }


def fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        json_safe(payload), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def atomic_write(path: Path, writer: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(WRITE_ATTEMPTS):
        temporary = None
        try:
            descriptor, name = tempfile.mkstemp(
                prefix=f".{path.stem}.", suffix=path.suffix or ".tmp", dir=path.parent
            )
            os.close(descriptor)
            temporary = Path(name)
            writer(temporary)
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt + 1 == WRITE_ATTEMPTS:
                raise
            time.sleep(attempt + 1)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    content = json.dumps(
        json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False
    ) + "\n"
    atomic_write(path, lambda temporary: temporary.write_text(content, encoding="utf-8-sig"))


def write_text(path: Path, content: str) -> None:
    atomic_write(path, lambda temporary: temporary.write_text(content, encoding="utf-8-sig"))


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    atomic_write(
        path,
        lambda temporary: frame.to_csv(
            temporary, index=False, encoding="utf-8-sig"
        ),
    )


def create_stage_metadata(
    metadata_path: Path,
    output_paths: list[Path],
    stage: str,
    config: dict[str, Any],
    script_path: Path,
) -> tuple[str, dict[str, Any]]:
    tracked = [
        DEVELOPMENT_CSV,
        MODEL_PATH,
        MODEL_METADATA_PATH,
        SOURCE_DIR / "research_common.py",
        SOURCE_DIR / "03_baseline_models.py",
        SOURCE_DIR / "05_train_final_model.py",
        script_path,
    ]
    hashes = source_hashes(tracked)
    run_fingerprint = fingerprint({"stage": stage, "config": config, "hashes": hashes})
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        if previous.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError(
                f"{stage}의 기존 메타데이터 지문과 다릅니다. "
                "이전 결과를 덮어쓰지 않습니다."
            )
    else:
        existing = [str(path) for path in output_paths if path.exists()]
        if existing:
            raise FileExistsError(
                "결과 메타데이터가 없는데 대상 파일이 이미 있습니다. "
                "확인 전 덮어쓰지 않습니다:\n" + "\n".join(existing)
            )
    meta = {
        "stage": stage,
        "status": "running",
        "run_fingerprint": run_fingerprint,
        "independent_test_data_used": False,
        "external_network_access": False,
        "final_model_modified": False,
        "started_at": pd.Timestamp.now(tz="Asia/Seoul").isoformat(),
        "source_sha256": hashes,
        "configuration": config,
        "outputs": [str(path.relative_to(PROJECT_ROOT)) for path in output_paths],
        "warnings": [],
    }
    write_json(metadata_path, meta)
    return run_fingerprint, meta


def verify_locked_files(before: dict[str, str]) -> dict[str, str]:
    after = {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in (DEVELOPMENT_CSV, MODEL_PATH)
    }
    for name, digest in before.items():
        if after.get(name) != digest:
            raise RuntimeError(f"잠금 파일 무결성 검사 실패: {name}")
    return after


def locked_hashes() -> dict[str, str]:
    return {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in (DEVELOPMENT_CSV, MODEL_PATH)
    }


def smoke_directory(stage: str, script_path: Path) -> Path:
    """소규모 검사를 코드/공통 유틸리티 지문별 별도 폴더에 보존합니다."""
    digest = hashlib.sha256()
    for path in (script_path, SOURCE_DIR / "research_common.py"):
        digest.update(path.read_bytes())
    return RESULTS_DIR / "smoke_tests" / stage / digest.hexdigest()[:16]


def mark_completed(metadata_path: Path, meta: dict[str, Any], started: float) -> None:
    meta["status"] = "completed"
    meta["runtime_seconds"] = time.perf_counter() - started
    meta["finished_at"] = pd.Timestamp.now(tz="Asia/Seoul").isoformat()
    meta["integrity_after"] = verify_locked_files(meta["integrity_before"])
    write_json(metadata_path, meta)


def mark_failed(metadata_path: Path, meta: dict[str, Any], error: BaseException) -> None:
    meta["status"] = "failed"
    meta["error"] = f"{type(error).__name__}: {error}"
    meta["finished_at"] = pd.Timestamp.now(tz="Asia/Seoul").isoformat()
    write_json(metadata_path, meta)
