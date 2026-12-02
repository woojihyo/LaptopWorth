"""순차 심화 연구 실행기. 기본 실행은 공식 연구를 시작하며 --preflight는 점검만 합니다."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from research_common import (
    BOOSTING_PARAMETERS,
    DEVELOPMENT_CSV,
    ENSEMBLE_WEIGHTS,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PROJECT_ROOT,
    RESULTS_DIR,
    RIDGE_PARAMETERS,
    SOURCE_DIR,
    json_safe,
    locked_hashes,
    sha256_file,
    write_json,
    write_text,
)


STAGES = [
    ("learning_curve", SOURCE_DIR / "11_learning_curve.py", RESULTS_DIR / "learning_curve_metadata.json"),
    ("ablation", SOURCE_DIR / "12_ablation_study.py", RESULTS_DIR / "ablation_metadata.json"),
    ("uncertainty", SOURCE_DIR / "13_prediction_uncertainty.py", RESULTS_DIR / "uncertainty_metadata.json"),
    ("data_leakage_audit", SOURCE_DIR / "14_data_leakage_audit.py", RESULTS_DIR / "data_leakage_audit_metadata.json"),
]
STATUS_PATH = RESULTS_DIR / "overnight_research_status.json"
SUMMARY_PATH = RESULTS_DIR / "overnight_research_summary.txt"
LOG_DIR = RESULTS_DIR / "logs"
MASTER_LOG = LOG_DIR / "overnight_research.log"
INPUT_PATHS = [
    DEVELOPMENT_CSV,
    MODEL_PATH,
    MODEL_METADATA_PATH,
    SOURCE_DIR / "research_common.py",
    SOURCE_DIR / "features.py",
    SOURCE_DIR / "02_preprocess.py",
    SOURCE_DIR / "03_baseline_models.py",
    SOURCE_DIR / "04_model_tuning.py",
    SOURCE_DIR / "05_train_final_model.py",
    SOURCE_DIR / "06_evaluate_final_model.py",
    SOURCE_DIR / "09_feature_importance.py",
    SOURCE_DIR / "10_residual_analysis.py",
    *[path for _, path, _ in STAGES],
    RESULTS_DIR / "best_params.json",
    RESULTS_DIR / "split_summary.csv",
    RESULTS_DIR / "baseline_oof_predictions.csv",
    RESULTS_DIR / "tuning_oof_predictions.csv",
    RESULTS_DIR / "feature_importance_cv_baseline.csv",
    RESULTS_DIR / "residual_oof_predictions.csv",
    RESULTS_DIR / "residual_analysis_metadata.json",
    RESULTS_DIR / "ridge_feature_summary.csv",
    RESULTS_DIR / "gradient_boosting_feature_summary.csv",
    PROJECT_ROOT / "README.md",
    RESULTS_DIR / "data_analysis.txt",
    RESULTS_DIR / "preprocessing_report.txt",
]


def build_fingerprint() -> tuple[str, dict[str, str]]:
    missing = [str(path) for path in INPUT_PATHS if not path.is_file()]
    if missing:
        raise FileNotFoundError("필수 입력/소스 파일 누락:\n" + "\n".join(missing))
    model_metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8-sig"))
    if model_metadata.get("training_data_sha256") != sha256_file(DEVELOPMENT_CSV):
        raise RuntimeError("개발 데이터 지문이 저장 모델 학습 데이터 지문과 다릅니다.")
    parameters = model_metadata.get("parameters", {})
    if (
        parameters.get("Ridge Regression") != RIDGE_PARAMETERS
        or parameters.get("Gradient Boosting Regressor") != BOOSTING_PARAMETERS
        or parameters.get("ensemble_weights") != ENSEMBLE_WEIGHTS
        or not str(model_metadata.get("training_strategy", "")).startswith("A:")
    ):
        raise RuntimeError("저장 모델 metadata가 확정 파라미터/전략 A와 다릅니다.")
    hashes = {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in INPUT_PATHS
    }
    payload = json.dumps(
        {"version": 1, "python": sys.executable, "hashes": hashes},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), hashes


def output_plan() -> dict[str, list[str]]:
    return {
        "learning_curve": [
            "results/learning_curve_raw.csv",
            "results/learning_curve_summary.csv",
            "results/learning_curve_report.txt",
            "results/learning_curve_metadata.json",
            "results/figures/learning_curve/*.png",
        ],
        "ablation": [
            "results/ablation_raw.csv",
            "results/ablation_summary.csv",
            "results/ablation_fold_comparison.csv",
            "results/ablation_report.txt",
            "results/ablation_metadata.json",
            "results/figures/ablation/*.png",
        ],
        "uncertainty": [
            "results/uncertainty_predictions.csv",
            "results/uncertainty_coverage_summary.csv",
            "results/uncertainty_subgroup_metrics.csv",
            "results/uncertainty_calibration.csv",
            "results/uncertainty_report.txt",
            "results/uncertainty_metadata.json",
            "results/figures/uncertainty/*.png",
        ],
        "data_leakage_audit": [
            "results/data_leakage_audit.csv",
            "results/duplicate_specifications.csv",
            "results/near_duplicate_candidates.csv",
            "results/data_leakage_audit_report.txt",
            "results/data_leakage_audit_metadata.json",
            "results/dataset_provenance_preliminary.txt",
        ],
        "runner": [
            "results/overnight_research_status.json",
            "results/overnight_research_summary.txt",
            "results/logs/overnight_research.log",
            "results/logs/ per-stage logs",
        ],
    }


def preflight() -> dict[str, Any]:
    fingerprint, hashes = build_fingerprint()
    import_errors = []
    for package in ("numpy", "pandas", "sklearn", "matplotlib"):
        if importlib.util.find_spec(package) is None:
            import_errors.append(package)
    if import_errors:
        raise ModuleNotFoundError(
            "필요한 Python 패키지가 없습니다(자동 설치하지 않음): "
            + ", ".join(import_errors)
        )
    existing_metadata = []
    for _, _, metadata_path in STAGES:
        if metadata_path.exists():
            saved = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
            existing_metadata.append(
                {
                    "path": str(metadata_path.relative_to(PROJECT_ROOT)),
                    "status": saved.get("status"),
                    "run_fingerprint": saved.get("run_fingerprint"),
                }
            )
    commands = [
        [sys.executable, "-u", str(script)]
        for _, script, _ in STAGES
    ]
    return {
        "status": "preflight_passed",
        "formal_run_started": False,
        "python_executable": sys.executable,
        "project_root": str(PROJECT_ROOT),
        "execution_fingerprint": fingerprint,
        "input_sha256": hashes,
        "locked_file_sha256": locked_hashes(),
        "commands_to_be_run_sequentially": commands,
        "smoke_test_commands_already_validated": [
            [sys.executable, str(script), "--smoke-test"]
            for _, script, _ in STAGES
        ],
        "output_plan": output_plan(),
        "existing_stage_metadata": existing_metadata,
        "external_network_access": False,
        "independent_test_file_opened": False,
    }


def append_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8-sig", newline="") as stream:
        stream.write(text.rstrip() + "\n")


def stream_subprocess(
    command: list[str], env: dict[str, str], stage_log: Path
) -> int:
    stage_log.parent.mkdir(parents=True, exist_ok=True)
    with stage_log.open("a", encoding="utf-8-sig", newline="") as log:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        return process.wait()


def run_formal() -> dict[str, Any]:
    fingerprint, input_hashes = build_fingerprint()
    before = locked_hashes()
    if STATUS_PATH.exists():
        existing = json.loads(STATUS_PATH.read_text(encoding="utf-8-sig"))
        if existing.get("execution_fingerprint") != fingerprint:
            raise RuntimeError(
                "기존 overnight status의 실행 지문이 현재와 다릅니다. "
                "이전 상태를 무단 덮어쓰지 않고 실행을 중단합니다."
            )
        status = existing
    else:
        status = {
            "status": "running",
            "execution_fingerprint": fingerprint,
            "started_at": datetime.now().astimezone().isoformat(),
            "python_executable": sys.executable,
            "input_sha256": input_hashes,
            "locked_sha256_before": before,
            "stages": {},
            "independent_test_file_opened": False,
            "network_access": False,
        }
    write_json(STATUS_PATH, status)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    append_log(MASTER_LOG, f"\n[{datetime.now().astimezone().isoformat()}] overnight execution {fingerprint}")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    errors = []
    try:
        for stage_name, script, metadata_path in STAGES:
            stage_state = status["stages"].get(stage_name, {})
            saved_stage_metadata = (
                json.loads(metadata_path.read_text(encoding="utf-8-sig"))
                if metadata_path.is_file()
                else {}
            )
            if (
                stage_state.get("status") == "completed"
                and stage_state.get("execution_fingerprint") == fingerprint
                and saved_stage_metadata.get("status") == "completed"
                and stage_state.get("stage_run_fingerprint")
                == saved_stage_metadata.get("run_fingerprint")
            ):
                append_log(MASTER_LOG, f"[{stage_name}] completed result reused; matching fingerprint")
                continue
            start_iso = datetime.now().astimezone().isoformat()
            log_path = LOG_DIR / f"{stage_name}.log"
            command = [sys.executable, "-u", str(script)]
            append_log(MASTER_LOG, f"[{stage_name}] START {start_iso} command={command}")
            stage_state = {
                "status": "running",
                "execution_fingerprint": fingerprint,
                "started_at": start_iso,
                "command": command,
                "log": str(log_path.relative_to(PROJECT_ROOT)),
            }
            status["stages"][stage_name] = stage_state
            status["status"] = "running"
            write_json(STATUS_PATH, status)
            exit_code = stream_subprocess(command, env, log_path)
            after = locked_hashes()
            if after != before:
                status["status"] = "aborted_integrity_failure"
                status["locked_sha256_after"] = after
                stage_state["status"] = "integrity_failure"
                stage_state["exit_code"] = exit_code
                stage_state["finished_at"] = datetime.now().astimezone().isoformat()
                stage_state["error"] = "development.csv or final model SHA-256 changed"
                write_json(STATUS_PATH, status)
                raise RuntimeError(stage_state["error"])
            finish_iso = datetime.now().astimezone().isoformat()
            if exit_code == 0:
                stage_meta = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
                if stage_meta.get("status") != "completed":
                    exit_code = 1
                    error_text = "하위 스크립트 exit 0이지만 metadata 완료 상태가 아닙니다."
                else:
                    error_text = None
            else:
                error_text = f"subprocess exit code {exit_code}"
            stage_state.update(
                {
                    "status": "completed" if exit_code == 0 else "failed",
                    "exit_code": exit_code,
                    "finished_at": finish_iso,
                    "error": error_text,
                    "stage_run_fingerprint": (
                        stage_meta.get("run_fingerprint")
                        if exit_code == 0 else None
                    ),
                }
            )
            if exit_code != 0:
                errors.append(stage_name)
                append_log(MASTER_LOG, f"[{stage_name}] FAILED exit={exit_code}; continuing to next independent stage")
            else:
                append_log(MASTER_LOG, f"[{stage_name}] COMPLETED {finish_iso}")
            write_json(STATUS_PATH, status)

        status["locked_sha256_after"] = locked_hashes()
        status["finished_at"] = datetime.now().astimezone().isoformat()
        status["status"] = "completed_with_errors" if errors else "completed"
        status["failed_stages"] = errors
        write_json(STATUS_PATH, status)
        lines = [
            "LaptopWorth overnight research execution summary",
            "=" * 58,
            f"Status: {status['status']}",
            f"Fingerprint: {fingerprint}",
            f"Started: {status.get('started_at')}",
            f"Finished: {status['finished_at']}",
            "Stages run sequentially; no parallel model fitting.",
        ]
        lines.extend(
            f"- {name}: {detail.get('status')} (exit={detail.get('exit_code')})"
            for name, detail in status["stages"].items()
        )
        model_key = str(MODEL_PATH.relative_to(PROJECT_ROOT))
        data_key = str(DEVELOPMENT_CSV.relative_to(PROJECT_ROOT))
        lines.extend(
            [
                f"Locked model unchanged: {status['locked_sha256_before'].get(model_key) == status['locked_sha256_after'].get(model_key)}",
                f"Development data unchanged: {status['locked_sha256_before'].get(data_key) == status['locked_sha256_after'].get(data_key)}",
                "Independent test data opened: False",
                "Failures: " + (", ".join(errors) if errors else "none"),
            ]
        )
        write_text(SUMMARY_PATH, "\n".join(lines) + "\n")
        return status
    except BaseException as error:
        if status.get("status") != "aborted_integrity_failure":
            status["status"] = "aborted"
            status["error"] = f"{type(error).__name__}: {error}"
            status["finished_at"] = datetime.now().astimezone().isoformat()
            status["locked_sha256_after"] = locked_hashes()
            write_json(STATUS_PATH, status)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="검증만 수행하고 공식 분석 subprocess를 실행하지 않습니다.",
    )
    args = parser.parse_args()
    if args.preflight:
        result = preflight()
        smoke_path = RESULTS_DIR / "smoke_tests" / "overnight_preflight.json"
        write_json(smoke_path, result)
        print(json.dumps(json_safe(result), ensure_ascii=False, indent=2))
        print(f"Preflight saved (no formal run): {smoke_path}")
    else:
        result = run_formal()
        print(f"Overnight research {result['status']}")


if __name__ == "__main__":
    main()
