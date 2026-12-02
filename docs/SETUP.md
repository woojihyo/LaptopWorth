# 로컬 설치 및 재현 안내

## 1. 확인된 Python 환경과 패키지

현재 프로젝트 `.venv`에서 확인한 환경:

- Python 3.14.10
- pandas 3.1.2
- numpy 2.5.5
- scikit-learn 1.9.1
- matplotlib 3.11.2
- seaborn 0.13.2
- joblib 1.6.0
- Flask 3.1.3

`requirements.txt`에는 위 패키지 버전을 고정했습니다. 이는 현재 설치된 환경의 버전 기록이며, 다른 Python 버전 조합의 호환성이나 새 환경에서의 clean install은 검증되지 않았습니다. 검증된 Python 지원 범위가 정해진 것은 아닙니다.

PowerShell에서 프로젝트 루트에 있는지 확인한 뒤 로컬 가상환경을 만들 수 있습니다.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

이번 준비 작업에서는 패키지를 설치하거나 업그레이드하지 않았습니다.

## 2. 실행 전 준비 상태 검사

```powershell
python -B src\check_setup.py
```

이 도구는 Python 버전, 필수 패키지의 설치/버전 메타데이터, 기능별 필수 파일의 존재 여부만 확인합니다. 데이터 파일을 열거나 파싱하지 않고, 특히 `data/processed/test.csv`는 존재 여부만 확인하며 내용을 읽지 않습니다. 다운로드, 설치, 학습, 파일 수정 및 삭제도 하지 않습니다. 누락된 항목에는 다음 준비 단계의 명령을 안내합니다.

## 3. 공개 저장소를 복제한 뒤 필요한 로컬 자산

`.gitignore`는 프로젝트의 `data/`, `models/`, `results/` 디렉터리를 제외합니다. 그러므로 GitHub clone만으로는 서비스와 연구 소개 페이지가 완전히 동작하지 않습니다. 아래 경로는 로컬 재현에 필요한 입력 및 생성 산출물이며 저장소에 임의로 추가하지 마세요.

| 기능 | 주요 로컬 자산 |
|---|---|
| 가격 예측 및 가격 경쟁력 분석 | `data/processed/development.csv`, `models/laptopworth_model.joblib`, `models/model_metadata.json`, `models/input_options.json`, `models/gaming_input_options.json`, `results/residual_oof_predictions.csv`, `results/residual_analysis_metadata.json`, `results/residual_overall_metrics.csv`, `results/residual_frequency_metrics.csv`, `results/residual_subgroup_metrics.csv`, `results/uncertainty_coverage_summary.csv`, `results/uncertainty_calibration.csv`, `results/uncertainty_metadata.json`, `results/data_leakage_audit_metadata.json`, `results/dataset_provenance_preliminary.txt` |
| 추천 및 제품 비교 | 위 불확실성 검증 자산과 `models/recommendation_catalog.csv`, `results/value_recommendation_metadata.json` |
| 연구 소개 | `results/baseline_model_comparison.csv`, `results/ensemble_comparison.csv`, `results/grouped_permutation_importance_summary.csv`, `results/residual_price_bin_metrics.csv`, `results/learning_curve_summary.csv`, `results/ablation_summary.csv`, `results/unsupervised_cluster_profiles.csv`, `results/unsupervised_pca_summary.csv`, `results/unsupervised_anomaly_summary.csv`, `results/nested_cv_results.csv`, `results/final_evaluation.json`, `models/model_metadata.json` |

`models/uncertainty_reference.json`은 위에서 검증되는 연구 자료로부터 재구성할 수 있는 캐시입니다. 추천 카탈로그는 개발 데이터, OOF 결과, 모델 및 생성 메타데이터의 지문을 확인하므로 임의의 CSV나 다른 작업 사본의 카탈로그를 섞지 마세요. 자세한 경로·생성 명령은 프로젝트의 `results/submission_dependency_manifest.csv`에 정리합니다.

원본 CSV는 이용 권한을 먼저 확인한 뒤 새 작업 사본의 `data/raw/laptops.csv`에 직접 준비해야 합니다. 자동 다운로드는 제공하지 않습니다. 로컬 원본과 공개 배포본의 SHA-256 동일성은 검증되지 않았습니다. 데이터 출처·라이선스 한계는 [DATASET.md](DATASET.md)를 참고하세요.

## 4. 새 작업 사본에서의 재현 순서

기존 프로젝트와 결과를 보호하기 위해 **새롭고 비어 있는 로컬 작업 사본**에서 진행하세요. 모든 명령은 프로젝트 루트에서 실행합니다. 아래는 코드에 선언된 입력·출력 의존성에 따른 순서이며, 이 문서 갱신 과정에서는 학습·연구 작업을 재실행하지 않았습니다.

### 4.1 원본 분석과 데이터 분리

```powershell
python src\01_data_analysis.py
python src\02_preprocess.py
```

첫 스크립트는 원본 CSV를 분석해 `results/data_analysis.txt`, `results/missing_values.csv`, `results/gaming_candidates.csv`를 생성합니다. 두 번째 스크립트는 개발 데이터와 별도 시험 분할을 생성하고 전처리 보고서와 요약을 저장합니다. 시험 분할 생성은 모델 평가가 아닙니다. 이후 일반 서비스·개발 절차에서 시험 분할의 행이나 가격을 확인하거나 평가하지 마세요.

### 4.2 기준선, 튜닝 및 최종 모델 생성

```powershell
python src\03_baseline_models.py
python src\04_model_tuning.py
python src\05_train_final_model.py
```

순서대로 기준선 비교와 OOF/fold 결과, 튜닝·Nested CV 결과, 최종 모델과 모델 메타데이터를 생성합니다. `05_train_final_model.py`는 개발 데이터로 학습하는 작업입니다. 이미 승인된 모델 자산을 사용하는 서비스 실행만 필요하다면 이 단계를 실행할 이유가 없습니다.

### 4.3 서비스 입력 옵션과 연구 산출물

```powershell
python src\08_advanced_service_test.py
python src\09_feature_importance.py
python src\10_residual_analysis.py
python src\15_run_overnight_research.py
python src\16_test_value_recommendation.py
python src\17_unsupervised_analysis.py
```

- `08`은 개발 데이터와 저장 모델을 사용해 서비스 경계 사례를 점검하고, 웹 API가 읽는 입력 옵션 JSON을 생성합니다. 독립 시험 CSV를 사용하지 않습니다.
- `09`는 기준선·튜닝·최종 모델 산출물을 이용해 특성 중요도 결과를 만듭니다.
- `10`은 개발 데이터, 모델, 튜닝 및 특성 중요도 결과에서 잔차/OOF 분석 산출물을 만듭니다.
- `15`는 `11_learning_curve.py`, `12_ablation_study.py`, `13_prediction_uncertainty.py`, `14_data_leakage_audit.py`를 순서대로 실행하는 연구 실행기입니다.
- `16`은 검증된 OOF 자료를 사용해 불확실성 참고자료, 추천 카탈로그·메타데이터 및 서비스 검증 결과를 생성합니다.
- `17`은 개발 데이터, 저장 모델, OOF 및 추천 카탈로그를 이용해 군집/PCA/이상 탐지 연구 결과를 생성합니다.

연구 스크립트는 시간과 계산 자원을 사용할 수 있으며, 서비스만 실행하기 위해 전부 수행할 필요는 없습니다. 옵션 생성에 `07_test_price_service.py`를 별도로 사용할 수도 있지만, 이 스크립트도 개발 데이터를 읽고 결과 보고서를 씁니다.

### 4.4 독립 시험 평가 (일반 준비 절차와 분리)

`src/06_evaluate_final_model.py`는 `data/processed/test.csv`를 읽고 저장된 모델을 독립 시험 데이터에서 평가합니다. 이는 서비스 시작이나 위의 일반 개발 데이터 산출물 준비에 필수인 명령이 아닙니다. 연구 소개 화면은 기존 평가를 표시하기 위해 `results/final_evaluation.json`을 필요로 하므로, 이 자료가 없다면 시험 평가에 대한 별도 승인 후 별도 단계에서 생성해야 합니다. 이번 작업에서는 해당 스크립트를 실행하거나 시험 데이터를 열람하지 않았습니다.

## 5. 기존 결과와 덮어쓰기 방지

스크립트마다 보호 방식이 다릅니다. 예를 들어 `02_preprocess.py`는 기존 `development.csv` 또는 `test.csv`가 있으면 중단하고, `05_train_final_model.py`와 `06_evaluate_final_model.py`도 대상 산출물이 있으면 덮어쓰지 않도록 중단합니다. 여러 연구 단계는 지문과 체크포인트를 확인해 이어 하기 또는 충돌 중단을 적용합니다. 그러나 모든 연구 스크립트의 모든 산출물에 공통적인 덮어쓰기 보호가 보장되는 것은 아닙니다.

따라서 결과가 이미 있는 폴더에서 처음부터 재실행하지 마세요. 스크립트가 충돌하거나 중단되면 기존 파일을 지우거나 이름을 바꾸지 말고, 먼저 필요한 결과를 검토·백업한 다음 별도 빈 작업 사본에서 실행합니다. 연구 체크포인트는 같은 코드·입력 지문으로 재사용 가능한 경우에만 해당 스크립트의 메시지와 메타데이터를 확인해 사용합니다.

## 6. 웹서비스 실행과 테스트

모든 웹 기능에 필요한 로컬 자산이 준비되었는지 확인한 뒤 실행합니다.

```powershell
python app.py
```

기본 주소는 `http://127.0.0.1:5000`이며 서버는 loopback에만 바인딩됩니다. 종료는 실행한 터미널에서 `Ctrl+C`를 누릅니다.

모델 재학습이나 독립 시험 평가 없이 기존 웹·서비스 동작을 검사하는 테스트 명령:

```powershell
python -B -m unittest discover -s tests -p "test_web_*.py" -v
```

테스트는 저장된 모델, 개발 데이터/추천 카탈로그와 집계 연구 결과를 사용합니다. `test.csv`와 `final_test_predictions.csv`는 읽지 않습니다. 독립 시험 평가를 수행하는 `src/06_evaluate_final_model.py`는 위 테스트 명령에 포함되지 않습니다.

## 7. 출처 및 공개 제한

- `data/`, `models/`, `results/`는 `.gitignore`에서 제외됩니다. 입력·산출물을 저장소에 복사하기 전에 권리와 개인정보를 확인하세요.
- 데이터 라이선스 기록이 원본·파생 데이터, 모델, 추천 카탈로그에 모두 적용되는지 확인되지 않았습니다.
- 통화는 미확인(EUR 추정), 실제 가격 관측 시점도 미확인입니다. 현재 시장 가격이나 재고 정보로 해석하지 않습니다.
- 시험 분할 기반 독립 평가 결과의 재생성은 일반 서비스 실행과 별개이며 명시적으로 승인된 평가 절차로 관리합니다.
