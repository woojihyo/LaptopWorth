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

`requirements.txt`에는 위 패키지 버전을 고정했습니다. 2026-12-03에 공개 저장소를 새 임시 폴더에 복제하고, Windows Python 3.14.10에서 아래 설치 절차가 성공하는 것을 확인했습니다. 이 버전 조합 외의 호환성은 검증하지 않았으며, 별도의 Python 지원 범위를 선언하지 않습니다.

PowerShell에서 프로젝트 루트에 있는지 확인한 뒤 로컬 가상환경을 만들 수 있습니다.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

두 명령은 clean clone에서 실제 실행해 성공했습니다. 패키지를 추가 설치하거나 업그레이드하지 않았습니다.

## 2. 실행 전 준비 상태 검사

```powershell
.\.venv\Scripts\python.exe -B src\check_setup.py
```

이 도구는 Python 버전, 필수 패키지의 설치/버전 메타데이터, 기능별 필수 파일의 존재 여부만 확인합니다. 데이터 파일을 열거나 파싱하지 않고, 특히 `data/processed/test.csv`는 존재 여부만 확인하며 내용을 읽지 않습니다. 다운로드, 설치, 학습, 파일 수정 및 삭제도 하지 않습니다. 누락된 항목에는 다음 준비 단계의 명령을 안내합니다.

이번 clean clone에서 가격 예측, 가격 경쟁력 분석, 추천, 제품 비교에 필요한 자산은 모두 준비된 것으로 표시됐습니다. 전체 검사 종료 코드는 1이었으며, 이는 연구 소개용 학습 곡선·절제 분석·비지도 분석·독립 시험 평가 자료가 아직 없기 때문입니다. 검사기는 시험 CSV의 존재 여부만 확인했고 내용을 열지 않았습니다.

## 3. 공개 저장소를 복제한 뒤 필요한 로컬 자산

`.gitignore`는 프로젝트의 `data/`, `models/`, `results/` 디렉터리를 제외합니다. 그러므로 GitHub clone만으로는 서비스와 연구 소개 페이지가 완전히 동작하지 않습니다. 아래 경로는 로컬 재현에 필요한 입력 및 생성 산출물이며 저장소에 임의로 추가하지 마세요.

| 기능 | 주요 로컬 자산 |
|---|---|
| 가격 예측 및 가격 경쟁력 분석 | `data/processed/development.csv`, `models/laptopworth_model.joblib`, `models/model_metadata.json`, `models/input_options.json`, `models/gaming_input_options.json`, `results/residual_oof_predictions.csv`, `results/residual_analysis_metadata.json`, `results/residual_overall_metrics.csv`, `results/residual_frequency_metrics.csv`, `results/residual_subgroup_metrics.csv`, `results/uncertainty_coverage_summary.csv`, `results/uncertainty_calibration.csv`, `results/uncertainty_metadata.json`, `results/data_leakage_audit_metadata.json`, `results/dataset_provenance_preliminary.txt` |
| 추천 및 제품 비교 | 위 불확실성 검증 자산과 `models/recommendation_catalog.csv`, `results/value_recommendation_metadata.json` |
| 연구 소개 | `results/baseline_model_comparison.csv`, `results/ensemble_comparison.csv`, `results/grouped_permutation_importance_summary.csv`, `results/residual_price_bin_metrics.csv`, `results/learning_curve_summary.csv`, `results/ablation_summary.csv`, `results/unsupervised_cluster_profiles.csv`, `results/unsupervised_pca_summary.csv`, `results/unsupervised_anomaly_summary.csv`, `results/nested_cv_results.csv`, `results/final_evaluation.json`, `models/model_metadata.json` |

`models/uncertainty_reference.json`은 위에서 검증되는 연구 자료로부터 재구성할 수 있는 캐시입니다. 추천 카탈로그는 개발 데이터, OOF 결과, 모델 및 생성 메타데이터의 지문을 확인하므로 임의의 CSV나 다른 작업 사본의 카탈로그를 섞지 마세요. `results/submission_dependency_manifest.csv`는 `.gitignore` 대상이어서 공개 clone에는 포함되지 않습니다. 필수 파일은 위 표와 추적되는 `src/check_setup.py`에서 확인하세요.

원본 CSV를 사용할 권한을 먼저 확인하세요. 프로젝트는 자동 다운로드를 하지 않지만, 아래의 공개 CSV URL에서 새 작업 사본으로 내려받는 절차는 2026-12-03에 실행해 확인했습니다.

```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/alexeygrigorev/datasets/master/laptops.csv" -OutFile "data\raw\laptops.csv"
```

다운로드된 파일은 298,573 bytes, 2,160행·12열이며 코드가 요구하는 컬럼명과 일치했습니다. 이 검증은 데이터의 재배포 권리나 라이선스 적용 범위를 확인한 것이 아니며, 원본 파일을 저장소에 올리지 마세요. 데이터 출처·라이선스 한계는 [DATASET.md](DATASET.md)를 참고하세요.

## 4. 새 작업 사본에서의 재현 순서

기존 프로젝트와 결과를 보호하기 위해 **새롭고 비어 있는 로컬 작업 사본**에서 진행하세요. 모든 명령은 프로젝트 루트에서 실행합니다. 아래에는 clean clone에서 실제 실행한 단계와, 금지 조건 때문에 실행하지 못해 아직 검증되지 않은 단계를 구분합니다. 모델 생성은 임시 clone에서만 수행했으며 기존 프로젝트의 학습 데이터·모델·연구 결과는 변경하지 않았습니다.

### 4.1 원본 분석과 데이터 분리 (clean clone에서 실행 확인)

```powershell
.\.venv\Scripts\python.exe src\01_data_analysis.py
.\.venv\Scripts\python.exe src\02_preprocess.py
```

첫 스크립트는 원본 CSV를 분석해 `results/data_analysis.txt`, `results/missing_values.csv`, `results/gaming_candidates.csv`를 생성합니다. 두 번째 스크립트는 개발 데이터와 별도 시험 분할을 생성하고 전처리 보고서와 요약을 저장합니다. 시험 분할 생성은 모델 평가가 아닙니다. 이후 일반 서비스·개발 절차에서 시험 분할의 행이나 가격을 확인하거나 평가하지 마세요.

실제 실행 결과는 전체 2,160행·12열, 개발 데이터 1,736행, 시험 분할 424행이었습니다. 시험 분할은 생성만 되었고, 이 작업에서는 해당 파일을 다시 열거나 평가하지 않았습니다.

### 4.2 고정 파라미터 최종 모델 생성 (clean clone에서 실행 확인)

```powershell
.\.venv\Scripts\python.exe src\05_train_final_model.py
```

이 스크립트는 코드에 이미 고정된 Ridge 및 Gradient Boosting 파라미터로 개발 데이터 1,736행을 학습하고 모델·메타데이터·학습 보고서를 생성합니다. clean clone에서 완료됐으며 저장 후 재불러오기 검증도 통과했습니다. 독립 시험 데이터는 열지 않았습니다.

`src/03_baseline_models.py`와 `src/04_model_tuning.py`는 별도의 기준선 교차검증 및 모델 탐색·튜닝 단계입니다. 사용자가 기존에 정의된 탐색 범위로 임시 clone에서 실행하도록 허용한 후, 이어지는 4.3절 절차에서 실행을 완료했습니다.

### 4.3 교차검증 및 핵심 웹 기능용 산출물

```powershell
.\.venv\Scripts\python.exe src\08_advanced_service_test.py
.\.venv\Scripts\python.exe src\03_baseline_models.py
.\.venv\Scripts\python.exe src\04_model_tuning.py
.\.venv\Scripts\python.exe src\09_feature_importance.py
.\.venv\Scripts\python.exe src\10_residual_analysis.py
.\.venv\Scripts\python.exe src\13_prediction_uncertainty.py
.\.venv\Scripts\python.exe src\14_data_leakage_audit.py
.\.venv\Scripts\python.exe src\16_test_value_recommendation.py
```

- 위 명령은 별도 clean clone에서 각 단계가 성공하는 것을 확인한 순서입니다. `01_data_analysis.py`, `02_preprocess.py`, `05_train_final_model.py`, `08_advanced_service_test.py`를 먼저 성공적으로 실행한 뒤 이어서 실행했습니다. 튜닝 단계는 프로젝트에 이미 정의된 탐색 범위만 사용했습니다.
- `08`은 개발 데이터와 저장 모델로 입력 옵션을 준비하고 경계 사례를 점검합니다. 25/25 사례가 통과했습니다.
- `03`은 개발 데이터의 GroupKFold 기준선 비교와 OOF 예측을 생성했습니다. 전체 1,736행 중 게이밍 검증 행 450개를 사용했으며 독립 시험 데이터는 열지 않았습니다.
- `04`는 기존 고정 범위로 140개 일반 CV 조합을 성공적으로 평가했고, 이미 정의된 Ridge 및 Gradient Boosting 후보 절차의 Nested CV 결과를 생성했습니다. 이 결과는 모델 선택 절차의 교차검증이며 독립 시험 평가가 아닙니다.
- `09`는 개발 데이터만으로 특성 중요도 분석을 완료했습니다(개별 특성 순열 기록 7,200건, 그룹 순열 기록 5,400건). 보고서에 최종 모델 변경 없음이 확인됐습니다.
- `10`은 450개 OOF 예측으로 잔차 분석을 수행하고 2,000회 그룹 부트스트랩을 완료했습니다.
- `13`은 기존 잔차를 사용해 20,250개의 경험적 예측 구간 행을 생성했습니다. 이 구간은 보장된 신뢰구간이나 conformal coverage가 아닙니다.
- `14`는 17개 누수·중복 점검을 수행하고 출처 메모를 생성했습니다. 개발 데이터에서 완전 중복 사양 그룹 279개와 검토용 근접 후보 1,611개를 기록했으며, 독립 시험 데이터는 열지 않았습니다. 보고서의 REVIEW 항목은 자동 판정이 아닌 검토 주의사항입니다.
- `16`은 14/14 서비스 검증을 통과시키고 개발 데이터의 게이밍 450행에서 372개 고유 사양 그룹 추천 카탈로그를 생성했습니다. 개발 데이터와 모델 SHA-256 불변을 확인했고 독립 시험 파일을 읽지 않았습니다.
- 이 과정에서 예측·가격 분석에 필요한 OOF/불확실성 자료와 추천·비교 카탈로그를 생성했습니다. 연구 소개용 학습 곡선, 절제 분석, 비지도 분석 결과 및 독립 시험 평가 결과는 이 작업의 핵심 기능 검증에 불필요해 생성하지 않았습니다.

`src/11_learning_curve.py`, `src/12_ablation_study.py`, `src/17_unsupervised_analysis.py`는 추가 연구 소개 자료를 만드는 선택 단계입니다. `src/06_evaluate_final_model.py`는 독립 시험 데이터를 평가하므로 일반 서비스 준비 절차와 분리합니다. 이 스크립트들은 이번 검증에서 실행하지 않았습니다. `src/15_run_overnight_research.py`도 더 넓은 연구 파이프라인을 실행하므로 사용하지 않았습니다.

준비 검사 결과는 네 서비스 기능(가격 예측, 가격 경쟁력 분석, 추천, 제품 비교)이 모두 준비됨이었습니다. 연구 소개 기능에는 다음 자료가 없어 전체 검사 상태는 준비되지 않음으로 남았습니다.

- `results/learning_curve_summary.csv`
- `results/ablation_summary.csv`
- `results/unsupervised_cluster_profiles.csv`
- `results/unsupervised_pca_summary.csv`
- `results/unsupervised_anomaly_summary.csv`
- `results/final_evaluation.json`

직접 서비스 함수만 확인하는 것으로 API 기능을 성공 판정하지 않았습니다. 세 API에 대한 최종 HTTP 결과와 입력은 6절에 기록합니다.

### 4.4 독립 시험 평가 (일반 준비 절차와 분리)

`src/06_evaluate_final_model.py`는 `data/processed/test.csv`를 읽고 저장된 모델을 독립 시험 데이터에서 평가합니다. 이는 서비스 시작이나 위의 일반 개발 데이터 산출물 준비에 필수인 명령이 아닙니다. 연구 소개 화면은 기존 평가를 표시하기 위해 `results/final_evaluation.json`을 필요로 하므로, 이 자료가 없다면 시험 평가에 대한 별도 승인 후 별도 단계에서 생성해야 합니다. 이번 작업에서는 해당 스크립트를 실행하거나 시험 데이터를 열람하지 않았습니다.

## 5. 기존 결과와 덮어쓰기 방지

스크립트마다 보호 방식이 다릅니다. 예를 들어 `02_preprocess.py`는 기존 `development.csv` 또는 `test.csv`가 있으면 중단하고, `05_train_final_model.py`와 `06_evaluate_final_model.py`도 대상 산출물이 있으면 덮어쓰지 않도록 중단합니다. 여러 연구 단계는 지문과 체크포인트를 확인해 이어 하기 또는 충돌 중단을 적용합니다. 그러나 모든 연구 스크립트의 모든 산출물에 공통적인 덮어쓰기 보호가 보장되는 것은 아닙니다.

따라서 결과가 이미 있는 폴더에서 처음부터 재실행하지 마세요. 스크립트가 충돌하거나 중단되면 기존 파일을 지우거나 이름을 바꾸지 말고, 먼저 필요한 결과를 검토·백업한 다음 별도 빈 작업 사본에서 실행합니다. 연구 체크포인트는 같은 코드·입력 지문으로 재사용 가능한 경우에만 해당 스크립트의 메시지와 메타데이터를 확인해 사용합니다.

## 6. 웹서비스 실행과 테스트

모든 웹 기능에 필요한 로컬 자산이 준비되었는지 확인한 뒤 실행합니다.

```powershell
.\.venv\Scripts\python.exe app.py
```

기본 주소는 `http://127.0.0.1:5000`이며 서버는 loopback에만 바인딩됩니다. 종료는 실행한 터미널에서 `Ctrl+C`를 누릅니다.

이번 clean clone에서 Flask 서버를 실행하고 세 API의 실제 HTTP 요청을 확인했습니다. 브라우저 자동화는 수행하지 않았으며, 아래는 HTTP/API 수준 검증 결과입니다.

**가격 예측 및 가격 분석 입력**

| 항목 | 입력 |
|---|---|
| Brand / Model | `msi` / `katana` |
| CPU / GPU | `Intel Core i7 12700H` / `RTX 3050` |
| RAM / Storage | `16` GB / `1000` GB |
| Storage type / Screen | `ssd` / `15.6` |
| Touch / Status | `no` / `new` |
| 판매 가격 | `1199` (원본 데이터 단위, 통화 미확인) |

- `POST /api/predict` (percentile 90): HTTP 200, 앙상블 예측 `1610.4952`; Ridge `1754.5785`, Gradient Boosting `1466.4120`. 90번째 백분위 경험적 참고 범위는 `1103.2596`–`2117.7308`이었습니다. 모델 간 차이를 정확도나 신뢰도로 해석하지 않습니다.
- `POST /api/value` (위 사양, 판매 가격 1199): HTTP 200, `within_empirical_range`; 가격 차이 `+411.4952`, 참고 범위 안으로 분류됐습니다. 이 결과는 저렴한 구매라는 보장을 하지 않습니다.

**구매 추천 입력**

- `POST /api/recommend`: 최대 예산 `1199`, 최소 RAM `16`, 브랜드 `acer`, GPU `RTX 3050`, 정렬 `oof`: HTTP 200, 결과 3개.
- 결과의 관측 가격 중앙값: `666.69`, `1199.00`, `1042.47` (원본 단위, 통화 미확인). 이들은 과거 개발 데이터의 관측 사양 그룹이며 현재 판매 상품이나 재고가 아닙니다.

API 응답은 실제 카탈로그 및 기존 서비스에서 생성됐으며 예측·추천 결과를 임의로 만들지 않았습니다. 서버 프로세스는 테스트 후 종료했고 포트 5000의 수신 프로세스가 남지 않았음을 확인했습니다. 첫 PowerShell 준비 상태 확인 시도는 `$HOME` 예약 변수 사용으로 프로브가 실패했으나, 원인은 테스트 명령에 한정됐습니다. 수정된 실행 절차로 세 API를 모두 다시 검증했습니다. `test.csv`와 `final_test_predictions.csv`의 내용을 읽거나 독립 시험 평가를 수행하지 않았습니다.

## 7. 출처 및 공개 제한

- `data/`, `models/`, `results/`는 `.gitignore`에서 제외됩니다. 입력·산출물을 저장소에 복사하기 전에 권리와 개인정보를 확인하세요.
- 데이터 라이선스 기록이 원본·파생 데이터, 모델, 추천 카탈로그에 모두 적용되는지 확인되지 않았습니다.
- 통화는 미확인(EUR 추정), 실제 가격 관측 시점도 미확인입니다. 현재 시장 가격이나 재고 정보로 해석하지 않습니다.
- 시험 분할 기반 독립 평가 결과의 재생성은 일반 서비스 실행과 별개이며 명시적으로 승인된 평가 절차로 관리합니다.
