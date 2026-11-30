# 통합 PoC 결과

기존 표는 보존했다. 아래 신규 수치는 Windows CPU, Python 3.13.14, NumPy 2.5.5, scikit-learn 1.9.1, PyTorch 2.15.0+cpu에서 생성했다. 분할과 Seed는 각 결과에 기재했다. ZeMA의 고장은 설정 라벨로 해석한다. 공개 데이터에 맞춘 가설의 최종 검증에는 새 취득이 필요하다. [실행 코드와 입력 해시](results/integration_audit/PROVENANCE.json)

## 지금 인용할 수 있는 결과

| 실험 | 주요 결과 |
|---|---|
| 60초 전역 이벤트 수정 | Condition 평균 Macro-F1 변화는 절댓값 최대 0.006. Train-Only 조건의 RF F1은 Pump 0.9947, Valve 1.0000, Cooler 0.9504, Accumulator 0.9648. [점수](results/integration_audit/paired/event_paired_scores.csv) |
| Valve 12초, 축소 센서 | Condition Nested LR 0.99866, RF 1.00000. Inner 선정 경계 수정 전후 Outer F1 동일. [비교](results/integration_audit/valve/valve_nested_comparison.csv) |
| PHM 장비 보류, 정상 참조 | 5개 장비·20회 추출에 Macro-F1은 Zero-Shot 0.6946, 맞는 장비 k=10 참조 0.8401, 타 장비 0.3653, Source 평균 0.4506. k=2/5/10/20의 올바른 참조는 0.7997/0.8317/0.8401/0.8484. [분산과 장비별 값](results/integration_audit/phm/) |
| E13 60초 Cooler 보류 | 물리 RF의 Valve Macro-F1 1.0000. Pump 물리 RF는 동일 행에서 적응 없이 0.515, 조건별 참조 적용 후 0.716. PCA 물리 탐지의 적응 후 AP 0.983, ROC-AUC 0.958, F1 0.936, Recall 0.983, 오탐률 0.667. [E13 Fold와 행 ID](results/integration_audit/e13/course.json) |

E13 기존 탐지 적응의 AP 0.997과 FAR 0.0083은 수정 실행의 0.983과 0.6667보다 좋았다. 기존 방식은 반복 호출마다 Target 참조를 다시 추출했고 전역 보간을 사용했다. 수정 비교는 동일한 Fold 내부에서 적응 유무의 평가 행을 고정했다. 이 역사값 비교에는 평가 행과 보간 차이가 함께 들어간다. 새 Cooler 20·100 Fold에서는 정상 평가 표본이 각각 1개여서 FAR 변동이 특히 크다. 물리 선형 설정압 회귀는 수정 실행에서 평균 MAE 20.56 bar, RMSE 31.99 bar, R² −8.69로 실패했다. p0+온도·밸브 대리량의 별도 진단과 함께 해석해야 한다.

## 12초 통합 분할 대조

492개 대조 모델·Fold 평가에서 Macro-F1 평균을 기준으로 비교했다. 유온 대조는 TS1–TS4의 접두 통계, Sensor는 회로도 기반 구성요소 센서, Physics는 관측 기반 대리량, 결합은 동일 센서와 대리량을 사용했다. 100-tree RF, Seed 42, Dummy는 클래스 사전분포다.

| 보류 방식·부품 | Dummy | Cycle ID | 유온만 | Sensor | Physics | 결합 |
|---|---:|---:|---:|---:|---:|---:|
| Condition Pump | 0.2376 | 0.7688 | 0.6580 | 0.9119 | 0.4654 | 0.9224 |
| Condition Valve | 0.1666 | 0.1826 | 0.1958 | 0.9930 | 1.0000 | 1.0000 |
| Condition Cooler | 0.1060 | 0.9231 | 0.8887 | 0.8970 | 0.9835 | 0.9060 |
| Condition Accumulator | 0.0840 | 0.8689 | 0.5391 | 0.4729 | 0.8507 | 0.7979 |
| Cooler 보류 Accumulator | 0.1304 | 0.1304 | 0.0937 | 0.1188 | 0.4820 | 0.3060 |
| 순서 보류 Accumulator | 0.1203 | 0.0410 | 0.0608 | 0.0840 | 0.4672 | 0.2301 |
| 상위 Run 보류 Pump | 0.2321 | 0.2321 | 0.3735 | 0.8397 | 0.4718 | 0.8558 |
| 상위 Run 보류 Valve | 0.1638 | 0.1638 | 0.2716 | 0.9826 | 1.0000 | 1.0000 |

상위 Run 보류의 모든 Fold에서 Cooler와 축압기 평가 클래스가 빠졌고, 해당 다중 클래스 표는 생략했다. Cooler 보류로 Cooler 등급을 직접 예측하는 평가도 생략했다. Cycle 순서 보류는 Cycle 1758부터 시작한다. 전체 센서 RF 역사 비교에서 Accumulator는 동일 경계에서 0.1868이었다. [평균·변동](results/integration_audit/controls/control_summary.csv) · [Fold](results/integration_audit/controls/control_fold_metrics.csv) · [혼동행렬](results/integration_audit/controls/confusion_matrices.csv)

12초 Condition의 main 학습을 Seed 42로 다시 실행했다. Accumulator는 결합 RF 0.9127, 결합 GB 0.9025, 단일 CNN 0.7735, 공유 CNN 0.5175, 공유 CNN + 물리 0.6566이었다. Valve는 RF와 공유 CNN + 물리 모두 1.0000이었다. CNN은 동일 모델 설정과 Fold, CPU Thread 수 2로 실행했다. 작은 수치 차이는 기존 실행과 별도로 기재한다. [모델별 요약과 설정](results/integration_audit/main_12s_condition/)

## 적응 모드와 역사 결과

- PHM의 정상 참조는 공식 파일을 사용하고 모든 arm에서 평가 행을 고정했다. 동일 파형 해시 교집합은 0이었다. 취득 세션 독립성은 UNVERIFIED다.
- ZeMA 물리 정상 적응은 Cooler 상태로 정의한 조건부다. 고정 평가에서 `normal_only_scale.py`의 20°C 보정 입력은 무적응 Accuracy 0.880, 정상 20개 배율 적응 0.857이었다. 온도 보정 전 입력에서는 0.617→0.717로 방향이 달랐다. `physcal.py`의 5개 정상 참조는 수정된 고정 평가에서 0.202였고 일부 적합의 컴플라이언스가 음수였다. [참조 재실행](results/integration_audit/normal_reference_replays.csv) · [참조·평가 ID](results/integration_audit/reference_split_replays.json)
- 90/130 bar 라벨을 보정에 쓰는 실험은 Few-Shot이다. 수정된 `twostate_adapter.py`의 소스 2차 곡선은 5개씩 앵커로 100/115 bar 고정 평가 Accuracy 0.803이었다. 두 평가 등급에서 얻은 값이다.
- E17 §26의 Target 기준 최고치는 탐색적이다. §27의 시뮬 회로 선정과 통일 GB는 비교 원칙을 개선했으나 이미 관측한 ZeMA의 사후 보고다. 기존 E12 초기 트윈은 일부 실제 고장 램프와 설정 단계에 맞췄다. 실제 시뮬레이션 아카이브를 확보할 때까지 역사 수치를 신규 성능 표에서 보류한다.

## 가설과 남은 근거

| 가설 | 현재 근거 | 추가 검증 |
|---|---|---|
| H1 물리 기반 표현의 강건성 | Valve·Cooler에서 강함. Accumulator의 Condition 물리 특징 0.8507과 순서 보류 0.4672 사이에 큰 차이가 있다. Pump에서는 12초 물리 단독이 센서 단독보다 낮다. | 다른 실측 설비와 독립 수집, 온라인 센서와 실제 상태값 계측 |
| H2 정상 데이터 기반 적응 | PHM 장비 보류에서 합당한 참조로 개선됐다. ZeMA에서는 참조와 물리 가정에 따라 효과가 달랐다. | 별도 정상 취득 세션, 실제 회로 사양과 다른 온도·부하의 조합 |
| H3 다중 작업·그래프의 추가 이득 | 공개 실측의 공유 CNN은 일관된 이득을 보이지 않았다. E17 역사 GNN은 토폴로지마다 NodeMLP에 비해 개선과 하락이 모두 있었다. | 원본 가상 회로·시운전 복구 후 같은 5개 회로 Fold, 동일 모델 예산과 우선 지표. 독립 토폴로지·추가 부품 라벨 확보 |

H1~H3의 통합 해석은 모델 방법론에 대한 것이다. 다른 물리 회로로의 전이 및 실제 연속 심각도 추정은 각각 독립적인 증거가 필요하다.
