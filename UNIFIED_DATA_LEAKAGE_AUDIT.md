# 통합 데이터 누출 감사

판정은 **PASS** 검증한 경계, **FAIL** 확인한 위반, **UNVERIFIED** 증거 부족, **NOT APPLICABLE** 해당 경로가 없는 경우다. 기준은 `6faf01e`이다. 기준 데이터·모델·분할의 상세는 [통합 직후 감사](results/integration_audit/BASELINE.md)를 참고한다.

| 항목과 위치 | 기준 판정 | 수정·검증 | 잔여 범위 |
|---|---|---|---|
| P0-1 `accumulator_physics/feat.py`, CV·E13 하위 | FAIL, 직접 전처리 경계 | Train PS1 이벤트 → 같은 시점으로 평가 변환. 기존 1,184개 특징 수치 재현, 평가 행 교란·5/12/60초 경계 PASS. | ZeMA 실제 명령 시각 UNVERIFIED. 과거 고정 탐색 창 자체는 공개 데이터 탐색에 기반했다. |
| P0-2 `course_pipeline.py`, `p0_cv.py`, `stage0_sim2real.py`, `eval_xy.py`와 파생 실험 | FAIL, 직접 보간 경계 | ZeMA 모델 적합 행·E13 PCA의 정상 적합 행, Sim-to-Real Source만 보간에 사용. p0 세 Cooler 조건의 수치 비교 PASS. | Stage0/X/Y 실제 시뮬레이션 입력 부재로 성능 재검증 UNVERIFIED. |
| P0-3 `e17_full_methodology/nn.py` | FAIL, 평가 라벨 정보가 훈련 목적함수에 반영 | 실제 Train Index에 따라 모델별 스케일을 저장·사용. 0 분산은 1, 결측 표적은 Masked MSE. 합성 입력으로 24개 적합의 스케일·분리 검증 PASS. | 실제 시뮬 회로·토폴로지 성능 UNVERIFIED. |
| P0-4 `valve_transient_benchmark.py` | FAIL, Inner Validation의 레이블이 특징 선정에 관여 | Inner Train에서 순위 산출, Outer Train 재선정 및 재적합. 12초 Condition 10개 결과 재실행. | 다른 시간·Cooler의 수정 코드는 반영했고 해당 전체 Grid 재실행은 UNVERIFIED. `sensor_selection.py`의 고정 Pump Validation 순위에는 이 Nested 경로가 없어 NOT APPLICABLE. |
| P0-5 `physcal*`, `normal_only_scale.py`, E13, E17 `common/tabular/nn.py`, E12 Stage0/X/Y | FAIL, 일부 학습 참조를 평가하거나 arm별 행이 달랐음 | E13/Stage0/E17 등에서 예약 Pool 또는 Calibration+Alignment 합집합을 제외. E17 실제 ZeMA 기본 2,144개 공통 평가 ID와 61개 예약 ID 확인. E13의 출처별 참조·평가 ID 저장. | E12/E17 전수 성능 UNVERIFIED. 회로 제작 당시 정확한 보정 이력·실제 취득 세션은 별도 확인 필요. |
| P0-6 `ZEMA_MAP`, `twostate_adapter.py`, E12 트윈 | 섞인 가정 | 완전 정상만 쓰는 pooled와 Cooler 고장 등급을 아는 조건별 실험을 구분. 90/130 bar는 Few-Shot. `calibrate_healthy.py`는 기본 완전 정상, Cooler 상태 사용은 명시적 옵션. | E12 초기 트윈 고장 파형 맞춤과 이미 본 ZeMA 점수에 대한 개발 이력은 Exploratory. 장래 실제 정상 인증 필요. |
| P0-7 `p0_inverse.py`, `phys.py`, E17 `common.py`, E12 Stage0 | 초기 진단 해석은 FAIL | 후반 유량·유온·압력 이용은 60초 분석으로 표시. 초기 PS1·TS1 접두 실험을 따로 검증. | CE/CP/SE의 온라인 처리 지연 UNVERIFIED. PHM 제공자 전체 정규화 영향은 앞 556점 재표준화로 아핀 성분을 상쇄했고 이벤트 분절은 제공 방식 유지. |
| P0-8 E17 §26/§27 `select_by_sim.py` | §26 FAIL, §27 소스 순위 | §26 Target 성능으로 고른 최고치는 후향 탐색. §27 코드는 시뮬 회로 R²의 평균으로 고르고 동일 감사 Target 분할의 결과만 읽는다. | 선정 규칙의 사전 확정과 회로 난이도 차이는 UNVERIFIED. 1 Fold 신경망과 5 Fold 표형의 선택 점수를 등가로 다루기 어렵다. |

## 쌍별 실측 비교

- 60초 기존 전체 이벤트와 Fold 재적합은 120쌍이다. 첫 이벤트 이동은 Block-aware 최대 170 ms, Condition 최대 70 ms다. Condition 평균 Macro-F1 절댓값 변화는 0.006 이내다. 가장 큰 단일 차이는 Block Valve LR 0.9395 → 1.0000이다. [이벤트 및 점수](results/integration_audit/paired/event_paired_scores.csv)
- 예충전압 전역 중앙값 121.9117 bar를 Train 전용으로 바꾸면 Cooler 3/20/100에서 114.6349/124.7110/125.3903 bar다. 결측 13개는 Cooler 3에 집중됐다. 각 Fold Macro-F1은 0.5810→0.5805, 0.7996→0.8016, 0.8728→0.8728이다. [중앙값 재실행](results/integration_audit/paired/legacy_p0_median_replay.csv)
- Valve 12초 Condition에서 LR 평균 F1 0.99866, RF 1.00000을 두 방식에서 얻었다. 하이퍼파라미터는 10개 비교 전부에서 동일했고 LR의 평균 Inner F1은 0.99780→0.99818이었다. [벤치마크 재실행](results/integration_audit/valve/valve_nested_comparison.csv)

## 평가 집합과 Shortcut

모든 ZeMA 대조 Fold에서 원본 Cycle ID 중복은 0이었다. Block-aware에서 상위 Run 대리군은 11–12개, Condition은 9–12개, Cooler 보류도 1–2개를 공유했다. 이 Run은 원본 순서에서 연속된 같은 축압기 설정값의 12개 구간이다. 실제 세션 ID가 없으므로 구간을 독립 세션으로 해석하는 것은 UNVERIFIED다. 순서·유온 대조 성능은 데이터 구조의 단서이며, 모델에 평가 값을 적합하는 직접 누출과 구분한다. 클래스가 빠진 Fold는 전체 다중 분류에서 건너뛰고 표본 수를 기록했다. [분할과 클래스](results/integration_audit/controls/split_inventory.csv) · [Fold Cycle ID](results/integration_audit/controls/fold_cycle_ids.json) · [E17 Target ID](results/integration_audit/boundaries/e17_target_identity.json)

Cooler 상태를 아는 적응은 **Known Operating Condition**이다. **Strict Normal-Data-Only**는 배포에서 확보한 건강 확인 데이터와 사양으로 한정한다. **Few-Shot**은 실제 고장 앵커가 필요하다. **Exploratory Target-Informed**는 평가 결과를 본 후 고른 구성과 실제 고장 파형으로 보정한 초기 트윈에 해당한다.

E17의 분류 집계는 비유한 예측을 실패 클래스로 기록한다. 한 건이라도 실패하면 해당 회귀 오차·순위 지표는 미정의로 기록한다. 탐지의 운영점 집계에서는 실패가 정상 행이면 오탐, 고장 행이면 미탐으로 반영된다. 합성 회로 검증에서는 평가 행 수와 혼동행렬의 합계를 확인했다.
