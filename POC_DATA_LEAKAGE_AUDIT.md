# PoC 데이터 누출 및 평가 독립성 감사

기준은 로컬 `research/poc-spatiotemporal`의 Phase 0–4 작업본, `main`의 `168bfb5`, 팀원 브랜치의 `5bfc751`이다. **PASS**는 명시한 검사 범위의 통과, **FAIL**은 독립성 위반, **UNVERIFIED**는 검증에 필요한 메타데이터나 독립 관측이 부족함을 뜻한다.

## 파이프라인 감사표

| 항목 | 상태 | 실제 사용 데이터와 시점 | 영향 및 수정 |
|---|---|---|---|
| ZeMA 원시 채널과 행 정렬 | PASS | `profile.txt` 및 17개 행 정렬 채널. Cycle ID는 연결 및 분할에 사용한다. | 원래 피처 테이블 및 신규 Fold 행을 대조했다. 학습 입력에서 Cycle ID, Stable Flag, 다른 상태 라벨 및 그룹 ID를 제외했다. Cycle-Order 대조군만 의도적으로 Cycle ID를 받는다. |
| 통계·과도응답 특징과 CNN 입력 | PASS | `preprocess.py`, `valve_transient.py`, `poc_benchmark.py`에서 개별 사이클의 관측 접두 구간을 먼저 선택한다. | 원본 앞 12개 사이클에서 5·12·60초 이후 모든 센서를 바꿔도 해당 입력이 동일했다. 별도 행의 값을 바꿔도 유지한 행의 특징은 동일했다. 60초에서는 공개 최대 길이 뒤에 인공 꼬리를 붙여 경계를 확인했다. |
| UCI 제공 CE·CP·SE의 온라인 계산 | UNVERIFIED | 데이터셋에 들어 있는 계산 채널의 앞 5·12·60초 값. 원제작자의 전체 계산 코드와 지연이 미공개다. | 파일 배열을 자르는 테스트는 제공자가 계산할 때 사용한 정보를 검증하지 못한다. 실측 14채널과 파생 채널 제외 결과를 비교한다. |
| 팀원 `feat.py`의 이벤트 | FAIL | 전체 2,205개 PS1 사이클의 평균을 구한 뒤 피크 위치를 결정한다. 이 위치로 평가 특징도 생성한다. | 라벨을 직접 쓰지 않아도 평가 파형이 전처리 파라미터에 반영된다. 같은 특징 정의를 사용해 각 Outer Train으로 이벤트를 다시 추정했다. 이 비교는 튜닝 없이 설정을 고정했다. |
| Valve 고정 탐색 창의 독립적 사전 등록 | UNVERIFIED | 8–12초 창은 동일 공개 자료의 탐색에 영향을 받았다. 창 안의 응답 피크와 t10/t90은 각 사이클에서 계산한다. | 행 단위 시간 경계는 통과했다. 이 시험설비에서의 결과를 탐색적 지표로 유지한다. 독립 확인에는 사전에 기록한 제어 시퀀스나 새로운 취득 데이터가 필요하다. |
| 팀원 예충전압·전주기 물리 특징을 5초에 적용 | FAIL | `p0_inverse.py`의 Qeff는 FS1 30.9–38.9초를 사용한다. `phys.py`는 전체 사이클 온도와 여러 후반 구간을 사용한다. | 해당 특징을 5초 조기 추정에 사용할 수 없다. Phase 0–4 대체식은 초기 PS1 1.5초, TS1 앞 두 샘플, 명목 유량을 사용한다. |
| 신규 물리 특징과 설비 가정 | PASS | 관측 범위의 PS1·FS1·EPS1, PS2, TS3·TS4·FS2, PS1·TS1과 문서에 있는 명목 상수. | 시간 경계와 다른 채널 변경에 대한 의존성 검사를 통과했다. 연속 예충전압, 실제 누설 유량, 스풀 위치, 열전달 계수를 직접 검증할 계측은 없다. |
| 팀원 p0 전역 결측치 보간 | FAIL | `p0_cv.py` 등은 Cooler 분할 전에 전체 p0의 중앙값을 계산한다. | 학습 Cooler에서만 중앙값을 구해 동일한 평가 Cooler의 회귀와 등급 분류를 반복했다. 아래 재실행 결과를 참고한다. |
| Phase 0–4 정규화 및 스케일링 | PASS | PS·FS 등의 고정 블록 평균은 행별 연산이다. Imputer, 스케일러, CNN 채널 통계, 클래스 가중치는 각 Outer Train에서 적합한다. | 고정된 ML·CNN 비교 조건에서 Outer Test를 적합에 쓰는 경로는 발견되지 않았다. 학습 길이와 파생 채널 여부는 실험 보고서에 명시되어 있다. |
| Valve 축소 센서의 Inner CV | FAIL | 기존 코드는 Outer Train 라벨 전체로 센서를 선택한 뒤 같은 선택으로 Inner Validation을 평가한다. | Outer Test 행은 직접 쓰지 않았지만 Inner Validation 라벨이 선택에 관여한다. 12초 Condition에서 Inner Train마다 센서 선택을 다시 수행했다. |
| 신규 구성요소 센서 선택 | PASS | `COMPONENT_SENSORS`를 회로도에 근거해 고정했다. 새 S1–S4 RF와 이벤트 RF/LR는 고정 파라미터다. | Fold 내 순위를 보고 센서를 결정하지 않았다. S1–S3 순위는 사후 설명이며 장비 배치 최적화 결과로 간주하지 않는다. |
| 하이퍼파라미터 선정 | PASS | 대표 비교는 모델 설정을 고정했다. 기존 단일 분할 데모는 Validation으로 모델을 비교했고 Nested 모델은 Inner CV를 쓴다. | Valve 축소 센서 선택의 Inner CV 위반은 위 항목에 별도로 기록했다. 반복적으로 조회한 기존 Test 점수는 새 독립 결과로 해석할 수 없다. |
| 기존 Pump 캐시의 재사용 이력 | UNVERIFIED | 기존 Pump 캐시는 이전 실행 결과를 로드할 수 있다. | 캐시 키에 설정·입력 해시가 없어 누락된 실행 이력의 동일성을 확인할 수 없다. 분할이나 데이터 변경 시 키를 강화하거나 캐시를 비활성화해야 한다. 신규 비교는 이전 Pump 캐시를 사용하지 않았다. |
| Probability Calibration 및 임계값 | PASS | `uncertainty.py`는 모델을 Train에 적합하고 Validation으로 보정 및 임계값을 결정한다. Test는 두 적합에서 제외된다. | 같은 Validation을 모델 선택·보정·임계값 선택에 재사용한 Validation 지표는 낙관적일 수 있다. 새로운 배포 검증에는 그룹 분리 보정셋과 임계값 결정셋이 필요하다. 이번 분석에서 기존 확률은 재적합하지 않았다. |
| 팀원 `physcal.py`의 전체 건강 평가 S3 | FAIL | Target 건강 행 전체로 보정한 뒤 그 행을 포함해 Target을 채점한다. | 이 결과는 순수 외부 적응 성능으로 사용할 수 없다. Phase 4 실험은 참조 풀 전체를 평가에서 제외하고 고정 평가 행을 공유한다. |
| `twostate_adapter.py`를 Normal-Only로 해석 | FAIL | Target의 90 bar와 130 bar 라벨을 앵커로 쓴다. | 이 코드는 Few-Shot으로만 해석한다. 현재 PHM 정상 참조 실험의 모델 학습과 템플릿에는 고장 라벨이 들어가지 않는다. |
| PHM 공개 파형의 556점 조기 입력 | FAIL | 제공자가 전체 임팩트 사이클을 평균·표준편차로 정규화한 뒤 556점을 자르는 순서다. | 자르기 전 전체 파형의 영향이 남을 수 있다. 앞 556점 재표준화로 아핀 스케일을 상쇄했다. 공개본에는 절대 압력과 원본 실시간 분절 정보가 남아 있지 않다. |
| PHM 신규 Normal-Only와 참조 출처 | PASS | Source 라벨과 Source 정상 참조로만 적합한다. Target 적응은 별도 `ref_*` 정상 파형만 사용한다. | 타깃 고장 라벨은 채점에만 사용한다. Source–Target 평가 파형 및 평가–참조 파형 해시 교집합은 모두 0이었다. k와 방법을 Target 점수로 최적화하지 않았다. |
| PHM 정상 참조 획득 세션 독립성 | UNVERIFIED | 공식 데이터 설명과 파일 구조상 장비별 정상 참조가 별도로 배포된다. | 원시 세션 ID·타임스탬프 및 원파형 수집 로그가 없어 독립 취득이나 유사·중첩 임팩트의 부재는 확인할 수 없다. |

## 분할 독립성

| 평가 방식 | 공유 Cycle ID | Fold별 공유 추정 Block | Fold별 공유 상태 조합 |
|---|---:|---:|---:|
| Random Cycle | 0 | 137–145 | 128–131 |
| Block-aware | 0 | 0 | 9–16 |
| Condition Holdout | 0 | 0 | 0 |

세 방식에서 모든 구성요소의 학습·평가 클래스가 존재한다. Block은 다섯 개 프로파일 값이 연속하여 같은 구간이다. 실제 독립 취득 세션 ID는 공개되어 있지 않아 **UNVERIFIED**다. Condition Holdout은 네 구성요소의 조합을 통째로 제외한다. 모든 Cooler 등급을 통째로 제외하는 설계와 구분된다. [Fold별 클래스 수와 평가 조합](results/poc_validation/sensors/split_inventory.csv)

## 기존 p0 결측 보간의 수정 실험

| 보류 Cooler | 전역 중앙값 Macro-F1 | 학습 중앙값 Macro-F1 | 전역 → 학습 MAE (bar) |
|---:|---:|---:|---:|
| 3 | 0.5810 | 0.5805 | 6.566 → 6.557 |
| 20 | 0.7996 | 0.8016 | 3.659 → 3.650 |
| 100 | 0.8728 | 0.8728 | 4.450 → 4.463 |

결측값 13개가 모두 Cooler 3에서 나왔다. 전체 중앙값 121.91 bar는 학습만 사용한 114.63–125.39 bar와 달랐다. Macro-F1 차이는 세 조건에서 최대 0.0021이었다. 학습 전용 보간은 평가값이 대체값에 영향을 주는 경로를 제거했다. 압력 오차는 실험에서 설정한 압력 등급을 기준으로 계산했다.

## 팀원 이벤트 추출 재실행

팀원 `feat.py`의 60초 구간 특징 1,184개를 원본 `feats.npz`의 열 이름과 수치까지 대조했다. 전체 데이터에서 추정한 시점은 9.44, 19.04, 29.10, 39.09, 49.05초였다. 각 실험은 같은 Outer Train/Test, RF 100개 트리와 시드 42 또는 고정 C=1 Logistic Regression을 사용했다. 따라서 수정된 시점 외의 특징 정의와 튜닝 예산은 같다.

- Random의 모든 Fold에서 이벤트 시점이 동일했다. Block-aware와 Condition Holdout에서는 각각 2개 Fold에서 시점이 바뀌었다. 첫 이벤트 최대 이동은 각각 170 ms와 70 ms였다.
- Condition의 Fold 1에서는 공통 열 1,184개 중 470개에서 값 차이가 생겼고, 전체 평가 입력 셀 중 29.94%가 허용 오차를 넘겼다. 평가 행에만 큰 가상 변화를 주는 검사에서도 전체 기반 검출기는 움직였고 Train-Only 검출기는 그대로였다.
- 가장 큰 개별 Fold 차이는 Block-aware Valve LR **0.9395 → 1.0000**이었다. Condition Accumulator LR의 첫 Fold는 **0.8644 → 0.8343**으로 하락했다. 수정의 영향은 모델·Fold에 따라 방향이 달랐다.

| Condition Holdout | RF 전체 → 학습 전용 | LR 전체 → 학습 전용 |
|---|---:|---:|
| Pump | 0.9954 → 0.9947 | 0.9054 → 0.9018 |
| Valve | 1.0000 → 1.0000 | 0.9873 → 0.9915 |
| Cooler | 0.9487 → 0.9504 | 0.9598 → 0.9620 |
| Accumulator | 0.9632 → 0.9648 | 0.8319 → 0.8260 |

이 60초 구성에서는 전역 시점 추정으로 발생한 누출을 확인했다. Condition 평균 Macro-F1 변화는 절댓값 0.006 이내였고 구성요소와 모델에 따라 방향이 달랐다. 짧은 관측 모델은 해당 시점 내에서 계산할 수 있는 특징을 써야 한다. Inner CV로 특징이나 모델 설정을 고르는 후속 실험에서는 Inner Train에서도 이벤트 검출을 다시 적합해야 한다. [이벤트 시점](results/poc_validation/leakage/event_times.csv) · [평가 특징의 변화](results/poc_validation/leakage/event_feature_differences.csv) · [쌍별 점수](results/poc_validation/leakage/event_paired_scores.csv)

## Valve Inner CV 수정

12초 Condition Holdout에서 Inner Train마다 센서 선택을 다시 수행한 후 Outer Train에서 다시 선택해 적합했다. 다섯 Fold 모두 기존 최종 하이퍼파라미터를 그대로 선택했다. Outer Macro-F1도 Logistic Regression **0.9987**, RF **1.0000**으로 수정 전후 같았다. 이 검정은 기존 Inner 독립성 문제의 영향만 분리한다. Valve 타이밍 특징의 동일 공개 자료 탐색 이력과 시험설비 스케줄 의존성은 남는다. [수정 결과](results/poc_validation/leakage/valve_inner_selection.csv) · [Inner 센서 목록](results/poc_validation/leakage/valve_inner_sensor_assignments.csv)

## Cycle 순서 기준 추가 검정

정확한 80% 경계에서는 추정 Block 하나가 공유됐다. 직전 Block 경계로 옮겨 Cycle 1758부터 평가하자 공유 Block이 0이 됐다. 이 마지막 구간에서 Cooler 3과 20은 평가에 없어서 Cooler 분류 점수는 산출하지 않았다. 12초 Full RF의 Pump·Valve·Accumulator Macro-F1은 각각 **0.9511 / 0.7320 / 0.1868**, 구성요소 센서 + 물리 RF는 **0.8891 / 1.0000 / 0.2301**이었다. 특히 Accumulator의 큰 하락은 기존 Condition Holdout과 Cycle 순서 외삽이 서로 다른 평가임을 보여준다. Cycle ID는 원본 배열 순서를 나타내며 장비의 실제 취득 시각은 확인할 수 없다. [Cycle 순서 보류 결과](results/poc_validation/final_checks/cycle_order_holdout.csv)

## 출처

- [UCI 원시 센서·프로파일 설명](https://doi.org/10.24432/C5CW21)
- [ZeMA 원저자의 회로도와 파생 채널 설명](https://jsss.copernicus.org/articles/7/359/2018/jsss-7-359-2018.html)
- [PHM 공식 데이터 설명과 정상 참조 설계](https://data.phmsociety.org/wp-content/uploads/sites/9/2022/06/PHM2022_Data_Challenge_Description.pdf)
