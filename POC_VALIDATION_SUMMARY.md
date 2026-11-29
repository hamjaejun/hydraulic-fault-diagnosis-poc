# PoC 검증 요약

신규 작업은 기존 Phase 0–4와 팀원 브랜치를 기준으로 감사와 대조 실험을 수행했다. 기존 결과는 원래 폴더에 있고, 새 결과는 `results/poc_validation`에 있다.

| 연구 목표 | 이번 검증에서 확인한 범위 | 다음 단계에서 필요한 증거 |
|---|---|---|
| Cross-System Generalization | ZeMA에서 전체 파형으로 결정한 이벤트를 Train-Only로 바꿨을 때 60초 Condition 평균 F1 변화는 0.006 이내였다. Accumulator 전체 센서 RF는 Random 0.9902, Block-aware 0.8453, Condition 0.7743, 순서 Holdout 0.1868이었다. PHM에서는 라벨 공개 장비 다섯 개의 개체 간 전이를 평가했다. | 세션 ID가 있는 독립 취득과 실제 연결 구조가 다른 복수 회로. 새 토폴로지, 부품 개수·사양, 정상 운전 범위와 센서 좌표를 기록해야 한다. |
| Normal-Data-Only Adaptation | PHM 접두 재표준화와 장비 보류에서 k=10 정상 참조로 Macro-F1이 0.6946에서 0.8401로 향상됐다. 타 장비·Source 평균 참조는 각각 0.3653, 0.4506이었다. | 독립 획득 세션의 정상 참조, 재장착·시간차·압력 설정 변화와 실제 고장 평가 사이클. 참조 품질 확인과 정상 상태가 다른 부하에 대한 평가가 필요하다. |
| Fault Severity Estimation | ZeMA의 등급별 12초 Condition에서 PS2 응답만 쓴 Valve는 F1 1.0000, 유온차·유량 기반 Cooler는 0.9835, 초기 예충전압 근사·유온 기반 Accumulator는 0.8507이었다. Pump의 관련 실측 센서 + 물리 특징은 0.9224였고, 계산 효율 SE 단독이 0.9789였다. | 시간 동기화된 밸브 명령·스풀 위치, 실제 예충전압·가스 온도, 계측한 Pump 누설 유량과 냉각기 전체 유량. 연속 심각도는 해당 계측과 중간 등급을 확보한 뒤 검증해야 한다. |

## 결과를 인용할 때

- 팀원 이벤트 검출과 예충전압 보간에는 평가 파형이나 평가 값이 간접 반영됐다. 수정 실험에서 평균 영향은 작았고 일부 개별 Fold에서는 차이가 컸다.
- 원본 12개 사이클을 사용한 5·12·60초 입력 섭동 검사는 시간·사이클 경계를 통과했다. 계산 채널 제작 당시의 처리 방식과 취득 세션 독립성에는 추가 확인이 필요하다.
- 순서만 쓴 대조군의 Condition F1은 Cooler 0.9231, Accumulator 0.8689였다. 상태 조합이 분리돼도 원본 스케줄 단서가 남을 수 있다. 순서 Holdout에서는 Cooler 두 등급이 평가 구간에 없어 해당 점수를 건너뛰었다.
- Zero-Shot과 Normal-Only의 학습 절차는 Source만 사용한다. Few-Shot은 Target 고장 라벨을 사용한 별도 실험이다.
- PHM은 공식 라벨 학습본 5개 개체 안에서 보류한 실험이다. ZeMA는 단일 시험설비의 운전 상태 검증이다. 회로 토폴로지 일반화와 독립 계측 기반 연속 추정은 두 데이터셋에서 확인할 수 없다.

## 실행 검증

ZeMA 센서·모델별 Fold 점수 3,320건, 이벤트 방식의 쌍별 비교 120건, PHM 장비·참조·추출 점수 1,300건을 검증했다. 이전 Phase 검증 스크립트 다섯 개도 다시 실행해 통과했다. [시간 경계 검사](results/poc_validation/final_checks/causality.csv) · [공개 산출물 검증 명령](README.md#reproducing-the-audit)

## 재현

프로젝트 루트의 가상환경에서 실행한다. 공개 산출물 검사, 팀원 NPZ 생성, PHM ZIP 확보 및 감사 재실행 명령은 [README의 재현 절차](README.md#reproducing-the-audit)에 정리했다.

[데이터 누출 감사](POC_DATA_LEAKAGE_AUDIT.md) · [센서 기여도](POC_SENSOR_ABLATION_REPORT.md) · [정상 참조 강건성](POC_NORMAL_ADAPTATION_ROBUSTNESS.md)
