# 유압 진단 PoC 통합 보고서

통합 브랜치는 `integration/poc-audit`이다. `origin/main`의 `fb7b3de`에 팀원 브랜치 `53b470d`를 병합했다. 두 부모를 가진 기준 커밋 `6faf01e`에서 충돌은 없었다. [통합 직후 감사](results/integration_audit/BASELINE.md)에 실험별 데이터, 학습·적응 범위와 판정을 기록했다.

| 영역 | 통합 내용 |
|---|---|
| 공개 데이터 PoC | ZeMA 전처리·분할, Pump 보정과 불확실성, LR/RF/GB 및 단일·다중 1D-CNN, Valve 과도응답, PHM 정상 적응, Streamlit |
| 팀원 물리 진단 | PS1 충전 램프 역추정, Cooler 보류, E13 탐지·분류·설정압 회귀, OpenModelica `HydSim.mo`/`HydCycle.mo`, 생성기 v1/v2 및 E17 |
| Fold 경계 | `accumulator_physics/feat.py`에서 학습 행만으로 이벤트를 추정한다. 유효 관측 구간으로 자르고 불완전한 과도 창은 건너뛴다. 종속 CV, E13, 역추정 비교는 Fold 입력을 요청한다. |
| Valve | `valve_transient_benchmark.py`의 Reduced Sensor 탐색이 Inner Train 별도 순위를 사용한다. Cooler 보류도 같은 함수로 처리한다. 완료된 역사 결과 폴더와 실행 경로를 분리했다. |
| E17 | 모델별 학습 라벨 평균·표준편차 저장, 결측 라벨 손실 마스크, 회로·토폴로지별 독립 라벨 스케일, 시운전과 평가 회로 사양 검증, 실측 참조 ID의 고정 평가 합집합 제외 |
| Sim-to-Real | Stage0와 X/Y에 Source 기반 결측 보간을 적용했다. 건강 트윈은 정상 4종 기준과 Cooler 상태 사용 모드를 구분한다. 생성기 v2는 작업 ID와 실패 원인을 별도 manifest에 남긴다. |

기존 결과 파일은 보존되어 있다. 재실행 값은 [별도 결과 디렉터리](results/integration_audit/)에 있다. Streamlit 7개 탭과 회귀 검사 5개가 통과했다. E17 합성 회로 검증은 코드의 적합 경계를 검사했고 실제 생성기 성능의 평가는 별도다. 이번 범위는 구현된 두 PoC의 통합과 검증이다.

## OpenModelica와 물리 타당성

| 항목 | 코드에서 확인한 것 | 해석 및 검증 요구 |
|---|---|---|
| 유량·압축성·축압기 | `HydSim.AccNode`, `HydCycle`의 Polytropic/Real/Dia 노드에 포트 질량수지, 오일 압축성 및 가스 압축이 있다. Real/Dia는 벽 온도와 가스 열완화를 둔다. | 집중정수 모델이다. 배관 유효 체적, 벌크 모듈러스, 가스지수·온도 및 다이어프램 항의 식별에는 독립 측정이 필요하다. 기존 Q·C 보정에서 반복된 음의 컴플라이언스는 식별 한계의 실측 증거다. |
| 단위·압력 | 모델 내부는 SI. 입력 L/min을 60,000으로 나누고 탱크를 1 bar로 두며 게이지 bar는 `(p+1)×10⁵` Pa로 변환한다. 가스법칙은 절대압을 쓴다. | 1 bar는 고정 대기압 가정이다. EPS는 압력×유량/효율로 산출해 전동기 동특성과 역률을 생략한다. 독립된 에너지 잔차·단위 검증은 보류했다. |
| 밸브와 누설 | V10 명령 지연·열림 동특성, V11 단계 부하, 난류 고장 오리피스와 층류 기본 누설이 있다. | 9.32초 명령은 모델 입력이다. ZeMA에서는 압력 응답 시각만 관측된다. E12 초기 시뮬레이터의 지연·누설 보정은 실제 고장 응답을 참고했으므로 탐색 결과로 유지한다. |
| 냉각기·EPS/CP | v2는 `T_amb + P_heat/(UA_tank+eta*UA_cool)`에 상한을 두는 주기 준정상 모델이다. CP는 `eta*UA_cool*(T_oil-T_amb)`로 합성된다. | CP/유온에 생성 라벨 `eta`의 정보가 강하게 전달된다. PS1 기반 EPS 역시 단순 대리량이다. 실제 냉각 회로의 독립 유량·입출구 온도·전력 계측과 비교해야 한다. 과도 열수지는 보류다. |
| 실측–가상 센서 | PS1은 주 유압/축압기 노드, PS2는 부하측에 매핑했다. 시뮬 FS1은 주 밸브 유량, ZeMA FS1은 하류 복귀 분기다. 가상 PS3은 토폴로지에 따라 다른 노드다. | 역할 매핑에 근거한 대리량이다. 순간 유량과 물리 위치의 동등성은 미확인이다. ZeMA GNN은 T0 그래프만 사용한다. |
| 설계와 고장 매핑 | v1/v2의 `spec_*`는 명목 사양이다. 누설 직경, 밸브 약화, 냉각 효율 및 프리차지 비는 생성 설정이다. `ZEMA_MAP`은 등급과 물리값의 가정 매핑이다. | ZeMA의 설정 등급은 실제 연속 고장량 계측과 구분한다. 특히 오리피스 직경·밸브 지연 매핑 및 미지 온도에 대한 절대 심각도는 교정이 필요하다. |
| 실패·동일 사양 | v2 생성기는 동일 Seed의 회로 목록으로 시운전과 평가 주기를 별도 생성한다. E17 로더가 카탈로그·그래프·실현된 회로 ID와 시운전 라벨을 검사한다. | 원본 아카이브, OMC 실행 파일과 빌드가 없어 수치적 보존·실패 편향은 UNVERIFIED다. 새 실행은 실패 manifest를 남기고 빈 결과는 오류로 처리한다. |
| 그래프와 추가 부품 | GNN은 저장된 인접행렬로 이웃을 집계하며 NodeMLP는 동일 노드 특징과 헤드로 이웃 메시지를 끈다. | 과거 CNN/GNN은 회로 한 Outer Fold, 표형 모델은 다섯 Fold다. T1/T2의 추가 축압기·밸브는 생성 라벨만 있고 E17 헤드는 주 부품 네 개다. 새 구조와 추가 부품 식별 성능은 독립 검증이 필요하다. |

[ZeMA 설비 회로](https://jsss.copernicus.org/articles/7/359/2018/jsss-7-359-2018-f02.png) · [OpenHydraulics 축압기 문서](https://build.openmodelica.org/Documentation/OpenHydraulics.Components.Volumes.Accumulator.html) · [E12 역사 결과](results/accumulator_physics/experiments/E12_openmodelica_simulation.md) · [E17 역사 결과](results/accumulator_physics/experiments/E16_E17_generator_v2_full_methodology.md)
