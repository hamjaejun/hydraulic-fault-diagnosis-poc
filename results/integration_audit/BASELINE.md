# 통합 직후 코드 감사

기준 커밋은 main `fb7b3de`, 팀원 `53b470d`, 수정 전 두 부모의 통합 `6faf01e`이다. 병합 충돌은 없었다. 다음 판정은 수정 전 코드와 보존된 결과에 대한 것이다. PASS는 명시한 데이터 경계를 확인한 경우이며, UNVERIFIED는 데이터·실행·취득 근거가 부족한 경우다.

| 실험 | 데이터, 입력과 표적 | 모델·분할 및 선택 | 적응·최종 평가·지표 | 기준 판정과 근거 |
|---|---|---|---|---|
| main Pump 데모·불확실성 | ZeMA 접두 통계 → 3단계 Pump | Dummy/LR/RF, 층화 Cycle Train/Val/Test, Train 적합·Val 모델 선택 | Val 확률 보정/임계값, 역사적 Test Accuracy/F1/Recall | PASS 적합 경계. 세트 재조회와 Block 공유로 독립 외부 평가 UNVERIFIED |
| main ZeMA 모델 비교 | 5/12/60초 통계·과도·물리·실측 파형 → 4개 등급 | LR/RF/GB, 단일·공유 1D-CNN, Random/Block/Condition, 고정 설정, Outer Train 통계 | 동일 OOF, F1/Accuracy/혼동행렬 | PASS Fold와 접두 길이. 제공 CE/CP/SE 온라인 계산 UNVERIFIED |
| main Valve | PS/FS/EPS 과도응답 → 4개 등급 | LR/RF, 5×3 CV 및 Cooler 보류 | 선택 후 Outer Test F1/Recall | FAIL 축소 센서가 Inner Validation 라벨을 미리 봄. PS2 창 독립 사전 등록 UNVERIFIED |
| main ZeMA 적응 | PS1 초기·TS1 → 축압기 설정값 | 명목/유량·오프셋 보정, Cooler 보류 | 정상 10개 예약, 나머지 F1/압력 설정 오차 | PASS 참조 행 배제. Cooler 설정을 아는 조건부 적응 |
| main PHM | 공식 압력 파일 앞 556점 → 11개 등급 | RF, 장비 보류, 모델·예산 고정 | 공식 정상 ref, 동일 행 평가, Accuracy/균형 정확도/F1 | PASS 로컬 적합 경계 및 완전 동일 파형 검사. 독립 세션 UNVERIFIED, 제공자 전체 주기 아핀 스케일은 접두 재표준화로 상쇄 |
| E00–E03, E08 | ZeMA 60초 187/1184 통계, 물리 기울기, Cycle 대조 → 상태 | LR/RF/GB, 순서 Block/조합/Cooler 보류, 고정 설정 | 적응 없음, 평가 Accuracy/F1 | FAIL `feat.py` 전역 PS1 이벤트. 조기 E01은 후반 이벤트 적합·근사 경계도 확인 필요 |
| E04–E06, E09–E10 | 초기 PS1·TS·후기 FS1, 가스 모델 → 설정압 | 선형/구간/RF, Cooler/온도 보류 | 정상 또는 90/130 bar 앵커, Recall/MAE/Accuracy | FAIL 전역 보간 및 일부 참조 재평가. 90 bar 사용은 Few-Shot |
| E07, E11 | PHM 드릴 및 외부 액추에이터·추진계 데이터 | 장비/상태 보류, 참조 보정 | 정상 및 별도 Few-Shot, 정확도/Recall | 기존 PHM 비교 재현 기록 있음. E11 원본·재실행 UNVERIFIED |
| E12 | Modelica 생성 및 ZeMA 60초 파형 → 고장 등급 | 회로 규격 전이, RF/물리 수식, 건강 트윈 | 건강 PS1/PS2/FS1 적합, 일부 실측 고장 분포로 시뮬 고장 매핑, Accuracy/MAE | FAIL Stage0 Target 값 기반 보간·고장 매핑. E12 후속 건강 트윈은 Cooler 등급으로 그룹화. 시뮬 파일/컴파일러 미발견 |
| E13 | ZeMA 이벤트 통계·물리·온도 → 탐지·분류·설정압 | PCA/LR/RF/MLP/회귀/군집, Cooler 보류 + Source 75/25 | Source 검증 튜닝, Cooler 조건 내 건강 참조, AP/F1/MAE/R² | FAIL 전역 이벤트·보간, 적응 여부마다 평가 행이 달랐음. DBSCAN은 평가 배치 자체에 적합하는 탐색 |
| E14–E16 | 설계 사양과 생성 고장 → 가상 파형·연속 시뮬 라벨 | 생성 및 물리 타당성 점검 | 시운전 정상, 비교 통계 | 생성기 소스 있음. 공식 빌드·재생성·실측 매핑 독립성 UNVERIFIED |
| E17 | 시뮬 v2 파형·통계·물리/그래프 → 연속 심각도, ZeMA 등급 매핑 | Ridge/RF/GB nested 회로 CV, CNN/GNN/NodeMLP 회로 한 Fold, 그래프 4 토폴로지 보류 | 시운전 정상, ZeMA pooled/per-condition, R²/F1/Accuracy/Spearman/AUC | FAIL CNN/GNN 라벨 정규화 전체 데이터, 누락 라벨을 0으로 최적화, arm별 평가 집합 상이. §26 Target 최고는 탐색, §27 Source 선정 규칙의 사전 확정과 독립 반복 UNVERIFIED |

근거는 [main 감사](../../POC_DATA_LEAKAGE_AUDIT.md), [구현 감사](../../POC_IMPLEMENTATION_AUDIT.md), [모델 비교](../../POC_MODEL_COMPARISON_REPORT.md), [PHM](../../POC_NORMAL_ADAPTATION_ROBUSTNESS.md), 팀원 [문서·실험 목록](../accumulator_physics/README.md), [결과](../accumulator_physics/RESULTS_KO.md), [방법 검토](../accumulator_physics/METHOD_REVIEW_KO.md), [팀 요약](../accumulator_physics/TEAM_SUMMARY_KO.md), [E17](../accumulator_physics/experiments/E16_E17_generator_v2_full_methodology.md)이다. 이 기준 파일은 후속 수정 결과와 독립적으로 유지한다.
