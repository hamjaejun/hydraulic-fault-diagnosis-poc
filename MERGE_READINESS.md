# main 병합 검토 상태

**전체 검증 병합은 보류한다.** 통합 브랜치는 Draft PR에서 코드와 실데이터 근거를 검토할 수 있다. 원본 두 브랜치의 변경 이력은 통합 커밋에 들어 있다.

| 확인 | 상태 |
|---|---|
| 두 원본의 병합·역사 산출물 보존 | PASS |
| 공개 ZeMA 5/12/60초 접두 경계, Train-only 이벤트·보간, 12초 Valve 재실행 | PASS |
| ZeMA 492건 분할 대조, main 12초 ML/DL, E13 재실행, PHM Reference 1,300건 | PASS |
| E17 실제 ZeMA 참조 및 공통 평가 ID, 회귀 라벨 마스킹, 합성 24개 적합 검증 | PASS. 생성된 시뮬레이션 성능과 구분 |
| 기존 회귀 5개, Streamlit 7개 탭, 의존성 pip check | PASS |
| OMC 컴파일과 OpenHydraulics 라이브러리 실행 | UNVERIFIED. 이 PC에 `omc` 실행 환경을 찾지 못함 |
| 실제 E12/E17 생성·시뮬→실측, CNN/GNN/NodeMLP 이전 수치와 비교 | UNVERIFIED. 원본 가상 및 시운전 NPZ를 확보하지 못함 |
| 전 시간·모델의 최신 Valve 및 팀원 역사 실험 전체 반복 | UNVERIFIED. 12초 Condition 및 지정 범위 재실행 완료 |
| 실제 설비 간 독립 수집, Cycle 세션 정보, 연속 물리 심각도의 정답 | UNVERIFIED. 공개 데이터 한계 |

병합 전에는 원래의 컴파일러·라이브러리·생성 아카이브 및 트윈 보정 ID를 확보한다. 생성기 실패·물리 잔차를 검토하고, 영역별 Fold와 적응 Pool을 고정한 채 수정 E17을 재실행한다. Tabular 및 신경망 모델의 비교에 동일 회로 Fold를 지정하고, 평가를 열기 전에 모델 선택 기준과 지표를 확정한다. [통합 누출 감사](UNIFIED_DATA_LEAKAGE_AUDIT.md) · [재현 가이드](REPRODUCIBILITY_GUIDE.md)
