# 최종 정리: Scenario 1 (Simulation-Assisted Fault Diagnosis) PoC

> Target 장비의 고장 라벨 0개. 시뮬레이션 고장 데이터와 Target의 여러 온도 정상 운전 데이터만으로 실제 유압 시험설비(UCI ZeMA)의 고장 여부와 심각도 순서를 추정한다.

- 보고서 본문(2.2절, 3절): [`SCENARIO1_REPORT_SECTION_KO.md`](SCENARIO1_REPORT_SECTION_KO.md)

## 방법 요약
1. **시뮬레이션 데이터 (E18, `accumulator_physics/generator_v3/`)**
   - OpenModelica 회로 생성기 v3로 40개 구조(축압기 1–3, 분기 1–3, 배관 노드 1–3)와 구조당 회로 5개를 만든다. 총 200개 회로다.
   - 회로당 고장 사이클 100개와 정상 시운전 사이클 20개를 생성한다.
   - 시뮬레이터 내부 파라미터와 센서를 무작위화한다(Domain Randomization).
2. **특징 (`features_v3.py`)**
   - 구성요소 Node별로 물리 특징, 사건 기준 구간 통계, 설계 사양을 만든다.
   - 같은 코드를 시뮬레이션과 ZeMA에 모두 적용한다.
3. **정상 기준 정렬 (`temp_align.py`)**
   - 정상 기준값을 오일 온도에 대한 직선으로 둔다. 기준 범위 밖으로는 외삽하지 않는다.
   - 냉각기와 탱크는 상수 기준을 쓴다.
4. **모델 (`run_v3.py`, `run_par.py`)**
   - 구성요소별 Gradient Boosting으로 물리 심각도를 회귀한 뒤 상태로 변환한다.
   - 비교 모델은 GNN과 NodeMLP(같은 망에서 연결 제거)다.
   - 1D-CNN은 E17(`e17_full_methodology/`)에서 비교했다.
5. **평가**
   - 회로 단위 5-Fold, 구조 계열 단위 Leave-One-Group-Out, ZeMA 1회 채점, 시드 3개로 평가한다.
   - 짝 차이의 |평균| > 표준편차일 때 "차이 있음"으로 본다.
   - 예측과 판정 규칙은 결과를 보기 전에 정했다(`e19_structure_generalization/명세_E18_E19.md`, `명세_온도기준.md`).

## 핵심 결과 (GB, 온도 조건부 정렬, 시드 3개 평균)

| 부품 | 회로 빼기 R² | 계열 빼기 R² | ZeMA 탐지 AUC | ZeMA 순서 ρ | ZeMA Macro-F1 (정상/저하/심각) |
|---|---|---|---|---|---|
| 펌프 | 0.01 | −0.08 | 0.98 | 0.82 | 0.48 |
| 축압기 | 0.55 | 0.50 | 0.94 | 0.91 | 0.26 |
| 밸브 | 0.67 | 0.65 | 1.00 | 0.88 | 0.50 |
| 냉각기 | 0.97 | 0.97 | 1.00 | 0.94 | 0.55 |

ZeMA 정렬 조건 비교 (같은 채점 집합 2,155 사이클):

| 지표 | 정상 20개, 상수 | 정상 45개, 상수 | 정상 45개, 온도 직선 |
|---|---|---|---|
| 펌프 AUC / ρ | 0.86 / 0.66 | 0.93 / 0.75 | 0.98 / 0.82 |
| 축압기 AUC / ρ | 0.86 / 0.85 | 0.88 / 0.88 | 0.94 / 0.91 |
| 밸브 Macro-F1 | 0.36 | 0.50 | 0.50 |

- 고장 여부와 심각도 순서는 실제 설비로 이전된다.
- 심각도의 절대 척도는 한 방향으로 편향된다(혼동행렬: `e19_structure_generalization/결과_온도기준.md`). 이 편향은 상태별 소수의 실제 고장 사례로 보정하며, Scenario 2와 연결되는 지점이다.
- 원시 파형 1D-CNN은 ZeMA에서 ρ가 음수다(E17). 그래프 모델(GNN)은 GB, NodeMLP와 비슷하다(E19).

## 재현 방법
```powershell
# 1) 시뮬레이션 데이터 (OpenModelica 1.27.1 + OpenHydraulics, 빌드는 ASCII 경로의 OM_WORK)
cd accumulator_physics/generator_v3
python compose.py --build
python sample_v3.py --circuits 5 --per 100 --seed 0 --out data
python sample_v3.py --circuits 5 --per 20 --seed 0 --healthy-only --out data_comm
python sample_v3.py --circuits 5 --per 50 --seed 0 --no-fidelity --out data_nofid
python sample_v3.py --circuits 5 --per 20 --seed 0 --no-fidelity --healthy-only --out data_nofid_comm
# 2) 특징 (HYD_DATA_DIR = hyd.npz가 있는 폴더)
cd ../e19_structure_generalization
python features_v3.py --data data --comm data_comm --out feats_v3.npz
python features_v3.py --data data_nofid --comm data_nofid_comm --no-sensor --out feats_v3_nofid.npz
python features_v3.py --zema --out feats_zema.npz
python temp_align.py                      # feats_v3_temp.npz, zema_aligned.npz
# 3) 학습·평가 (작업 단위 병렬, 결과는 jobs/에 저장되어 이어서 실행 가능)
python run_par.py --workers 16 --sets main,nofid
python run_par.py --workers 16 --sets mainz,temp
python judge.py; python judge_temp.py
python pred_zema.py --workers 16; python score3.py   # 상태 단위 Macro-F1
```
- 실행 환경: numpy, scipy, scikit-learn, PyTorch. 원 실행은 RunPod(RTX 4090, 16 workers)에서 했고 약 65분이 걸렸다.
- 시뮬레이션 데이터, 특징 npz, `jobs/`는 용량 때문에 올리지 않았다. 위 명령으로 다시 만든다.

## 결과 파일
| 파일 | 내용 |
|---|---|
| `e19_structure_generalization/결과.md` | E19: 구조 일반화(GB/GNN/NodeMLP), 충실도 무작위화 대조 |
| `e19_structure_generalization/결과_온도기준.md` | E19b: 온도 조건부 정렬, 대조군 비교, 상태 단위 평가, 혼동행렬 |
| `e19_structure_generalization/명세_E18_E19.md`, `명세_온도기준.md` | 결과 전에 작성한 명세 |
| `e19_structure_generalization/results_*.json`, `*_out.txt` | 원 수치와 판정 출력 |
