# Accumulator physics-guided state estimation (research/accumulator-physics)

> 축압기 충전압을 물리식으로 역산하는 모듈과, 처음 보는 운전 조건·복합 고장에서의 일반화를 검증한 연구입니다.
> 기존 baseline 파일은 수정하지 않았고, 새 파일만 추가했습니다.
> - 스크립트: `accumulator_physics/`
> - 결과: `results/accumulator_physics/`

## 한 줄 요약
- 일반 ML은 무작위 분할에서 99%가 나옵니다. 하지만 처음 보는 오일 온도나 복합 고장에서는 축압기 진단이 0.2 수준까지 떨어집니다.
- 충전 램프 구간(처음 약 1초)에 기체법칙을 적용해 충전압(bar)을 역산하는 물리 모듈을 붙이면 0.78–0.81을 유지합니다.
- 새 조건에서 양 끝 상태(90/130 bar)를 10사이클 측정하고 2파라미터 어댑터로 보정하면 0.86이 됩니다.

## 실행 방법
1. 원시 데이터를 받습니다. 기존 `download_data.py`를 쓰면 `data/raw/*.txt`가 생깁니다.
2. 아래 명령을 차례로 실행합니다.
   ```powershell
   cd accumulator_physics
   mkdir work; cd work
   python ../load.py ../../data/raw hyd.npz   # 원신호 → hyd.npz
   python ../feat.py                           # 특징 → feats.npz (W: 전체 통계 187, I: 구간·과도응답 1184)
   python ../phys.py                           # 기체법칙 특징 → phys.npz
   python ../p0_inverse.py                     # 충전압 역산 → p0.npz
   python ../<실험 스크립트>.py                  # 아래 표 참고
   ```
- `work/` 폴더와 npz·zip 파일은 `accumulator_physics/.gitignore`로 커밋에서 제외됩니다.
- 2026-11-23에 원시 데이터부터 다시 만들어 동일한 수치가 나오는 것을 확인했습니다.
- 파이썬 환경: numpy, scipy, scikit-learn (Anaconda 기본 환경).
- 분류기는 주로 RandomForest(200–300 trees, random_state 0)를 썼습니다.

## 실험 목록 (상세: `experiments/`, 전체 수치: `RESULTS_KO.md`)
| ID | 스크립트 | 내용 |
|---|---|---|
| E00 | `load.py`, `feat.py` | 전처리, 특징 추출 |
| E01 | `cv.py`, `cv2.py`, `cv3.py`, `cv4.py` | 블록 CV 재현, **블록 분할의 측정 순서 누설**, 냉각기(온도) 하나 빼기, 조기 진단 |
| E02 | `rule.py` | 센서 하나 + 임계값 규칙 vs ML |
| E03 | `phys.py`, `phys_cv.py` | 기체법칙 특징 K |
| E04 | `p0_inverse.py`, `p0_cv.py` | **충전압 역산 + 기체 온도 보정** |
| E05 | `fewshot.py` | 학습량 곡선, 정상 데이터만으로 보정 |
| E06 | `physcal.py`, `physcal2.py` | 정상 데이터로 물리 파라미터 보정 (**부정적 결과**) |
| E07 | `phm22.py` | 다른 유압 장비(PHM 2022 암반 드릴) 사이의 이전. 데이터는 별도로 받아야 합니다 |
| E08 | `level3.py` | 검증 사다리 L1/L2/L3 (조합 빼기, 단일 → 복합 고장), 4개 부품 |
| E09 | `next_l4_twostate.py`, `twostate_adapter.py`, `zero_label_curve.py`, `zero_label_nested.py`, `normal_only_scale.py` | L4 온도 빼기(4개 부품) + 두 상태 보정 어댑터, 라벨 없는 보정 |
| E10 | (E07·E09 스크립트) | 고장 데이터 없이 적응: 라벨 0개 곡선 선택, PHM 드릴 정상 기준 (`phm22_normal.py`) |
| E11 | `phmap23_normal.py` | 추가 공개 데이터(PHMAP 2023, VT 액추에이터) 적합성 점검: 사용 불가 |
| E12 | `modelica/` (`HydCycle.mo`, `cycle_tools.py`, `gen_*.py`, `transfer_*.py`, `stage0_sim2real.py`, `eval_xy.py`, `diaphragm_test.py`) | OpenModelica 회로 모델, 규격 변경 전이, 정상 데이터로 트윈 보정, 시뮬레이션→실측(실측 고장 0개), 다이어프램 가설 |
| E13 | `course_pipeline.py`, `severity_check.py`, `torch_mlp.py` | 수업 방법론 기본 모델(PCA 탐지, LR/MLP/RF, Ridge/Lasso, K-means/DBSCAN), PyTorch MLP 재실행 |
| E04+ | `window_check.py` | 고압 뭉침 원인 점검(추정 구간 → 기각, 첫 운전 웜업 발견) |
| E14 | `generator_v1/` (`gen_v1.py`, `gen_v11.py`, `check_v1.py`) | 회로 생성기 v1/v1.1: 사양을 바꾼 ZeMA형 회로 40개, 고장 심각도 물리량 라벨 |
| E16 | `generator_v2/` (`gen_v2.py`, `simv2.py`, `smoke_v2.py`) + `modelica/HydCycle.mo`의 `GenBase/GenDual/GenBranch/GenSeries`, `build_v2.mos` | 회로 생성기 v2: 구조 4종 × 20 = 회로 80개, 부품 4개 고장(냉각기 열 회로 포함), 회로 그래프, 시운전 정상 사이클 |
| E17 | `e17_full_methodology/` (`common.py`, `tabular.py`, `rescore_percond.py`, `nn.py`, `summarize.py`, `select_by_sim.py`, `nn_5fold.py`) | 방법론 전체 실행: 시뮬레이션 학습 → ZeMA 정상 20개로 적응 → ZeMA 고장 한 번 채점. Ridge/RF/GB, 1D-CNN, GNN vs NodeMLP |
| E18 | `generator_v3/` (`compose.py`, `sample_v3.py`, `HydV3.mo`, `topologies.json`) | 회로 생성기 v3: 구조 40개 × 회로 5개, 축압기·분기 여러 개, 충실도 무작위화 |
| E19 | `e19_structure_generalization/` (`features_v3.py`, `run_v3.py`, `run_par.py`, `judge.py`) | 구조 일반화: 회로 빼기 / 구조 계열 빼기 / ZeMA, GB vs GNN vs NodeMLP |
| E19b | `e19_structure_generalization/` (`temp_align.py`, `judge_temp.py`, `pred_zema.py`, `score3.py`) | **온도 조건부 정상 기준 정렬** (최종 Scenario 1 방법). 정리: `final/README_KO.md` |

- `modelica/` 실행 환경: OpenModelica 1.27.1 + OpenHydraulics. 빌드는 ASCII 경로 폴더에서 해야 합니다(환경변수 `OM_WORK`). 스크립트 경로는 `HYD_SIM_DIR`(modelica 폴더), `HYD_DATA_DIR`(hyd.npz 등이 있는 work 폴더) 환경변수로 지정합니다.
- E16/E17: 시뮬레이션 데이터(`sim_v2.npz` 약 870 MB, `sim_v2_commissioning.npz` 약 87 MB)는 올리지 않았습니다. `gen_v2.py`로 다시 만들고(실행 명령은 `experiments/E16_E17_generator_v2_full_methodology.md`), 위치는 `HYD_SIM_DATA`로 지정합니다. E17의 1D-CNN·GNN은 PyTorch(CPU)가 필요합니다.
- E13의 `torch_mlp.py`는 PyTorch(CPU)가 필요합니다.

## 핵심 결과 (정확도)
### 검증 사다리
| 단계 | 냉각기 | 밸브: 전체 통계 → 구간 | 펌프 | 축압기: 전체 → 구간 → **물리** |
|---|---|---|---|---|
| L1 무작위 | 1.00 | 0.99 → 1.00 | 1.00 | 0.99 |
| L2 블록 | 0.96 | 0.94 → 1.00 | 1.00 | 0.83 → 0.98 → 0.95 |
| L3a 조합 빼기 | 0.95 | 0.94 → 1.00 | 1.00 | 0.80 → 0.96 → 0.95 |
| L3b 단일 → 복합 고장 | 1.00 | 0.39 → **0.77** | 0.63–0.71 | 0.23 → 0.41 → **0.63** |
| L4 처음 보는 온도 | – | 0.83 → **1.00** | 0.91–0.92 | 0.21 → 0.62 → **0.81** |

- **사이클 번호만 넣어도 축압기가 맞혀집니다.**
  - L2 블록 분할에서 0.875, L3a 조합 빼기에서 0.858입니다.
  - 측정 순서가 중첩 구조(냉각기 > 축압기 > 펌프 > 밸브)라서, 블록이나 조합 단위로 빼도 시간 위치가 상태를 알려 줍니다.
  - L4에서는 0.37로 떨어지므로 누설이 거의 없습니다.
  - baseline의 Block-aware·Condition Holdout 축압기 점수(macro-F1 0.84–0.90)를 해석할 때 이 점을 함께 고려하는 것이 좋겠습니다.
- L3b는 온도 변화와 섞여 있습니다. 단일 고장 학습 데이터가 냉각기 100% 조건(약 36 °C)에서만 측정되었기 때문입니다. 학습 데이터도 587사이클로 적습니다.

### 적은 데이터로 보정
- 학습량 곡선: 물리 + 직선 보정은 8사이클로 0.77입니다. 순수 ML은 1,400사이클로 0.62입니다.
- 두 상태 보정(새 온도에서 90/130 bar 각 5사이클):

  | 방법 | 전체 | 100/115 bar |
  |---|---|---|
  | 보정 없음 | 0.78 | 0.75 |
  | 두 점 직선 | 0.76 | 0.53 |
  | ML에 앵커 섞기 | 0.66 | 0.10 |
  | **원 곡선 + 배율·오프셋 어댑터** | **0.86** | **0.80** |

- 다른 장비(PHM 2022 드릴, 장비 하나 빼기):

  | 설정 | 정확도 |
  |---|---|
  | 보정 없음 | 0.70 |
  | 정상 기준 빼기 | 0.85 |
  | 정상 기준 + 클래스당 라벨 2개 | 0.89 |

## 증명된 것과 가설
- **증명됨 (같은 설비 안에서):**
  - 블록·조합 분할에는 측정 순서 누설이 있다.
  - 처음 보는 온도와 복합 고장에서 ML의 축압기 진단이 무너진다.
  - 물리 모듈이 있으면 버틴다.
  - 소량 보정으로 충분하다.
- **가설:** 규격이 다른 회로(축압기 용량, 펌프 유량)로 옮길 수 있다. 다른 규격 회로의 데이터나 시뮬레이션이 필요합니다.
- **새롭지 않음:**
  - 냉각기 빼기 평가: Goodarzi et al. 2025, JSSS 14:119와 같은 방식입니다.
  - 충전압 물리 추정 자체
- **정확도 비교:** 라벨 없이 같은 조건에서는 Goodarzi 2025가 0.85, 우리가 0.78–0.81입니다. 우리 0.86은 새 조건의 10사이클을 쓴 값입니다.

## 문서
| 파일 | 내용 |
|---|---|
| **`final/README_KO.md`** | **최종 정리: Scenario 1 방법, PoC 결과, 재현 방법** |
| **`final/SCENARIO1_REPORT_SECTION_KO.md`** | **최종 보고서 2.2절(Scenario 1)과 3절(PoC) 본문** |
| `e19_structure_generalization/` | E19·E19b 명세, 결과, 판정 출력, 결과 JSON |
| **`RESEARCH_PLAN_KO.md`** | **앞으로의 연구 계획: 시뮬레이션 사전학습 + 정상 데이터 적응, 평가 설계, 데이터 계획, 할 일** |
| `METHOD_REVIEW_KO.md` | 팀원 방법론(CNN–GNN–Physics Loss)을 실험 근거로 평가 |
| `TEAM_SUMMARY_KO.md` | 수업 방법론 기본 모델(E13) 쉬운 정리 |
| **`REPORT_REVISION_KO.md`** | **영문 보고서용 정리: 통일 모델, 시나리오 1 방법론과 이유, PoC 구현과 결과, 남은 실험(CNN·GNN 5묶음), 보고서 수정 사항** |
| `RESULTS_KO.md` | 실험 1–28절 전체 수치와 해석 (24–26절: 생성기 v1.1·v2, 방법론 전체 실행 / 27절: 통일 모델(GB) + Macro-F1 최종 결과, 26절 정정 / 28절: CNN·GNN 5묶음 평가) |
| `e13_course_baseline/` | E13 결과 JSON |
| `e17_full_methodology/` | E17 결과 JSON (`tabular_results.json`, `nn_results.json`) |
| `figures/` | 회로도(`circuit_diagram`), 충전 구간 점검(`window_check.png`), 생성기 v1 예시(`generator_v1_examples.png`) |
| `HYDRAULIC_PROJECT_SUMMARY_KO.md` | 연구 요약 |
| `RIG_SPECS_KO.md` | 시험설비 규격과 센서 위치 (Helwig 2018 학위논문 기반) |
| `PRIOR_WORK_UPDATE_KO.md` | 겹치는 선행연구 |
| `DATASET_SURVEY_KO.md` | 다른 유압 고장진단 공개 데이터셋 조사 |
| `experiments/` | 실험별 결과와 실행 명령 |
