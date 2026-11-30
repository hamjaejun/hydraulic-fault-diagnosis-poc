# 통합 브랜치 재현 가이드

기준 두 브랜치와 실험 이력은 [통합 보고서](INTEGRATION_REPORT.md)에 기록했다. 이번 ZeMA, PHM 실행 환경은 Windows CPU, Python 3.13.14, NumPy 2.5.5, scikit-learn 1.9.1, PyTorch 2.15.0+cpu다. 기존 데모 구축과 앱 실행은 [README](README.md#streamlit-dashboard)를 따른다.

```powershell
git clone --branch integration/poc-audit https://github.com/hamjaejun/hydraulic-fault-diagnosis-poc.git
cd hydraulic-fault-diagnosis-poc
python -m venv .venv
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pip install -r requirements.txt
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py download_data.py
& $py preprocess.py
& $py split_data.py
& $py valve_transient.py build-features
```

Dataset 파일은 [공식 UCI](https://doi.org/10.24432/C5CW21)와 [공식 PHM 2022 Training Data](https://data.phmsociety.org/2022-phm-conference-data-challenge/)에서 확보한다. PHM ZIP은 `data/features/phm2022_training.zip`에 저장한다. 재실행에는 새 `results/reproduction` 하위 경로를 사용한다.

```powershell
$root = (Get-Location).Path
$raw = (Resolve-Path data/raw).Path
$team = (Resolve-Path accumulator_physics).Path
$legacy = Join-Path $root 'data/features/integration_inputs'
New-Item -ItemType Directory -Path $legacy -Force | Out-Null
Push-Location $legacy
try {
    & $py (Join-Path $team 'load.py') $raw hyd.npz
    & $py (Join-Path $team 'feat.py') --legacy-global
    & $py (Join-Path $team 'phys.py')
    & $py (Join-Path $team 'p0_inverse.py')
} finally { Pop-Location }
$env:HYD_DATA_DIR = $legacy
$out = 'results/reproduction/integration'
& $py integration_audit.py checks --legacy-dir $legacy --output "$out/boundaries"
& $py integration_audit.py valve --output "$out/valve"
& $py integration_audit.py controls --output "$out/controls" --workers 6
& $py poc_leakage_audit.py --output "$out/paired" --legacy-features "$legacy/feats.npz" --legacy-p0 "$legacy/p0.npz"
& $py poc_benchmark.py --mode all --seconds 12 --schemes condition_holdout --threads 2 --output "$out/main_12s"
& $py poc_phm_reference_audit.py --archive data/features/phm2022_training.zip --draws 20 --threads 4 --output "$out/phm"
& $py verify_e17_integration.py --real-data $legacy
```

`--legacy-global`은 과거 결과와 비교할 특징 파일을 만드는 명시적 대조 옵션이다. 수정된 하위 실험은 Train으로 특징을 계산한다. 기준 검증 시 기존 팀원 `5bfc751` 아카이브가 있다면 이를 대조 입력으로 사용할 수 있다. E13 실행은 작업 디렉터리에 `hyd.npz`, `p0.npz`가 있는 상태에서 진행한다.

```powershell
$env:HYD_COURSE_OUTPUT = Join-Path $root 'results/reproduction/integration/e13/course.json'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
Push-Location $legacy
try {
    & $py (Join-Path $team 'course_pipeline.py')
    & $py (Join-Path $team 'p0_cv.py')
    & $py (Join-Path $team 'normal_only_scale.py')
} finally { Pop-Location }
& $py valve_transient_benchmark.py --stage all --output-dir "$out/full_valve"
```

## 생성기 및 Sim-to-Real

팀원 원본에서 기록한 환경은 Windows OpenModelica 1.27.1과 OpenHydraulics 2.0.0이다. OMEdit에서 라이브러리를 설치하고 셸에서 `omc --version`을 확인한다. OpenModelica Windows 컴파일 경로에는 ASCII만 사용한다. 아래 절차는 코드와 팀원 문서를 대조했으며 이 PC에서는 빌드를 실행하지 못했다. [OpenModelica 다운로드](https://openmodelica.org/download/) · [팀원 생성기 절차](results/accumulator_physics/experiments/E16_E17_generator_v2_full_methodology.md)

```powershell
$env:OM_BIN = Split-Path (Get-Command omc.exe).Source
$env:OM_WORK = Join-Path $env:PUBLIC 'cabd_hydsim'
New-Item -ItemType Directory -Path $env:OM_WORK -Force | Out-Null
Copy-Item -LiteralPath @("$team/modelica/HydCycle.mo", "$team/modelica/build_gen.mos", "$team/modelica/build_v2.mos") -Destination $env:OM_WORK
Push-Location $env:OM_WORK
try {
    omc build_gen.mos
    omc build_v2.mos
} finally { Pop-Location }
$env:HYD_SIM_DATA = Join-Path $legacy 'sim_v2'
$env:HYD_AUDIT_OUTPUT = Join-Path $root 'results/reproduction/integration/e17'
& $py "$team/generator_v2/gen_v2.py" --per-topology 20 --per 200 --seed 0 --out "$env:HYD_SIM_DATA/sim_v2.npz"
& $py "$team/generator_v2/gen_v2.py" --per-topology 20 --per 20 --seed 0 --healthy-only --out "$env:HYD_SIM_DATA/sim_v2_commissioning.npz"
& $py "$team/e17_full_methodology/tabular.py"
& $py "$team/e17_full_methodology/nn.py"
& $py "$team/e17_full_methodology/select_by_sim.py"
```

각 가상 아카이브에 시도·성공·실패 job 및 회로 카탈로그 해시 manifest가 생긴다. 회로별 정상 시운전 데이터와 평가 데이터를 같은 Seed의 카탈로그로 생성한다. GPU 없이도 동작하나 전체 생성과 학습에는 시간이 걸린다. 시뮬레이터 기반 E12 원본은 [E12 실행 순서](results/accumulator_physics/experiments/E12_openmodelica_simulation.md)를 따르고, 새 트윈 보정에는 `calibrate_healthy.py --output <새 JSON>`을 사용한다. `--known-cooler-condition`은 기존 조건별 보정을 켠다. 생성과 평가의 `HYD_CALIBRATION_MANIFEST`에 같은 JSON을 지정하면 보정 ID가 평가에서 제외된다.

## 출력 확인

- [재실행 결과](results/integration_audit/)에 Fold, 클래스, 분할, 설정과 지표가 있다. 원본 ZIP·NPZ, 모델, 대용량 행별 예측과 로그는 로컬에서 생성된다.
- 새 ZeMA 대조는 profile 해시와 주기 ID를, PHM은 입력 ZIP 해시를 기록한다. E17은 회로 카탈로그 일치와 Target ID 합집합을 검증한다. 역사적인 Pump 캐시는 데이터 및 설정 해시 검증이 없어 별도로 재적합해야 한다.
- 기본 데모의 회귀 검사는 로컬 학습 모델과 전체 예측 파일을 요구할 수 있다. [README 설치·검증 순서](README.md#verification)로 생성한다.
