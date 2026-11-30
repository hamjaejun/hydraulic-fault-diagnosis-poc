# Hydraulic Fault Diagnosis PoC

The integrated review branch brings the accumulator research, OpenModelica generators, and E17 simulation/CNN/GNN code alongside the public-data PoC. The [integration report](INTEGRATION_REPORT.md) explains the boundary fixes, and the [unified results](UNIFIED_POC_RESULTS.md) distinguish rerun results from historical Sim-to-Real results. Use the [integration reproduction guide](REPRODUCIBILITY_GUIDE.md) to check out the review branch and rerun its audits.

Reliability-oriented machine learning for early, multi-component fault diagnosis on the [UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) dataset.

The project classifies Pump leakage, Valve switching, Cooler efficiency, and Accumulator pressure settings from observed prefixes of a 60-second operating cycle. It pairs a Streamlit diagnosis demo with reproducible studies of model comparisons, sensor contribution, probability calibration, and normal-reference adaptation.

## Project overview

The study measures how much diagnostic performance holds up when contiguous operating blocks, complete four-component state combinations, or a target device are withheld. The ZeMA workflow reads row-aligned sensor cycles, crops each input at the observation endpoint, builds statistical, transient, or physics-guided features, and fits predictors within the declared split. A separate PHM experiment evaluates adaptation from normal signals on held-out rock drills.

The Valve extension asks:

> Can transient-aware, physics-guided features improve hydraulic Valve diagnosis under unseen fault combinations?

## Repository layout

| Path | Contents |
|---|---|
| `download_data.py`, `preprocess.py`, `split_data.py` | UCI retrieval and verification, prefix features, fixed demo split |
| `train.py`, `evaluate.py`, `uncertainty.py`, `sensor_selection.py` | Pump model fitting, scoring, probability calibration, selective prediction, and sensor optimization |
| `generalization_audit.py`, `multi_component*.py`, `valve_transient*.py` | Dataset audit, four-component benchmarks, Valve response features and holdouts |
| `poc_benchmark.py`, `poc_temporal.py`, `poc_physics.py` | Matched ML and 1D-CNN benchmarks with optional circuit-based features |
| `poc_adaptation.py`, `poc_*_audit.py` | ZeMA/PHM adaptation, normal-reference controls, leakage checks, and sensor ablations |
| `app.py`, `requirements.txt`, `verify_*.py` | Streamlit demo, base dependencies, and verification |
| `results/poc_extension/`, `results/poc_validation/` | Published metrics, fold assignments, confusion counts, and audit figures |

## Dataset

The UCI dataset contains 2,205 operating cycles, each 60 seconds long, with 17 process channels sampled at 1, 10, or 100 Hz. `profile.txt` supplies five cycle-level state values:

- Cooler: 3, 20, 100
- Valve: 73, 80, 90, 100
- Pump leakage: 0, 1, 2
- Accumulator pressure: 90, 100, 115, 130
- Stable Flag: 0 or 1

Stable Flag and all component labels are excluded from predictors. Generate ZeMA data locally using the preparation steps below. For the PHM experiments, obtain the labeled rock-drill training archive and its device-specific normal references from the challenge site. PHM is a separate fault-classification task. [Official UCI dataset](https://doi.org/10.24432/C5CW21) · [Official PHM 2022 challenge](https://data.phmsociety.org/2022-phm-conference-data-challenge/)

## Implemented methods

- Component-specific Pump, Valve, Cooler, and Accumulator classification
- Dummy, Logistic Regression, Random Forest, and Gradient Boosting baselines
- Causal 5/10/20/40/60-second multi-component features
- Valve-specific 2/5/8/10/12/15/20/30/40/60-second study
- Statistical and transient pressure/flow/motor-power features
- Per-cycle response amplitude, derivative, t10/t90, rise-time, overshoot, and settling proxies
- Five outer × three inner fold Nested Cross-Validation
- Random Cycle, inferred Block-aware, and four-component Condition Holdout evaluation
- Leave-One-Cooler-Condition-Out evaluation
- Reduced-sensor selection, plus an audit that repeats selection inside each inner training fold
- OOF predictions, classwise metrics, confusion matrices, and Cycle-ID error tracing
- Component-specific and shared multi-task 1D-CNNs, including a shared model with concatenated physics features
- Circuit-based proxies for Pump flow/power, Valve pressure response, Cooler heat transfer, and Accumulator precharge
- Zero-shot, normal-reference, and labeled few-shot comparisons with matched scoring rows where applicable
- Pump probability calibration, coverage vs. accuracy, confidence thresholds, and Streamlit diagnosis
- Global vs. train-only event extraction, sensor removal and grouped ablations, and a Cycle-order diagnostic control

The event near 9.3–10.2 seconds is reported as a measured sensor-response region. The dataset does not provide Valve command or spool-position measurements, so it is not called the physical command time.

## Multi-component baseline results

The values below are the higher Macro-F1 of Logistic Regression and Random Forest under each condition. They do not represent one pre-fixed model across every column.

| Component | Time | Random | Block-aware | Condition Holdout |
|---|---:|---:|---:|---:|
| Pump | 5 s | 0.9965 | 0.9901 | 0.9881 |
| Pump | 60 s | 0.9972 | 0.9964 | 0.9943 |
| Valve | 5 s | 0.6424 | 0.1735 | 0.1450 |
| Valve | 60 s | 0.9829 | 0.8225 | 0.8682 |
| Cooler | 5 s | 0.9982 | 0.9787 | 0.9909 |
| Cooler | 60 s | 0.9995 | 0.9925 | 0.9943 |
| Accumulator | 5 s | 0.9776 | 0.9028 | 0.8990 |
| Accumulator | 60 s | 0.9804 | 0.8749 | 0.8439 |

See `results/multi_component_benchmark/MULTI_COMPONENT_REPORT.md` for both models, fold variability, class recalls, and limitations.

### Historical Pump fixed test

The validation-selected Logistic Regression used a stratified cycle-level split. These values come from the existing [test metrics](results/test_model_metrics.csv). The strict holdout studies below answer a separate generalization question.

| Observation | Accuracy | Macro-F1 | Severe recall |
|---|---:|---:|---:|
| 5 s | 0.9970 | 0.9968 | 1.0000 |
| 10 s | 0.9970 | 0.9955 | 1.0000 |
| 20 s | 0.9909 | 0.9878 | 0.9865 |
| 40 s | 0.9940 | 0.9910 | 1.0000 |
| 60 s | 0.9879 | 0.9820 | 1.0000 |

## Valve transient research results

### Observation time

Random Cycle Nested-CV statistical baseline Macro-F1:

| Time | Logistic Regression | Random Forest |
|---:|---:|---:|
| 2 s | 0.3973 | 0.6237 |
| 5 s | 0.3906 | 0.6285 |
| 8 s | 0.3949 | 0.6430 |
| 10 s | 0.9970 | 0.9987 |
| 12 s | 0.9984 | 0.9973 |
| 60 s | 0.9813 | 0.9815 |

The first tested endpoint exceeding mean Macro-F1 0.90 was 10 seconds, immediately after the first strong measured response. This supports the conclusion that additional observation is more important than model complexity before that event.

### Feature ablation and generalization

At 12 seconds, the Combined Random Forest achieved Macro-F1 1.0000 in Random, Block-aware, and Condition Holdout OOF evaluation. The Statistical-only Condition Holdout results were 0.9841 for Logistic Regression and 0.9791 for Random Forest. Transient-only Random Forest also reached 1.0000.

The result is explained largely by PS2 response timing: its per-cycle t90 proxy takes 9.4, 9.5, 9.6, and 9.7 seconds for Valve classes 100, 90, 80, and 73 respectively. The feature uses only measured PS2 samples before 12 seconds and no target label, but it remains a waveform proxy rather than a direct spool measurement.

The original outer-training selection chose PS2 and PS3 in every 12-second fold/model and FS1 in 26 of 30 selections. These three-sensor models used about 96 features instead of 360. The [leakage audit](POC_DATA_LEAKAGE_AUDIT.md) repeated selection inside each inner training fold. On the same Condition Holdout the Random Forest result remained 1.0000.

### Cooler domain holdout

At 12 seconds, Transient Random Forest Macro-F1 was:

| Held-out Cooler condition | Macro-F1 |
|---:|---:|
| 3 | 0.9986 |
| 20 | 1.0000 |
| 100 | 1.0000 |

These are domain-holdout results on the same test rig, not external-machine validation. Full results are in `results/valve_transient_analysis/VALVE_TRANSIENT_REPORT.md`.

## Extension and audit results

| Evidence | Result |
|---|---|
| Same-fold temporal benchmark | At 12 s Condition Holdout, combined RF and shared CNN + physics both reached Valve Macro-F1 1.0000. Accumulator scores were 0.9127 and 0.6591 respectively. [Model comparison](POC_MODEL_COMPARISON_REPORT.md) |
| Event extraction | Moving the legacy 60 s event fit inside each training fold changed mean Condition Holdout Macro-F1 by at most 0.006 across LR/RF and the four components. [Leakage audit](POC_DATA_LEAKAGE_AUDIT.md) |
| Schedules and sensor contribution | At 12 s the Accumulator full-sensor RF reached 0.9902 on Random Cycle, 0.7743 on Condition Holdout, and 0.1868 on a late-cycle inferred-block holdout. Cycle ID alone scored 0.8689 on Condition Holdout as a diagnostic control. [Sensor ablation](POC_SENSOR_ABLATION_REPORT.md) |
| PHM normal references | On five held-out rock drills with 20 reference draws, Macro-F1 averaged 0.6946 with zero-shot, 0.8401 with 10 correct-device references, 0.3653 with other-device references, and 0.4506 with a source-mean reference. [Reference robustness](POC_NORMAL_ADAPTATION_ROBUSTNESS.md) |

See the [validation summary](POC_VALIDATION_SUMMARY.md) for result boundaries and the [sensor figures](results/poc_validation/sensors/) for both heatmaps and the component comparison.

## Installation

Windows PowerShell. The extension was run with Python 3.13.14. Library versions for the recorded model runs are in [ML run metadata](results/poc_extension/ml_compact/12s/run.json) and [CNN run metadata](results/poc_extension/cnn/run.json).

```powershell
git clone --branch research/poc-spatiotemporal https://github.com/hamjaejun/hydraulic-fault-diagnosis-poc.git
cd hydraulic-fault-diagnosis-poc
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Data preparation

```powershell
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe preprocess.py
.\.venv\Scripts\python.exe split_data.py
```

The download script obtains the official UCI archive and verifies shapes and alignment. If direct download fails, place the official ZIP at `data\condition_monitoring_of_hydraulic_systems.zip` and rerun the command.

## Model training and evaluation

Original Pump PoC:

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe uncertainty.py
.\.venv\Scripts\python.exe sensor_selection.py --repeats 10
```

Multi-component models and benchmark:

```powershell
.\.venv\Scripts\python.exe multi_component.py train
.\.venv\Scripts\python.exe generalization_audit.py
.\.venv\Scripts\python.exe multi_component_benchmark.py
```

Valve study:

```powershell
.\.venv\Scripts\python.exe valve_transient.py build-features
.\.venv\Scripts\python.exe valve_transient.py analyze-signals
.\.venv\Scripts\python.exe valve_transient.py train-demo
.\.venv\Scripts\python.exe valve_transient_benchmark.py --stage all
```

The Valve benchmark writes checkpoints after completed experiments. The complete Nested-CV run is CPU intensive; use `--stage time`, `generalization`, `cooler`, or `summarize` for staged execution.

## Verification

```powershell
.\.venv\Scripts\python.exe verify_pipeline.py
.\.venv\Scripts\python.exe verify_generalization_audit.py
.\.venv\Scripts\python.exe verify_multi_component.py
.\.venv\Scripts\python.exe verify_valve_transient.py
```

Run these after preparing the data and training the corresponding demo models. They check causal windows, Cycle-ID alignment, classes, group isolation, artifact counts, and probability validity. For the published audit artifacts, run the verification command under [Reproducing the audit](#reproducing-the-audit).

## Streamlit dashboard

After data preparation, run `train.py` for the calibrated Pump models, `multi_component.py train` for the four-component demo, and `valve_transient.py train-demo` for the Valve panel. Then start Streamlit.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The dashboard uses the saved demo classifiers and includes simultaneous diagnosis, timelines, fixed-test and Nested-CV results, sensor optimization, multiple-fault analysis, and Valve transients. The temporal CNN and adaptation experiments are available through their CLI scripts. The demo shows a setup message when the corresponding local model bundle is missing.

## Reproducibility and repository policy

- Random seed: 42
- Raw data, generated feature tables, trained models, large per-prediction exports, and execution logs are ignored by Git.
- Reports, compact results, fold assignments, confusion matrices, and figures are shared. The sensor audit also includes a small compressed table for tracing classification errors.
- Generated models are rebuilt using the commands above.
- Existing historical test results are not presented as a new independent test after repeated inspection.

## Limitations

- ZeMA covers one hydraulic test rig. PHM covers five labeled devices of the same challenge family on a separate task.
- Inferred label blocks rather than published session IDs
- Unseen combinations are not the same as unseen hardware
- No Valve command trace or spool-position signal
- State settings are not maintenance-confirmed root-cause labels
- Transient timing proxies can encode the configured Valve lag extremely directly
- The Valve response window was informed by the same public traces. Independent confirmation needs a prespecified timing protocol and fresh signals.
- Session metadata is unavailable for validating PHM reference acquisition independence. No exact overlap was found between released waveform prefixes in the audited sets.
- Subsequent research choices are informed by these results and require new confirmation data

## Proposed methods and follow-up validation

| Proposed work | Status |
|---|---|
| Physics-informed neural network (PINN) | Proposed. Requires governing equations, measured boundary conditions, and a residual-based training objective. |
| Graph neural network (GNN) | Proposed. Requires an explicit circuit graph and independent topology splits. |
| Independent rig/site transfer and continuous severity estimation | Unverified. Requires different circuits, acquisition session IDs, and direct measurements such as precharge pressure and spool position. |

The implemented CNN fusion appends engineered physics features to measured-signal embeddings. The [research proposal evidence](POC_TO_RESEARCH_PROPOSAL.md) describes what additional measurements would support those proposed methods. Teammate work remains available on [`research/accumulator-physics`](https://github.com/hamjaejun/hydraulic-fault-diagnosis-poc/tree/research/accumulator-physics).

See `METHODOLOGY.md` and `CONTRIBUTING.md` for research boundaries and collaboration rules.

## Temporal models and adaptation experiments

After preparing ZeMA, use a fresh output prefix for the runs below. Install CPU PyTorch for the CNN and the `all` modes. The recorded CNN used PyTorch 2.15.0+cpu. [PyTorch installation](https://pytorch.org/get-started/locally/)

```powershell
$extension = "results/reproduction/extension"
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe verify_poc_extension.py
.\.venv\Scripts\python.exe -u poc_benchmark.py --mode ml --output "$extension/ml"
.\.venv\Scripts\python.exe -u poc_benchmark.py --mode cnn --threads 3 --output "$extension/cnn"
.\.venv\Scripts\python.exe -u poc_adaptation.py zema --seeds 42 43 44 45 46 47 48 49 50 51 --output "$extension/zema"
```

Download the [official labeled PHM 2022 Training Data Set](https://data.phmsociety.org/2022-phm-conference-data-challenge/) to `data/features/phm2022_training.zip`. The script reads the archive directly and checks channel alignment and the healthy-reference labels.

```powershell
.\.venv\Scripts\python.exe -u poc_adaptation.py phm --archive data/features/phm2022_training.zip --threads 4 --output "$extension/phm"
.\.venv\Scripts\python.exe -u poc_adaptation.py phm --archive data/features/phm2022_training.zip --threads 8 --seeds 43 --output "$extension/phm_seed43"
.\.venv\Scripts\python.exe -u poc_adaptation.py phm --archive data/features/phm2022_training.zip --threads 8 --prefix-standardize --output "$extension/phm_prefix"
.\.venv\Scripts\python.exe verify_poc_extension.py --results $extension
```

Choose fresh output directories for a rerun. The benchmark accepts subsets of the three observation times and split schemes via `--seconds` and `--schemes`. Standard comparisons use all five outer folds and seed 42. The CNN takes measured streams at 10 Hz and 1 Hz through independent towers and uses a fixed 15-epoch budget. High-rate inputs use nonoverlapping averages before each cutoff. Tabular cases include a measured-only baseline to assess the influence of the UCI-derived CE, CP and SE channels. Where absolute gas pressure, flow and oil temperature are required, the reports state the measurement and nominal-model assumptions.

To repeat the 12-second initialization sensitivity experiment:

```powershell
.\.venv\Scripts\python.exe -u poc_benchmark.py --mode all --seconds 12 --schemes condition_holdout --seeds 43 --output "$extension/seed43_12s_condition"
```

## Reproducing the audit

To check the published artifacts, prepare ZeMA data and run the command below. It checks the shipped fold assignments, sensor metrics, and event and PHM comparison tables.

```powershell
.\.venv\Scripts\python.exe verify_poc_validation.py --output results/reproduction/check_published --results results/poc_validation
```

To repeat the historical event parity and precharge comparisons, first build the Valve features and generate the legacy NPZ files from teammate commit `5bfc7517588b0f4e97a17118e5ec15042364a5f5`. The original scripts use their current directory for intermediate files. Use a fresh extraction directory when repeating the export.

```powershell
.\.venv\Scripts\python.exe valve_transient.py build-features
git fetch origin research/accumulator-physics
git archive --format=zip -o data/features/accumulator-source.zip 5bfc7517588b0f4e97a17118e5ec15042364a5f5 accumulator_physics
Expand-Archive data/features/accumulator-source.zip data/features/teammate_reproduction
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$raw = (Resolve-Path data/raw).Path
Push-Location data/features/teammate_reproduction/accumulator_physics
& $py load.py $raw hyd.npz
& $py p0_inverse.py
& $py feat.py
Pop-Location
```

```powershell
$audit = "results/reproduction/validation"
$legacy = "data/features/teammate_reproduction/accumulator_physics"
.\.venv\Scripts\python.exe -u poc_leakage_audit.py --output "$audit/leakage" --legacy-features "$legacy/feats.npz" --legacy-p0 "$legacy/p0.npz"
.\.venv\Scripts\python.exe -u poc_phm_reference_audit.py --archive data/features/phm2022_training.zip --output "$audit/phm" --draws 20 --trees 100
.\.venv\Scripts\python.exe -u poc_sensor_audit.py --output "$audit/sensors" --trees 100
.\.venv\Scripts\python.exe verify_poc_validation.py --output "$audit/checks" --results $audit
```

The sensor audit matches the committed CNN fold assignment file. Full extension verification uses the regenerated per-prediction exports in `$extension`. The original teammate adaptation replays can be run in the same extracted directory after generating `hyd.npz` and `p0.npz`.

```powershell
$phm = (Resolve-Path data/features/phm2022_training.zip).Path
Push-Location data/features/teammate_reproduction/accumulator_physics
& $py physcal.py
& $py physcal2.py
& $py phys.py
& $py p0_cv.py
& $py twostate_adapter.py
& $py -u phm22.py $phm
Pop-Location
```

See the [implementation audit](POC_IMPLEMENTATION_AUDIT.md), [model comparison](POC_MODEL_COMPARISON_REPORT.md), and [adaptation report](POC_ADAPTATION_REPORT.md) for the full comparisons.
