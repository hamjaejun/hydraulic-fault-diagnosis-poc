# Normal-reference adaptation

## PHM 2022 rock drills

The labeled training archive provided 34,045 cycles from individuals 1, 2, 4, 5 and 6, plus 20 separate no-fault reference cycles per individual. The loader checked the class sequence across all three pressure channels and checked that no evaluated waveform was byte-identical to a reference after cropping. The first 556 samples per channel match the common prefix used in the teammate study. The organizers normalize pressure per full cycle. The reproduction arm retains their supplied representation. A prefix-standardized arm removes the full-cycle affine normalization by centering and scaling again using only the available 556 samples. Both arms start from organizer-segmented impact cycles. Live impact detection is a separate task. [Official dataset](https://data.phmsociety.org/2022-phm-conference-data-challenge/) · [Dataset description, §4](https://data.phmsociety.org/wp-content/uploads/sites/9/2022/06/PHM2022_Data_Challenge_Description.pdf)

For each target, four other individuals supply labeled training cycles. In the normal-reference arms, source cycles are aligned with their own healthy template and the target transformation uses only the target's separate healthy references. Subtraction removes the reference mean waveform. Mean/scale additionally divides by channelwise variability around that template. Reference counts are nested draws from the same seeded permutation. Each reference count is evaluated on the same target rows. The Few-Shot arm adds two labeled target cycles per class and its zero-shot control uses the same held-back evaluation rows.

| Method | Target healthy references | Accuracy | Macro-F1 | Recall 5 | Recall 11 |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 0 | 0.7014 | 0.6691 | 0.7845 | 0.6230 |
| Subtract reference | 2 | 0.7631 | 0.7449 | 0.7005 | 0.8117 |
| Subtract reference | 5 | 0.8215 | 0.8090 | 0.8214 | 0.9407 |
| Subtract reference | 10 | 0.8462 | 0.8358 | 0.8786 | 0.9802 |
| Subtract reference | 20 | 0.8438 | 0.8313 | 0.8695 | 0.9875 |
| Mean and scale | 2 | 0.6008 | 0.5771 | 0.2992 | 0.6299 |
| Mean and scale | 5 | 0.8080 | 0.7963 | 0.7945 | 0.9330 |
| Mean and scale | 10 | 0.8485 | 0.8356 | 0.8703 | 0.9853 |
| Mean and scale | 20 | 0.8463 | 0.8326 | 0.8936 | 0.9917 |
| Zero-shot on Few-Shot evaluation rows | 0 | 0.7016 | 0.6693 | 0.7845 | 0.6230 |
| Few-Shot, 2 labeled cycles per class | 0 | 0.7703 | 0.7519 | 0.8054 | 0.7161 |

Values are unweighted means across the five individuals and use RF with 100 trees and seed 42. Class 5 is return-accumulator damage. Class 11 is low charge in the high-pressure accumulator. Full individual-level Accuracy, Balanced Accuracy, Macro-F1, confusion counts and evaluation predictions are in [PHM outputs](results/poc_extension/phm/).

| Individual | Zero-shot F1 | Subtraction F1, 10 references | Mean/scale F1, 2 references | Mean/scale F1, 10 references |
|---|---:|---:|---:|---:|
| 1 | 0.4974 | 0.7457 | 0.6328 | 0.7309 |
| 2 | 0.5688 | 0.8507 | 0.5019 | 0.8686 |
| 4 | 0.7454 | 0.8737 | 0.3854 | 0.8750 |
| 5 | 0.8506 | 0.8941 | 0.7212 | 0.8728 |
| 6 | 0.6830 | 0.8148 | 0.6443 | 0.8306 |

Ten-reference subtraction improved Macro-F1 in all five individuals in this run. Two-reference variance estimation harmed four individuals, particularly individual 4. More references did not guarantee a monotonic gain. Target fault labels were reserved for scoring in every normal-only arm. The labeled Few-Shot arm provides separate evidence.

### Sensitivity to seed and prefix normalization

| Representation and seed | Zero-shot F1 | Subtraction F1 with 10 references | Mean/scale F1 with 2 references | Mean/scale F1 with 10 references |
|---|---:|---:|---:|---:|
| As released, seed 42 | 0.6691 | 0.8358 | 0.5771 | 0.8356 |
| As released, seed 43 | 0.6637 | 0.8272 | 0.6843 | 0.8210 |
| Prefix-standardized, seed 42 | 0.6946 | 0.8488 | 0.6268 | 0.8604 |

The prefix-standardized run improved Macro-F1 in every individual with ten-reference subtraction. Mean/scale with ten references achieved mean Accuracy 0.8682 and mean class-5/class-11 recall of 0.8902/0.9794. Individual 5's Macro-F1 fell from 0.8795 to 0.8578 under mean/scale and rose to 0.8977 under subtraction. Variance alignment with two references remained unstable. The full individual-level results are in [second seed](results/poc_extension/phm_seed43/) and [prefix-standardized evaluation](results/poc_extension/phm_prefix/).

## ZeMA cooler-domain calibration

For each cooler grade, the new comparison reserves ten stable cycles with Accumulator 130 bar, Valve 100 and no Pump leakage as known normal references for those three components. Cooler state indexes the operating domain. Target reference rows are always excluded from scoring. The stable flag helps select eligible calibration rows. Predictors use the first 1.5 s PS1 ramp and first two TS1 samples.

With fixed gas volume, exponent 1.4 and zero line compliance, we fitted an effective charging flow using either other-domain healthy ramps or k target healthy ramps. A separate method fits a scalar pressure offset using the known 130 bar healthy anchor. We repeated target reference draws over seeds 42–51 and report representative k=5 results on the same test rows. Coverage records the fraction of valid ramp estimates. Unsupported ramps count as errors in classification and are excluded from conditional MAE and RMSE.

| Cooler | Method | Accuracy | Macro-F1 | MAE (bar) | RMSE (bar) | Coverage |
|---:|---|---:|---:|---:|---:|---:|
| 3 | Zero-shot nominal | 0.4460 | 0.1925 | 16.24 | 17.52 | 0.982 |
| 3 | Source healthy flow | 0.4765 | 0.2788 | 8.44 | 10.07 | 0.982 |
| 3 | Target healthy flow | 0.5454 | 0.4083 | 6.97 | 7.81 | 0.982 |
| 3 | Target healthy offset | 0.6661 | 0.6109 | 6.24 | 7.05 | 0.982 |
| 20 | Zero-shot nominal | 0.1717 | 0.1512 | 16.84 | 17.48 | 1.000 |
| 20 | Source healthy flow | 0.4709 | 0.4718 | 6.91 | 7.89 | 1.000 |
| 20 | Target healthy flow | 0.2483 | 0.2669 | 10.00 | 10.90 | 1.000 |
| 20 | Target healthy offset | 0.2994 | 0.3244 | 8.97 | 9.99 | 1.000 |
| 100 | Zero-shot nominal | 0.1669 | 0.1250 | 21.17 | 21.73 | 1.000 |
| 100 | Source healthy flow | 0.1847 | 0.1890 | 11.56 | 12.44 | 1.000 |
| 100 | Target healthy flow | 0.1817 | 0.1844 | 11.77 | 12.64 | 1.000 |
| 100 | Target healthy offset | 0.1951 | 0.2024 | 10.58 | 11.51 | 1.000 |

In the Cooler 20 domain, target-only calibration performed worse than the source healthy-flow fit. Cooler 100 remained difficult across all methods. Target healthy flow landed near 6.97, 7.19 and 7.08 L/min respectively at k=5. For the target offset, the Cooler 3 Macro-F1 standard deviation decreased from 0.0461 with 3 references to 0.0220 with 5 references. At 10 references every draw used the same pool, so its zero across-draw spread gives no estimate of uncertainty in a new campaign. Healthy calibration identifies one operating point. The effective charging flow, exponent, line compliance and unmeasured gas temperature can jointly alter that response. The pressure error is relative to the configured class setpoint.

The k=5 offset illustrates why the error reduction needs class-level checks. For Cooler 100, recall was 0.9797 at the healthy 130 bar setting and only 0.0181, 0.0090 and 0.1105 at 90, 100 and 115 bar. Anchoring the normal state was insufficient to recover the abnormal grade boundaries.

## Reproduction of teammate results

Branch `5bfc751` was exported into a generated-data folder and run there using the original scripts. [Reproduction commands](README.md#reproducing-the-audit) are provided for the local replays. The nominal-flow, temperature-corrected `p0_inverse.py` run reproduced accuracy 0.278 at exponent 1.4. Its high ramp-fit R² coexisted with weak severity estimation. In `physcal.py`, source-only calibration gave negative line compliance in all three targets. Its 5-reference S2 mean accuracy was 0.287. `physcal2.py` reached 0.373 at k=5, with Cooler 100 at 0.173. These legacy runs use different reference eligibility and scoring policies from the new table.

The legacy `twostate_adapter.py` achieved mean accuracy 0.858 with the source quadratic curve and five target references from each of 90 and 130 bar. The 90 bar anchors are labeled target faults, so that result is Few-Shot.

The original 200-tree `phm22.py` completed on all five individuals. The table records its rounded outputs from the local execution log.

| Original method | Accuracy | Recall 5 | Recall 11 |
|---|---:|---:|---:|
| Zero-shot | 0.702 | 0.778 | 0.640 |
| Normal-reference subtraction | 0.852 | 0.879 | 0.989 |
| Few-Shot, 2 labeled cycles per class | 0.767 | 0.798 | 0.726 |
| Few-Shot, 10 labeled cycles per class | 0.896 | 0.888 | 0.944 |
| Normal reference and 2 labeled cycles per class | 0.888 | 0.938 | 0.998 |

The original zero-shot and subtraction runs use model seed 0. The new runs use a smaller forest, different seeds and explicit matched controls for the labeled-shot comparison. The original log reports accuracy and class recalls. Macro-F1 above comes from the new evaluation predictions.
