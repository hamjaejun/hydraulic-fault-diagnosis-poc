# ZeMA model comparison

## Evaluation protocol

The study used all 2,205 cycles and the same five held-out folds for each ML and CNN comparison. Random Cycle, Block-aware and four-component Condition Holdout replicate the fold assignments of the main audit. The three endpoints were 5, 12 and 60 seconds. The extension fixed model budgets before fitting. The existing reports use their own nested hyperparameter selection and should be compared at the fold and protocol level.

The historical nested RF scored 0.1139 and 0.8189 on Valve Condition Holdout at 5 and 60 seconds. This run's fixed RF statistical baseline scored 0.1096 and 0.7215. Both use the same outer assignments. The different inner tuning and forest budgets account for a protocol difference, so gains in the table below compare configurations within this run.

| Family | Configuration |
|---|---|
| Random Forest | 100 trees, balanced subsample class weights, fixed square-root feature sampling |
| Logistic Regression | C=1, balanced class weights, outer-train imputation and scaling |
| Gradient Boosting | 65 shallow stages, depth 2 and square-root feature sampling with balanced sample weights |
| Single-task CNN | Separate dual-rate Conv1D encoders for each component with 15 training epochs |
| Multi-task CNN | Shared dual-rate encoder and four independent heads. The physics variant appends the corresponding component proxies to each head. |

The CNN averages complete 100 Hz bins to 10 Hz, keeps native 10 Hz channels, and processes five measured 1 Hz channels separately. The full statistical baseline uses all 17 channels. The measured statistical sensitivity arm uses the same 14 channels as the CNN. Fold-specific imputation, normalization and class weights are fit on outer training rows. No model receives Cycle ID, group, Stable Flag or any component label as a predictor.

## Condition Holdout at 12 seconds

Numbers are mean outer-fold Macro-F1 at seed 42. The full summaries contain Accuracy, Balanced Accuracy, Macro-F1, fold standard deviations, training time and model sizes.

| Input and model | Pump | Valve | Cooler | Accumulator |
|---|---:|---:|---:|---:|
| RF statistical, 17 channels | 0.9816 | 0.9758 | 0.9902 | 0.7743 |
| RF statistical, 14 measured channels | 0.9172 | 0.9771 | 0.9010 | 0.7686 |
| RF transient | 0.7200 | 1.0000 | 0.8981 | 0.9021 |
| RF physics | 0.4654 | 1.0000 | 0.9835 | 0.8507 |
| RF component sensors | 0.9119 | 0.9930 | 0.8970 | 0.4729 |
| RF component sensors + physics | 0.9224 | 1.0000 | 0.9060 | 0.7979 |
| RF combined | 0.9510 | 1.0000 | 0.9926 | 0.9127 |
| LR statistical | 0.9782 | 0.9896 | 0.9762 | 0.8873 |
| LR combined | 0.9787 | 0.9989 | 0.9355 | 0.9110 |
| Gradient Boosting statistical | 0.9826 | 0.9746 | 0.9909 | 0.7910 |
| Gradient Boosting combined | 0.9736 | 1.0000 | 0.9933 | 0.9025 |
| Single-task CNN | 0.5952 | 1.0000 | 0.9409 | 0.7798 |
| Multi-task CNN | 0.3578 | 0.9983 | 0.9616 | 0.4927 |
| Multi-task CNN + physics | 0.8453 | 1.0000 | 0.9744 | 0.6591 |

The largest gain from adding the component proxies to a reduced RF appeared in Accumulator, where the statistical component RF increased from 0.4729 to 0.7979. The reduced sensor set used PS1 and TS1 and the added features included a nominal precharge estimate. The combined model also adds transient information. In the Pump and Cooler results, removing supplied derived channels caused a sizable drop at 12 seconds. The resulting differences describe reliance on available signals and processing under this design.

At 12 seconds, sharing the encoder lowered Pump and Accumulator Macro-F1 compared with the single-task CNN. Fusion raised both scores relative to sharing alone. Accumulator fusion still trailed its single-task result and the combined RF. Valve had substantial timing information by 12 seconds. Its near-perfect measured response classification is tied to the rig's controlled switching patterns. At 5 seconds, the short-window Valve fusion scored 0.1159 under Condition Holdout, and even the strongest input/model result only reached 0.2403.

The physical estimates use nominal rig parameters and measured prefixes. The Pump inputs are pressure-flow and motor-power proxies at documented measurement points. The Cooler inputs use TS3–TS4 and the flow-temperature product. Valve inputs come from measured pressure response. Accumulator uses the first 1.5 seconds of PS1 and a two-sample TS1 oil-temperature proxy. The derived thermal and hydraulic quantities carry no assumption of measured leakage flow, heat-transfer coefficient, absolute gas temperature or spool position.

## Time, split and seed sensitivity

| Condition Holdout | Time | RF combined | Single CNN | Shared CNN | Shared CNN + physics |
|---|---:|---:|---:|---:|---:|
| Valve | 5 s | 0.1055 | 0.1588 | 0.1262 | 0.1159 |
| Valve | 12 s | 1.0000 | 1.0000 | 0.9983 | 1.0000 |
| Valve | 60 s | 1.0000 | 0.5875 | 0.3357 | 0.9560 |
| Accumulator | 5 s | 0.9563 | 0.7938 | 0.7716 | 0.8601 |
| Accumulator | 12 s | 0.9127 | 0.7798 | 0.4927 | 0.6591 |
| Accumulator | 60 s | 0.9203 | 0.7113 | 0.5781 | 0.8165 |

The 60-second CNN uses the same five temporal pooling bins as the shorter models. Each bin covers a longer span at 60 seconds. Loss of event-time resolution is a plausible contributor to the Valve drop. The fusion arm supplies explicit timing proxies and recovers much of the lost performance.

At 12 seconds, Accumulator combined RF scores were 0.9934 on Random Cycle, 0.9492 on Block-aware and 0.9127 on Condition Holdout. The shared CNN with physics scored 0.9590, 0.7116 and 0.6591 under the same schemes. Condition Holdout exposes a gap hidden by the random split.

Seed 43 repeated all 12-second Condition Holdout configurations. Accumulator combined RF moved from 0.9127 to 0.9089 and its shared fusion model from 0.6591 to 0.6592. Pump fusion moved from 0.8453 to 0.6201. Its single CNN moved from 0.5952 to 0.8554. The Pump CNN comparison is sensitive to initialization and training stochasticity on these folds.

At 12 seconds, the shared CNN has 13,478 parameters and the fusion model has 13,814. The mean measured fit times under Condition Holdout were about 3.39 and 3.44 seconds respectively on this PC. Parallel runs shared CPU resources, so these numbers characterize this experiment rather than serving as isolated hardware benchmarks.

## Artifacts

- [ML runs](results/poc_extension/ml_compact/) include fold settings, compact metrics and confusion counts for each duration. Generate per-prediction exports locally with the [benchmark commands](README.md#temporal-models-and-adaptation-experiments).
- [CNN run](results/poc_extension/cnn/) contains the corresponding same-fold evaluation, including parameter count and per-fit time. The fit time for a shared network is repeated for each of its four heads.
- [Second-seed 12-second Condition Holdout](results/poc_extension/seed43_12s_condition/) checks model-initialization sensitivity on the original assignments.
