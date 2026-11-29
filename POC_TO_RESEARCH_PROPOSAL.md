# Evidence for the research proposal

The proposal combines a physics-informed spatiotemporal GNN, adaptation with healthy target data and estimation of fault severity. The experiments in this branch test prerequisites for that design on two datasets.

| Research objective | Evidence available in this PoC | Evidence required next |
|---|---|---|
| Cross-system generalization | ZeMA holds out contiguous blocks and four-component state combinations. PHM 2022 holds out complete rock-drill individuals. | Independent acquisitions from multiple hydraulic circuits with known differences in node types, component counts and connections. Evaluation should reserve entire topologies and acquisition campaigns. |
| Normal-data-only adaptation | PHM tries per-individual pressure reference subtraction and scale alignment. ZeMA measures healthy-reference flow and offset correction across cooler conditions on one rig. | Healthy calibration cycles from independent circuits plus separately released labeled fault evaluations. Record operating regimes, sensor calibration and a predetermined healthy-data budget. |
| Severity estimation | All four ZeMA heads predict configured condition grades. The accumulator gas-law inversion gives an estimated pressure compared to nominal setpoints. | Independently measured gas pressure with temperature, metered leakage flow, and synchronized valve command and spool or displacement data. Collect intermediate severities and repeat tests across operating conditions. |

The PHM prefix-standardized comparison provides the clearest adaptation evidence. Ten normal reference cycles per target lifted mean Macro-F1 from 0.6946 to 0.8488 by template subtraction. The ZeMA experiment provides a counterexample for physical calibration. A healthy anchor improved nominal pressure estimates but recovered few abnormal grades in the Cooler 100 domain. A follow-up should evaluate both adaptation gains and failures by machine and fault grade.

## Graph and physics-loss feasibility

Helwig's schematic identifies the main circuit topology and provides a basis for annotating a ZeMA graph. A fixed-graph experiment would measure performance on this particular rig. The two released datasets lack a common node-level label and signal schema, and complete graph annotations are absent for the individual PHM configurations. Phase 5 is deferred to a data collection that supports topology-level holdout.

To evaluate physical losses, collect synchronized pressure and flow at relevant junctions, layout and point-to-point sensor coordinates, valve commands and modes, calibrated pump flow and leakage, and accumulator gas pressure and temperature. Gather unit-consistent geometry and compliance parameters and keep uncertainty estimates for each measurement. Fault-state continuity must include leakage or bypass flow, and accumulator dynamics must account for thermal state and effective inflow before a residual can be interpreted.

The CNN experiment uses explicit physics proxies as input features. Physics residual training and continuous engineering validation are future milestones. [ZeMA rig schematic and specifications](https://scidok.sulb.uni-saarland.de/bitstream/20.500.11880/27392/1/Diss_Helwig.pdf) · [PHM 2022 dataset paper](https://papers.phmsociety.org/index.php/phmconf/article/view/3144)
