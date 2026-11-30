"""Exercise E17 fit boundaries on a synthetic circuit fixture, without publishing scores."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from accumulator_physics.generator_v2.gen_v2 import GRAPH


def fixture(path, ids, topology, commissioning, rng):
    n = len(ids)
    severity = np.zeros(n) if commissioning else rng.uniform(.15, .8, n)
    fault = severity > 0
    pressure = np.linspace(135, 197, 6000, dtype=np.float32)[None, :] + severity[:, None]
    flow = np.full((n, 600), 6.8, dtype=np.float32)
    ratio = np.ones(n) if commissioning else np.where(np.arange(n) % 3 == 0, np.nan, 1 - severity)
    np.savez(path, topology=topology, circuit_uid=ids, circuit_spec_json=np.array(json.dumps(list(range(20)))),
             graph_json=np.array(json.dumps(GRAPH)), lab_acc_fault=fault, lab_pump_fault=fault,
             lab_valve_fault=fault, lab_cooler_fault=fault, lab_accB_fault=np.zeros(n, bool),
             lab_valveB_fault=np.zeros(n, bool), spec_Q_nom_lpm=np.full(n, 7.5),
             spec_V0_nom_L=np.full(n, .6), spec_p_relief_bar=np.full(n, 191.5),
             lab_pump_leak_d_mm=severity, lab_acc_ratio=ratio, lab_valve_s=severity, lab_cooler_eta=1 - severity,
             PS1=pressure, PS2=pressure * .5, PS3=pressure * .25, FS1=flow,
             TS=np.full((n, 60), 45), CP=np.full((n, 60), 1), EPS=flow * 100, has_PS3=topology > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-data", required=True, type=Path, help="directory containing hyd.npz")
    args = parser.parse_args()
    rng = np.random.default_rng(4)
    ids = np.repeat(np.arange(20), 5)
    topology = ids // 5
    with TemporaryDirectory(prefix="cabd_e17_smoke_") as temp:
        work = Path(temp)
        main_file, ref_file = work / "sim_v2.npz", work / "sim_v2_commissioning.npz"
        fixture(main_file, ids, topology, False, rng)
        fixture(ref_file, ids[::5], topology[::5], True, rng)
        env = dict(os.environ, HYD_SIM_DATA=temp, HYD_DATA_DIR=str(args.real_data.resolve()),
                   HYD_AUDIT_OUTPUT=temp, HYD_TORCH_THREADS="2")
        script = Path(__file__).resolve().parent / "accumulator_physics/e17_full_methodology/nn.py"
        result = subprocess.run([sys.executable, str(script)], env=env, capture_output=True,
                                encoding="utf-8", errors="replace")
        if result.returncode:
            raise RuntimeError(result.stderr)
        scored = json.loads((work / "nn_results.json").read_text(encoding="utf-8"))
        fields = dict(pump="lab_pump_leak_d_mm", accumulator="lab_acc_ratio",
                      valve="lab_valve_s", cooler="lab_cooler_eta")
        normalizations = scored["label_normalization"]
        assert len(normalizations) == len({row["fit"] for row in normalizations}) == 24
        assert len(scored["topology_regression_errors"]) == 8
        size = len(scored["target_split"]["test"])
        for report in scored["zema"].values():
            assert report["all"]["n_evaluation"] == size
            assert sum(map(sum, report["all"]["confusion"])) == size
        with np.load(main_file) as source, np.load(ref_file) as commissioning:
            for row in normalizations:
                train = row["train_circuits"]
                assert set(train).isdisjoint(row["validation_circuits"])
                if "|topology-" in row["fit"]:
                    heldout = int(row["fit"].rsplit("-", 1)[1])
                    assert all(circuit // 5 != heldout for circuit in train)
                for i, name in enumerate(row["targets"]):
                    key = fields[name]
                    values = np.r_[source[key][np.isin(ids, train)],
                                   commissioning[key][np.isin(ids[::5], train)]]
                    np.testing.assert_allclose(row["mean"][i], np.nanmean(values))
                    np.testing.assert_allclose(row["scale"][i], np.nanstd(values) or 1)
    print("PASS 24 E17 model fit boundaries with synthetic circuits")


if __name__ == "__main__":
    main()
