"""Test-set error of the final transistor models against temperature, |vth0| and VDD (error analysis of the report).

    python3 ML_Models/Scripts/error_by_condition.py     (from the repository root; writes ML_Models/Results/test_error_by_condition.csv)

For each case the 2,000 test rows are split into quarters of temperature, |vth0| and VDD (500 rows each); the table gives the
median error in % of each current, error = |ML / SPICE - 1| on the current magnitudes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from leakage_model import OUTPUT_COLS, LeakageModel, split_indices  # noqa: E402

rows = []
for case in ("NMOS_ON", "NMOS_OFF", "PMOS_ON", "PMOS_OFF"):
    df = pd.read_csv(ROOT / "Data_Generation" / "Datasets" / f"{case}_20k.csv")
    test = df.iloc[split_indices(len(df))[2]].reset_index(drop=True)
    pred = LeakageModel(ROOT / "ML_Models" / "Saved_Models" / f"{case}.pt").predict(test)
    err = pd.DataFrame(np.abs(pred.to_numpy() / test[OUTPUT_COLS].abs().to_numpy() - 1) * 100, columns=OUTPUT_COLS)
    for name, v in {"temp": test.temp, "|vth0|": test.vth0.abs(), "vdd": test.vdd}.items():
        q = pd.qcut(v, 4, labels=False)
        for k in range(4):
            sel = q == k
            rows.append({"case": case, "condition": name, "quarter": k + 1, "from": v[sel].min(), "to": v[sel].max(),
                         "rows": int(sel.sum()), **{f"median err % {c}": err.loc[sel, c].median() for c in OUTPUT_COLS}})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "ML_Models" / "Results" / "test_error_by_condition.csv", index=False)
print(out.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
