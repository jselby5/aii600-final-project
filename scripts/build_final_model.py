from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

INPUT = Path("data/resistance_model_data.csv")
OUT = Path("outputs/final_model"); OUT.mkdir(parents=True, exist_ok=True)

HULL = ["Beta", "Lp/Bpx", "LCG", "Ap/Nabla^(2/3)", "Ta", "CAP", "Nabla_Lp3"]
FLOW = ["flow_Fn_ln", "flow_Fn_ln_square", "flow_Re_raw", "flow_Re_ln"]
PARAMS = dict(loss="squared_error", max_iter=300, learning_rate=0.05,
              max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=0.0,
              early_stopping=False, random_state=42)

def flow_features(fn, re):
    fn, re = np.asarray(fn, float), np.asarray(re, float)
    return np.column_stack([np.log(fn), np.log(fn) ** 2, re, np.log(re)])

df = pd.read_csv(INPUT)
X = df[HULL].copy()
X[FLOW] = flow_features(df["Fn"], df["Re"])
y = df["C_T"].to_numpy(float)

model = HistGradientBoostingRegressor(**PARAMS).fit(X, y)
joblib.dump(model, OUT / "final_model.joblib")

meta = {
    "sklearn_version": sklearn.__version__,
    "feature_order": HULL + FLOW,
    "hull_inputs": HULL,
    "params": PARAMS,
    "n_rows": len(df),
    "training_ranges": {c: [float(df[c].min()), float(df[c].max())]
                        for c in HULL + ["Fn", "Re"]},
}
(OUT / "final_model_meta.json").write_text(json.dumps(meta, indent=2))

# Optional dependency-free export; verified against model.predict.
try:
    baseline = float(np.ravel(model._baseline_prediction)[0])
    trees = []
    for stage in model._predictors:
        n = stage[0].nodes
        trees.append({k: n[k].tolist() for k in
                      ["value", "feature_idx", "num_threshold",
                       "missing_go_to_left", "left", "right", "is_leaf"]})
    Xn = X.to_numpy(float)

    def predict_trees(row):
        total = baseline
        for t in trees:
            i = 0
            while not t["is_leaf"][i]:
                v = row[t["feature_idx"][i]]
                go_left = (t["missing_go_to_left"][i] if np.isnan(v)
                           else v <= t["num_threshold"][i])
                i = t["left"][i] if go_left else t["right"][i]
            total += t["value"][i]
        return total

    check = np.array([predict_trees(r) for r in Xn[:200]])
    assert np.allclose(check, model.predict(X.iloc[:200]), atol=1e-10)
    (OUT / "final_model_trees.json").write_text(json.dumps(
        {"baseline": baseline, "feature_order": HULL + FLOW, "trees": trees}))
    print("Tree export verified against model.predict.")
except Exception as exc:
    print(f"Tree export skipped: {exc}")
print("Saved to", OUT.resolve())