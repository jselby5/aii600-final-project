from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# ============================================================
# 0. SETTINGS
# ============================================================

INPUT_FILE = Path("data") / "resistance_model_data.csv"
OUTPUT_DIR = Path("outputs") / "hull_exploration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "C_T"
N_SPLITS = 5
RANDOM_STATE = 42
UNDERPRED_WEIGHT = 2.0
RANKING_METRIC = "GroupBalanced_AsymMAE"
SIG = 4
CSV_FMT = f"%.{SIG}g"

# Changes smaller than this (percent of the reference score) count as ties.
TIE_TOLERANCE_PCT = 0.5
MIN_FOLDS_BETTER = 3

HISTGB_PARAMETERS = {
    "loss": "squared_error",
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
    "early_stopping": False,
    "random_state": RANDOM_STATE,
}

HULL_POLYNOMIAL_DEGREE = 2
RIDGE_ALPHA = 10.0

RIDGE_NAME = "HullPoly2_Ridge_a10"
HISTGB_NAME = "HistGB_leaves15_l2_0"
MODEL_NAMES = [RIDGE_NAME, HISTGB_NAME]

HULL_FEATURES = [
    "Beta", "Lp/Bpx", "LCG", "Ap/Nabla^(2/3)",
    "Ta", "Theta_0", "CAP", "Nabla_Lp3",
]

METADATA = ["source_excel_row", "Configuration", "Model", "Year", "hull_group"]

# Ta = deadrise at Ord. 10 minus deadrise at Ord. 0.
# Theta_0 = static trim, positive bow-down. LCG and CAP are in %Lp.
BLOCKS = {
    "Angles":       ["Beta", "Ta"],
    "Proportions":  ["Lp/Bpx", "Ap/Nabla^(2/3)", "Nabla_Lp3"],
    "Longitudinal": ["LCG", "CAP"],
    "StaticTrim":   ["Theta_0"],
}


def fmt(x):
    return f"{x:.{SIG}g}"


def save_csv(frame, name):
    frame.to_csv(OUTPUT_DIR / name, index=False, float_format=CSV_FMT)


# ============================================================
# 1. LOAD AND VALIDATE
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Missing {INPUT_FILE.resolve()}")

df = pd.read_csv(INPUT_FILE)

required = METADATA + HULL_FEATURES + ["Fn", "Re", TARGET]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

numeric = HULL_FEATURES + ["Fn", "Re", TARGET]
for c in numeric:
    df[c] = pd.to_numeric(df[c], errors="raise")

if not np.isfinite(df[numeric].to_numpy(float)).all():
    raise ValueError("Non-finite modeling values.")
if (df[["Fn", "Re", "Lp/Bpx", "Nabla_Lp3"]] <= 0).any().any():
    raise ValueError("Fn, Re, Lp/Bpx and Nabla_Lp3 must be positive.")
if df["source_excel_row"].duplicated().any():
    raise ValueError("Duplicate source_excel_row values.")
if df["hull_group"].nunique() < N_SPLITS:
    raise ValueError("Fewer groups than folds.")

df = df.reset_index(drop=True)
y = df[TARGET].to_numpy(float)
groups = df["hull_group"].to_numpy()


# ============================================================
# 2. MODEL-SPECIFIC FIXED FLOW REPRESENTATIONS
# ============================================================

ln_fn = np.log(df["Fn"].to_numpy(float))
ln_re = np.log(df["Re"].to_numpy(float))

df["flow_Fn_ln"] = ln_fn
df["flow_Fn_ln_square"] = ln_fn ** 2
df["flow_Fn_ln_cube"] = ln_fn ** 3
df["flow_Re_raw"] = df["Re"]
df["flow_Re_ln"] = ln_re

FLOW = {
    RIDGE_NAME: {
        "name": "Fn_LogCubic__Re_Zero",
        "features": ["flow_Fn_ln", "flow_Fn_ln_square", "flow_Fn_ln_cube"],
    },
    HISTGB_NAME: {
        "name": "Fn_LogQuadratic__Re_RawPlusLog",
        "features": ["flow_Fn_ln", "flow_Fn_ln_square",
                     "flow_Re_raw", "flow_Re_ln"],
    },
}


# ============================================================
# 3. DERIVED HULL CANDIDATES (information a single column lacks)
# ============================================================

df["Nabla_Bpx3"] = df["Nabla_Lp3"] * df["Lp/Bpx"] ** 3
# Beam-based speed coefficient Cv = Fn * (Nabla/Bpx^3)^(1/6): couples flow and hull.
df["Cv_beam"] = df["Fn"] * df["Nabla_Bpx3"] ** (1 / 6)
# Valid only if LCG and CAP share an origin and positive direction.
df["LCG_minus_CAP"] = df["LCG"] - df["CAP"]
df["Theta_0_abs"] = df["Theta_0"].abs()
df["Ta_abs"] = df["Ta"].abs()

ADDITIONS = {
    "Add_Nabla_Bpx3":    ["Nabla_Bpx3"],
    "Add_Cv_beam":       ["Cv_beam"],
    "Add_LCG_minus_CAP": ["LCG_minus_CAP"],
    "Add_Theta0_abs":    ["Theta_0_abs"],
    "Add_Ta_abs":        ["Ta_abs"],
}
if not np.isfinite(
    df[[c for v in ADDITIONS.values() for c in v]].to_numpy(float)
).all():
    raise ValueError("Non-finite derived hull feature.")


# ============================================================
# 4. EXPERIMENTS (shared by both models)
# ============================================================

experiments = {}


def add_experiment(name, kind, hull_cols, note=""):
    experiments[name] = {"kind": kind, "hull_features": list(hull_cols),
                         "note": note}


add_experiment("Reference_AllHull", "reference", HULL_FEATURES)
add_experiment("FlowOnly_NoHull", "block_removal", [],
               "Lower reference: no hull/static inputs")
for block, cols in BLOCKS.items():
    add_experiment(f"DropBlock_{block}", "block_removal",
                   [c for c in HULL_FEATURES if c not in cols])
for col in HULL_FEATURES:
    add_experiment(f"DropFeature_{col}", "feature_removal",
                   [c for c in HULL_FEATURES if c != col])
for name, cols in ADDITIONS.items():
    note = {"Add_Cv_beam": "Couples flow and hull",
            "Add_LCG_minus_CAP": "Requires common LCG/CAP origin"}.get(name, "")
    add_experiment(name, "addition", HULL_FEATURES + cols, note)


# ============================================================
# 5. MODEL BUILDERS
# ============================================================

def build_model(model_name, hull_cols, flow_cols):
    if model_name == HISTGB_NAME:
        return HistGradientBoostingRegressor(**HISTGB_PARAMETERS)

    # Ridge: quadratic expansion of the hull block only. Flow terms are
    # explicit and are not re-expanded or crossed with the hull block.
    transformers = []
    if hull_cols:
        transformers.append((
            "hull",
            Pipeline([
                ("input_scale", StandardScaler()),
                ("polynomial", PolynomialFeatures(
                    degree=HULL_POLYNOMIAL_DEGREE, include_bias=False)),
                ("term_scale", StandardScaler()),
            ]),
            hull_cols,
        ))
    transformers.append(("flow", StandardScaler(), flow_cols))
    return Pipeline([
        ("preprocessing", ColumnTransformer(
            transformers, remainder="drop", sparse_threshold=0)),
        ("model", Ridge(alpha=RIDGE_ALPHA)),
    ])


# ============================================================
# 6. FOLDS AND METRICS
# ============================================================

splits = list(GroupKFold(n_splits=N_SPLITS).split(df, y, groups=groups))

assign = df[METADATA].copy()
assign["fold"] = -1
for k, (tr, te) in enumerate(splits, start=1):
    if set(groups[tr]) & set(groups[te]):
        raise RuntimeError(f"Group overlap in fold {k}")
    assign.loc[te, "fold"] = k
save_csv(assign, "hull_cv_assignments.csv")


def metrics(y_true, y_pred, grp):
    err = y_pred - y_true
    short = np.maximum(-err, 0.0)
    asym = UNDERPRED_WEIGHT * short + np.maximum(err, 0.0)
    per = (pd.DataFrame({"g": grp, "a": np.abs(err), "s": asym})
           .groupby("g")[["a", "s"]].mean())
    return {
        "GroupBalanced_AsymMAE": per["s"].mean(),
        "GroupBalanced_MAE": per["a"].mean(),
        "AsymMAE": asym.mean(),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "Bias": err.mean(),
        "Underpred_Freq_pct": 100.0 * np.mean(err < 0),
        "NegativePrediction_pct": 100.0 * np.mean(y_pred < 0),
    }


def run_experiment(model_name, label, spec):
    flow_cols = FLOW[model_name]["features"]
    X = df[spec["hull_features"] + flow_cols]
    base = build_model(model_name, spec["hull_features"], flow_cols)
    oof = np.full(len(df), np.nan)
    folds = []
    for k, (tr, te) in enumerate(splits, start=1):
        model = clone(base)
        model.fit(X.iloc[tr], y[tr])
        pred = np.asarray(model.predict(X.iloc[te]), float).ravel()
        if not np.isfinite(pred).all():
            raise ValueError(f"Non-finite prediction: {model_name}/{label}, fold {k}")
        oof[te] = pred
        folds.append(metrics(y[te], pred, groups[te])[RANKING_METRIC])
    if not np.isfinite(oof).all():
        raise RuntimeError(f"Incomplete predictions: {model_name}/{label}")
    return oof, np.array(folds)


def record(model_name, label, spec, oof, folds):
    return {
        "Model": model_name,
        "Flow": FLOW[model_name]["name"],
        "Experiment": label,
        "Kind": spec["kind"],
        "N_hull_features": len(spec["hull_features"]),
        "Features": ";".join(spec["hull_features"]),
        "Note": spec["note"],
        **metrics(y, oof, groups),
        "Fold_Score_mean": folds.mean(),
        "Fold_Score_std": folds.std(ddof=1),
    }


# ============================================================
# 7. RUN
# ============================================================

rows = []
fold_scores = {}   # (model, experiment) -> array of fold scores
oof_store = {}
all_specs = {m: dict(experiments) for m in MODEL_NAMES}

n_total = len(MODEL_NAMES) * len(experiments)
print(f"Rows: {len(df)}  Groups: {df['hull_group'].nunique()}")
print(f"Single experiments: {n_total}  (before any combined candidates)")
t0 = time.perf_counter()
count = 0

for model_name in MODEL_NAMES:
    print(f"\n{model_name}  flow = {FLOW[model_name]['name']}")
    for label, spec in experiments.items():
        count += 1
        print(f"[{count}/{n_total}] {model_name}__{label}")
        oof, folds = run_experiment(model_name, label, spec)
        oof_store[(model_name, label)] = oof
        fold_scores[(model_name, label)] = folds
        rows.append(record(model_name, label, spec, oof, folds))


def compare(model_rows):
    """Add comparison columns, computed separately within each model."""
    out = []
    for model_name in MODEL_NAMES:
        s = pd.DataFrame([r for r in model_rows if r["Model"] == model_name])
        ref = s.loc[s["Experiment"] == "Reference_AllHull"].iloc[0]
        ref_folds = fold_scores[(model_name, "Reference_AllHull")]
        s["Change_vs_ref_pct"] = (
            100.0 * (s[RANKING_METRIC] - ref[RANKING_METRIC])
            / ref[RANKING_METRIC]
        )  # negative = better than the reference
        s["Folds_better_than_ref"] = [
            int(np.sum(fold_scores[(model_name, e)] < ref_folds))
            for e in s["Experiment"]
        ]
        s = s.sort_values([RANKING_METRIC, "RMSE"]).reset_index(drop=True)
        s.insert(0, "Rank_within_model", np.arange(1, len(s) + 1))
        out.append(s)
    return pd.concat(out, ignore_index=True)


summary = compare(rows)

# ---- Combined candidate per model, from its own single-change results ----
combined_info = {}
for model_name in MODEL_NAMES:
    s = summary[summary["Model"] == model_name].set_index("Experiment")
    drops = [
        c for c in HULL_FEATURES
        if s.loc[f"DropFeature_{c}", "Change_vs_ref_pct"] <= TIE_TOLERANCE_PCT
        and s.loc[f"DropFeature_{c}", "Folds_better_than_ref"] >= MIN_FOLDS_BETTER
    ]
    adds = [
        a for a in ADDITIONS
        if s.loc[a, "Change_vs_ref_pct"] < -TIE_TOLERANCE_PCT
        and s.loc[a, "Folds_better_than_ref"] >= MIN_FOLDS_BETTER
    ]
    cols = [c for c in HULL_FEATURES if c not in drops]
    for a in adds:
        cols += [c for c in ADDITIONS[a] if c not in cols]

    combined_info[model_name] = {"drop": drops, "add": adds}
    if drops or adds:
        spec = {"kind": "combined", "hull_features": cols,
                "note": f"drop={drops}; add={adds}"}
        all_specs[model_name]["Combined_Candidate"] = spec
        print(f"\n[combined] {model_name}: {spec['note']}")
        oof, folds = run_experiment(model_name, "Combined_Candidate", spec)
        oof_store[(model_name, "Combined_Candidate")] = oof
        fold_scores[(model_name, "Combined_Candidate")] = folds
        rows.append(record(model_name, "Combined_Candidate", spec, oof, folds))
    else:
        print(f"\n[combined] {model_name}: no change met the selection rule")

summary = compare(rows)


# ============================================================
# 8. SAVE
# ============================================================

save_csv(summary, "hull_summary.csv")

fold_df = pd.DataFrame(
    {f"{m}__{e}": v for (m, e), v in fold_scores.items()},
    index=range(1, N_SPLITS + 1),
)
fold_df.index.name = "Fold"
fold_df.reset_index().to_csv(
    OUTPUT_DIR / "hull_fold_scores.csv", index=False, float_format=CSV_FMT)

oof_out = df[METADATA].copy()
oof_out["C_T_true"] = y
for (m, e), pred in oof_store.items():
    oof_out[f"pred__{m}__{e}"] = pred
save_csv(oof_out, "hull_oof_predictions.csv")

with open(OUTPUT_DIR / "hull_experiment_config.json", "w", encoding="utf-8") as f:
    json.dump({
        "input_file": str(INPUT_FILE.resolve()),
        "target": TARGET,
        "n_splits": N_SPLITS,
        "underprediction_weight": UNDERPRED_WEIGHT,
        "flow_representations": {m: FLOW[m] for m in MODEL_NAMES},
        "models": {
            RIDGE_NAME: {"hull_polynomial_degree": HULL_POLYNOMIAL_DEGREE,
                         "ridge_alpha": RIDGE_ALPHA,
                         "flow_terms_expanded": False,
                         "flow_hull_interactions": False},
            HISTGB_NAME: HISTGB_PARAMETERS,
        },
        "tie_tolerance_pct": TIE_TOLERANCE_PCT,
        "min_folds_better": MIN_FOLDS_BETTER,
        "selection_rule": (
            "Drop a feature if its removal is within the tolerance of the "
            "reference and the score is lower than the reference in at least "
            "the minimum number of folds; keep an addition only if it improves "
            "beyond the tolerance in at least that many folds."),
        "combined_candidates": combined_info,
        "experiments": experiments,
        "notes": [
            "Running Trim is not an input.",
            "Static wetted area is not yet in the schema.",
            "Single-column monotonic transforms are omitted: largely "
            "redundant for histogram boosting.",
            "For Ridge, derived additions enter the quadratic hull expansion, "
            "which also creates their squares and cross terms.",
            "LCG_minus_CAP assumes a common origin and direction.",
            "Cv_beam couples flow and hull.",
            "Scores are development results; the folds were also used for selection.",
        ],
    }, f, indent=2, ensure_ascii=False)


# ============================================================
# 9. DISPLAY AND FIGURE
# ============================================================

cols = ["Rank_within_model", "Experiment", RANKING_METRIC,
        "Change_vs_ref_pct", "Folds_better_than_ref",
        "GroupBalanced_MAE", "RMSE", "Bias",
        "Underpred_Freq_pct", "NegativePrediction_pct"]

for model_name in MODEL_NAMES:
    print(f"\nResults: {model_name}  (flow {FLOW[model_name]['name']})")
    print("Lower score is better; Change_vs_ref_pct < 0 means better than all-hull reference.")
    print(summary[summary["Model"] == model_name][cols]
          .to_string(index=False, float_format=fmt))

fig, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(20, 8), squeeze=False)
for ax, model_name in zip(axes.ravel(), MODEL_NAMES):
    d = summary[summary["Model"] == model_name].iloc[::-1]
    ref_score = d.loc[d["Experiment"] == "Reference_AllHull", RANKING_METRIC].iloc[0]
    colors = ["darkorange" if e == "Reference_AllHull"
              else "seagreen" if e == "Combined_Candidate"
              else "steelblue" for e in d["Experiment"]]
    ax.barh(d["Experiment"], d[RANKING_METRIC], color=colors)
    ax.axvline(ref_score, color="darkorange", linestyle="--", linewidth=1)
    ax.set_title(f"{model_name}\nflow: {FLOW[model_name]['name']}")
    ax.set_xlabel("Group-balanced asymmetric MAE")
    ax.tick_params(axis="y", labelsize=8)
fig.suptitle("Hull-representation study (orange = all-hull reference, "
             "green = combined candidate)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "hull_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"\nElapsed seconds: {fmt(time.perf_counter() - t0)}")
print(f"Results: {OUTPUT_DIR.resolve()}")
print("These are development scores; the folds were also used for selection.")