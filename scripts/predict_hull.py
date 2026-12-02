import json
import joblib
import numpy as np
import pandas as pd

DIR = "outputs/final_model/"
MODEL = joblib.load(DIR + "final_model.joblib")
META = json.load(open(DIR + "final_model_meta.json"))
G = 9.80665  # must match the gravity value used in data preparation

def predict_CT(hull, Fn, nu, warn=True):
    """hull: dict with Beta, Lp/Bpx, LCG, Ap/Nabla^(2/3), Ta, CAP, Nabla_Lp3
    and Nabla [m^3]. Fn: scalar or array. nu: kinematic viscosity [m^2/s]."""
    Fn = np.atleast_1d(np.asarray(Fn, float))
    nabla = hull["Nabla"]
    lp = (nabla / hull["Nabla_Lp3"]) ** (1 / 3)
    V = Fn * np.sqrt(G * nabla ** (1 / 3))
    Re = V * lp / nu
    X = pd.DataFrame({c: hull[c] for c in META["hull_inputs"]}, index=range(len(Fn)))
    X["flow_Fn_ln"], X["flow_Fn_ln_square"] = np.log(Fn), np.log(Fn) ** 2
    X["flow_Re_raw"], X["flow_Re_ln"] = Re, np.log(Re)
    if warn:
        values = {**{c: hull[c] for c in META["hull_inputs"]}, "Fn": Fn, "Re": Re}
        for c, (lo, hi) in META["training_ranges"].items():
            v = np.asarray(values[c], float)
            if (v < lo).any() or (v > hi).any():
                print(f"WARNING: {c} outside training range [{lo:.4g}, {hi:.4g}]")
    return pd.DataFrame({"Fn": Fn, "V_m_per_s": V, "Re": Re,
                         "C_T_pred": MODEL.predict(X[META["feature_order"]])})