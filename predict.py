"""Predict the X-band EMI shielding effectiveness (SET, dB) of an MXene-based film.

Examples
--------
python predict.py --matrix ANF --mxene-content 60 --thickness 15 --conductivity 2e4
python predict.py --csv my_films.csv
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "models"

MU0 = 4e-7 * np.pi          # vacuum permeability (H/m)
ETA0 = 376.73               # impedance of free space (ohm)
OMEGA = 2 * np.pi * 10e9    # angular frequency at 10 GHz, the centre of the X-band


def slab_se(sigma, thickness_um):
    """Shielding (dB) of a uniform conductive slab at 10 GHz, normal incidence."""
    if pd.isna(sigma) or pd.isna(thickness_um) or thickness_um <= 0:
        return np.nan
    if sigma == 0:
        return 0.0
    t = thickness_um * 1e-6
    gamma = np.sqrt(1j * OMEGA * MU0 * sigma)
    z = np.sqrt(1j * OMEGA * MU0 / sigma)
    transmission = 1 / (np.cosh(gamma * t) + 0.5 * (z / ETA0 + ETA0 / z) * np.sinh(gamma * t))
    return float(-20 * np.log10(abs(transmission)))


def engineer(films):
    """Add the log-transformed and physics-based features used by the model."""
    d = films.copy()
    d["log10_thickness"] = np.log10(d["Thickness (um)"].astype(float))
    d["log10_conductivity"] = np.log10(d["Conductivity (S/m)"].astype(float) + 1)
    d["SE_physics_dB"] = [slab_se(s, t) for s, t in zip(d["Conductivity (S/m)"], d["Thickness (um)"])]
    return d


def predict_set(films):
    """Return the predicted SET and its 90% interval for each film.

    `films` is a DataFrame or a list of dicts with the dataset's column names. Conductivity is
    required; missing thickness or contents are imputed. The interval suits films similar to the
    training data: it covered 79% of films from papers the model had not seen.
    """
    films = pd.DataFrame(films).reset_index(drop=True)
    if films["Conductivity (S/m)"].isna().any():
        raise ValueError("Conductivity (S/m) is required for every film.")
    if (films["Conductivity (S/m)"] < 0).any() or (films["Thickness (um)"] <= 0).any():
        raise ValueError("Conductivity must be >= 0 and thickness must be > 0.")
    model = joblib.load(MODEL_DIR / "mxene_set_model.joblib")
    meta = json.loads((MODEL_DIR / "mxene_set_model_meta.json").read_text())
    d = engineer(films)
    pred = model.predict(d[meta["categorical_features"] + meta["numeric_features"]])
    q = meta["PI90_halfwidth_dB"]
    return pd.DataFrame({"Predicted SET (dB)": pred,
                         "90% low (dB)": np.clip(pred - q, 0, None),
                         "90% high (dB)": pred + q}).round(1)


def main():
    p = argparse.ArgumentParser(description="Predict the X-band shielding effectiveness of MXene films.")
    p.add_argument("--csv", help="CSV file with the dataset's column names, one film per row")
    p.add_argument("--mxene", default="Ti3C2Tx", help="MXene type (default: Ti3C2Tx)")
    p.add_argument("--matrix", default="No matrix", help='polymer matrix (default: "No matrix")')
    p.add_argument("--mxene-content", type=float, default=100, help="MXene content in wt%% (default: 100)")
    p.add_argument("--filler", default="No second filler", help="second filler")
    p.add_argument("--filler-content", type=float, default=0, help="second-filler content in wt%%")
    p.add_argument("--thickness", type=float, help="film thickness in micrometres")
    p.add_argument("--conductivity", type=float, help="electrical conductivity in S/m")
    a = p.parse_args()

    if a.csv:
        films = pd.read_csv(a.csv)
    elif a.thickness is None or a.conductivity is None:
        p.error("give --thickness and --conductivity, or --csv")
    else:
        films = pd.DataFrame([{"MXene type": a.mxene, "Matrix": a.matrix,
                               "MXene content (wt%)": a.mxene_content, "Second filler": a.filler,
                               "Second filler (wt%)": a.filler_content, "Thickness (um)": a.thickness,
                               "Conductivity (S/m)": a.conductivity}])
    print(predict_set(films).to_string(index=False))


if __name__ == "__main__":
    main()
