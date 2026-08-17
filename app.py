"""
DockLens — Streamlit app
Paste a SMILES string, pick a target, get a predicted binding affinity,
a SHAP explanation, and a 3D view of the molecule.

Run locally:   streamlit run app.py
Deploy:        push this folder (+ models/) to a Hugging Face Space (Streamlit SDK)
"""

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb
from rdkit.Chem import Draw
import py3Dmol
from streamlit.components.v1 import html as st_html

from featurize import (
    DESCRIPTOR_COLS,
    InvalidSMILESError,
    featurize_smiles,
    paffinity_to_readable,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="DockLens", page_icon="🧪", layout="centered")

MODEL_PATHS = {
    "CDK2": {
        "full": "models/cdk2_rf_final.pkl",
        "shap": "models/cdk2_descriptor_shap.pkl",
        "algo": "Random Forest",
        "format": "joblib",
    },
    "AChE": {
        "full": "models/ache_xgb_final.json",
        "shap": "models/ache_descriptor_shap.json",
        "algo": "XGBoost",
        "format": "xgboost_json",
    },
    "DPP4": {
        "full": "models/dpp4_xgb_final.json",
        "shap": "models/dpp4_descriptor_shap.json",
        "algo": "XGBoost",
        "format": "xgboost_json",
    },
}

# Reported held-out test R² per target (Week 3/4 results) — shown for honesty,
# not hidden, so users know the model's real accuracy ceiling per target.
TEST_R2 = {"CDK2": 0.713, "AChE": 0.599, "DPP4": 0.527}


def _load_one(path: str, fmt: str):
    """Load a single model, dispatching on save format.
    joblib = sklearn pickle (RandomForest). xgboost_json = version-portable
    XGBoost native format (avoids pickle incompatibility across xgboost
    versions, which is what caused the earlier 'input stream corrupted' error).
    """
    if fmt == "joblib":
        return joblib.load(path)
    elif fmt == "xgboost_json":
        model = xgb.XGBRegressor()
        model.load_model(path)
        return model
    raise ValueError(f"Unknown model format: {fmt}")


@st.cache_resource
def load_models():
    models = {}
    for target, paths in MODEL_PATHS.items():
        models[target] = {
            "full_model": _load_one(paths["full"], paths["format"]),
            "shap_model": _load_one(paths["shap"], paths["format"]),
        }
    return models


# ---------------------------------------------------------------------------
# UI — header
# ---------------------------------------------------------------------------
st.title("🧪 DockLens")
st.caption("A ligand-based surrogate for binding affinity screening — seconds instead of a full docking run.")

with st.expander("What this is (and isn't)", expanded=False):
    st.markdown(
        """
        **DockLens** predicts binding affinity (pAffinity) from a molecule's structure
        alone, using models trained on PDBbind + BindingDB data for three targets.

        - This is a **personal/learning project**, not a validated clinical or production tool.
        - Predictions are a **screening-stage signal** to help prioritize molecules —
          not a replacement for docking, assays, or expert review.
        - Held-out test R² per target is shown below each prediction so you can judge
          how much to trust a given number.
        """
    )

try:
    models = load_models()
except FileNotFoundError as e:
    st.error(
        "Model files not found. Make sure the `models/` folder "
        "(cdk2_rf_final.pkl, ache_xgb_final.pkl, dpp4_xgb_final.pkl, "
        "and the *_descriptor_shap.pkl files) sits next to this app.py.\n\n"
        f"Details: {e}"
    )
    st.stop()

# ---------------------------------------------------------------------------
# UI — input
# ---------------------------------------------------------------------------
col1, col2 = st.columns([3, 1])
with col1:
    smiles_input = st.text_input(
        "SMILES string",
        value="CC(=O)OC1=CC=CC=C1C(=O)O",  # aspirin, harmless default
        help="Paste a valid SMILES string for the molecule you want to screen.",
    )
with col2:
    target = st.selectbox("Target", list(MODEL_PATHS.keys()))

run = st.button("Predict binding affinity", type="primary")

if run:
    try:
        mol, desc_dict, X_desc, X_combined = featurize_smiles(smiles_input)
    except InvalidSMILESError as e:
        st.error(str(e))
        st.stop()

    model_bundle = models[target]
    full_model = model_bundle["full_model"]
    shap_model = model_bundle["shap_model"]

    # --- Prediction (full model: 13 descriptors + 2048 fingerprint bits) ---
    pAffinity_pred = float(full_model.predict(X_combined)[0])
    readable = paffinity_to_readable(pAffinity_pred)

    st.divider()
    st.subheader("Prediction")

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted pAffinity", f"{readable['pAffinity']:.2f}")
    m2.metric("Estimated affinity", f"{readable['affinity_nM']:.1f} nM")
    m3.metric(f"{target} held-out test R²", f"{TEST_R2[target]:.2f}")

    st.caption(
        f"Model: {MODEL_PATHS[target]['algo']} on descriptors + Morgan fingerprints. "
        "Lower nM = stronger predicted binding. This is an estimate, not a measurement."
    )

    # --- 2D structure ---
    st.subheader("Molecule")
    img_col, threeD_col = st.columns(2)
    with img_col:
        st.image(Draw.MolToImage(mol, size=(320, 320)), caption="2D structure")

    # --- 3D view (py3Dmol) — labeled honestly as a ligand view, not a docked pose ---
    with threeD_col:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol3d = Chem.AddHs(mol)
        embed_ok = AllChem.EmbedMolecule(mol3d, randomSeed=42) == 0
        if embed_ok:
            AllChem.MMFFOptimizeMolecule(mol3d)
            mol_block = Chem.MolToMolBlock(mol3d)

            view = py3Dmol.view(width=320, height=320)
            view.addModel(mol_block, "mol")
            view.setStyle({"stick": {}})
            view.zoomTo()
            st_html(view._make_html(), height=340)
            st.caption("3D ligand structure (energy-minimized conformer) — not a docked pose.")
        else:
            st.info("Couldn't generate a 3D conformer for this molecule.")

    # --- SHAP panel (descriptor-only model, so it's human-readable) ---
    st.subheader("What drove this prediction")
    st.caption(
        "Computed on a descriptor-only model variant for interpretability — "
        "this explains direction/magnitude of chemical properties, not the fingerprint bits. "
        "SHAP reflects model behavior, not proven biological causation."
    )

    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X_desc)

    shap_df = pd.DataFrame(
        {
            "feature": DESCRIPTOR_COLS,
            "value": X_desc[0],
            "shap_value": shap_values[0],
        }
    ).sort_values("shap_value", key=abs, ascending=True)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#D85A30" if v < 0 else "#1D9E75" for v in shap_df["shap_value"]]
    ax.barh(shap_df["feature"], shap_df["shap_value"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on predicted pAffinity)")
    fig.tight_layout()
    st.pyplot(fig)

    with st.expander("Raw descriptor values"):
        st.dataframe(shap_df[["feature", "value", "shap_value"]].round(3), hide_index=True)

st.divider()
st.caption(
    "DockLens is a personal cheminformatics/ML project. Not for clinical, "
    "regulatory, or production use. Built on PDBbind + BindingDB data."
)
