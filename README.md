# DockLens

![DockLens demo](https://raw.githubusercontent.com/sanchitk866-glitch/Docklens/main/demo.gif)

Live url - https://docklens-bioedge.streamlit.app/
A ligand-based surrogate model for binding affinity screening. Paste a SMILES
string, pick a target (CDK2, AChE, or DPP-4), and get a predicted binding
affinity in seconds — along with a SHAP explanation and a 3D view of the
molecule.

> This is a personal/learning project exploring ligand-based binding affinity
> prediction. It is **not a validated tool** and is **not for clinical,
> regulatory, or production use**. Predictions are a screening-stage signal,
> not a replacement for docking or wet-lab validation.

## Folder structure

```
docklens_app/
├── app.py              # Streamlit app
├── featurize.py         # Feature extraction (must match training pipeline exactly)
├── requirements.txt
├── README.md
└── models/               # <-- you need to add this (see below)
    ├── cdk2_rf_final.pkl
    ├── ache_xgb_final.pkl
    ├── dpp4_xgb_final.pkl
    ├── cdk2_descriptor_shap.pkl
    ├── ache_descriptor_shap.pkl
    ├── dpp4_descriptor_shap.pkl
    └── feature_metadata.pkl
```

## 1. Get your models into this folder

Your Week 3/4 notebook already saved these files to a `models/` folder
(likely under `/content/drive/MyDrive/PDBbind_Project/models/` in Colab).
Download that `models/` folder from Google Drive and place it next to
`app.py` here, keeping the exact filenames above.

## 2. Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`.

## 3. Deploy (free)

**Hugging Face Spaces (recommended — handles RDKit/XGBoost deps well):**
1. Create a new Space → SDK: Streamlit
2. Upload `app.py`, `featurize.py`, `requirements.txt`, and the `models/` folder
3. Space builds automatically and gives you a public URL

**Streamlit Community Cloud:**
1. Push this folder (including `models/`) to a public GitHub repo
2. Go to share.streamlit.io → New app → point at `app.py`
3. Deploys automatically

## Why featurize.py matters

The app must generate features for a new SMILES string in **exactly** the
same way Week 2 generated them for training — same 13 descriptors in the
same order, same Morgan fingerprint settings (radius 2, 2048 bits), same
concatenation order (`[descriptors, fingerprint]`). `featurize.py` mirrors
that pipeline directly from `week2_featurization.ipynb` so predictions are
valid. If you change anything in the training featurization later, update
this file to match.

## Notes on the 3D view

The app shows an energy-minimized 3D conformer of the ligand (RDKit
`EmbedMolecule` + MMFF optimization) — this is **not a docked pose**. If you
later want a real docked pose (e.g. via AutoDock Vina against a reference
structure), that's a good v2 addition — just make sure the label in the UI
changes accordingly so it isn't misleading.
