# Automated Cheminformatics & Machine Learning Research Pipeline 🧪💻

An experimental, multi-phase workflow for cheminformatics, molecular-property modelling, and organic photovoltaic (OPV) material exploration. The repository brings together RDKit-based molecular features, conventional machine learning, explainability examples, a Streamlit interface, and a graph-neural-network architecture template.

> **Important:** This repository contains the workflow and model code, but it does not include a validated experimental/DFT-labelled training dataset. Meaningful HOMO, LUMO, and band-gap models require your own labelled data. The web app currently validates SMILES, draws structures, and displays molecular descriptors; it does not yet provide trained-model property predictions.

## 🚀 Repository structure

### Phase 1 — Cheminformatics and machine learning

- **`cheminformatics_ml_pipeline.py`** — Validates and canonicalizes SMILES, calculates RDKit molecular descriptors and Morgan fingerprints, trains Random Forest and XGBoost regressors for available HOMO/LUMO/band-gap targets, evaluates held-out predictions using R², RMSE, and MAE, and performs model-based virtual screening.
- **`generate_structures.py`** — Generates 2D molecular structure images from SMILES input.

The core pipeline expects a `training_data.csv` file in the repository directory with these columns:

```csv
SMILES,HOMO,LUMO,Bandgap
```

Each target column must contain genuine, consistently defined values. Do not use placeholder or randomly generated labels for scientific model evaluation. The pipeline skips rows with invalid SMILES and handles missing target values separately for each property.

### Phase 2 — Explainable AI (XAI)

- **`phase2_shap_explainability.py.txt`** — SHAP demonstration/script file. It must be renamed to `phase2_shap_explainability.py` before running it with Python. Treat its current output as a demonstration unless it is connected to the trained model and real dataset; it should not be interpreted as scientific evidence about feature importance in a validated OPV model.

### Phase 3 — Interactive application and graph learning

- **`phase3_streamlit_webapp.py`** — Streamlit interface for SMILES input, molecular validation, 2D structure visualization, and basic molecular descriptors (molecular weight, LogP, and TPSA). Trained-model property prediction is not implemented yet.
- **`phase3_gnn_pytorch.py`** — PyTorch Geometric GCN architecture template. It defines a graph-based model concept (atoms as nodes and bonds as edges); a complete data conversion, training, validation, and evaluation workflow is still required before it can be used for predictions.

## 🛠️ Installation

Clone the repository:

```bash
git clone https://github.com/Humaira-Imtiaz/Cheminformatics-ML-Pipeline.git
cd Cheminformatics-ML-Pipeline
```

Create and activate a virtual environment:

**Windows**
```bash
python -m venv venv
venv\\Scripts\\activate
```

**Linux / macOS**
```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

If PyTorch Geometric installation fails, install the PyTorch/PyG packages using the official instructions matching your installed Python, PyTorch, and CUDA versions.

## 🖥️ Usage

Run the core machine-learning pipeline (after adding `training_data.csv`):

```bash
python cheminformatics_ml_pipeline.py
```

Generate 2D molecular structures:

```bash
python generate_structures.py
```

Launch the Streamlit interface:

```bash
streamlit run phase3_streamlit_webapp.py
```

The SHAP file currently has a `.py.txt` extension. After renaming it to `phase2_shap_explainability.py`, inspect its inputs and connect it to the actual trained model before treating its plots as model explanations.

## 📊 Outputs

Depending on the input data and which scripts are run, outputs may include:

- Model evaluation metrics (R², RMSE, and MAE) for trained targets.
- Actual-versus-predicted and residual plots, plus feature-importance visualizations from the core pipeline.
- 2D molecular structure images.
- SHAP demonstration plots from the explainability script, subject to the limitations above.
- An interactive Streamlit view of molecular structures and descriptors.

## 🔬 Scope

The project is intended as a developing research workflow for computational chemistry and materials-science exploration. Results should be validated against suitable experimental or quantum-chemical reference data before being used to draw scientific conclusions or guide material selection.


## Quantum-chemical HOMO-LUMO calculation

The Streamlit interface now includes an optional GFN2-xTB workflow. It generates a 3D conformer from the submitted SMILES, performs an MMFF/UFF starting-geometry relaxation, optimises the geometry with GFN2-xTB, and obtains orbital eigenvalues from a GFN2-xTB single-point calculation. The reported molecular orbital gap is calculated as:

`E_gap = E_LUMO - E_HOMO`

This is a semi-empirical quantum-chemical molecular orbital gap for an isolated molecule. It is **not** a DFT result, optical excitation energy, or periodic/solid-state band gap. Results should be treated as method-dependent estimates and validated against higher-level calculations or experimental data before scientific use. The public demo limits calculations to molecules with at most 80 heavy atoms.

The deployment is configured for Python 3.11 because the published xTB 22.1 wheel is built for CPython 3.11 on Linux x86-64. If the hosted app has not rebuilt yet, wait for dependency installation to finish before testing.
