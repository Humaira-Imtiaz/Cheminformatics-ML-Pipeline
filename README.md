# Automated Cheminformatics & Machine Learning Research Pipeline

An experimental workflow for cheminformatics, machine learning, and organic photovoltaic (OPV) materials research. The repository includes molecular descriptors, ML workflow templates, explainability examples, and a Streamlit interface for preparing periodic solid-state DFT calculations.

## Current Streamlit capability: periodic polymer / solid-state band gap

The main application is designed around a **3D periodic polymer crystal structure**, not an isolated SMILES molecule.

1. Upload a polymer crystal structure in CIF format.
2. Upload the element-matched Quantum ESPRESSO UPF pseudopotential files.
3. Select either a `vc-relax` geometry/cell relaxation or an SCF band-edge calculation, plus the plane-wave cutoffs and 3D k-point mesh.
4. Generate a downloadable package containing the periodic input and pseudopotentials.
5. Run the job using Quantum ESPRESSO `pw.x` on a workstation or HPC system. After `vc-relax`, upload its output to export the relaxed CIF, re-upload that CIF, and generate the final SCF input.
6. Upload the completed SCF `pw.x` output to extract the valence-band maximum (VBM), conduction-band minimum (CBM), and sampled-k-point fundamental gap:

`E_g = E_{CBM} - E_{VBM}`

The app prepares inputs, exports the relaxed CIF after a `vc-relax` job, and parses the SCF output; **it does not run Quantum ESPRESSO on Streamlit Community Cloud**. A valid periodic CIF and suitable pseudopotentials are required. The CIF should represent the intended 3D polymer crystal. Use the app's `vc-relax` stage first when geometry/cell relaxation is needed, then generate and run the final SCF calculation from the relaxed CIF.

The extracted gap is a periodic DFT result for the supplied structure and chosen functional, pseudopotentials, cutoffs, and k-point sampling. It is not an optical excitation gap. Converge the computational settings and validate against appropriate experimental or higher-level reference data before scientific interpretation. A coarse k-point mesh is only a starting point.

### Files

- `phase3_streamlit_webapp.py` — CIF/UPF upload, periodic DFT input preparation, and SCF output analysis.
- `solid_state_bandgap.py` — CIF validation, Quantum ESPRESSO SCF input generation, and VBM/CBM gap extraction.
- `quantum_calculations.py` — legacy isolated-molecule GFN2-xTB HOMO–LUMO calculation; this is not used as the solid-state band gap.

## Machine-learning workflow

The core pipeline expects a `training_data.csv` file with genuine, consistently defined labels:

```csv
SMILES,HOMO,LUMO,Bandgap
```

The model targets must be defined consistently. Do not use placeholder or randomly generated labels for scientific model evaluation. The repository does not currently include a validated experimental/periodic-DFT-labelled polymer training dataset or a validated trained model artifact for solid-state band-gap prediction. The periodic DFT workflow currently calculates a reference result for a supplied crystal structure; it does not claim an ML prediction.

### Repository components

- `cheminformatics_ml_pipeline.py` — molecular descriptors, conventional ML regressors, evaluation, and virtual-screening workflow.
- `generate_structures.py` — 2D molecular structure generation.
- `phase2_shap_explainability.py.txt` — SHAP demonstration; rename to `.py` and connect to a validated model and real data before interpreting its output scientifically.
- `phase3_gnn_pytorch.py` — graph-neural-network architecture template; a complete data conversion, training, validation, and evaluation workflow is still required.

## Installation

```bash
git clone https://github.com/Humaira-Imtiaz/Cheminformatics-ML-Pipeline.git
cd Cheminformatics-ML-Pipeline
python -m venv venv
```

Activate the environment and install Python dependencies:

**Windows**
```bash
venv\\Scripts\\activate
pip install -r requirements.txt
```

**Linux / macOS**
```bash
source venv/bin/activate
pip install -r requirements.txt
```

Quantum ESPRESSO is a separate system-level application and must be installed on the computer or HPC cluster used to run the generated input. The Python requirements file does not install the `pw.x` executable or supply licensed/third-party pseudopotential libraries.

## Run the Streamlit app

```bash
streamlit run phase3_streamlit_webapp.py
```

## Scientific limitations

- SMILES describes molecular connectivity; it does not uniquely define a polymer's 3D crystal packing.
- A bulk polymer band gap requires a periodic crystal model (or another explicitly defined periodic solid-state model).
- Results depend on crystal structure, exchange-correlation functional, pseudopotentials, plane-wave cutoffs, k-point sampling, and convergence.
- The current parser extracts the occupied/unoccupied band-edge values printed by Quantum ESPRESSO's SCF output. It does not independently construct a full band-structure plot or calculate an optical gap.
- The repository does not yet provide a validated ML model for predicting periodic solid-state polymer band gaps.
