import streamlit as st
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw

from quantum_calculations import calculate_gfn2xtb_gap

st.set_page_config(page_title="OPV Discovery UI", layout="centered")
st.title("🧪 Cheminformatics OPV Discovery App")
st.write(
    "Explore molecular structures, calculate RDKit descriptors, and estimate "
    "molecular orbital energies using the GFN2-xTB quantum-chemical method."
)

user_smiles = st.text_input("Enter SMILES string:", "c1ccsc1")
charge = st.number_input("Molecular charge", min_value=-3, max_value=3, value=0, step=1)

if st.button("Analyze Molecule"):
    mol = Chem.MolFromSmiles(user_smiles.strip())
    if mol:
        st.success("Valid SMILES! Structure generated.")
        img = Draw.MolToImage(mol, size=(350, 350))
        st.image(img, caption=f"2D structure of {user_smiles}", width=350)

        st.subheader("Molecular descriptors")
        features = {
            "Molecular Weight (Da)": Descriptors.ExactMolWt(mol),
            "LogP (hydrophobicity)": Descriptors.MolLogP(mol),
            "Topological Polar Surface Area (Å²)": Descriptors.TPSA(mol),
            "H-bond donors": Descriptors.NumHDonors(mol),
            "H-bond acceptors": Descriptors.NumHAcceptors(mol),
            "Aromatic rings": Descriptors.NumAromaticRings(mol),
            "Rotatable bonds": Descriptors.NumRotatableBonds(mol),
        }
        st.table(pd.DataFrame(features.items(), columns=["Descriptor", "Value"]))

        heavy_atoms = mol.GetNumHeavyAtoms()
        if heavy_atoms > 80:
            st.warning(
                "The quantum-chemical calculation is limited to molecules with "
                "80 or fewer heavy atoms in this public demo. Descriptor analysis "
                "is still available."
            )
        else:
            st.subheader("Quantum-chemical orbital calculation")
            st.caption(
                "GFN2-xTB geometry optimisation followed by an orbital-energy "
                "calculation. This may take some time."
            )
            try:
                with st.spinner("Generating 3D geometry and running GFN2-xTB..."):
                    result = calculate_gfn2xtb_gap(user_smiles.strip(), charge=int(charge))

                c1, c2, c3 = st.columns(3)
                c1.metric("HOMO", f"{result['homo_ev']:.4f} eV")
                c2.metric("LUMO", f"{result['lumo_ev']:.4f} eV")
                c3.metric("HOMO–LUMO gap", f"{result['gap_ev']:.4f} eV")
                st.write(f"**Method:** {result['method']}")
                st.write(f"**Total electronic energy:** {result['total_energy_hartree']:.8f} Hartree")
                st.write(f"**Atoms including hydrogens:** {result['atom_count']}")
                st.info(result["note"])
            except ImportError as exc:
                st.error(
                    "The GFN2-xTB calculation engine is not available in this "
                    "deployment. Check that xtb and ASE installed successfully."
                )
                st.exception(exc)
            except Exception as exc:
                st.error("The quantum-chemical calculation could not be completed.")
                st.exception(exc)
    else:
        st.error("Invalid SMILES. Please enter a valid chemical string.")
