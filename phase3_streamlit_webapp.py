import io
import re
import zipfile

import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw

from solid_state_bandgap import (
    build_qe_scf_input,
    extract_qe_solid_state_gap,
    export_relaxed_cif,
    read_periodic_cif,
)

st.set_page_config(page_title="Polymer Solid-State Band Gap", layout="wide")
st.title("🧪 Polymer / Solid-State Band-Gap Workflow")
st.write(
    "Prepare a periodic polymer-crystal DFT calculation with Quantum ESPRESSO, "
    "then extract the solid-state band gap from its completed SCF output."
)

st.info(
    "A solid-state band gap requires a periodic 3D crystal structure (CIF) and "
    "element-matched UPF pseudopotentials. SMILES alone is not enough to define "
    "polymer packing or a bulk solid."
)

st.header("1. Upload the periodic polymer crystal")
cif_file = st.file_uploader("Upload polymer crystal structure (.cif)", type=["cif"])
upf_files = st.file_uploader(
    "Upload the UPF pseudopotential files required for every element in the CIF",
    type=["upf", "UPF"],
    accept_multiple_files=True,
)

atoms = None
if cif_file is not None:
    try:
        atoms = read_periodic_cif(cif_file.getvalue())
        symbols = sorted(set(atoms.get_chemical_symbols()))
        st.success(
            f"Periodic structure loaded: {len(atoms)} atoms; "
            f"elements: {', '.join(symbols)}."
        )
        st.write("**Unit-cell lengths (Å):**", [round(x, 4) for x in atoms.cell.lengths()])
        st.write("**Unit-cell angles (°):**", [round(x, 3) for x in atoms.cell.angles()])
        st.write("**Cell volume (Å³):**", round(float(atoms.get_volume()), 3))
    except Exception as exc:
        st.error("Could not read a valid 3D periodic CIF structure.")
        st.exception(exc)
        atoms = None

if atoms is not None:
    st.header("2. Prepare periodic DFT input")
    upf_by_name = {f.name: f for f in (upf_files or [])}
    elements = sorted(set(atoms.get_chemical_symbols()))
    if not upf_by_name:
        st.warning("Upload the UPF files before generating the Quantum ESPRESSO input.")

    selected_pseudos = {}
    for element in elements:
        matching = [
            name for name in upf_by_name
            if re.match(r"^" + re.escape(element) + r"(?:[._-]|$)", name, re.IGNORECASE)
        ]
        options = sorted(upf_by_name.keys())
        if matching:
            default_index = options.index(matching[0])
        else:
            default_index = 0
        if options:
            selected_pseudos[element] = st.selectbox(
                f"UPF pseudopotential for {element}",
                options,
                index=default_index,
                key=f"pseudo_{element}",
            )

    calculation_stage = st.radio(
        "Calculation stage",
        ["SCF band-edge calculation (structure already relaxed)", "VC-relax (relax unit cell first)"],
        horizontal=True,
    )
    calculation = "vc-relax" if calculation_stage.startswith("VC-relax") else "scf"

    c1, c2, c3 = st.columns(3)
    ecutwfc = c1.number_input("Wavefunction cutoff (Ry)", min_value=20.0, max_value=200.0, value=60.0, step=5.0)
    ecutrho = c2.number_input("Charge-density cutoff (Ry)", min_value=80.0, max_value=1600.0, value=480.0, step=20.0)
    kx = c3.number_input("k-points along a", min_value=1, max_value=12, value=2, step=1)
    c4, c5 = st.columns(2)
    ky = c4.number_input("k-points along b", min_value=1, max_value=12, value=2, step=1)
    kz = c5.number_input("k-points along c", min_value=1, max_value=12, value=2, step=1)

    if st.button("Generate Quantum ESPRESSO input package", type="primary"):
        if len(selected_pseudos) != len(elements):
            st.error("A UPF pseudopotential must be selected for every element.")
        else:
            try:
                pseudo_names = {
                    element: upf_by_name[selected_name].name
                    for element, selected_name in selected_pseudos.items()
                }
                qe_input = build_qe_scf_input(
                    atoms,
                    pseudo_names,
                    ecutwfc=float(ecutwfc),
                    ecutrho=float(ecutrho),
                    kpoints=(int(kx), int(ky), int(kz)),
                    calculation=calculation,
                )
                stage_file = "polymer_solid.vc-relax.in" if calculation == "vc-relax" else "polymer_solid.scf.in"
                package = io.BytesIO()
                with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr(stage_file, qe_input)
                    for element, selected_name in selected_pseudos.items():
                        archive.writestr(
                            "pseudo/" + upf_by_name[selected_name].name,
                            upf_by_name[selected_name].getvalue(),
                        )
                    archive.writestr(
                        "README.txt",
                        "Run with Quantum ESPRESSO installed: "
                        f"pw.x -in {stage_file} > {stage_file}.out\n"
                        "For vc-relax, upload the resulting output to the app's relaxed-CIF "
                        "exporter, then re-upload that relaxed CIF and generate an SCF input. "
                        "For SCF, use a previously relaxed crystal structure. "
                        "Check pseudopotential suitability, cutoffs, and k-point convergence.\n",
                    )
                st.session_state["qe_package_bytes"] = package.getvalue()
                st.session_state["qe_input_preview"] = qe_input
                st.session_state["qe_package_name"] = "polymer_solid_qe_package.zip"
                st.warning(
                    "This hosted app prepares the periodic DFT job; it does not "
                    "execute Quantum ESPRESSO on the Streamlit server. Run the "
                    "downloaded package on a machine/HPC system with pw.x installed. "
                    + ("After vc-relax, export and re-upload the relaxed CIF before the final SCF step."
                       if calculation == "vc-relax" else
                       "Use this SCF stage only with a suitably relaxed 3D crystal structure.")
                )
            except Exception as exc:
                st.error("Could not generate the periodic DFT input.")
                st.exception(exc)

    if "qe_package_bytes" in st.session_state:
        st.download_button(
            "Download QE input + pseudopotentials (.zip)",
            data=st.session_state["qe_package_bytes"],
            file_name=st.session_state.get("qe_package_name", "polymer_solid_qe_package.zip"),
            mime="application/zip",
        )
        st.code(st.session_state["qe_input_preview"], language="text")


st.divider()
st.header("3. Export the relaxed structure after a VC-relax job")
st.write(
    "If you ran the VC-relax stage, upload its completed pw.x output here. "
    "The app will export the final periodic structure as a CIF. Re-upload that "
    "CIF above and generate the SCF input for the band-gap calculation."
)
relax_output = st.file_uploader(
    "Upload completed VC-relax output (.out or .txt)",
    type=["out", "txt"],
    key="relax_output",
)
if relax_output is not None and st.button("Export relaxed crystal as CIF"):
    try:
        st.session_state["relaxed_cif_bytes"] = export_relaxed_cif(relax_output.getvalue())
    except Exception as exc:
        st.error("Could not extract a final relaxed structure from this Quantum ESPRESSO output.")
        st.exception(exc)
if "relaxed_cif_bytes" in st.session_state:
    st.download_button(
        "Download relaxed polymer crystal (.cif)",
        data=st.session_state["relaxed_cif_bytes"],
        file_name="polymer_solid_relaxed.cif",
        mime="chemical/x-cif",
    )

st.divider()
st.header("4. Extract the solid-state band gap from Quantum ESPRESSO")
st.write(
    "After running the SCF calculation, upload the complete pw.x output file "
    "(polymer_solid.scf.out). The app will extract the occupied and unoccupied "
    "band edges reported by Quantum ESPRESSO."
)
qe_output = st.file_uploader(
    "Upload completed Quantum ESPRESSO pw.x output (.out or .txt)",
    type=["out", "txt"],
    key="qe_output",
)
if qe_output is not None and st.button("Extract periodic DFT band gap"):
    try:
        parsed = extract_qe_solid_state_gap(qe_output.getvalue().decode("utf-8", errors="replace"))
        a, b, c = st.columns(3)
        a.metric("VBM", f"{parsed['vbm_ev']:.4f} eV")
        b.metric("CBM", f"{parsed['cbm_ev']:.4f} eV")
        c.metric("Solid-state band gap", f"{parsed['gap_ev']:.4f} eV")
        st.write(f"**Method:** {parsed['method']}")
        st.write(f"**Definition:** {parsed['definition']}")
        st.write(f"**SCF convergence message found:** {'Yes' if parsed['scf_converged'] else 'No'}")
        if parsed["is_metallic_or_zero_gap"]:
            st.warning("The parsed band-edge gap is approximately zero; this may indicate metallic/zero-gap behaviour.")
        if not parsed["scf_converged"]:
            st.warning("The output does not contain the usual SCF convergence confirmation. Do not treat this result as final.")
        st.info(parsed["note"])
    except Exception as exc:
        st.error("Could not extract a valid solid-state band gap from this output.")
        st.exception(exc)

st.divider()
with st.expander("Optional: molecular SMILES descriptors"):
    st.caption(
        "This section calculates molecular descriptors only. It does not calculate "
        "a polymer or solid-state band gap."
    )
    user_smiles = st.text_input("Enter molecular SMILES:", "c1ccsc1")
    if st.button("Analyze isolated molecule"):
        mol = Chem.MolFromSmiles(user_smiles.strip())
        if mol is None:
            st.error("Invalid SMILES.")
        else:
            st.image(Draw.MolToImage(mol, size=(300, 300)), width=300)
            features = {
                "Molecular weight (Da)": Descriptors.ExactMolWt(mol),
                "LogP": Descriptors.MolLogP(mol),
                "TPSA (Å²)": Descriptors.TPSA(mol),
                "H-bond donors": Descriptors.NumHDonors(mol),
                "H-bond acceptors": Descriptors.NumHAcceptors(mol),
                "Aromatic rings": Descriptors.NumAromaticRings(mol),
                "Rotatable bonds": Descriptors.NumRotatableBonds(mol),
            }
            st.table(pd.DataFrame(features.items(), columns=["Descriptor", "Value"]))
            st.caption("These descriptors describe the isolated molecular graph; they are not bulk-material electronic properties.")
