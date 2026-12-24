"""GFN2-xTB HOMO/LUMO calculation for small molecules.

This is a semi-empirical quantum-chemical calculation, not a DFT calculation
and not an ML estimate. Energies are orbital eigenvalues from a GFN2-xTB
single-point calculation on an xTB-optimised 3D geometry.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from ase import Atoms
from ase.optimize import BFGS
from xtb.ase.calculator import XTB
from xtb.interface import Calculator, Param
from xtb.libxtb import VERBOSITY_MUTED

HARTREE_TO_EV = 27.211386245988
ANGSTROM_TO_BOHR = 1.8897261254578281


def calculate_gfn2xtb_gap(smiles: str, charge: int = 0, max_steps: int = 150):
    """Optimise a 3D conformer with GFN2-xTB and return orbital gap in eV."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("The supplied SMILES string is not valid.")

    mol = Chem.AddHs(mol)
    status = AllChem.EmbedMolecule(mol, randomSeed=42)
    if status != 0:
        raise RuntimeError("RDKit could not generate a 3D conformer for this structure.")

    # A molecular-mechanics pre-optimisation provides a sensible starting geometry.
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=300)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=300)

    conformer = mol.GetConformer()
    positions = np.asarray(conformer.GetPositions(), dtype=float)
    numbers = np.asarray([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=int)

    atoms = Atoms(numbers=numbers, positions=positions)
    atoms.calc = XTB(method="GFN2-xTB", charge=int(charge))
    optimiser = BFGS(atoms, logfile=None)
    converged = optimiser.run(fmax=0.05, steps=int(max_steps))
    if not converged:
        raise RuntimeError(
            "GFN2-xTB geometry optimisation did not converge within the step limit. "
            "Try a smaller molecule or increase the optimisation steps."
        )

    # xtb.interface uses Bohr for Cartesian coordinates.
    optimized_bohr = np.asarray(atoms.get_positions(), dtype=float) * ANGSTROM_TO_BOHR
    calculator = Calculator(
        Param.GFN2xTB, numbers, optimized_bohr, charge=int(charge)
    )
    calculator.set_verbosity(VERBOSITY_MUTED)
    result = calculator.singlepoint()

    eigenvalues = np.asarray(result.get_orbital_eigenvalues(), dtype=float)
    occupations = np.asarray(result.get_orbital_occupations(), dtype=float)
    occupied = np.where(occupations > 0.5)[0]
    virtual = np.where(occupations <= 0.5)[0]
    if len(occupied) == 0 or len(virtual) == 0:
        raise RuntimeError(
            "Could not identify both occupied and virtual orbitals for this charge state."
        )

    homo_h = float(eigenvalues[occupied[-1]])
    lumo_h = float(eigenvalues[virtual[0]])
    homo_ev = homo_h * HARTREE_TO_EV
    lumo_ev = lumo_h * HARTREE_TO_EV
    gap_ev = (lumo_h - homo_h) * HARTREE_TO_EV

    if not np.isfinite(gap_ev) or gap_ev <= 0:
        raise RuntimeError("The calculated orbital gap is not physically usable.")

    return {
        "method": "GFN2-xTB",
        "homo_ev": homo_ev,
        "lumo_ev": lumo_ev,
        "gap_ev": gap_ev,
        "total_energy_hartree": float(result.get_energy()),
        "atom_count": int(len(numbers)),
        "optimisation_converged": bool(converged),
        "note": (
            "Semi-empirical GFN2-xTB orbital-energy gap on an optimised isolated "
            "molecule. It is not a DFT result, an optical excitation energy, or "
            "a solid-state/polymer band gap."
        ),
    }
