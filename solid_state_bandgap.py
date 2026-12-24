"""Periodic solid-state band-gap workflow for polymer crystal structures.

This module prepares Quantum ESPRESSO plane-wave DFT inputs from a periodic CIF
structure and extracts the occupied/unoccupied band-edge gap reported by pw.x.
It does not substitute an isolated-molecule HOMO-LUMO calculation for a solid-state gap.
"""
from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

from ase.data import atomic_masses, atomic_numbers
from ase.io import read, write


def read_periodic_cif(cif_bytes: bytes):
    """Read a CIF and require a valid 3D periodic cell."""
    if not cif_bytes:
        raise ValueError("The CIF file is empty.")
    atoms = read(BytesIO(cif_bytes), format="cif")
    if len(atoms) == 0:
        raise ValueError("No atoms were found in the CIF structure.")
    if atoms.cell.rank < 3 or atoms.get_volume() <= 1.0e-6:
        raise ValueError("A valid 3D periodic unit cell is required.")
    atoms.set_pbc((True, True, True))
    return atoms


def build_qe_scf_input(atoms, pseudopotentials: dict[str, str],
                       ecutwfc: float = 60.0, ecutrho: float = 480.0,
                       kpoints: tuple[int, int, int] = (2, 2, 2),
                       calculation: str = "scf") -> str:
    """Create a Quantum ESPRESSO SCF or VC-relax input for a periodic CIF."""
    if calculation not in {"scf", "vc-relax"}:
        raise ValueError("Calculation must be 'scf' or 'vc-relax'.")
    if not all(isinstance(k, int) and k >= 1 for k in kpoints):
        raise ValueError("All three k-point grid values must be positive integers.")
    if ecutwfc <= 0 or ecutrho <= 0:
        raise ValueError("Plane-wave cutoffs must be positive.")
    symbols = sorted(set(atoms.get_chemical_symbols()))
    missing = [symbol for symbol in symbols if symbol not in pseudopotentials]
    if missing:
        raise ValueError("Missing UPF pseudopotential(s) for: " + ", ".join(missing))

    lines = [
        "&CONTROL",
        f" calculation = '{calculation}',",
        " prefix = 'polymer_solid',",
        " pseudo_dir = './pseudo/',",
        " outdir = './tmp/',",
        " verbosity = 'high',",
        " tstress = .true.,",
        " tprnfor = .true.,",
        "/",
        "&SYSTEM",
        " ibrav = 0,",
        f" nat = {len(atoms)},",
        f" ntyp = {len(symbols)},",
        f" ecutwfc = {float(ecutwfc):.2f},",
        f" ecutrho = {float(ecutrho):.2f},",
        " occupations = 'fixed',",
        "/",
        "&ELECTRONS",
        " conv_thr = 1.0d-8,",
        " mixing_beta = 0.3,",
        "/",
        "",
        "ATOMIC_SPECIES",
    ]
    for symbol in symbols:
        mass = float(atomic_masses[atomic_numbers[symbol]])
        lines.append(f"{symbol} {mass:.6f} {Path(pseudopotentials[symbol]).name}")
    lines.extend(["", "CELL_PARAMETERS angstrom"])
    for vector in atoms.cell.array:
        lines.append(" ".join(f"{float(value):.10f}" for value in vector))
    lines.extend(["", "ATOMIC_POSITIONS crystal"])
    scaled = atoms.get_scaled_positions(wrap=True)
    for symbol, xyz in zip(atoms.get_chemical_symbols(), scaled):
        lines.append(symbol + " " + " ".join(f"{float(value):.10f}" for value in xyz))
    if calculation == "vc-relax":
        lines.extend([
            "",
            "&IONS",
            " ion_dynamics = 'bfgs',",
            "/",
            "&CELL",
            " cell_dynamics = 'bfgs',",
            " press = 0.0,",
            " cell_dofree = 'all',",
            "/",
        ])
    lines.extend([
        "",
        "K_POINTS automatic",
        f"{kpoints[0]} {kpoints[1]} {kpoints[2]} 0 0 0",
        "",
    ])
    return "\n".join(lines)



def export_relaxed_cif(qe_output_bytes: bytes) -> bytes:
    """Convert the final structure in a Quantum ESPRESSO vc-relax output to CIF."""
    if not qe_output_bytes:
        raise ValueError("The Quantum ESPRESSO output file is empty.")
    atoms = read(BytesIO(qe_output_bytes), format="espresso-out", index=-1)
    if len(atoms) == 0 or atoms.cell.rank < 3 or atoms.get_volume() <= 1.0e-6:
        raise ValueError("No valid relaxed 3D periodic structure was found in this output.")
    atoms.set_pbc((True, True, True))
    buffer = BytesIO()
    write(buffer, atoms, format="cif")
    return buffer.getvalue()


def extract_qe_solid_state_gap(output_text: str) -> dict:
    """Extract the global occupied/unoccupied edge gap printed by pw.x."""
    patterns = [
        r"highest\s+occupied,\s*lowest\s+unoccupied\s+level\s*\(ev\)\s*:\s*"
        r"([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)\s+"
        r"([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)",
        r"highest\s+occupied,\s*lowest\s+occupied\s+level\s*\(ev\)\s*:\s*"
        r"([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)\s+"
        r"([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)",
    ]
    match = None
    for pattern in patterns:
        matches = list(re.finditer(pattern, output_text, flags=re.IGNORECASE))
        if matches:
            match = matches[-1]
            break
    if match is None:
        raise ValueError(
            "Quantum ESPRESSO did not report both occupied and unoccupied band edges. "
            "Check that this is a completed insulating SCF calculation using "
            "occupations='fixed', and inspect the pw.x output for convergence."
        )
    vbm, cbm = float(match.group(1)), float(match.group(2))
    gap = cbm - vbm
    if gap < -1.0e-6:
        raise ValueError("The parsed conduction edge is below the valence edge; "
                         "the output may describe a metal or an unsupported format.")
    converged = "convergence has been achieved" in output_text.lower()
    return {
        "vbm_ev": vbm,
        "cbm_ev": cbm,
        "gap_ev": max(0.0, gap),
        "is_metallic_or_zero_gap": gap <= 1.0e-6,
        "scf_converged": converged,
        "method": "Periodic plane-wave DFT (Quantum ESPRESSO pw.x)",
        "definition": "Sampled-k-point fundamental gap = CBM - VBM",
        "note": (
            "This value is extracted from the periodic DFT SCF output and depends "
            "on the exchange-correlation functional, pseudopotentials, cutoffs, "
            "k-point sampling, and crystal structure. It is not an optical gap. "
            "Converge these settings and compare with suitable experimental data."
        ),
    }
