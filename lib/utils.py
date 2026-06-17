import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.PDB.Atom import Atom

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def parse_pdb_atoms(pdb_path: str | Path) -> list[Atom]:
    parser = PDBParser(PERMISSIVE=True, QUIET=True)
    pdb_path = Path(pdb_path)
    structure = parser.get_structure(pdb_path.stem, str(pdb_path))
    return list(structure.get_atoms())


def build_negative_residue_centers(
    atoms: Iterable[Atom],
    negative_residues: Sequence[str],
    pair_atom_names: Sequence[str],
    extra_atom_names: Sequence[str] = (),
) -> pd.DataFrame:
    negative_residue_set = set(negative_residues)
    target_atom_names = set(pair_atom_names) | set(extra_atom_names)

    residue_map: dict[tuple[str, str, str], dict[str, object]] = {}

    for atom in atoms:
        residue = atom.get_parent()
        chain = residue.get_parent()

        residue_name = str(residue.get_resname())
        if residue_name not in negative_residue_set:
            continue
        atom_name = str(atom.get_name())
        if atom_name not in target_atom_names:
            continue

        residue_id = residue.get_id()
        residue_seq = str(residue_id[1])
        insertion_code = str(residue_id[2]).strip()
        if insertion_code:
            residue_seq = f"{residue_seq}{insertion_code}"

        chain_id = str(chain.id)
        key = (chain_id, residue_seq, residue_name)
        residue_map.setdefault(
            key,
            {
                "chain_id": chain_id,
                "residue_seq": residue_seq,
                "residue_name": residue_name,
                "atom_names": [],
                "coords": [],
            },
        )
        residue_map[key]["atom_names"].append(atom_name)
        residue_map[key]["coords"].append(atom.get_coord().astype(float).tolist())

    rows = []
    for values in residue_map.values():
        coords = np.asarray(values["coords"], dtype=float)
        if coords.size == 0:
            continue

        center = coords.mean(axis=0)
        rows.append(
            {
                "chain_id": values["chain_id"],
                "residue_seq": values["residue_seq"],
                "residue_name": values["residue_name"],
                "residue_atom_names": ",".join(sorted(set(values["atom_names"]))),
                "center_x": center[0],
                "center_y": center[1],
                "center_z": center[2],
            }
        )

    return pd.DataFrame(rows)

def get_selected_atom_coords(
    atoms: Iterable[Atom],
    atom_names: Sequence[str],
    excluded_residues: Sequence[str] = (),
) -> np.ndarray:
    atom_name_set = set(atom_names)
    excluded_residue_set = set(excluded_residues)

    coords = []
    for atom in atoms:
        residue = atom.get_parent()
        residue_name = str(residue.get_resname())
        atom_name = str(atom.get_name())

        if atom_name not in atom_name_set:
            continue
        if residue_name in excluded_residue_set:
            continue

        coords.append(atom.get_coord().astype(float).tolist())

    if not coords:
        return np.zeros((0, 3), dtype=float)
    return np.asarray(coords, dtype=float)
