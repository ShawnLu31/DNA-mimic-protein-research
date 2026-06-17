"""Preprocess raw PDB structure files.

Steps:
  1. Extract dimer structures from original_pdb.zip → data/raw/dimer_structures/
  2. Center each structure at its atomic centroid
  3. Save monomer/centroid structures to data/processed/monomer_structures_centroid/
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser, PDBIO, Select
from Bio.PDB.Polypeptide import is_aa

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_EXTRACT_FOLDER = PROJECT_ROOT / "data" / "raw" / "dimer_structures"
PROCESSED_FOLDER = PROJECT_ROOT / "data" / "processed" / "monomer_structures_centroid"

# For some PDBs with multiple chains, we prefer a specific chain based on manual inspection.
PREFERRED_CHAIN = {
    "DMP19_18": "A",
    "ICP11": "A",
    "MFPA": "B",
    "p56": "B",
    "GAM": "A",
}

class ChainSelect(Select):
    def __init__(self, chain_id: str):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id


def count_standard_residues(chain) -> int:
    return sum(
        1
        for residue in chain
        if is_aa(residue, standard=True)
    )

def choose_representative_chain(structure, pdb_id: str):
    model = next(structure.get_models())

    chains = list(model.get_chains())
    if not chains:
        raise ValueError(f"No chains found in {pdb_id}")

    # if PDB ID is in preferred list, select that chain
    if pdb_id in PREFERRED_CHAIN:
        chain_id = PREFERRED_CHAIN[pdb_id]
        if chain_id in model:
            return model[chain_id]
        raise ValueError(f"{pdb_id}: preferred chain {chain_id} not found")

    # otherwise, choose the chain with the most standard amino acid residues
    chains = sorted(
        chains,
        key=lambda c: count_standard_residues(c),
        reverse=True
    )

    return chains[0]


def center_structure(structure):
    atom_coords = np.array([atom.coord for atom in structure.get_atoms()])

    if len(atom_coords) == 0:
        return structure

    centroid = atom_coords.mean(axis=0)

    for atom in structure.get_atoms():
        atom.coord = atom.coord - centroid

    return structure


def process_all_pdb(input_dir: Path, output_dir: Path, use_preferred_chain: bool = True) -> None:
    parser = PDBParser(QUIET=True)
    count = 0

    for fname in os.listdir(str(input_dir)):
        if not fname.endswith(".pdb"):
            continue

        pdb_id = fname[:-4]
        structure = parser.get_structure(pdb_id, str(input_dir / fname))

        # Use Select to save a single chain or entire structure
        io = PDBIO()
        centered = center_structure(structure)
        io.set_structure(centered)

        output_path = output_dir / fname
        if use_preferred_chain:
            # Select specific chain
            selected_chain = choose_representative_chain(structure, pdb_id)
            selected_chain_id = selected_chain.id
            io.save(str(output_path), ChainSelect(selected_chain_id))
        else:
            # Save entire structure without chain selection
            io.save(str(output_path))

        count += 1
        # residue_count = count_standard_residues(selected_chain)

        # print(
        #     f"{pdb_id}: selected chain {selected_chain_id}, "
        #     f"residues={residue_count}"
        # )

        
    print(f"Processed {count} PDB files.")


if __name__ == "__main__":
    PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)
    process_all_pdb(RAW_EXTRACT_FOLDER, PROCESSED_FOLDER, use_preferred_chain=True)
    print(f"Done. Processed structures saved to {PROCESSED_FOLDER}")
