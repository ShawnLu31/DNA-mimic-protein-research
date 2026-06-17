"""Extract basic protein features from PDB files.

Loads protein lists, computes residue counts, shell volumes, and labels.
Output: ../data/sheet/protein_basic_features.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from lib.utils import build_negative_residue_centers, get_selected_atom_coords, load_json, parse_pdb_atoms

# ── Paths & Config ────────────────────────────────────────────
DATASET_FOLDER = PROJECT_ROOT / "data" / "processed" / "monomer_structures_centroid"
OUTPUT_PATH = PROJECT_ROOT / "data" / "sheet" / "protein_basic_features.csv"


lists = load_json(str(PROJECT_ROOT / "assets" / "lists" / "protein_lists.json"))
negative_ids = set(lists.get("negative", []))
positive_ids = set(lists.get("positive", []))

config = load_json(str(PROJECT_ROOT / "assets" / "lists" / "atom_residue_config.json"))
negative_residues = config["negative_charged_residues"]["mode1"]
negative_pair_atoms = config["negative_atom_names"]["mode2"]
negative_extra_atoms = config["negative_atom_names"]["mode3"]
backbone_atoms = config["backbone_atoms"]["mode5"]
excluded_residues = config["excluded_residues"]["mode6"]

if __name__ == "__main__":
    # ── Collect protein IDs ───────────────────────────────────────
    all_file_names = os.listdir(str(DATASET_FOLDER))
    total_protein_ids = [fn[:-4] for fn in all_file_names if fn.endswith(".pdb")]
    # Keep all proteins (including unknown/background) for downstream screening.
    protein_ids = total_protein_ids

    # ── Feature computation ───────────────────────────────────────
    records = []
    for protein_id in protein_ids:
        atoms = parse_pdb_atoms(str(DATASET_FOLDER / f"{protein_id}.pdb"))

        neg_df = build_negative_residue_centers(
            atoms,
            negative_residues=negative_residues,
            pair_atom_names=negative_pair_atoms,
            extra_atom_names=negative_extra_atoms,
        )
        neg_coords = (
            neg_df[["center_x", "center_y", "center_z"]].to_numpy(float)
            if not neg_df.empty
            else np.zeros((0, 3))
        )

        ca_coords = get_selected_atom_coords(
            atoms,
            atom_names=backbone_atoms,
            excluded_residues=excluded_residues,
        )

        neg_radii = np.linalg.norm(neg_coords, axis=1) if len(neg_coords) else np.array([], dtype=float)
        ca_radii = np.linalg.norm(ca_coords, axis=1) if len(ca_coords) else np.array([], dtype=float)

        shell_outer_radius = float(neg_radii.max()) if len(neg_radii) else 0.0
        shell_inner_radius = float(neg_radii.min()) if len(neg_radii) else 0.0

        total_residue_count = int(len(ca_coords))
        effective_shell_residue_count = int(
            len(neg_coords) + np.sum((ca_radii >= shell_inner_radius) & (ca_radii <= shell_outer_radius))
        )
        outer_shell_residue_count = int(
            len(neg_coords) + np.sum(ca_radii <= shell_outer_radius)
        )
        mid_shell_residue_count = int(
            len(neg_coords) + np.sum((ca_radii > shell_inner_radius) & (ca_radii < shell_outer_radius))
        )

        shell_span = max(shell_outer_radius - shell_inner_radius, 0.0)
        effective_shell_volume = shell_outer_radius**3 if shell_span == 0.0 else shell_span**3

        records.append(
            {
                "protein_id": protein_id,
                "label_dna_mimic": (
                    1 if protein_id in positive_ids
                    else 0 if protein_id in negative_ids
                    else -1  # Use -1 for unknown/background proteins to distinguish from known negatives (0)
                ),
                "basic_total_residue_count": total_residue_count,
                "basic_negative_residue_count": int(len(neg_coords)),
                "basic_effective_shell_residue_count": effective_shell_residue_count,
                "basic_outer_shell_residue_count": outer_shell_residue_count,
                "basic_mid_shell_residue_count": mid_shell_residue_count,
                "basic_effective_shell_volume": effective_shell_volume,
                "basic_negative_residue_ratio": (len(neg_coords) / total_residue_count) if total_residue_count else 0.0,
                "basic_negative_shell_radius_min": shell_inner_radius,
                "basic_negative_shell_radius_max": shell_outer_radius,
            }
        )

    # ── Save ──────────────────────────────────────────────────────
    basic_df = pd.DataFrame(records).sort_values("protein_id").reset_index(drop=True)
    basic_df.to_csv(str(OUTPUT_PATH), index=False)

    print(f"Saved: {OUTPUT_PATH}")
