from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
import pandas as pd

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from lib.utils import build_negative_residue_centers, parse_pdb_atoms


ACIDIC_RESIDUES = {"ASP", "GLU"}
ACIDIC_PAIR_ATOMS = ("OD1", "OD2", "OE1", "OE2")


def extract_residue_info(
    pdb_path: str | Path,
    chain_id: str | None = None,
) -> tuple[list[tuple[str, str, str]], list[dict[str, str]], np.ndarray]:
    """
    Return:
    - all residues (only standard ATOM residues with CA)
    - acidic residue metadata list
    - acidic coordinate array with shape (N, 3)
    """
    def residue_seq_with_insertion(residue) -> str:
        residue_id = residue.get_id()
        residue_seq = str(residue_id[1])
        insertion_code = str(residue_id[2]).strip()
        if insertion_code:
            return f"{residue_seq}{insertion_code}"
        return residue_seq

    atoms = parse_pdb_atoms(pdb_path)
    filtered_atoms = [
        atom
        for atom in atoms
        if atom.get_parent().get_id()[0] == " "
        and (chain_id is None or str(atom.get_parent().get_parent().id) == chain_id)
    ]

    # Use the same center logic as other feature scripts: mean of selected acidic atoms.
    center_df = build_negative_residue_centers(
        filtered_atoms,
        negative_residues=sorted(ACIDIC_RESIDUES),
        pair_atom_names=ACIDIC_PAIR_ATOMS,
        extra_atom_names=(),
    )

    center_map: dict[tuple[str, str, str], np.ndarray] = {}
    for row in center_df.to_dict("records"):
        key = (str(row["chain_id"]), str(row["residue_seq"]), str(row["residue_name"]))
        center_map[key] = np.asarray(
            [row["center_x"], row["center_y"], row["center_z"]],
            dtype=float,
        )

    ca_map: dict[tuple[str, str, str], np.ndarray] = {}
    for atom in filtered_atoms:
        if atom.get_name() != "CA":
            continue
        residue = atom.get_parent()
        chain = residue.get_parent()
        key = (
            str(chain.id),
            residue_seq_with_insertion(residue),
            str(residue.get_resname()),
        )
        ca_map[key] = np.asarray(atom.get_coord(), dtype=float)

    residues = sorted(ca_map.keys())

    acidic_residues: list[dict[str, str]] = []
    acidic_coords: list[np.ndarray] = []
    for chain, res_seq, res_name in residues:
        if res_name not in ACIDIC_RESIDUES:
            continue

        key = (chain, res_seq, res_name)
        coord = center_map.get(key)
        if coord is None:
            # Keep compatibility with prior behavior when side-chain acidic atoms are absent.
            coord = ca_map.get(key)
        if coord is None:
            continue

        acidic_residues.append(
            {
                "chain_id": chain,
                "residue_seq": res_seq,
                "residue_name": res_name,
            }
        )
        acidic_coords.append(coord)

    if acidic_coords:
        coord_array = np.asarray(acidic_coords, dtype=float)
    else:
        coord_array = np.zeros((0, 3), dtype=float)

    return residues, acidic_residues, coord_array


def detect_acidic_patches(
    pdb_path: str | Path,
    chain_id: str | None = None,
    eps: float = 6.0,
    min_samples: int = 3,
) -> dict[str, Any]:
    residues, acidic_residues, acidic_coords = extract_residue_info(
        pdb_path=pdb_path,
        chain_id=chain_id,
    )

    total_residue_count = len(residues)
    acidic_count = len(acidic_residues)

    if acidic_count == 0 or total_residue_count == 0:
        return {
            "labels": np.array([], dtype=int),
            "acidic_coords": acidic_coords,
            "acidic_residues": acidic_residues,
            "de_ratio": 0.0,
            "num_patches": 0,
            "largest_patch_size": 0,
            "clustered_ratio": 0.0,
            "patch_score": 0.0,
        }

    labels = DBSCAN(eps=eps, min_samples=min_samples).fit(acidic_coords).labels_

    patch_labels = [x for x in set(labels) if x != -1]
    patch_sizes = [int(np.sum(labels == patch_label)) for patch_label in patch_labels]

    num_patches = len(patch_labels)
    largest_patch_size = max(patch_sizes) if patch_sizes else 0

    de_ratio = acidic_count / total_residue_count
    clustered_acidic_count = int(np.sum(labels != -1))
    clustered_ratio = clustered_acidic_count / acidic_count
    largest_patch_ratio = largest_patch_size / total_residue_count

    patch_score = (
        0.40 * de_ratio + 0.35 * largest_patch_ratio + 0.25 * clustered_ratio
    )

    return {
        "labels": labels,
        "acidic_coords": acidic_coords,
        "acidic_residues": acidic_residues,
        "de_ratio": de_ratio,
        "num_patches": num_patches,
        "largest_patch_size": largest_patch_size,
        "clustered_ratio": clustered_ratio,
        "patch_score": patch_score,
    }


def plot_acidic_patch_heatmap(
    result: dict[str, Any],
    title: str = "Acidic Patch Heatmap",
) -> None:
    coords = result["acidic_coords"]
    labels = result["labels"]

    if len(coords) == 0:
        print("No acidic residues found.")
        return

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    unique_labels = sorted(set(labels))
    for label in unique_labels:
        mask = labels == label
        cluster_coords = coords[mask]

        if label == -1:
            ax.scatter(
                cluster_coords[:, 0],
                cluster_coords[:, 1],
                cluster_coords[:, 2],
                s=30,
                alpha=0.35,
                label="noise",
            )
        else:
            ax.scatter(
                cluster_coords[:, 0],
                cluster_coords[:, 1],
                cluster_coords[:, 2],
                s=80,
                alpha=0.85,
                label=f"patch {label}",
            )

    ax.set_title(title)
    ax.set_xlabel("X A")
    ax.set_ylabel("Y A")
    ax.set_zlabel("Z A")
    ax.legend()
    plt.tight_layout()
    plt.show()


def print_patch_summary(result: dict[str, Any]) -> None:
    print(f"Protein ID: {result['protein_id']}")
    print("D/E ratio:", round(result["de_ratio"], 4))
    print("Number of patches:", result["num_patches"])
    print("Largest patch size:", result["largest_patch_size"])
    print("Clustered acidic ratio:", round(result.get("clustered_ratio", 0.0), 4))
    print("Acidic patch score:", round(result["patch_score"], 4))
    print("-" * 40)


if __name__ == "__main__":
        # Replace with a real PDB filename under data/raw/original_pdb
        basic_df = pd.read_csv("../data/sheet/protein_basic_features.csv")

        all_results = []

        for id in basic_df["protein_id"]:
            pdb_path = Path(f"../data/raw/dimer_structures/{id}.pdb")
            if not pdb_path.exists():
                raise FileNotFoundError(f"PDB file not found: {pdb_path}")

            result = detect_acidic_patches(
                pdb_path=pdb_path,
                chain_id=None,
                eps=6.0,
                min_samples=3,
            )
            result["protein_id"] = id
            result["label_dna_mimic"] = basic_df.loc[basic_df["protein_id"] == id, "label_dna_mimic"].values[0]

            all_results.append(result)
        
        if False:
            for result in all_results:
                print_patch_summary(result)
        
        # Convert all_results to DataFrame
        results_df = pd.DataFrame([{
            'protein_id': r['protein_id'],
            'num_patches': r['num_patches'],
            'largest_patch_size': r['largest_patch_size'],
            'clustered_ratio': r.get('clustered_ratio', 0.0),
            'patch_score': r['patch_score'],
        } for r in all_results])

        cols_to_prefix = [c for c in results_df.columns if c not in ['protein_id']]
        results_df = results_df.rename(columns={c: f'acidic_{c}' for c in cols_to_prefix})

        results_df.to_csv("../data/sheet/acidic_patch_results.csv", index=False)