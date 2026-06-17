"""Extract protein spatial features from negative residue coordinates.

Computes 19 spatial features (Global, Radial, Pairwise).
Output: ../data/sheet/protein_negative_charge_spatial_features.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import skew
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from lib.utils import build_negative_residue_centers, get_selected_atom_coords, load_json, parse_pdb_atoms

# ── Paths & Config ────────────────────────────────────────────
DATASET_FOLDER = PROJECT_ROOT / "data" / "processed" / "monomer_structures_centroid"
OUTPUT_PATH = PROJECT_ROOT / "data" / "sheet" / "protein_negative_charge_spatial_features.csv"

basic_df = pd.read_csv(PROJECT_ROOT / "data" / "sheet" / "protein_basic_features.csv")
config = load_json(str(PROJECT_ROOT / "assets" / "lists" / "atom_residue_config.json"))

negative_residues = config["negative_charged_residues"]["mode1"]
negative_pair_atoms = config["negative_atom_names"]["mode2"]
negative_extra_atoms = config["negative_atom_names"]["mode3"]
backbone_atoms = config["backbone_atoms"]["mode5"]
excluded_residues = config["excluded_residues"]["mode6"]

# ── Feature computation ───────────────────────────────────────
if __name__ == "__main__":
    records = []
    for protein_id in basic_df["protein_id"]:
        pdb_path = DATASET_FOLDER / f"{protein_id}.pdb"
        if not pdb_path.exists():
            continue

        atoms = parse_pdb_atoms(str(pdb_path))
        neg_df = build_negative_residue_centers(
            atoms,
            negative_residues=negative_residues,
            pair_atom_names=negative_pair_atoms,
            extra_atom_names=negative_extra_atoms,
        )
        if neg_df.empty:
            print(f"Warning: No negative residues found for {protein_id}, skipping.")
            continue

        neg_coords = neg_df[["center_x", "center_y", "center_z"]].to_numpy(float)
        ca_coords = get_selected_atom_coords(
            atoms,
            atom_names=backbone_atoms,
            excluded_residues=excluded_residues,
        )

        centroid = neg_coords.mean(axis=0)
        radius_values = np.linalg.norm(neg_coords - centroid, axis=1)

        if len(neg_coords) > 1:
            pairwise_matrix = squareform(pdist(neg_coords))
            pairwise_values = pairwise_matrix[np.triu_indices_from(pairwise_matrix, k=1)]
            nn_values = np.partition(pairwise_matrix, 1, axis=1)[:, 1]
            epsilon = np.median(pairwise_values)
            local_density = (
                (pairwise_matrix < epsilon).sum(axis=1) - 1
                if epsilon > 0
                else np.zeros(len(neg_coords))
            )
        else:
            pairwise_values = np.array([], dtype=float)
            nn_values = np.array([], dtype=float)
            local_density = np.zeros(len(neg_coords), dtype=float)

        if len(neg_coords) >= 3:
            pca = PCA(n_components=3)
            pca.fit(neg_coords)
            eigenvalues = pca.explained_variance_
        else:
            eigenvalues = np.array([0.0, 0.0, 0.0], dtype=float)

        pairwise_entropy = 0.0
        if len(pairwise_values):
            hist, _ = np.histogram(pairwise_values, bins=20, density=True)
            probs = hist / max(hist.sum(), 1e-12)
            pairwise_entropy = float(-np.sum(probs * np.log(probs + 1e-12)))

        radius_density_corr = 0.0
        if len(radius_values) > 1 and len(local_density) > 1:
            corr = np.corrcoef(radius_values, local_density)[0, 1]
            radius_density_corr = 0.0 if np.isnan(corr) else float(corr)

        records.append(
            {
                "protein_id": protein_id,
                "spatial_surface_negative_residue_ratio": (
                    np.mean(radius_values > np.quantile(radius_values, 0.70))
                    if len(radius_values)
                    else 0.0
                ),
                "spatial_radius_mean": float(np.mean(radius_values)),
                "spatial_radius_std": float(np.std(radius_values)),
                "spatial_radius_min": float(np.min(radius_values)),
                "spatial_radius_max": float(np.max(radius_values)),
                "spatial_radius_q25": float(np.quantile(radius_values, 0.25)),
                "spatial_radius_q75": float(np.quantile(radius_values, 0.75)),
                "spatial_pairwise_distance_mean": float(np.mean(pairwise_values)) if len(pairwise_values) else 0.0,
                "spatial_pairwise_distance_std": float(np.std(pairwise_values)) if len(pairwise_values) else 0.0,
                "spatial_pairwise_distance_min": float(np.min(pairwise_values)) if len(pairwise_values) else 0.0,
                "spatial_pairwise_distance_max": float(np.max(pairwise_values)) if len(pairwise_values) else 0.0,
                "spatial_pairwise_distance_cv": (
                    float(np.std(pairwise_values) / np.mean(pairwise_values))
                    if len(pairwise_values) and np.mean(pairwise_values) != 0
                    else 0.0
                ),
                "spatial_pairwise_distance_skew": float(skew(pairwise_values)) if len(pairwise_values) > 2 else 0.0,
                "spatial_nearest_neighbor_distance_mean": float(np.mean(nn_values)) if len(nn_values) else 0.0,
                "spatial_nearest_neighbor_distance_std": float(np.std(nn_values)) if len(nn_values) else 0.0,
                "spatial_local_density_mean": float(np.mean(local_density)) if len(local_density) else 0.0,
                "spatial_radius_density_corr": radius_density_corr,
                "spatial_pairwise_distance_entropy": pairwise_entropy,
                "spatial_shape_anisotropy": (
                    float(eigenvalues[0] / eigenvalues.sum()) if eigenvalues.sum() > 0 else 0.0
                ),
            }
        )

    # ── Save ──────────────────────────────────────────────────────
    spatial_df = pd.DataFrame(records).sort_values("protein_id").reset_index(drop=True)
    spatial_df.to_csv(str(OUTPUT_PATH), index=False)

    print(f"Saved: {OUTPUT_PATH}")
