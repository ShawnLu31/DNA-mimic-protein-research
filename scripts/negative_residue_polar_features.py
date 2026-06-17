"""Convert negative residue coordinates to polar/spherical form.

Outputs raw and principal-axis-aligned polar coordinates for each residue.
Outputs:
  ../data/sheet/negative_residue_polar_points.csv
  ../data/sheet/negative_residue_polar_points_aligned.csv
  ../data/sheet/negative_residue_polar_point_stats.csv
  ../data/sheet/negative_residue_polar_point_stats_aligned.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from lib.utils import build_negative_residue_centers, load_json, parse_pdb_atoms

# ── Paths & Config ────────────────────────────────────────────
DATASET_FOLDER = PROJECT_ROOT / "data" / "processed" / "monomer_structures_centroid"

basic_df = pd.read_csv(PROJECT_ROOT / "data" / "sheet" / "protein_basic_features.csv")
config = load_json(str(PROJECT_ROOT / "assets" / "lists" / "atom_residue_config.json"))

negative_residues = config["negative_charged_residues"]["mode1"]
negative_pair_atoms = config["negative_atom_names"]["mode2"]
negative_extra_atoms = config["negative_atom_names"]["mode3"]

volume_map = basic_df.set_index("protein_id")["basic_effective_shell_volume"].to_dict()


# ── Helper functions ──────────────────────────────────────────
def cartesian_to_spherical_array(coords: np.ndarray) -> pd.DataFrame:
    if coords.size == 0:
        return pd.DataFrame(columns=["radius", "theta_deg", "phi_deg"])

    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    radius = np.linalg.norm(coords, axis=1)
    safe_radius = np.where(radius == 0.0, 1.0, radius)
    theta_deg = np.degrees(np.arccos(np.clip(z / safe_radius, -1.0, 1.0)))
    theta_deg = np.where(radius == 0.0, 0.0, theta_deg)
    phi_deg = np.mod(np.degrees(np.arctan2(y, x)), 360.0)
    return pd.DataFrame({"radius": radius, "theta_deg": theta_deg, "phi_deg": phi_deg})


def get_backbone_coords_from_pdb(pdb_path: str) -> np.ndarray:
    coords = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM"):
                atom = line[12:16].strip()
                if atom in {"N", "CA", "C", "O"}:
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(coords)


def principal_axis_transform(backbone_coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if backbone_coords.shape[0] < 3:
        return np.zeros(3, dtype=float), np.eye(3, dtype=float)

    centroid = backbone_coords.mean(axis=0)
    pca = PCA(n_components=3)
    pca.fit(backbone_coords - centroid)
    main_axis = pca.components_[0] / np.linalg.norm(pca.components_[0])
    target = np.array([0.0, 0.0, 1.0], dtype=float)

    if np.allclose(main_axis, target):
        return centroid, np.eye(3, dtype=float)
    if np.allclose(main_axis, -target):
        return centroid, np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)

    v = np.cross(main_axis, target)
    s = np.linalg.norm(v)
    c = float(np.dot(main_axis, target))
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float)
    rotation = np.eye(3, dtype=float) + vx + (vx @ vx) * ((1.0 - c) / (s**2))
    return centroid, rotation


def apply_transform(points: np.ndarray, centroid: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    if points.size == 0:
        return np.zeros((0, 3), dtype=float)
    return (points - centroid) @ rotation.T


def build_group_stats(
    df: pd.DataFrame,
    protein_col: str,
    value_cols: Sequence[str],
    prefix: str,
) -> pd.DataFrame:
    records = []
    for protein_id, group in df.groupby(protein_col):
        row = {protein_col: protein_id, f"{prefix}_count": int(len(group))}
        for col in value_cols:
            values = group[col].astype(float)
            base = f"{prefix}_{col}"
            row[f"{base}_mean"] = values.mean()
            row[f"{base}_std"] = values.std() if len(values) > 1 else 0.0
            row[f"{base}_min"] = values.min()
            row[f"{base}_max"] = values.max()
            row[f"{base}_median"] = values.median()
            row[f"{base}_q25"] = values.quantile(0.25)
            row[f"{base}_q75"] = values.quantile(0.75)
            row[f"{base}_range"] = values.max() - values.min()
        records.append(row)
    return pd.DataFrame(records)


def normalize_residue_seq(values: pd.Series) -> pd.Series:
    seq_num = pd.to_numeric(values.astype(str).str.extract(r"(-?\d+)", expand=False), errors="coerce")
    return seq_num.fillna(0).astype(int)



# ── Main loop ─────────────────────────────────────────────────
if __name__ == "__main__":
    raw_rows = []
    aligned_rows = []

    for protein_id in basic_df["protein_id"]:
        pdb_path = DATASET_FOLDER / f"{protein_id}.pdb"
        if not pdb_path.exists():
            print(f"Missing: {pdb_path}")
            continue

        atoms = parse_pdb_atoms(str(pdb_path))
        centers_df = build_negative_residue_centers(
            atoms,
            negative_residues=negative_residues,
            pair_atom_names=negative_pair_atoms,
            extra_atom_names=negative_extra_atoms,
        )
        if centers_df.empty:
            continue

        center_coords = centers_df[["center_x", "center_y", "center_z"]].to_numpy(float)
        raw_spherical = cartesian_to_spherical_array(center_coords)
        raw_linear_size = max(volume_map.get(protein_id, 1.0), 1e-12) ** (1.0 / 3.0)

        raw_export_df = centers_df.copy()
        raw_export_df.insert(0, "protein_id", protein_id)
        raw_export_df["residue_seq"] = normalize_residue_seq(raw_export_df["residue_seq"])
        raw_export_df["neg_polar_center_x"] = raw_export_df["center_x"]
        raw_export_df["neg_polar_center_y"] = raw_export_df["center_y"]
        raw_export_df["neg_polar_center_z"] = raw_export_df["center_z"]
        raw_export_df["neg_polar_radius"] = raw_spherical["radius"].to_numpy()
        raw_export_df["neg_polar_theta_deg"] = raw_spherical["theta_deg"].to_numpy()
        raw_export_df["neg_polar_phi_deg"] = raw_spherical["phi_deg"].to_numpy()
        raw_export_df["neg_polar_radius_norm"] = raw_export_df["neg_polar_radius"] / raw_linear_size
        raw_export_df = raw_export_df[[
            "protein_id", "chain_id", "residue_seq", "residue_name", "residue_atom_names",
            "neg_polar_center_x", "neg_polar_center_y", "neg_polar_center_z",
            "neg_polar_radius", "neg_polar_theta_deg", "neg_polar_phi_deg", "neg_polar_radius_norm",
        ]]
        raw_rows.extend(raw_export_df.to_dict("records"))

        backbone_coords = get_backbone_coords_from_pdb(str(pdb_path))
        centroid, rotation = principal_axis_transform(backbone_coords)
        aligned_coords = apply_transform(center_coords, centroid, rotation)
        aligned_spherical = cartesian_to_spherical_array(aligned_coords)
        aligned_linear_size = max(volume_map.get(protein_id, 1.0), 1e-12) ** (1.0 / 3.0)

        aligned_export_df = centers_df.copy()
        aligned_export_df.insert(0, "protein_id", protein_id)
        aligned_export_df["residue_seq"] = normalize_residue_seq(aligned_export_df["residue_seq"])
        aligned_export_df["neg_polar_aligned_center_x"] = aligned_coords[:, 0]
        aligned_export_df["neg_polar_aligned_center_y"] = aligned_coords[:, 1]
        aligned_export_df["neg_polar_aligned_center_z"] = aligned_coords[:, 2]
        aligned_export_df["neg_polar_aligned_radius"] = aligned_spherical["radius"].to_numpy()
        aligned_export_df["neg_polar_aligned_theta_deg"] = aligned_spherical["theta_deg"].to_numpy()
        aligned_export_df["neg_polar_aligned_phi_deg"] = aligned_spherical["phi_deg"].to_numpy()
        aligned_export_df["neg_polar_aligned_radius_norm"] = aligned_export_df["neg_polar_aligned_radius"] / aligned_linear_size
        aligned_export_df = aligned_export_df[[
            "protein_id", "chain_id", "residue_seq", "residue_name", "residue_atom_names",
            "neg_polar_aligned_center_x", "neg_polar_aligned_center_y", "neg_polar_aligned_center_z",
            "neg_polar_aligned_radius", "neg_polar_aligned_theta_deg", "neg_polar_aligned_phi_deg",
            "neg_polar_aligned_radius_norm",
        ]]
        aligned_rows.extend(aligned_export_df.to_dict("records"))

    raw_df = pd.DataFrame(raw_rows)
    aligned_df = pd.DataFrame(aligned_rows)

    # ── Save ──────────────────────────────────────────────────────
    raw_output = PROJECT_ROOT / "data" / "sheet" / "negative_residue_polar_points.csv"
    aligned_output = PROJECT_ROOT / "data" / "sheet" / "negative_residue_polar_points_aligned.csv"
    raw_df.to_csv(str(raw_output), index=False)
    aligned_df.to_csv(str(aligned_output), index=False)

    raw_stats_df = build_group_stats(
        raw_df, protein_col="protein_id",
        value_cols=["neg_polar_radius", "neg_polar_radius_norm", "neg_polar_theta_deg", "neg_polar_phi_deg"],
        prefix="neg_polar_stat",
    )
    raw_stats_output = PROJECT_ROOT / "data" / "sheet" / "negative_residue_polar_point_stats.csv"
    raw_stats_df.to_csv(str(raw_stats_output), index=False)

    aligned_stats_df = build_group_stats(
        aligned_df, protein_col="protein_id",
        value_cols=["neg_polar_aligned_radius", "neg_polar_aligned_radius_norm", "neg_polar_aligned_theta_deg", "neg_polar_aligned_phi_deg"],
        prefix="neg_polar_aligned_stat",
    )
    aligned_stats_output = PROJECT_ROOT / "data" / "sheet" / "negative_residue_polar_point_stats_aligned.csv"
    aligned_stats_df.to_csv(str(aligned_stats_output), index=False)

    print(f"Saved: {raw_output}")
    print(f"Saved: {aligned_output}")
    print(f"Saved: {raw_stats_output}")
    print(f"Saved: {aligned_stats_output}")
