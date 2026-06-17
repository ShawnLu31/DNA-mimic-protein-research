"""Compute negative charge distribution and helical features.

Reads aligned polar points and computes spatial distribution statistics
and helical arrangement features for each protein.
Outputs:
  ../data/sheet/negative_charge_distribution_features_aligned.csv
  ../data/sheet/negative_residue_helical_features_aligned.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.linalg import norm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# ── Load inputs ───────────────────────────────────────────────
polar_df = pd.read_csv(PROJECT_ROOT / "data" / "sheet" / "negative_residue_polar_points_aligned.csv")
features_df = pd.read_csv(PROJECT_ROOT / "data" / "sheet" / "protein_basic_features.csv")
protein_stats_df = pd.read_csv(PROJECT_ROOT / "data" / "sheet" / "negative_residue_polar_point_stats_aligned.csv")


# ── Helper ────────────────────────────────────────────────────
def _resolve_column(df: pd.DataFrame, candidates: list[str]) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(f"None of columns found: {candidates}")


# ── Distribution features ─────────────────────────────────────
def build_negative_charge_distribution_features(
    protein_stats_df: pd.DataFrame,
    polar_df: pd.DataFrame,
    features_df: pd.DataFrame,
) -> list[dict]:
    protein_col = _resolve_column(protein_stats_df, ["protein_id", "Protein pdb"])
    polar_protein_col = _resolve_column(polar_df, ["protein_id", "Protein pdb"])
    feature_protein_col = _resolve_column(features_df, ["protein_id", "Protein pdb"])
    volume_col = _resolve_column(features_df, ["basic_effective_shell_volume", "Volume"])
    radius_col = _resolve_column(polar_df, ["neg_polar_radius", "neg_polar_aligned_radius", "radius"])
    radius_norm_col = _resolve_column(polar_df, ["neg_polar_radius_norm", "neg_polar_aligned_radius_norm", "normalized_radius"])
    theta_col = _resolve_column(polar_df, ["neg_polar_theta_deg", "neg_polar_aligned_theta_deg", "theta_deg"])
    phi_col = _resolve_column(polar_df, ["neg_polar_phi_deg", "neg_polar_aligned_phi_deg", "phi_deg"])

    distribution_features = []
    for _, row in protein_stats_df.iterrows():
        protein_id = row[protein_col]
        protein_data = polar_df[polar_df[polar_protein_col] == protein_id]
        if len(protein_data) == 0:
            print(f"Warning: No polar data for protein_id={protein_id}")
            continue

        volume_row = features_df[features_df[feature_protein_col] == protein_id]
        volume = float(volume_row[volume_col].values[0]) if len(volume_row) > 0 else 1.0
        linear_size = volume ** (1 / 3) if volume > 0 else 1.0

        distances = protein_data[radius_col].to_numpy(float)
        normalized_distances = protein_data[radius_norm_col].to_numpy(float)
        theta_values = protein_data[theta_col].to_numpy(float)
        phi_values = protein_data[phi_col].to_numpy(float)

        min_dist, max_dist = distances.min(), distances.max()
        mean_dist, std_dist = distances.mean(), distances.std()
        inner_threshold = mean_dist * 0.5
        outer_threshold = max_dist * 0.8

        inner_count = int((distances <= inner_threshold).sum())
        outer_count = int((distances >= outer_threshold).sum())
        middle_count = int(((distances > inner_threshold) & (distances < outer_threshold)).sum())

        theta_range = theta_values.max() - theta_values.min()
        phi_range = phi_values.max() - phi_values.min()
        theta_north = int((theta_values < 90).sum())
        theta_south = int((theta_values > 90).sum())
        phi_q1 = int(((phi_values >= 0) & (phi_values < 90)).sum())
        phi_q2 = int(((phi_values >= 90) & (phi_values < 180)).sum())
        phi_q3 = int(((phi_values >= 180) & (phi_values < 270)).sum())
        phi_q4 = int(((phi_values >= 270) & (phi_values < 360)).sum())
        angle_uniformity = (theta_values.std() + (phi_values.std() if len(phi_values) > 1 else 0)) / 2
        residue_density = len(protein_data) / linear_size if linear_size > 0 else 0
        spread_ratio = max_dist / mean_dist if mean_dist > 0 else 0
        cv_distance = std_dist / mean_dist if mean_dist > 0 else 0
        outer_ratio = outer_count / len(protein_data) if len(protein_data) > 0 else 0

        distribution_features.append({
            "protein_id": protein_id,
            "neg_dist_reference_volume": volume,
            "neg_dist_reference_linear_size": linear_size,
            "neg_dist_residue_count": len(protein_data),
            "neg_dist_radius_min": min_dist,
            "neg_dist_radius_max": max_dist,
            "neg_dist_radius_mean": mean_dist,
            "neg_dist_radius_std": std_dist,
            "neg_dist_radius_median": np.median(distances),
            "neg_dist_radius_range": max_dist - min_dist,
            "neg_dist_radius_cv": cv_distance,
            "neg_dist_radius_norm_mean": normalized_distances.mean(),
            "neg_dist_radius_norm_std": normalized_distances.std(),
            "neg_dist_radius_norm_range": normalized_distances.max() - normalized_distances.min(),
            "neg_dist_inner_threshold": inner_threshold,
            "neg_dist_outer_threshold": outer_threshold,
            "neg_dist_inner_count": inner_count,
            "neg_dist_middle_count": middle_count,
            "neg_dist_outer_count": outer_count,
            "neg_dist_outer_ratio": outer_ratio,
            "neg_dist_theta_range_deg": theta_range,
            "neg_dist_phi_range_deg": phi_range,
            "neg_dist_theta_north_count": theta_north,
            "neg_dist_theta_south_count": theta_south,
            "neg_dist_phi_q1_count": phi_q1,
            "neg_dist_phi_q2_count": phi_q2,
            "neg_dist_phi_q3_count": phi_q3,
            "neg_dist_phi_q4_count": phi_q4,
            "neg_dist_angle_uniformity": angle_uniformity,
            "neg_dist_residue_density": residue_density,
            "neg_dist_spread_ratio": spread_ratio,
        })
    return distribution_features


# ── Helical features ──────────────────────────────────────────
def _compute_principal_axis(coords: np.ndarray) -> np.ndarray:
    coords_centered = coords - coords.mean(axis=0)
    _, _, vh = np.linalg.svd(coords_centered, full_matrices=False)
    axis = vh[0]
    return axis / (norm(axis) + 1e-12)


def _compute_cylindrical_coords(
    coords: np.ndarray, axis: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords_centered = coords - coords.mean(axis=0)
    axial = coords_centered.dot(axis)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(axis, ref)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    perp1 = ref - axis * np.dot(axis, ref)
    perp1 = perp1 / (norm(perp1) + 1e-12)
    perp2 = np.cross(axis, perp1)
    perp2 = perp2 / (norm(perp2) + 1e-12)
    xy = np.column_stack([coords_centered.dot(perp1), coords_centered.dot(perp2)])
    angles = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    radii = np.linalg.norm(xy, axis=1)
    return axial, angles, radii


def build_negative_helical_features(
    protein_stats_df: pd.DataFrame,
    polar_df: pd.DataFrame,
) -> list[dict]:
    protein_col = _resolve_column(protein_stats_df, ["protein_id", "Protein pdb"])
    polar_protein_col = _resolve_column(polar_df, ["protein_id", "Protein pdb"])
    x_col = _resolve_column(polar_df, ["neg_polar_center_x", "neg_polar_aligned_center_x", "center_x"])
    y_col = _resolve_column(polar_df, ["neg_polar_center_y", "neg_polar_aligned_center_y", "center_y"])
    z_col = _resolve_column(polar_df, ["neg_polar_center_z", "neg_polar_aligned_center_z", "center_z"])
    theta_col = _resolve_column(polar_df, ["neg_polar_theta_deg", "neg_polar_aligned_theta_deg", "theta_deg"])

    helical_features = []
    for _, row in protein_stats_df.iterrows():
        protein_id = row[protein_col]
        protein_data = polar_df[polar_df[polar_protein_col] == protein_id]
        if len(protein_data) < 3:
            helical_features.append({
            "protein_id": protein_id,
            "neg_helical_residue_count": 0,
            "neg_helical_twist_mean_deg": 0,
            "neg_helical_twist_std_deg": 0,
            "neg_helical_twist_range_deg": 0,
            "neg_helical_z_range": 0,
            "neg_helical_z_span_per_residue": 0,
            "neg_helical_pitch": 0,
            "neg_helical_phi_periodicity_score": 0,
            "neg_helical_radius_periodicity_score": 0,
            "neg_helical_theta_regularity": 0,
            "neg_helical_index": 0,
            "neg_helical_xy_radius_variance": 0,
            "neg_helical_phi_range_deg": 0,
            "neg_helical_theta_range_deg": 0,
            })
            continue

        protein_data_sorted = protein_data.reset_index(drop=True)
        coords = protein_data_sorted[[x_col, y_col, z_col]].to_numpy(float)
        if np.isnan(coords).any():
            continue

        axis = _compute_principal_axis(coords)
        axial_coords, cylindrical_angles, cylindrical_radii = _compute_cylindrical_coords(coords, axis)
        order = np.argsort(axial_coords)
        axial_sorted = axial_coords[order]
        angle_sorted = np.unwrap(np.deg2rad(cylindrical_angles[order]))
        radius_sorted = cylindrical_radii[order]
        theta_values = protein_data_sorted[theta_col].to_numpy(float)[order]
        z_coords = protein_data_sorted[z_col].to_numpy(float)[order]

        if len(axial_sorted) < 2:
            continue

        delta_angle = np.diff(angle_sorted)
        delta_axial = np.diff(axial_sorted)
        valid = delta_axial > 1e-6
        delta_angle = delta_angle[valid]
        delta_axial = delta_axial[valid]

        helical_twist_mean = np.degrees(np.mean(np.abs(delta_angle))) if len(delta_angle) > 0 else 0
        helical_twist_std = np.degrees(np.std(delta_angle)) if len(delta_angle) > 0 else 0
        helical_twist_range = (
            np.degrees(np.max(np.abs(delta_angle)) - np.min(np.abs(delta_angle)))
            if len(delta_angle) > 0 else 0
        )
        z_range = z_coords.max() - z_coords.min()
        z_span_per_residue = z_range / len(protein_data) if len(protein_data) > 0 else 0

        slope, intercept = np.polyfit(axial_sorted, angle_sorted, 1)
        residuals = angle_sorted - (slope * axial_sorted + intercept)
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((angle_sorted - np.mean(angle_sorted))**2)
        linearity_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        mean_twist_rate = np.mean(delta_angle / delta_axial) if len(delta_angle) > 0 else 0
        pitch = 2 * np.pi / abs(mean_twist_rate) if abs(mean_twist_rate) > 1e-6 else 0
        radius_periodicity = (
            np.mean(radius_sorted) / (np.std(radius_sorted) + 1e-6)
            if len(radius_sorted) > 1 else 0
        )
        theta_diffs = np.diff(theta_values)
        theta_regularity = 1 / (np.std(theta_diffs) + 1e-6) if len(theta_diffs) > 0 else 0
        helicity_index = abs(slope) * max(linearity_r2, 0)
        xy_radius_var = np.var(radius_sorted) if len(radius_sorted) > 1 else 0

        helical_features.append({
            "protein_id": protein_id,
            "neg_helical_residue_count": len(protein_data),
            "neg_helical_twist_mean_deg": helical_twist_mean,
            "neg_helical_twist_std_deg": helical_twist_std,
            "neg_helical_twist_range_deg": helical_twist_range,
            "neg_helical_z_range": z_range,
            "neg_helical_z_span_per_residue": z_span_per_residue,
            "neg_helical_pitch": pitch,
            "neg_helical_phi_periodicity_score": linearity_r2,
            "neg_helical_radius_periodicity_score": radius_periodicity,
            "neg_helical_theta_regularity": theta_regularity,
            "neg_helical_index": helicity_index,
            "neg_helical_xy_radius_variance": xy_radius_var,
            "neg_helical_phi_range_deg": np.max(cylindrical_angles) - np.min(cylindrical_angles),
            "neg_helical_theta_range_deg": np.max(theta_values) - np.min(theta_values),
        })
    return helical_features


# ── Run & save ────────────────────────────────────────────────
if __name__ == "__main__":
    distribution_features = build_negative_charge_distribution_features(protein_stats_df, polar_df, features_df)
    distribution_df = pd.DataFrame(distribution_features)
    output_csv = PROJECT_ROOT / "data" / "sheet" / "negative_charge_distribution_features_aligned.csv"
    distribution_df.to_csv(str(output_csv), index=False)
    print(f"Saved: {output_csv}  shape={distribution_df.shape}")

    helical_features = build_negative_helical_features(protein_stats_df, polar_df)
    helical_df = pd.DataFrame(helical_features)
    helical_output = PROJECT_ROOT / "data" / "sheet" / "negative_residue_helical_features_aligned.csv"
    helical_df.to_csv(str(helical_output), index=False)
    print(f"Saved: {helical_output}  shape={helical_df.shape}")
