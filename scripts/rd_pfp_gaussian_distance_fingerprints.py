"""RD-PFP Gaussian-smeared distance fingerprints.

Computes three Gaussian-kernel binned fingerprints per protein:
  - NxN      : neg-center to neg-center pairwise (149 bins)
  - NxOther  : neg-center to backbone-CA          (149 bins)
  - NxCenter : neg-center to protein origin        (149 bins)

Output: ../data/sheet/rd_pfp_gaussian_distance_features.csv
"""
from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from lib.utils import build_negative_residue_centers, get_selected_atom_coords, load_json, parse_pdb_atoms

# ── Config ────────────────────────────────────────────────────
config = load_json(str(PROJECT_ROOT / "assets" / "lists" / "atom_residue_config.json"))
basic_df = pd.read_csv(PROJECT_ROOT / "data" / "sheet" / "protein_basic_features.csv")

negative_residues = config["negative_charged_residues"]["mode1"]
negative_pair_atoms = config["negative_atom_names"]["mode2"]
negative_extra_atoms = config["negative_atom_names"]["mode3"]
backbone_atoms = config["backbone_atoms"]["mode5"]
excluded_residues = config["excluded_residues"]["mode6"]

DATASET_FOLDER = PROJECT_ROOT / "data" / "processed" / "monomer_structures_centroid"
OUTPUT_PATH = PROJECT_ROOT / "data" / "sheet" / "rd_pfp_gaussian_distance_features.csv"

bin_edges = np.arange(0, 150, 1, dtype=np.float32)
bin_centers = (0.5 * (bin_edges[:-1] + bin_edges[1:])).astype(np.float32, copy=False)
SIGMA = np.float32(1.0)
MAX_EFFECTIVE_DISTANCE = np.float32(bin_centers[-1] + 5.0 * SIGMA)
NEG_BLOCK = 32
OTHER_BLOCK = 256
WRITE_BATCH_SIZE = 200


# ── Gaussian kernel ───────────────────────────────────────────
def gaussian_kernel(distances: np.ndarray, bin_centers: np.ndarray, sigma: float) -> np.ndarray:
    distances_32 = np.asarray(distances, dtype=np.float32)
    centers_32 = np.asarray(bin_centers, dtype=np.float32)
    sigma_32 = np.float32(sigma)

    z = (distances_32[..., None] - centers_32) / sigma_32
    norm = sigma_32 * np.sqrt(np.float32(2.0 * np.pi))
    return (np.exp(np.float32(-0.5) * z * z) / norm).astype(np.float32, copy=False)


def accumulate_gaussian_bins(distances: np.ndarray, bins_out: np.ndarray, eps: np.float32) -> None:
    if distances.size == 0:
        return
    valid = distances <= MAX_EFFECTIVE_DISTANCE
    if not np.any(valid):
        return
    bins_out += gaussian_kernel(distances[valid], bin_centers, SIGMA).sum(axis=0, dtype=np.float32)
    bins_out[bins_out < eps] = 0.0


def compute_nxn_bins(neg_coords: np.ndarray, eps: np.float32) -> np.ndarray:
    bins_out = np.zeros(len(bin_centers), dtype=np.float32)
    n = len(neg_coords)
    if n < 2:
        return bins_out

    for i in range(n - 1):
        distances = np.linalg.norm(neg_coords[i + 1 :] - neg_coords[i], axis=1).astype(np.float32, copy=False)
        accumulate_gaussian_bins(distances, bins_out, eps)

    return bins_out


def compute_nxother_bins(neg_coords: np.ndarray, other_coords: np.ndarray, eps: np.float32) -> np.ndarray:
    bins_out = np.zeros(len(bin_centers), dtype=np.float32)
    if len(neg_coords) == 0 or len(other_coords) == 0:
        return bins_out

    for i in range(0, len(neg_coords), NEG_BLOCK):
        neg_block = neg_coords[i : i + NEG_BLOCK]
        for j in range(0, len(other_coords), OTHER_BLOCK):
            other_block = other_coords[j : j + OTHER_BLOCK]
            distances = np.linalg.norm(
                neg_block[:, None, :] - other_block[None, :, :], axis=2
            ).astype(np.float32, copy=False).ravel()
            accumulate_gaussian_bins(distances, bins_out, eps)

    return bins_out


def flush_rows(rows: list[dict], output_path: Path, header_written: bool) -> bool:
    if not rows:
        return header_written
    pd.DataFrame(rows).to_csv(
        str(output_path),
        mode="a",
        header=not header_written,
        index=False,
    )
    rows.clear()
    gc.collect()
    return True


# ── Main loop ─────────────────────────────────────────────────
if __name__ == "__main__":
    if OUTPUT_PATH.exists():
        os.remove(OUTPUT_PATH)

    records: list[dict] = []
    header_written = False
    eps = np.float32(1e-12)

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

        neg_coords = (
            neg_df[["center_x", "center_y", "center_z"]].to_numpy(np.float32)
            if not neg_df.empty
            else np.zeros((0, 3), dtype=np.float32)
        )
        other_coords = np.asarray(
            get_selected_atom_coords(atoms, atom_names=backbone_atoms, excluded_residues=excluded_residues),
            dtype=np.float32,
        )

        nxn_bins = compute_nxn_bins(neg_coords, eps)
        nxother_bins = compute_nxother_bins(neg_coords, other_coords, eps)

        nxcenter_bins = np.zeros(len(bin_centers), dtype=np.float32)
        if len(neg_coords):
            centroid = neg_coords.mean(axis=0, dtype=np.float32)
            center_distances = np.linalg.norm(neg_coords - centroid, axis=1).astype(np.float32, copy=False)
            nxcenter_bins = gaussian_kernel(center_distances, bin_centers, SIGMA).sum(axis=0)
            nxcenter_bins[nxcenter_bins < eps] = 0.0

        row = {"protein_id": protein_id}
        row.update({f"rdpfp_gaussian_distance_nxn_bin_{i:03d}": v for i, v in enumerate(nxn_bins)})
        row.update({f"rdpfp_gaussian_distance_nxother_bin_{i:03d}": v for i, v in enumerate(nxother_bins)})
        row.update({f"rdpfp_gaussian_distance_nxcenter_bin_{i:03d}": v for i, v in enumerate(nxcenter_bins)})
        records.append(row)

        if len(records) >= WRITE_BATCH_SIZE:
            header_written = flush_rows(records, OUTPUT_PATH, header_written)

        del atoms, neg_df, neg_coords, other_coords, nxn_bins, nxother_bins, nxcenter_bins, row

    # ── Save ──────────────────────────────────────────────────────
    flush_rows(records, OUTPUT_PATH, header_written)

    print(f"Saved: {OUTPUT_PATH}")
