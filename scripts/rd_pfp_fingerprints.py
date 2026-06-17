"""RD-PFP distance histogram fingerprints.

Computes three histogram-binned fingerprints per protein:
  - NxN    : negative-center to negative-center pairwise distances (148 bins)
  - NxOther: negative-center to backbone-CA distances             (151 bins)
  - NxCenter: negative-center to protein origin distances         (151 bins)

Output: ../data/sheet/rd_pfp_distance_histogram_features.csv
"""
from __future__ import annotations

import gc
import glob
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
DATASET_DIR = PROJECT_ROOT / "data" / "processed" / "monomer_structures_centroid"
FEATURE_PATH = PROJECT_ROOT / "data" / "sheet" / "protein_basic_features.csv"
OUTPUT_CSV = PROJECT_ROOT / "data" / "sheet" / "rd_pfp_distance_histogram_features.csv"

config = load_json(str(PROJECT_ROOT / "assets" / "lists" / "atom_residue_config.json"))

negative_residues = set(config["negative_charged_residues"]["mode1"])
negative_pair_atoms = set(config["negative_atom_names"]["mode2"])
negative_extra_atoms = set(config["negative_atom_names"]["mode3"])
backbone_atoms = set(config["backbone_atoms"]["mode5"])

feature_df = pd.read_csv(str(FEATURE_PATH))[["protein_id", "basic_effective_shell_volume"]].copy()
feature_df = feature_df.rename(columns={"basic_effective_shell_volume": "reference_volume"})
volume_map = feature_df.set_index("protein_id")["reference_volume"].to_dict()

# Bin edges
nxn_edges = np.arange(3, 152, 1, dtype=float)       # 148 bins
global_edges = np.arange(0, 152, 1, dtype=float)      # 151 bins
nxn_bin_starts = nxn_edges[:-1].astype(int)
global_bin_starts = global_edges[:-1].astype(int)
NEG_BLOCK = 32
OTHER_BLOCK = 256
WRITE_BATCH_SIZE = 200

# Use all proteins that have both basic features and preprocessed structures.
# This keeps the script robust when the active dataset is larger than curated lists.
candidate_ids = set(feature_df["protein_id"].astype(str))
pdb_ids = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(str(DATASET_DIR / "*.pdb"))}
protein_ids = sorted(candidate_ids & pdb_ids)

# ── Distance helpers ──────────────────────────────────────────
def pairwise_hist_count(coords: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    hist = np.zeros(len(bin_edges) - 1, dtype=np.float64)
    if len(coords) < 2:
        return hist
    for i in range(len(coords) - 1):
        distances = np.linalg.norm(coords[i + 1 :] - coords[i], axis=1)
        hist += np.histogram(distances, bins=bin_edges)[0]
    return hist


def cross_hist_count(a: np.ndarray, b: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    hist = np.zeros(len(bin_edges) - 1, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return hist
    for i in range(0, len(a), NEG_BLOCK):
        a_block = a[i : i + NEG_BLOCK]
        for j in range(0, len(b), OTHER_BLOCK):
            b_block = b[j : j + OTHER_BLOCK]
            distances = np.linalg.norm(a_block[:, None, :] - b_block[None, :, :], axis=2).ravel()
            hist += np.histogram(distances, bins=bin_edges)[0]
    return hist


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
    if OUTPUT_CSV.exists():
        os.remove(OUTPUT_CSV)

    records: list[dict] = []
    header_written = False

    for protein_id in protein_ids:
        pdb_path = DATASET_DIR / f"{protein_id}.pdb"
        atoms = parse_pdb_atoms(str(pdb_path))

        neg_center_df = build_negative_residue_centers(
            atoms,
            negative_residues=negative_residues,
            pair_atom_names=negative_pair_atoms,
            extra_atom_names=negative_extra_atoms,
        )
        neg_centers = (
            neg_center_df[["center_x", "center_y", "center_z"]].to_numpy(dtype=np.float32)
            if not neg_center_df.empty
            else np.zeros((0, 3), dtype=np.float32)
        )
        backbone_coords = np.asarray(get_selected_atom_coords(atoms, atom_names=backbone_atoms), dtype=np.float32)

        ref_volume = max(float(volume_map.get(protein_id, 1.0)), 1e-12)

        nxn_scaled = pairwise_hist_count(neg_centers, nxn_edges) * nxn_bin_starts / ref_volume
        nxother_scaled = cross_hist_count(neg_centers, backbone_coords, global_edges) / ref_volume
        nxcenter_dist = np.linalg.norm(neg_centers, axis=1) if len(neg_centers) else np.zeros((0,), dtype=np.float32)
        nxcenter_scaled = np.histogram(nxcenter_dist, bins=global_edges)[0].astype(float) * global_bin_starts / ref_volume

        records.append({
            "protein_id": protein_id,
            **{f"rdpfp_hist_nxn_bin_{s:03d}": float(v) for s, v in zip(nxn_bin_starts, nxn_scaled)},
            **{f"rdpfp_hist_nxother_bin_{s:03d}": float(v) for s, v in zip(global_bin_starts, nxother_scaled)},
            **{f"rdpfp_hist_nxcenter_bin_{s:03d}": float(v) for s, v in zip(global_bin_starts, nxcenter_scaled)},
        })

        if len(records) >= WRITE_BATCH_SIZE:
            header_written = flush_rows(records, OUTPUT_CSV, header_written)

        del atoms, neg_center_df, neg_centers, backbone_coords, nxcenter_dist

    # ── Save ──────────────────────────────────────────────────────
    header_written = flush_rows(records, OUTPUT_CSV, header_written)
    output_shape = pd.read_csv(str(OUTPUT_CSV), usecols=["protein_id"]).shape if header_written else (0, 1)

    print(f"Output shape: {output_shape}")
    print(f"Saved: {OUTPUT_CSV}")
