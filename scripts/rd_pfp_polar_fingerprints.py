"""RD-PFP polar-coordinate fingerprints.

Builds two fingerprints from aligned polar coordinates:
  1. Polar histogram  (3-D histogram over r × phi × theta)
  2. Polar Gaussian   (Gaussian-weighted 3-D fingerprint)

Outputs:
  ../data/sheet/rd_pfp_polar_histogram_features.csv
  ../data/sheet/rd_pfp_polar_gaussian_features.csv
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

# ── Parameters ────────────────────────────────────────────────
R_BINS = 4      # normalized_radius bins  (0 ~ r_max)
AZ_BINS = 9     # phi_deg bins            (0 ~ 360°)
POLAR_BINS = 3  # theta_deg bins          (0 ~ 180°)
# Total dimensions: 4 × 9 × 3 = 108
WRITE_BATCH_SIZE = 200

# ── Load data ─────────────────────────────────────────────────
polar_df = pd.read_csv(
    PROJECT_ROOT / "data" / "sheet" / "negative_residue_polar_points_aligned.csv",
    low_memory=False,
)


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


# ── Polar histogram fingerprint ───────────────────────────────
def build_polar_hist_fingerprint(
    df: pd.DataFrame,
    protein_col: str = "protein_id",
    residue_col: str = "residue_name",
    r_col: str = "neg_polar_aligned_radius_norm",
    az_col: str = "neg_polar_aligned_phi_deg",
    polar_col: str = "neg_polar_aligned_theta_deg",
    r_bins: int = R_BINS,
    az_bins: int = AZ_BINS,
    polar_bins: int = POLAR_BINS,
    split_channels: bool = False,
    l1_normalize: bool = True,
    r_max_quantile: float = 0.99,
    eps: float = 1e-12,
    output_path: Path | None = None,
    write_batch_size: int = WRITE_BATCH_SIZE,
) -> pd.DataFrame:
    data = df.dropna(subset=[protein_col, r_col, az_col, polar_col]).copy()
    data[r_col] = data[r_col].clip(lower=0)
    data[az_col] = np.mod(data[az_col], 360.0)
    data[polar_col] = data[polar_col].clip(0.0, 180.0)

    r_max = float(data[r_col].quantile(r_max_quantile))
    if r_max <= 0:
        r_max = float(data[r_col].max())

    r_edges = np.linspace(0.0, r_max, r_bins + 1, dtype=np.float32)
    az_edges = np.linspace(0.0, 360.0, az_bins + 1, dtype=np.float32)
    polar_edges = np.linspace(0.0, 180.0, polar_bins + 1, dtype=np.float32)

    channels = sorted(data[residue_col].astype(str).unique()) if split_channels else ["all"]
    protein_ids = sorted(data[protein_col].astype(str).unique())

    records: list[dict] = []
    header_written = False
    eps_32 = np.float32(eps)
    for protein_id in protein_ids:
        group = data.loc[data[protein_col].astype(str) == protein_id]
        row = {protein_col: protein_id}
        for channel in channels:
            channel_df = group if channel == "all" else group.loc[group[residue_col].astype(str) == channel]
            if channel_df.empty:
                hist = np.zeros(r_bins * az_bins * polar_bins, dtype=np.float32)
            else:
                points = channel_df[[r_col, az_col, polar_col]].to_numpy(np.float32)
                hist, _ = np.histogramdd(points, bins=[r_edges, az_edges, polar_edges])
                hist = hist.astype(np.float32, copy=False).ravel()

            vec = hist / (hist.sum(dtype=np.float32) + eps_32) if l1_normalize else hist
            channel_prefix = "rdpfp_polar_hist" if channel == "all" else f"rdpfp_polar_hist_{channel.lower()}"
            for idx, value in enumerate(vec):
                row[f"{channel_prefix}_bin_{idx:03d}"] = float(value if value >= eps_32 else 0.0)
        records.append(row)

        if output_path is not None and len(records) >= write_batch_size:
            header_written = flush_rows(records, output_path, header_written)

    if output_path is not None:
        flush_rows(records, output_path, header_written)
        return pd.DataFrame()
    return pd.DataFrame(records)


# ── Polar Gaussian fingerprint ────────────────────────────────
def build_polar_gaussian_fingerprint(
    polar_df: pd.DataFrame,
    protein_col: str = "protein_id",
    r_col: str = "neg_polar_aligned_radius_norm",
    az_col: str = "neg_polar_aligned_phi_deg",
    polar_col: str = "neg_polar_aligned_theta_deg",
    r_bins: int = R_BINS,
    az_bins: int = AZ_BINS,
    polar_bins: int = POLAR_BINS,
    sigma_r: float | None = None,
    sigma_az: float | None = None,
    sigma_po: float | None = None,
    eps: float = 1e-12,
    output_path: Path | None = None,
    write_batch_size: int = WRITE_BATCH_SIZE,
) -> pd.DataFrame:
    r_edges = np.linspace(0.0, 1.0, r_bins + 1, dtype=np.float32)
    az_edges = np.linspace(0.0, 360.0, az_bins + 1, dtype=np.float32)
    po_edges = np.linspace(0.0, 180.0, polar_bins + 1, dtype=np.float32)

    r_centers = ((r_edges[:-1] + r_edges[1:]) / 2).astype(np.float32, copy=False)
    az_centers = ((az_edges[:-1] + az_edges[1:]) / 2).astype(np.float32, copy=False)
    po_centers = ((po_edges[:-1] + po_edges[1:]) / 2).astype(np.float32, copy=False)

    sigma_r = np.float32(sigma_r or (r_edges[1] - r_edges[0]) / 2)
    sigma_az = np.float32(sigma_az or (az_edges[1] - az_edges[0]) / 2)
    sigma_po = np.float32(sigma_po or (po_edges[1] - po_edges[0]) / 2)
    eps_32 = np.float32(eps)

    def gaussian(dist, sigma):
        dist_32 = np.asarray(dist, dtype=np.float32)
        sigma_32 = np.float32(sigma)
        return np.exp(np.float32(-0.5) * (dist_32 / sigma_32) ** 2).astype(np.float32, copy=False)

    records: list[dict] = []
    header_written = False
    for protein_id, group in polar_df.groupby(protein_col):
        r = group[r_col].to_numpy(np.float32)[:, None]
        phi = group[az_col].to_numpy(np.float32)[:, None]
        theta = group[polar_col].to_numpy(np.float32)[:, None]

        w_r = gaussian(np.abs(r - r_centers), sigma_r)
        w_po = gaussian(np.abs(theta - po_centers), sigma_po)
        dphi = np.abs(phi - az_centers)
        dphi = np.minimum(dphi, 360.0 - dphi)
        w_az = gaussian(dphi, sigma_az)

        hist = np.einsum("nr,na,np->rap", w_r, w_az, w_po, dtype=np.float32)
        vec = hist.ravel()

        records.append({
            protein_col: protein_id,
            **{f"rdpfp_polar_gaussian_bin_{i:03d}": float(value if value >= eps_32 else 0.0)
               for i, value in enumerate(vec)},
        })

        if output_path is not None and len(records) >= write_batch_size:
            header_written = flush_rows(records, output_path, header_written)

    if output_path is not None:
        flush_rows(records, output_path, header_written)
        return pd.DataFrame()
    return pd.DataFrame(records)


# ── Run & save ────────────────────────────────────────────────
if __name__ == "__main__":
    hist_output = PROJECT_ROOT / "data" / "sheet" / "rd_pfp_polar_histogram_features.csv"
    if hist_output.exists():
        os.remove(hist_output)
    build_polar_hist_fingerprint(polar_df, output_path=hist_output, write_batch_size=WRITE_BATCH_SIZE)
    print(f"Saved: {hist_output}")

    gauss_output = PROJECT_ROOT / "data" / "sheet" / "rd_pfp_polar_gaussian_features.csv"
    if gauss_output.exists():
        os.remove(gauss_output)
    build_polar_gaussian_fingerprint(polar_df, output_path=gauss_output, write_batch_size=WRITE_BATCH_SIZE)
    print(f"Saved: {gauss_output}")
