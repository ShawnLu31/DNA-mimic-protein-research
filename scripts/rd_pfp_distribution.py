"""RD-PFP distribution summary statistics.

Compresses the four high-dimensional RD-PFP fingerprints into per-protein
summary statistics (mean, std, skew, kurtosis, entropy, peak_bin, peak_val, com).

Outputs:
  ../data/sheet/rd_pfp_distance_histogram_summary.csv
  ../data/sheet/rd_pfp_gaussian_distance_summary.csv
  ../data/sheet/rd_pfp_polar_histogram_summary.csv
  ../data/sheet/rd_pfp_polar_gaussian_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import entropy as sp_entropy
from scipy.stats import kurtosis, skew

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHEET_DIR = PROJECT_ROOT / "data" / "sheet"


# ── Summary helper ────────────────────────────────────────────
def histogram_summary(hist: np.ndarray, prefix: str) -> dict:
    eps = 1e-12
    hist = np.nan_to_num(np.asarray(hist, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(hist)
    indices = np.arange(n, dtype=float)
    total = float(hist.sum())

    mean_val = float(np.mean(hist))
    std_val = float(np.std(hist)) if len(hist) > 0 else 0.0
    skew_val = float(np.nan_to_num(skew(hist), nan=0.0, posinf=0.0, neginf=0.0)) if len(hist) > 0 else 0.0
    kurt_val = float(np.nan_to_num(kurtosis(hist), nan=0.0, posinf=0.0, neginf=0.0)) if len(hist) > 0 else 0.0
    prob = hist / (total + eps)
    ent_val = float(np.nan_to_num(sp_entropy(prob), nan=0.0, posinf=0.0, neginf=0.0)) if len(hist) > 0 else 0.0
    peak_idx = int(np.argmax(hist)) if len(hist) > 0 else 0
    peak_val = float(hist[peak_idx])
    com_val = float(np.dot(indices, hist) / (total + eps))

    return {
        f"{prefix}_mean": mean_val,
        f"{prefix}_std": std_val,
        f"{prefix}_skew": skew_val,
        f"{prefix}_kurtosis": kurt_val,
        f"{prefix}_entropy": ent_val,
        f"{prefix}_peak_bin": peak_idx,
        f"{prefix}_peak_val": peak_val,
        f"{prefix}_com": com_val,
    }


def summarize_fingerprint(
    df: pd.DataFrame,
    groups: list[tuple[str, str]],
    output_csv: Path,
) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        r = {"protein_id": row["protein_id"]}
        for col_prefix, stat_prefix in groups:
            cols = [c for c in df.columns if c.startswith(col_prefix)]
            hist = np.nan_to_num(row[cols].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
            r.update(histogram_summary(hist, stat_prefix))
        records.append(r)

    result_df = pd.DataFrame(records).sort_values("protein_id").reset_index(drop=True)
    num_cols = [c for c in result_df.columns if c != "protein_id"]
    result_df[num_cols] = result_df[num_cols].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    result_df.to_csv(str(output_csv), index=False)
    print(f"Saved {output_csv}  shape={result_df.shape}")
    return result_df

if __name__ == "__main__":
    # ── 1. Distance histogram ─────────────────────────────────────
    dist_hist_df = pd.read_csv(SHEET_DIR / "rd_pfp_distance_histogram_features.csv")
    summarize_fingerprint(dist_hist_df, [
        ("rdpfp_hist_nxn_bin_",      "rdpfp_dist_nxn"),
        ("rdpfp_hist_nxother_bin_",  "rdpfp_dist_nxother"),
        ("rdpfp_hist_nxcenter_bin_", "rdpfp_dist_nxcenter"),
    ], SHEET_DIR / "rd_pfp_distance_histogram_summary.csv")

    # ── 2. Gaussian distance ──────────────────────────────────────
    gauss_dist_df = pd.read_csv(SHEET_DIR / "rd_pfp_gaussian_distance_features.csv")
    summarize_fingerprint(gauss_dist_df, [
        ("rdpfp_gaussian_distance_nxn_bin_",      "rdpfp_gauss_nxn"),
        ("rdpfp_gaussian_distance_nxother_bin_",  "rdpfp_gauss_nxother"),
        ("rdpfp_gaussian_distance_nxcenter_bin_", "rdpfp_gauss_nxcenter"),
    ], SHEET_DIR / "rd_pfp_gaussian_distance_summary.csv")

    # ── 3. Polar histogram ────────────────────────────────────────
    polar_hist_df = pd.read_csv(SHEET_DIR / "rd_pfp_polar_histogram_features.csv")
    summarize_fingerprint(polar_hist_df, [
        ("rdpfp_polar_hist_bin_", "rdpfp_polar_hist"),
    ], SHEET_DIR / "rd_pfp_polar_histogram_summary.csv")

    # ── 4. Polar Gaussian ─────────────────────────────────────────
    polar_gauss_df = pd.read_csv(SHEET_DIR / "rd_pfp_polar_gaussian_features.csv")
    summarize_fingerprint(polar_gauss_df, [
        ("rdpfp_polar_gaussian_bin_", "rdpfp_polar_gauss"),
    ], SHEET_DIR / "rd_pfp_polar_gaussian_summary.csv")
