from final_model_functions import (
    train_final_model, 
    train_cv_models
    )
import pandas as pd
from sklearn.linear_model import LogisticRegression

all_df = {
    "features_df": pd.read_csv("../data/sheet/protein_basic_features.csv"),
    "spatial_df": pd.read_csv("../data/sheet/protein_negative_charge_spatial_features.csv"),
    "helical_df": pd.read_csv("../data/sheet/negative_residue_helical_features_aligned.csv"),
    "rd_pfp_distance_histogram_df": pd.read_csv("../data/sheet/rd_pfp_distance_histogram_features.csv"),
    "rd_pfp_gaussian_distance_df": pd.read_csv("../data/sheet/rd_pfp_gaussian_distance_features.csv"),
    "rd_pfp_polar_histogram_df": pd.read_csv("../data/sheet/rd_pfp_polar_histogram_features.csv"),
    "rd_pfp_polar_gaussian_df": pd.read_csv("../data/sheet/rd_pfp_polar_gaussian_features.csv"),
    "acidic_df": pd.read_csv("../data/sheet/acidic_patch_results.csv"),
}

feature_name = 'select_freq_03'
feature_cols = [
    'basic_negative_residue_ratio', 
    'neg_helical_phi_periodicity_score', 
    'neg_helical_theta_regularity', 
    'rdpfp_gaussian_distance_nxcenter_bin_005', 
    'neg_helical_index', 
    'neg_helical_xy_radius_variance', 
    'rdpfp_gaussian_distance_nxcenter_bin_006', 
    'acidic_patch_score', 
    'rdpfp_gaussian_distance_nxcenter_bin_004', 
    'spatial_radius_min', 
    'rdpfp_polar_hist_bin_054'
]

if __name__ == "__main__":
    # Merge dataframes on 'protein_id'
    labeled_df = all_df["features_df"]
    for key in all_df:
        if key != "features_df":
            labeled_df = labeled_df.merge(all_df[key], on='protein_id', how='left')

    # Define feature sets for different experiments
    rdpfp_hist = [col for col in all_df["rd_pfp_distance_histogram_df"].columns if col.startswith('rdpfp_hist')]
    rdpfp_gaussian = [col for col in all_df["rd_pfp_gaussian_distance_df"].columns if col.startswith('rdpfp_gaussian_distance')]
    rdpfp_polar_hist = [col for col in all_df["rd_pfp_polar_histogram_df"].columns if col.startswith('rdpfp_polar_hist')]
    rdpfp_polar_gaussian = [col for col in all_df["rd_pfp_polar_gaussian_df"].columns if col.startswith('rdpfp_polar_gaussian')]

    lr = LogisticRegression(
        l1_ratio=0.5,               # 使用 L1 正則化進行特徵稀疏化（自動選取特徵）
        solver='saga',         # 小數據集下 L1 正則化的標準求解器
        C=2,                      # 正則化強度倒數，值越小正則化越強，防止過擬合
        class_weight='balanced',    # 自動根據 19:33 的比例調整權重，補償樣本不平衡
        max_iter=5000,
        random_state=42
        )

    # final model
    model_path = train_final_model(labeled_df, feature_cols, "label_dna_mimic", lr, feature_name)
    print(f"Final model saved to: {model_path}")
    # final model CV
    fold_folder_path = train_cv_models(labeled_df, feature_cols, "label_dna_mimic", lr, feature_name)
    print(f"CV models saved to: {fold_folder_path}")