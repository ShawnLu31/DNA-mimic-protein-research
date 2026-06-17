from final_model_functions import (
    predict_final_model,
    predict_cv_models
    )
import pandas as pd

model_path = "../models/model/final_LogisticRegression_select_freq_03.joblib"
fold_folder_path = "../models/cv_model/"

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


    unknown_df = labeled_df[feature_cols + ["protein_id"] + ['label_dna_mimic']].copy()

    pred_df, metrics_df = predict_final_model(unknown_df, model_path, target_col="label_dna_mimic", output_dir="../result/final_model/")
    pred_cv_df, metrics_cv_df = predict_cv_models(unknown_df, fold_folder_path, target_col="label_dna_mimic", output_dir="../result/cv_model/")