from pathlib import Path
from sys import argv

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from final_model_functions import run_leave_some_known_mimic_out_screening


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_SHEET_DIR = PROJECT_ROOT / "data" / "sheet"
TARGET_COL = "label_dna_mimic"
OUTPUT_DIR = PROJECT_ROOT / "result" / "screening_results" 
MODEL_DIR = PROJECT_ROOT / "models" / "screening_models"
HELD_OUT_SIZE = 3
N_ITERATIONS = 50
RANDOM_STATE = 42

DEFAULT_FEATURE_COLS = [
    "basic_negative_residue_ratio",
    "neg_helical_theta_regularity",
    "rdpfp_hist_nxn_bin_007",
    "spatial_nearest_neighbor_distance_mean",
    "rdpfp_hist_nxcenter_bin_018",
    "neg_helical_phi_periodicity_score",
    "rdpfp_polar_gaussian_bin_037",
    "rdpfp_hist_nxcenter_bin_025",
]

SHEET_FILES = {
    "features_df": DATA_SHEET_DIR / "protein_basic_features.csv",
    "spatial_df": DATA_SHEET_DIR / "protein_negative_charge_spatial_features.csv",
    "negative_distribution_df": DATA_SHEET_DIR / "negative_charge_distribution_features_aligned.csv",
    "helical_df": DATA_SHEET_DIR / "negative_residue_helical_features_aligned.csv",
    "rd_pfp_distance_histogram_df": DATA_SHEET_DIR / "rd_pfp_distance_histogram_features.csv",
    "rd_pfp_gaussian_distance_df": DATA_SHEET_DIR / "rd_pfp_gaussian_distance_features.csv",
    "rd_pfp_polar_histogram_df": DATA_SHEET_DIR / "rd_pfp_polar_histogram_features.csv",
    "rd_pfp_polar_gaussian_df": DATA_SHEET_DIR / "rd_pfp_polar_gaussian_features.csv",
    "rd_pfp_distance_histogram_summary_df": DATA_SHEET_DIR / "rd_pfp_distance_histogram_summary.csv",
    "rd_pfp_gaussian_distance_summary_df": DATA_SHEET_DIR / "rd_pfp_gaussian_distance_summary.csv",
    "rd_pfp_polar_histogram_summary_df": DATA_SHEET_DIR / "rd_pfp_polar_histogram_summary.csv",
    "rd_pfp_polar_gaussian_summary_df": DATA_SHEET_DIR / "rd_pfp_polar_gaussian_summary.csv",
    "acidic_df": DATA_SHEET_DIR / "acidic_patch_results.csv",
}

def build_model(choose_model="DT"):
    models = {
        "LR": LogisticRegression(
            l1_ratio=0.5,               # 使用 L1 正則化進行特徵稀疏化（自動選取特徵）
            solver='saga',              # 小數據集下 L1 正則化的標準求解器
            C=1,                      # 正則化強度倒數，值越小正則化越強，防止過擬合
            class_weight='balanced',    # 自動根據 19:33 的比例調整權重，補償樣本不平衡
            max_iter=5000,
            random_state=42),
        "SVM": SVC(probability=True),
        "RF": RandomForestClassifier(n_estimators=100, random_state=42),
        "DT": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "XGB": XGBClassifier(
            n_estimators=100,           # 樹的數量
            learning_rate=0.05,         # 較低的學習率配上較多的樹通常更穩定
            max_depth=3,                # 限制深度防止過擬合 (Master's level 建議)
            scale_pos_weight=1.73,      # 解決 19 vs 33 的不平衡 
            subsample=0.8,              # 隨機採樣蛋白質
            colsample_bytree=0.8,       # 隨機採樣特徵 (RD-PFP bins) 
            gamma=0.2,                  # 防止微小分割
            eval_metric=['logloss', 'aucpr'], # 同時監控兩項指標
            random_state=42)
    }
    return models.get(choose_model)


def load_all_features() -> pd.DataFrame:
    all_df = {name: pd.read_csv(path) for name, path in SHEET_FILES.items()}

    merged_df = all_df["features_df"].copy()
    for key, frame in all_df.items():
        if key == "features_df":
            continue
        merged_df = merged_df.merge(frame, on="protein_id", how="left")

    return merged_df

def screening_run(held_out_size=HELD_OUT_SIZE, choose_model="DT"):
    df = load_all_features()
    model = build_model(choose_model=choose_model)

    rankings_df, held_out_summary_df, metrics_df, aggregated_summary_df = (
        run_leave_some_known_mimic_out_screening(
            df=df,
            feature_cols=DEFAULT_FEATURE_COLS,
            target_col=TARGET_COL,
            model=model,
            held_out_size=held_out_size,
            n_iterations=N_ITERATIONS,
            random_state=RANDOM_STATE,
            select_features=None,
            output_dir=str(OUTPUT_DIR / f"held_out_{held_out_size}"),
            model_dir=str(MODEL_DIR / f"held_out_{held_out_size}"),
            k_values=[10, 20, 50, 100],
        )
    )

    print("\n[screening] aggregated summary")
    print(aggregated_summary_df.to_string(index=False))

    print("\n[screening] top held-out mimic ranks")
    print(held_out_summary_df.head(20).to_string(index=False))

    print("\n[screening] outputs")
    print(f"number of unknown mimics and held out per iteration: {len(rankings_df[rankings_df['iteration'] == 0])}")  # Assuming it's the same for all iterations
    print(f"rankings rows: {len(rankings_df)}")
    print(f"held-out summary rows: {len(held_out_summary_df)}")
    print(f"metrics rows: {len(metrics_df)}")

if __name__ == "__main__":
    if len(argv) < 3:
        print("Usage: python screening_run.py [model] [held_out_size]")
    else:
        model = str(argv[1])
        held_out_size = int(argv[2])
        print(f"\n\n=== Running screening with held_out_size={held_out_size} and model={model} ===")
        screening_run(held_out_size=held_out_size, choose_model=model)

                    