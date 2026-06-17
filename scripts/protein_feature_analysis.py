import matplotlib.pyplot as plt
from scipy import stats
import numpy as np
import pandas as pd

from pathlib import Path

def load_and_prepare_data(
    features_path,
    labels_path
):
    """讀取資料並合併標籤。"""
    features_df = pd.read_csv(features_path)
    labels_df = pd.read_csv(labels_path)

    if 'label_dna_mimic' in features_df.columns:
        combined_df = features_df.copy()
    else:
        combined_df = features_df.join(labels_df['label_dna_mimic'])

    combined_df['label_dna_mimic'] = combined_df['label_dna_mimic'].astype(int)

    mimic = combined_df[combined_df['label_dna_mimic'] == 1]
    non_mimic = combined_df[combined_df['label_dna_mimic'] == 0]

    print(f"✓ 已載入 {len(combined_df)} 個蛋白質")
    print(f"  - DNA mimic: {combined_df['label_dna_mimic'].sum()}")
    print(f"  - Non-mimic: {len(combined_df) - combined_df['label_dna_mimic'].sum()}")

    return combined_df, mimic, non_mimic


def calculate_feature_statistics(combined_df, mimic, non_mimic):
    """數據計算：描述統計、t-test、Mann-Whitney U、Cohen's d、Fisher ratio。"""
    exclude_cols = {'protein_id', 'label_dna_mimic'}
    feature_cols = [
        col for col in combined_df.columns
        if col not in exclude_cols and pd.api.types.is_numeric_dtype(combined_df[col])
    ]

    stats_results = []

    for feature in feature_cols:
        mimic_vals = mimic[feature].dropna()
        non_mimic_vals = non_mimic[feature].dropna()

        if len(mimic_vals) == 0 or len(non_mimic_vals) == 0:
            continue

        mimic_mean = mimic_vals.mean()
        mimic_std = mimic_vals.std()
        non_mimic_mean = non_mimic_vals.mean()
        non_mimic_std = non_mimic_vals.std()

        try:
            t_stat, t_p_value = stats.ttest_ind(
                mimic_vals,
                non_mimic_vals,
                equal_var=False,
                nan_policy='omit'
            )
        except Exception:
            t_stat, t_p_value = np.nan, np.nan

        try:
            mw_stat, mw_p_value = stats.mannwhitneyu(
                mimic_vals,
                non_mimic_vals,
                alternative='two-sided'
            )
        except Exception:
            mw_stat, mw_p_value = np.nan, np.nan

        denom = len(mimic_vals) + len(non_mimic_vals) - 2
        if denom > 0:
            pooled_std = np.sqrt(
                (
                    (len(mimic_vals) - 1) * mimic_std**2 +
                    (len(non_mimic_vals) - 1) * non_mimic_std**2
                ) / denom
            )
        else:
            pooled_std = 0

        cohens_d = (mimic_mean - non_mimic_mean) / pooled_std if pooled_std > 0 else 0
        fisher_ratio = (mimic_mean - non_mimic_mean)**2 / (mimic_std**2 + non_mimic_std**2 + 1e-10)

        stats_results.append({
            'Feature': feature,
            'Mimic_Mean': mimic_mean,
            'Mimic_Std': mimic_std,
            'NonMimic_Mean': non_mimic_mean,
            'NonMimic_Std': non_mimic_std,
            'Mean_Diff': mimic_mean - non_mimic_mean,
            't_stat': t_stat,
            't_p_value': t_p_value,
            'mw_stat': mw_stat,
            'mw_p_value': mw_p_value,
            'cohens_d': cohens_d,
            'Fisher_Ratio': fisher_ratio,
            'significant': 'Yes' if (pd.notna(t_p_value) and t_p_value < 0.05) or (pd.notna(mw_p_value) and mw_p_value < 0.05) else 'No'
        })

    stats_df = pd.DataFrame(stats_results)

    if stats_df.empty:
        print("⚠ 沒有可分析的數值特徵")
        return stats_df

    stats_df = stats_df.sort_values('t_p_value', na_position='last').reset_index(drop=True)
    return stats_df


def display_ranked_results(stats_df):
    """排序呈現：依 p-value 與 Fisher ratio 顯示。"""
    if stats_df.empty:
        return

    print("\n" + "=" * 80)
    print("特徵差異分析（Mimic vs Non-Mimic）")
    print("=" * 80)

    print("\n【所有特徵排序 - 按 t-test p-value 從小到大】")
    print(
        stats_df[
            ['Feature', 'Mimic_Mean', 'NonMimic_Mean', 'Mean_Diff', 't_p_value', 'mw_p_value', 'cohens_d', 'significant']
        ].to_string(index=False)
    )

    sig_features = stats_df[(stats_df['t_p_value'] < 0.05) | (stats_df['mw_p_value'] < 0.05)]
    print(f"\n✓ 顯著特徵（t-test 或 Mann-Whitney p < 0.05）: {len(sig_features)} 個")
    if not sig_features.empty:
        print(sig_features[['Feature', 't_p_value', 'mw_p_value', 'cohens_d', 'significant']].to_string(index=False))

    print("\n" + "=" * 80)
    print("特徵判別力排序（Fisher Ratio 按大小排列）")
    print("=" * 80)

    sep_df = stats_df[['Feature', 'Fisher_Ratio', 't_p_value', 'mw_p_value', 'cohens_d']].sort_values(
        'Fisher_Ratio', ascending=False
    )
    print("\n【所有特徵 - Fisher 判別率排序】")
    print(sep_df.to_string(index=False))


def save_statistics(stats_df, output_path):
    """儲存統計結果。"""
    if stats_df.empty:
        return
    if output_path is None:
        print("\n⚠ 沒有指定輸出路徑，統計結果未儲存。")
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats_df.to_excel(output_path, index=False)
    print(f"\n✓ 統計結果已儲存至 {output_path}")


def plot_top_features(stats_df, mimic, non_mimic, output_path, top_n=6):
    """畫圖：顯示最顯著特徵的箱線圖。"""
    if stats_df.empty:
        return
    if output_path is None:
        print("\n⚠ 没有指定输出路径，图表未保存。")

    top_n = min(top_n, len(stats_df))
    n_cols = 3
    n_rows = int(np.ceil(top_n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = np.array(axes).reshape(-1)

    for idx, (_, row) in enumerate(stats_df.head(top_n).iterrows()):
        feature = row['Feature']
        ax = axes[idx]

        data_to_plot = [mimic[feature].dropna(), non_mimic[feature].dropna()]
        bp = ax.boxplot(data_to_plot, tick_labels=['Mimic', 'Non-Mimic'], patch_artist=True)

        for patch, color in zip(bp['boxes'], ['lightblue', 'lightcoral']):
            patch.set_facecolor(color)

        ax.set_ylabel(feature)
        ax.set_title(
            f"{feature}\n"
            f"t-test p={row['t_p_value']:.4f}, MW p={row['mw_p_value']:.4f}\n"
            f"Cohen's d={row['cohens_d']:.3f}"
        )
        ax.grid(True, alpha=0.3)

    for idx in range(top_n, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ 圖表已儲存至 {output_path}")
    plt.show()

def auto_run_analysis(
    features_path,
    labels_path,
    stats_output_path,
    plot_output_path
):
    combined_df, mimic, non_mimic = load_and_prepare_data(features_path, labels_path)
    stats_df = calculate_feature_statistics(combined_df, mimic, non_mimic)
    display_ranked_results(stats_df)
    save_statistics(stats_df, stats_output_path)
    plot_top_features(stats_df, mimic, non_mimic, plot_output_path)
