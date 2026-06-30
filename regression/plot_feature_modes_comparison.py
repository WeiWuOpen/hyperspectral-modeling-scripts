import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch
import argparse
import glob
import re

def read_summary_data(file_path, feature_mode_key=None, read_folds=False):

    try:

        df = pd.read_csv(file_path)

        avg_row = df[df.iloc[:, 0] == 'Average']
        std_row = df[df.iloc[:, 0] == 'StdDev']

        if avg_row.empty or std_row.empty:
            print(f"Warning: Cannot find Average or StdDev row in {file_path}")
            return None, set(), None

        metrics_dict = {
            'means': {},
            'stds': {}
        }

        fold_data = None
        if read_folds:
            fold_data = {}
            fold_rows = df[~df.iloc[:, 0].isin(['Average', 'StdDev'])]
            if not fold_rows.empty:
                for _, row in fold_rows.iterrows():
                    fold = row.iloc[0]
                    fold_data[fold] = {}

        regressors_found = set()

        if feature_mode_key == 'feature_engineering':

            for col in df.columns[1:]:
                if 'R2' in col:
                    col_prefix = col.split('_')[0]
                    if col_prefix == 'FeatureEngineering':

                        regressors_found.add('feature_engineering')
                        metrics_dict['means'][col] = avg_row[col].values[0]
                        metrics_dict['stds'][col] = std_row[col].values[0]

                        if read_folds:
                            for _, row in fold_rows.iterrows():
                                fold = row.iloc[0]
                                if fold not in fold_data:
                                    fold_data[fold] = {}
                                if 'feature_engineering' not in fold_data[fold]:
                                    fold_data[fold]['feature_engineering'] = {}
                                fold_data[fold]['feature_engineering'][col] = row[col]
        else:

            for col in df.columns[1:]:
                if 'R2' in col:
                    col_parts = col.split('_')
                    if len(col_parts) >= 2:
                        regressor = col_parts[0].lower()
                        regressors_found.add(regressor)
                        metrics_dict['means'][col] = avg_row[col].values[0]
                        metrics_dict['stds'][col] = std_row[col].values[0]

                        if read_folds:
                            for _, row in fold_rows.iterrows():
                                fold = row.iloc[0]
                                if fold not in fold_data:
                                    fold_data[fold] = {}
                                if regressor not in fold_data[fold]:
                                    fold_data[fold][regressor] = {}
                                fold_data[fold][regressor][col] = row[col]

        return metrics_dict, regressors_found, fold_data

    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return None, set(), None

def create_all_in_one_comparison(data_dict, regressor_types, output_path, feature_mode_names=None):

    if feature_mode_names is None:
        feature_mode_names = {
            'feature_engineering': 'Feature\nEngineering',
            'original': 'Original\nFeatures',
            'all_high_dim': 'All High-dim\nFeatures'
        }

    plt.figure(figsize=(14, 8), dpi=600)

    regressor_colors = {
        'adaboost': '#3498db',
        'randomforest': '#2ecc71',
        'xgboost': '#e74c3c',
        'svr': '#9b59b6',
        'pls': '#f39c12',
        'feature_engineering': '#34495e'
    }

    feature_modes = list(data_dict.keys())
    if 'feature_engineering' in feature_modes:
        feature_modes.remove('feature_engineering')
        feature_modes.insert(0, 'feature_engineering')

    n_feature_modes = len(feature_modes)
    n_regressors = len(regressor_types)

    group_width = 0.8
    bar_width = group_width / n_regressors
    indices = np.arange(n_feature_modes)

    for r_idx, regressor_type in enumerate(regressor_types):
        r2_means = []
        r2_stds = []

        for mode in feature_modes:

            r2_mean = None
            r2_std = None

            if mode in data_dict and regressor_type in data_dict[mode]:
                for col in data_dict[mode][regressor_type]['means'].keys():

                    if mode == 'feature_engineering' and regressor_type == 'feature_engineering':
                        if 'FeatureEngineering_Test_R2' in col:
                            r2_mean = data_dict[mode][regressor_type]['means'][col]
                            r2_std = data_dict[mode][regressor_type]['stds'][col]
                            break
                    elif f'{regressor_type.capitalize()}_Test_R2' in col:
                        r2_mean = data_dict[mode][regressor_type]['means'][col]
                        r2_std = data_dict[mode][regressor_type]['stds'][col]
                        break

            if r2_mean is None:
                r2_mean = np.nan
                r2_std = np.nan

            r2_means.append(r2_mean)
            r2_stds.append(r2_std)

        bar_positions = indices + (r_idx - n_regressors/2 + 0.5) * bar_width

        color = regressor_colors.get(regressor_type.lower(), f'C{r_idx}')
        label = "Feature Engineering" if regressor_type == 'feature_engineering' else regressor_type.capitalize()
        bars = plt.bar(bar_positions, r2_means, bar_width, color=color,
                     alpha=0.85, edgecolor='black', linewidth=1,
                     label=label)

        plt.errorbar(bar_positions, r2_means, yerr=r2_stds, fmt='none',
                   color='black', capsize=3, capthick=1, elinewidth=1)

        for i, bar in enumerate(bars):
            height = bar.get_height()
            if not np.isnan(height) and height > 0:
                plt.text(bar.get_x() + bar.get_width()/2., height + r2_stds[i] + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=7,
                       rotation=45)

    plt.ylabel('Test R²', fontsize=14)
    plt.xlabel('Feature Mode', fontsize=14)

    plt.ylim([0, 1.05])

    plt.xticks(indices, custom_labels := [feature_mode_names.get(mode, mode) for mode in feature_modes], fontsize=12)
    plt.yticks(fontsize=10)

    plt.legend(fontsize=10, title="Regressor Type", title_fontsize=12, loc='upper right')

    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.title('Comparison of R² Performance Across Feature Modes and Regressors', fontsize=16, pad=15)

    plt.subplots_adjust(bottom=0.2)

    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    print(f"Saved all-in-one comparison: {output_path}")

    plt.close()

def create_best_folds_comparison(best_fold_data, regressor_types, output_path, feature_mode_names=None, top_n=3):

    if feature_mode_names is None:
        feature_mode_names = {
            'feature_engineering': 'Feature\nEngineering',
            'original': 'Original\nFeatures',
            'all_high_dim': 'All High-dim\nFeatures'
        }

    plt.figure(figsize=(14, 8), dpi=600)

    regressor_colors = {
        'adaboost': '#3498db',
        'randomforest': '#2ecc71',
        'xgboost': '#e74c3c',
        'svr': '#9b59b6',
        'pls': '#f39c12',
        'feature_engineering': '#34495e'
    }

    feature_modes = list(best_fold_data.keys())
    if 'feature_engineering' in feature_modes:
        feature_modes.remove('feature_engineering')
        feature_modes.insert(0, 'feature_engineering')

    n_feature_modes = len(feature_modes)
    n_regressors = len(regressor_types)

    group_width = 0.8
    bar_width = group_width / n_regressors
    indices = np.arange(n_feature_modes)

    for r_idx, regressor_type in enumerate(regressor_types):
        r2_means = []
        r2_stds = []

        for mode in feature_modes:

            r2_mean = np.nan
            r2_std = np.nan

            if mode in best_fold_data and regressor_type in best_fold_data[mode]:
                r2_mean = best_fold_data[mode][regressor_type]['mean']
                r2_std = best_fold_data[mode][regressor_type]['std']

            r2_means.append(r2_mean)
            r2_stds.append(r2_std)

        bar_positions = indices + (r_idx - n_regressors/2 + 0.5) * bar_width

        color = regressor_colors.get(regressor_type.lower(), f'C{r_idx}')
        label = "Feature Engineering" if regressor_type == 'feature_engineering' else regressor_type.capitalize()
        bars = plt.bar(bar_positions, r2_means, bar_width, color=color,
                     alpha=0.85, edgecolor='black', linewidth=1,
                     label=label)

        plt.errorbar(bar_positions, r2_means, yerr=r2_stds, fmt='none',
                   color='black', capsize=3, capthick=1, elinewidth=1)

        for i, bar in enumerate(bars):
            height = bar.get_height()
            if not np.isnan(height) and height > 0:
                plt.text(bar.get_x() + bar.get_width()/2., height + r2_stds[i] + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=7,
                       rotation=45)

    plt.ylabel('Test R²', fontsize=14)
    plt.xlabel('Feature Mode', fontsize=14)

    plt.ylim([0, 1.05])

    plt.xticks(indices, custom_labels := [feature_mode_names.get(mode, mode) for mode in feature_modes], fontsize=12)
    plt.yticks(fontsize=10)

    plt.legend(fontsize=10, title="Regressor Type", title_fontsize=12, loc='upper right')

    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.title(f'Comparison of Top {top_n} Folds R² Performance', fontsize=16, pad=15)

    plt.subplots_adjust(bottom=0.2)

    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    print(f"Saved best folds comparison: {output_path}")

    plt.close()

def process_feature_files(results_dir, preproc_method, read_folds=False):

    data_dict = {}
    all_regressors = set()
    fold_data_dict = {} if read_folds else None

    feature_mode_names = {
        'feature_engineering': 'Feature\nEngineering',
        'original': 'Original\nFeatures',
        'all_high_dim': 'All High-dim\nFeatures'
    }

    feature_files = {
        'feature_engineering': f"{preproc_method}_FeatureEngineering_nested_cv_summary.csv",
        'original': f"{preproc_method}_original_features_nested_cv_summary.csv",
        'all_high_dim': f"{preproc_method}_all_high_dim_features_nested_cv_summary.csv"
    }

    for mode_key, file_name in feature_files.items():
        file_path = os.path.join(results_dir, file_name)

        if os.path.exists(file_path):
            print(f"Processing {mode_key} file: {file_path}")

            metrics_data, regressors, fold_data = read_summary_data(file_path, mode_key, read_folds)

            if metrics_data:

                if mode_key not in data_dict:
                    data_dict[mode_key] = {}

                if read_folds and fold_data:
                    fold_data_dict[mode_key] = fold_data

                if mode_key == 'feature_engineering':
                    data_dict[mode_key]['feature_engineering'] = metrics_data
                    all_regressors.add('feature_engineering')
                else:

                    for regressor in regressors:
                        data_dict[mode_key][regressor] = metrics_data
                        all_regressors.add(regressor)
            else:
                print(f"Warning: Could not extract metrics from {file_path}")
        else:
            print(f"Warning: File not found: {file_path}")

    return data_dict, all_regressors, fold_data_dict

def calculate_best_folds(fold_data_dict, top_n=3):

    best_fold_data = {}

    for mode, fold_data in fold_data_dict.items():
        best_fold_data[mode] = {}

        regressor_performances = {}

        for fold, regressors in fold_data.items():
            for regressor, metrics in regressors.items():
                if regressor not in regressor_performances:
                    regressor_performances[regressor] = []

                r2_value = None
                for metric, value in metrics.items():
                    if 'Test_R2' in metric:
                        r2_value = value
                        break

                if r2_value is not None:
                    regressor_performances[regressor].append((fold, r2_value))

        for regressor, performances in regressor_performances.items():

            performances.sort(key=lambda x: x[1], reverse=True)

            best_n = performances[:top_n]

            if best_n:

                values = [p[1] for p in best_n]
                best_fold_data[mode][regressor] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'folds': [p[0] for p in best_n]
                }

    return best_fold_data

def main():

    parser = argparse.ArgumentParser(description='Generate performance comparison plots for different feature modes and regressors')
    parser.add_argument('--results_dir', type=str, default='./',
                      help='Directory containing the training result CSV files')
    parser.add_argument('--output_dir', type=str, default='./feature_mode_comparison_plots',
                      help='Directory where output plots will be saved')
    parser.add_argument('--preproc_method', type=str, default='SNV',
                      help='Name of preprocessing method (e.g., SNV, MSC, SG)')
    parser.add_argument('--top_n', type=int, default=3,
                     help='Number of top performing folds to include in the best folds plot')

    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    feature_mode_names = {
        'feature_engineering': 'Feature\nEngineering',
        'original': 'Original\nFeatures',
        'all_high_dim': 'All High-dim\nFeatures'
    }

    data_dict, all_regressors, fold_data_dict = process_feature_files(args.results_dir, args.preproc_method, read_folds=True)

    if not data_dict:
        print(f"Error: No valid data found for preprocessing method '{args.preproc_method}'")
        return

    regressor_list = sorted([r for r in all_regressors if r != 'feature_engineering'])
    if 'feature_engineering' in all_regressors:
        regressor_list.append('feature_engineering')

    print(f"Found regressors: {regressor_list}")
    print(f"Found feature modes: {list(data_dict.keys())}")

    all_in_one_path = os.path.join(output_dir, f"{args.preproc_method}_all_comparisons.png")
    create_all_in_one_comparison(
        data_dict,
        regressor_list,
        all_in_one_path,
        feature_mode_names=feature_mode_names
    )

    if fold_data_dict:

        best_fold_data = calculate_best_folds(fold_data_dict, top_n=args.top_n)

        best_folds_path = os.path.join(output_dir, f"{args.preproc_method}_top{args.top_n}_folds_comparisons.png")
        create_best_folds_comparison(
            best_fold_data,
            regressor_list,
            best_folds_path,
            feature_mode_names=feature_mode_names,
            top_n=args.top_n
        )

    print(f"All plots completed for {args.preproc_method} preprocessing method!")

if __name__ == "__main__":
    main()
