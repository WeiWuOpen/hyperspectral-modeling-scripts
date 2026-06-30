import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec
import torch
from collections import deque
from sklearn.neighbors import KDTree
import subprocess
import re
import shutil
import glob

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

try:
    from fenlei.spectral_preprocessing import preprocess_spectra
except ImportError:
    print("警告: 无法导入 fenlei.spectral_preprocessing 模块")

def parse_arguments():
    parser = argparse.ArgumentParser(description='联合分类和回归预测处理。')

    parser.add_argument('--input_file', type=str, required=True,
                      help='输入光谱数据文件路径')

    parser.add_argument('--classification_script_path', type=str,
                      default=os.path.join(current_dir, "fenlei/predict_classification.py"),
                      help='分类预测脚本的路径（默认: fenlei/predict_classification.py）')
    parser.add_argument('--regression_script_path', type=str,
                      default=os.path.join(current_dir, "dingliang/train-regression/predict_regression.py"),
                      help='回归预测脚本的路径（默认: dingliang/train-regression/predict_regression.py）')

    parser.add_argument('--preproc_method', type=str, choices=['SG', 'SNV', 'MSC'], default="SNV",
                      help='预处理方法: "SG" (Savitzky-Golay滤波), "SNV" (标准正态变换), "MSC" (多元散射校正)')
    parser.add_argument('--window_length', type=int, default=15,
                      help='SG滤波窗口长度')
    parser.add_argument('--polyorder', type=int, default=3,
                      help='SG滤波多项式阶数')

    parser.add_argument('--classification_model_dir', type=str,
                      default="./model_results/fenlei/",
                      help='分类模型文件基础目录')
    parser.add_argument('--classification_model_type', type=str,
                      choices=['transformer', 'bilstm', 'cnn', 'all'],
                      default='all',
                      help='分类预测使用的模型类型')
    parser.add_argument('--classification_num_folds', type=int, default=5,
                      help='分类预测中每种模型使用的折数')
    parser.add_argument('--cascade_prediction', action='store_true',
                      help='分类预测开启级联预测: 先用phase1模型区分CK和非CK，然后用phase3模型预测非CK样本的具体类型')

    parser.add_argument('--regression_train_result_dir', type=str,
                      default="./transformer-adaboost_nestedcv/",
                      help='回归模型文件基础目录')
    parser.add_argument('--regression_num_models', type=int, default=5,
                      help='回归预测使用的模型数量')
    parser.add_argument('--regressor', type=str,
                      choices=['adaboost', 'xgboost', 'randomforest', 'svr', 'pls', 'none'],
                      default='adaboost',
                      help='回归器类型')
    parser.add_argument('--feature_mode', type=str,
                      choices=['all_high_dim_features', 'original_features'],
                      default='all_high_dim_features',
                      help='特征模式: "all_high_dim_features"表示transformer特征, "original_features"表示原始光谱数据')

    parser.add_argument('--batch_size', type=int, default=1024,
                      help='批处理大小，用于控制GPU内存使用')
    parser.add_argument('--device', type=str, default='cuda',
                      choices=['cuda', 'cpu'],
                      help='推理设备: "cuda"或"cpu"')
    parser.add_argument('--gpu', type=int, default=None,
                      help='指定使用的GPU编号 (如0, 1, 2...)')

    parser.add_argument('--output_dir', type=str,
                      default="./combined_results/",
                      help='联合预测结果输出目录')

    return parser.parse_args()

def extract_wavelengths_from_header(header):

    wavelengths = []

    for column in header[2:]:
        try:

            wavelength = float(column)
            wavelengths.append(wavelength)
        except ValueError:
            try:

                import re

                matches = re.findall(r'(\d+\.\d+)', column)
                if matches:

                    wavelength = float(matches[0])
                    wavelengths.append(wavelength)
                else:

                    if 'spe' in column:
                        parts = column.split('spe')
                        if len(parts) > 1:

                            columnx = parts[1].replace('...', '.').replace('.Nanometers.', '')

                            columnx = re.sub(r'[^\d.]', '', columnx)
                            wavelength = float(columnx)
                            wavelengths.append(wavelength)
            except Exception as e:

                print(f"无法从列名 '{column}' 提取波长: {e}")
                continue

    if len(wavelengths) == 0:
        print("警告: 未能从任何列名中提取波长值")
        return None

    if min(wavelengths) < 200 or max(wavelengths) > 2500:
        print(f"警告: 提取的波长范围 ({min(wavelengths)}-{max(wavelengths)}) 可能不合理")

    return np.array(wavelengths)

def run_classification_prediction(args, output_dir):

    print("\n" + "="*80)
    print("开始分类预测...")
    print("="*80)

    if not os.path.exists(args.classification_script_path):
        raise FileNotFoundError(f"分类预测脚本不存在: {args.classification_script_path}")

    cmd = [
        sys.executable,
        args.classification_script_path,
        f"--input_file={args.input_file}",
        f"--preproc_method={args.preproc_method}",
        f"--window_length={args.window_length}",
        f"--polyorder={args.polyorder}",
        f"--model_dir={args.classification_model_dir}",
        f"--output_dir={output_dir}",
        f"--batch_size={args.batch_size}",
        f"--model_type={args.classification_model_type}",
        f"--num_folds={args.classification_num_folds}",
        f"--device={args.device}"
    ]

    if args.cascade_prediction:
        cmd.append("--cascade_prediction")

    print("执行命令：", " ".join(cmd))
    process = subprocess.run(cmd, check=True, text=True)
    print(f"分类预测完成，返回码: {process.returncode}")

    input_file_name = os.path.basename(args.input_file)
    output_file_prefix = os.path.splitext(input_file_name)[0]

    if args.cascade_prediction:
        prediction_file = os.path.join(output_dir, f"{output_file_prefix}_classification_predictions.csv")
        prediction_column = 'cascade_ensemble'
    else:
        prediction_file = os.path.join(output_dir, f"{output_file_prefix}_classification_predictions.csv")
        prediction_column = 'ensemble_prediction'

    if not os.path.exists(prediction_file):
        raise FileNotFoundError(f"分类预测结果文件不存在: {prediction_file}")

    try:
        classification_results = pd.read_csv(prediction_file, sep='\t')

        if prediction_column not in classification_results.columns:
            available_columns = [col for col in classification_results.columns if 'prediction' in col.lower() or 'ensemble' in col.lower()]
            if available_columns:
                prediction_column = available_columns[0]
                print(f"未找到预期的预测列 '{prediction_column}'，使用替代列: {prediction_column}")
            else:
                raise ValueError(f"分类结果中未找到任何预测结果列")

        print(f"成功读取分类结果，使用列: {prediction_column}")
        return classification_results, prediction_column

    except Exception as e:
        print(f"读取分类结果时出错: {e}")
        raise

def run_regression_prediction(args, output_dir):

    print("\n" + "="*80)
    print("开始回归预测...")
    print("="*80)

    if not os.path.exists(args.regression_script_path):
        raise FileNotFoundError(f"回归预测脚本不存在: {args.regression_script_path}")

    cmd = [
        sys.executable,
        args.regression_script_path,
        f"--input_file={args.input_file}",
        f"--preproc_method={args.preproc_method}",
        f"--window_length={args.window_length}",
        f"--polyorder={args.polyorder}",
        f"--train_result_dir={args.regression_train_result_dir}",
        f"--output_dir={output_dir}",
        f"--batch_size={args.batch_size}",
        f"--regressor={args.regressor}",
        f"--feature_mode={args.feature_mode}",
        f"--num_models={args.regression_num_models}"
    ]

    if args.gpu is not None:
        cmd.append(f"--gpu={args.gpu}")

    print("执行命令：", " ".join(cmd))
    process = subprocess.run(cmd, check=True, text=True)
    print(f"回归预测完成，返回码: {process.returncode}")

    input_file_name = os.path.basename(args.input_file)
    output_file_prefix = os.path.splitext(input_file_name)[0]

    possible_file_patterns = [
        f"{output_file_prefix}_regressor_predicted_data.txt",
        f"{output_file_prefix}_transformer_predicted_data.txt",
        f"{output_file_prefix}_*_predicted_data.txt"
    ]

    prediction_file = None
    for pattern in possible_file_patterns:

        if '*' in pattern:
            matching_files = glob.glob(os.path.join(output_dir, pattern))
            if matching_files:
                prediction_file = matching_files[0]
                break
        else:
            file_path = os.path.join(output_dir, pattern)
            if os.path.exists(file_path):
                prediction_file = file_path
                break

    if not prediction_file or not os.path.exists(prediction_file):

        txt_files = glob.glob(os.path.join(output_dir, f"{output_file_prefix}*predicted*.txt"))
        if txt_files:
            prediction_file = txt_files[0]
            print(f"找到可能的回归预测结果文件: {os.path.basename(prediction_file)}")
        else:
            raise FileNotFoundError(f"回归预测结果文件不存在，尝试的路径模式: {possible_file_patterns}")

    try:
        regression_results = pd.read_csv(prediction_file, sep='\t')
        print(f"成功读取回归结果: {os.path.basename(prediction_file)}")
        return regression_results

    except Exception as e:
        print(f"读取回归结果时出错: {e}")
        raise

def combine_predictions(classification_results, regression_results, class_column):

    print("\n" + "="*80)
    print("合并分类和回归预测结果...")
    print("="*80)

    if (len(classification_results) != len(regression_results) or
        not np.array_equal(classification_results['x'], regression_results['x']) or
        not np.array_equal(classification_results['y'], regression_results['y'])):
        raise ValueError("分类和回归结果的行数或坐标不匹配，无法正确合并")

    combined_results = classification_results.copy()

    combined_results['original_predicted_value'] = regression_results['predicted_value']

    combined_results['adjusted_predicted_value'] = combined_results.apply(
        lambda row: 1.0 if (any(ck_label in str(row[class_column]).upper() for ck_label in ["CK", "ck", "Ck"])
                            and row['original_predicted_value'] != -1)
                       else row['original_predicted_value'],
        axis=1
    )

    ck_count = combined_results[combined_results[class_column].str.contains('CK|ck|Ck', case=False, regex=True)].shape[0]
    non_ck_count = combined_results.shape[0] - ck_count

    valid_predictions = combined_results.dropna(subset=['adjusted_predicted_value'])
    mean_before = valid_predictions['original_predicted_value'].mean()
    mean_after = valid_predictions['adjusted_predicted_value'].mean()

    ck_minus_one_count = combined_results[(combined_results[class_column].str.contains('CK|ck|Ck', case=False, regex=True)) &
                                         (combined_results['original_predicted_value'] == -1)].shape[0]

    print(f"分类统计:")
    print(f"  - CK类别点数: {ck_count} ({ck_count/len(combined_results)*100:.2f}%)")
    print(f"  - 非CK类别点数: {non_ck_count} ({non_ck_count/len(combined_results)*100:.2f}%)")
    print(f"预测值统计:")
    print(f"  - 调整前平均值: {mean_before:.4f}")
    print(f"  - 调整后平均值: {mean_after:.4f}")
    print(f"  - CK类别中预测值为-1的点数: {ck_minus_one_count} (这些点保持不变)")

    return combined_results

def create_visualization(combined_results, output_folder, file_prefix):

    print("\n" + "="*80)
    print("创建可视化结果...")
    print("="*80)

    x_all = combined_results['x'].values
    y_all = combined_results['y'].values
    pred_values_all = combined_results['adjusted_predicted_value'].values

    fig_width = 8
    x_range = (max(x_all) - min(x_all)) if len(x_all) > 1 else 1
    y_range = (max(y_all) - min(y_all)) if len(y_all) > 1 else 1
    aspect_ratio = y_range / x_range if x_range != 0 else 1.0
    fig_height = fig_width * aspect_ratio

    custom_colors = [
        (0.00, 'darkblue'),
        (0.10, 'blue'),
        (0.20, 'royalblue'),
        (0.30, 'deepskyblue'),
        (0.40, 'cyan'),
        (0.50, 'springgreen'),
        (0.60, 'lime'),
        (0.65, 'yellowgreen'),
        (0.70, 'yellow'),
        (0.75, 'gold'),
        (0.80, 'orange'),
        (0.85, 'darkorange'),
        (0.90, 'orangered'),
        (0.95, 'red'),
        (1.00, 'darkred')
    ]
    my_cmap = LinearSegmentedColormap.from_list('Custom_divergent', custom_colors, N=512)

    my_cmap.set_under('white')
    my_cmap.set_bad('white')

    fig = plt.figure(figsize=(fig_width, fig_height))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 0.05], wspace=0.02)
    ax = fig.add_subplot(gs[0])
    cax = fig.add_subplot(gs[1])

    ax.set_facecolor('white')

    my_cmap.set_under('white')

    sc = ax.scatter(x_all, y_all,
                    c=pred_values_all,
                    cmap=my_cmap, s=5,
                    vmin=1.0, vmax=8.0,
                    marker='o',
                    alpha=0.9)

    cbar = plt.colorbar(sc, cax=cax)
    cbar.ax.set_ylabel('Predicted value', fontsize=14)
    cbar.ax.set_yticks(np.linspace(1, 8, 15))
    cbar.ax.tick_params(labelsize=10)

    ax.set_aspect('auto')

    plt.suptitle(f'{file_prefix} Combined Prediction', fontsize=16, y=0.95)

    plot_file = os.path.join(output_folder, f"{file_prefix}_combined_prediction_plot.png")
    plt.savefig(plot_file, dpi=1200, bbox_inches='tight')
    plt.close()
    print(f"合并预测图已保存到：{plot_file}")

    return plot_file

def perform_connected_domain_analysis(combined_results, output_folder, file_prefix):

    print("\n" + "="*80)
    print("执行连通域分析...")
    print("="*80)

    non_minus_one_data = combined_results[combined_results['adjusted_predicted_value'] >= 0].copy()

    if non_minus_one_data.empty:
        print("没有 >=0 的预测值，不存在聚集区。")
        return None

    points = non_minus_one_data[['x','y','adjusted_predicted_value']].to_numpy()
    N = points.shape[0]

    points_xy = points[:, :2]
    kd_tree = KDTree(points_xy)
    dist_mat, idx_mat = kd_tree.query(points_xy, k=2)
    nearest_dists = dist_mat[:,1]

    median_nn = np.median(nearest_dists)
    adjacency_threshold = 1.2 * median_nn
    print(f"根据KDTree最近邻距离，中位数×1.2 => adjacency_threshold={adjacency_threshold}")

    neighbors_list = kd_tree.query_radius(points_xy, r=adjacency_threshold)
    adjacency = [[] for _ in range(N)]
    for i in range(N):
        adjacency[i] = list(neighbors_list[i])

    visited = np.zeros(N, dtype=bool)
    cluster_labels = np.full(N, -1, dtype=int)
    current_label = 0

    def bfs(start_idx):
        queue = deque([start_idx])
        visited[start_idx] = True
        cluster_labels[start_idx] = current_label
        while queue:
            idx_curr = queue.popleft()
            for idx_next in adjacency[idx_curr]:
                if not visited[idx_next]:
                    visited[idx_next] = True
                    cluster_labels[idx_next] = current_label
                    queue.append(idx_next)

    for i in range(N):
        if not visited[i]:
            bfs(i)
            current_label += 1

    print(f"一共找到 {current_label} 个连通块(预测值>=0)。")

    non_minus_one_data['cluster_label'] = cluster_labels
    cluster_sizes = non_minus_one_data.groupby('cluster_label').size().sort_values(ascending=False)
    print("各块大小：")
    print(cluster_sizes)

    top_n = min(6, len(cluster_sizes))
    top6_labels = cluster_sizes.index[:top_n]
    filtered_data = non_minus_one_data[non_minus_one_data['cluster_label'].isin(top6_labels)].copy()
    cluster_means = filtered_data.groupby('cluster_label')['adjusted_predicted_value'].mean()

    six_cluster_means_file = os.path.join(output_folder, f"{file_prefix}_six_clusters_means.txt")
    with open(six_cluster_means_file, 'w', encoding='utf-8') as f:
        for cl_label, cl_mean in cluster_means.items():
            f.write(f"保留连通块 {cl_label} 的平均预测值: {cl_mean}\n")
        mean_of_six = cluster_means.mean()
        f.write(f"这{top_n}个连通块的平均预测值之平均: {mean_of_six}\n")

    print(f"{top_n} 个连通块的均值信息已写入: {six_cluster_means_file}")

    centers_df = filtered_data.groupby('cluster_label')[['x','y']].mean()

    fig_width = 8
    x_range = (max(non_minus_one_data['x']) - min(non_minus_one_data['x'])) if len(non_minus_one_data) > 1 else 1
    y_range = (max(non_minus_one_data['y']) - min(non_minus_one_data['y'])) if len(non_minus_one_data) > 1 else 1
    aspect_ratio = y_range / x_range if x_range != 0 else 1.0
    fig_height = fig_width * aspect_ratio

    fig2, ax2 = plt.subplots(figsize=(fig_width, fig_height))

    unique_labels = top6_labels.tolist()
    colors_map = plt.cm.get_cmap('tab10', len(unique_labels))

    for i, lab in enumerate(unique_labels):
        cluster_points = filtered_data[filtered_data['cluster_label'] == lab]
        ax2.scatter(cluster_points['x'], cluster_points['y'],
                    color=colors_map(i), label=f"Block {i+1}", s=10)

    for i, lab in enumerate(unique_labels):
        cx = centers_df.loc[lab, 'x']
        cy = centers_df.loc[lab, 'y']
        mean_val = cluster_means[lab]
        ax2.text(cx, cy, f"{mean_val:.2f}", fontsize=10, color='black',
                 ha='center', va='bottom', weight='bold')

    ax2.set_aspect('equal', adjustable='box')
    min_x, max_x = min(combined_results['x']), max(combined_results['x'])
    min_y, max_y = min(combined_results['y']), max(combined_results['y'])
    ax2.set_xlim(min_x, max_x)
    ax2.set_ylim(min_y, max_y)
    ax2.legend(loc='upper left', bbox_to_anchor=(1, 1), title="Blocks")
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')

    top6_plot_file = os.path.join(output_folder, f"{file_prefix}_top{top_n}_blocks_plot.png")
    plt.savefig(top6_plot_file, dpi=1200, bbox_inches='tight')
    plt.close()
    print(f"仅保留{top_n}个连通块的图已保存到：{top6_plot_file}")

    mean_all_non_minus_one = non_minus_one_data['adjusted_predicted_value'].mean()
    print(f"所有 (predicted_value>=0) 的平均值: {mean_all_non_minus_one}")

    return {
        'cluster_means_file': six_cluster_means_file,
        'top_blocks_plot': top6_plot_file,
        'total_blocks': current_label,
        'top_blocks': top_n,
        'mean_all_valid': mean_all_non_minus_one
    }

def main():

    args = parse_arguments()

    os.makedirs(args.output_dir, exist_ok=True)

    try:

        classification_results, class_column = run_classification_prediction(args, args.output_dir)

        regression_results = run_regression_prediction(args, args.output_dir)

        combined_results = combine_predictions(classification_results, regression_results, class_column)

        input_file_name = os.path.basename(args.input_file)
        output_file_prefix = os.path.splitext(input_file_name)[0]

        combined_output_file = os.path.join(args.output_dir, f"{output_file_prefix}_combined_predictions.csv")
        combined_results.to_csv(combined_output_file, sep='\t', index=False)
        print(f"合并预测结果已保存到: {combined_output_file}")

        visualization_file = create_visualization(combined_results, args.output_dir, output_file_prefix)

        domain_analysis_results = perform_connected_domain_analysis(combined_results, args.output_dir, output_file_prefix)

        classification_ensemble_plot = None
        for file in os.listdir(args.output_dir):
            if file.endswith("_ensemble_prediction.png") or file.endswith("_cascade_ensemble_prediction.png"):
                classification_ensemble_plot = os.path.join(args.output_dir, file)
                print(f"找到分类预测图: {os.path.basename(classification_ensemble_plot)}")
                break

        summary_file = os.path.join(args.output_dir, f"{output_file_prefix}_summary_report.txt")
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(f"联合分类与回归预测汇总报告\n")
            f.write(f"===========================\n\n")
            f.write(f"输入文件: {args.input_file}\n")
            f.write(f"预处理方法: {args.preproc_method}\n\n")

            f.write(f"分类统计信息:\n")
            class_counts = combined_results[class_column].value_counts()
            for class_name, count in class_counts.items():
                f.write(f"  - {class_name}: {count} 样本 ({count/len(combined_results)*100:.2f}%)\n")

            f.write(f"\n回归预测统计信息:\n")
            f.write(f"  - 合并后平均预测值: {combined_results['adjusted_predicted_value'].mean():.4f}\n")

            if domain_analysis_results:
                f.write(f"\n连通域分析结果:\n")
                f.write(f"  - 总连通块数: {domain_analysis_results['total_blocks']}\n")
                f.write(f"  - 选取的前 {domain_analysis_results['top_blocks']} 个连通块均值: 见 {os.path.basename(domain_analysis_results['cluster_means_file'])}\n")
                f.write(f"  - 所有有效预测值的平均值: {domain_analysis_results['mean_all_valid']:.4f}\n")

            f.write(f"\n输出文件:\n")
            f.write(f"  - 合并预测结果: {os.path.basename(combined_output_file)}\n")
            f.write(f"  - 合并预测可视化: {os.path.basename(visualization_file)}\n")
            if domain_analysis_results:
                f.write(f"  - 连通块分析图: {os.path.basename(domain_analysis_results['top_blocks_plot'])}\n")
            if classification_ensemble_plot:
                f.write(f"  - 分类预测图: {os.path.basename(classification_ensemble_plot)}\n")

        print(f"\n汇总报告已生成: {summary_file}")
        print("\n处理完成!")

    except Exception as e:
        print(f"处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
