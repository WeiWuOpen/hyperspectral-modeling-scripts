import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec
import argparse
import torch
from collections import deque
from sklearn.neighbors import KDTree
import joblib
import re

from spectral_preprocessing import preprocess_spectra
from transformer_models import MultiScaleTransformerFeatureExtractor

def parse_arguments():
    parser = argparse.ArgumentParser(description='Spectral Data Prediction.')

    parser.add_argument('--input_file', type=str, required=True,
                      help='Path to the input spectral data file')

    parser.add_argument('--preproc_method', type=str, choices=['SG', 'SNV', 'MSC'], default="SNV",
                        help='Preprocessing method: "SG" for Savitzky-Golay filter, "SNV" for Standard Normal Variate, "MSC" for Multiplicative Scatter Correction.')
    parser.add_argument('--window_length', type=int, default=15, help='Window length for SG filter')
    parser.add_argument('--polyorder', type=int, default=3, help='Polynomial order for SG filter')

    parser.add_argument('--train_result_dir', type=str,
                      default="./transformer-adaboost_nestedcv/",
                      help='Base directory for model files')
    parser.add_argument('--output_dir', type=str,
                      default="./predict_results/",
                      help='Directory for prediction outputs')

    parser.add_argument('--batch_size', type=int, default=1024,
                      help='Batch size for feature extraction to manage GPU memory usage')

    parser.add_argument('--regressor', type=str, choices=['adaboost', 'xgboost', 'randomforest', 'svr', 'pls', 'none'], default='adaboost',
                      help='Regressor type: "adaboost", "xgboost", "randomforest", "svr", "pls" or "none" (only feature engineering)')

    parser.add_argument('--feature_mode', type=str,
                      choices=['all_high_dim_features', 'original_features'],
                      default='all_high_dim_features',
                      help='Feature mode to use: "all_high_dim_features" for transformer features, '
                           '"original_features" for raw spectral data')

    parser.add_argument('--num_models', type=int, default=5,
                      help='Number of top performing models to use for prediction (default: 5)')

    parser.add_argument('--gpu', type=int, default=None,
                      help='Specify which GPU to use (e.g., 0, 1, 2...). If not specified, uses the first available GPU.')

    return parser.parse_args()

def find_model_paths(base_folder, preproc_method, model_stage=None, feature_mode=None, regressor_type='adaboost', num_models=3):

    if feature_mode == "all_high_dim_features":
        data_type = 'all_high_dim'
    else:
        data_type = 'original'

    search_folder = os.path.join(base_folder, f"transformer_Regressors_nestedcv")

    model_folder = os.path.join(search_folder, preproc_method)
    if not os.path.exists(model_folder):
        release_model_folder = os.path.join(base_folder, preproc_method)
        if os.path.exists(release_model_folder):
            model_folder = release_model_folder
    if not os.path.exists(model_folder):
        raise FileNotFoundError(f"未找到预处理方法 {preproc_method} 对应的文件夹")

    outer_fold_dirs = glob.glob(os.path.join(model_folder, "OuterFold_*"))

    model_info = []

    for fold_dir in sorted(outer_fold_dirs):
        fold_name = os.path.basename(fold_dir)
        transformer_path = None
        regressor_path = None
        performance_info = {}

        if data_type != 'original':

            transformer_path = os.path.join(fold_dir, "FeatureEngineering", "FeatureEngineering_Final", "best_feature_model.pth")

            if not os.path.exists(transformer_path):
                print(f"警告: 未找到特征提取模型: {transformer_path}")
                continue

        regressor_base_path = os.path.join(fold_dir, "Regressors", f"{regressor_type.capitalize()}")

        feature_mode_subfolder = feature_mode

        feature_mode_regressor_path = os.path.join(regressor_base_path, feature_mode_subfolder, "Regressor_Final", "best_regressor_model.pkl")
        if os.path.exists(feature_mode_regressor_path):
            regressor_path = feature_mode_regressor_path

            performance_file = os.path.join(os.path.dirname(regressor_path), "regressor_performance.txt")

            if not os.path.exists(performance_file):
                alternative_file = os.path.join(os.path.dirname(regressor_path), "performance_metrics.txt")
                if os.path.exists(alternative_file):
                    performance_file = alternative_file

            if os.path.exists(performance_file):
                with open(performance_file, 'r') as f:
                    content = f.read()

                    test_r2_match = re.search(r'Test.*R²:\s*([\d\.]+)', content)
                    if test_r2_match:
                        test_r2 = float(test_r2_match.group(1))
                        performance_info['test_r2'] = test_r2

            if 'test_r2' not in performance_info:
                performance_info['test_r2'] = 0.0
                print(f"警告: 未能读取到{fold_name}的R²值，默认设为0")

            model_info.append({
                'fold': fold_name,
                'transformer_path': transformer_path,
                'regressor_path': regressor_path,
                'test_r2': performance_info.get('test_r2', 0.0),
                'hyperparams': {}
            })
        else:
            print(f"警告: 未找到指定特征模式的回归器模型: {feature_mode_subfolder}")

    if not model_info:
        raise FileNotFoundError(f"未找到任何可用的 {model_stage} 模型")

    model_info.sort(key=lambda x: x['test_r2'], reverse=True)

    top_models = model_info[:min(num_models, len(model_info))]

    print(f"\n选择R²值最高的{len(top_models)}个模型进行预测:")
    for i, model in enumerate(top_models):
        print(f"排名 #{i+1}: {model['fold']}, R² = {model['test_r2']:.4f}")

    model_pairs = [(m['transformer_path'], m['regressor_path'], m['hyperparams']) for m in top_models]

    return model_pairs

def load_model(model_path, model_type, device):

    if model_type == 'transformer':
        try:

            checkpoint = torch.load(model_path, map_location=device, weights_only=False)

            model_state_dict = checkpoint.get('model_state_dict')
            params = checkpoint.get('params', {})
            config = checkpoint.get('config', {})

            input_size = config.get('input_size', checkpoint.get('input_size', None))

            kernel_sizes = config.get('kernel_sizes', [3, 11, 25])

            feature_extractor = MultiScaleTransformerFeatureExtractor(
                input_dim=1,
                d_model=config.get('d_model', 256),
                nhead=config.get('nhead', 4),
                num_layers=config.get('num_layers', 4),
                dim_feedforward=config.get('dim_feedforward', 1024),
                dropout=config.get('dropout', 0.2),
                kernel_sizes=kernel_sizes
            ).to(device)

            fixed_state_dict = {}
            for key, value in model_state_dict.items():

                if key.startswith('feature_extractor.'):
                    fixed_state_dict[key[18:]] = value

                elif not key.startswith('regressor_head.'):
                    fixed_state_dict[key] = value

            feature_extractor.load_state_dict(fixed_state_dict)
            feature_extractor.eval()

            return feature_extractor, config
        except Exception as e:
            print(f"加载Transformer模型失败: {e}")
            raise

    elif model_type == 'regressor':
        try:

            regressor_data = joblib.load(model_path)
            hyperparams = {}

            if isinstance(regressor_data, dict):
                if 'model' in regressor_data:

                    regressor = regressor_data['model']

                    if 'model_type' in regressor_data:
                        model_type = regressor_data['model_type']
                        print(f"模型类型: {model_type}")

                    if 'hyperparams' in regressor_data:
                        hyperparams = regressor_data['hyperparams']
                        print(f"从模型文件中提取训练的超参数: {hyperparams}")

                    if 'n_estimators' in regressor_data:
                        n_estimators = regressor_data['n_estimators']
                        print(f"估计器数量: {n_estimators}")
                        hyperparams['n_estimators'] = n_estimators

            else:

                print("警告: 回归器以直接模型对象形式保存，没有超参数信息")
                regressor = regressor_data

            return regressor, hyperparams

        except Exception as e:
            print(f"加载回归器模型失败: {e}")
            raise

    else:
        raise ValueError(f"未知的模型类型: {model_type}")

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

def extract_features(transformer_model, X_data, device, batch_size=1024):

    transformer_model.eval()
    n_samples = X_data.shape[0]
    all_features = []

    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            batch_end = min(i + batch_size, n_samples)
            batch_data = X_data[i:batch_end]

            batch_tensor = torch.tensor(batch_data, dtype=torch.float32).unsqueeze(2).to(device)

            batch_features = transformer_model(batch_tensor).cpu().numpy()
            all_features.append(batch_features)

    features = np.vstack(all_features)
    return features

def main():
    args = parse_arguments()

    print(f"使用特征模式: {args.feature_mode}")

    model_stage = 'transformer' if args.regressor == 'none' else 'regressor'

    print(f"使用模型阶段: {model_stage}")

    if args.gpu is not None:

        device_str = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_str)
        if torch.cuda.is_available():
            print(f"使用指定的GPU设备: {device_str}")
        else:
            print(f"警告: 指定的GPU不可用，回退到CPU")
    else:

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            print(f"使用默认GPU设备: {device}")
        else:
            print(f"使用CPU设备: {device}")

    print(f"开始查找{model_stage}模型路径...")
    model_pairs = find_model_paths(
        args.train_result_dir,
        args.preproc_method,
        model_stage,
        args.feature_mode,
        args.regressor,
        args.num_models
    )

    print(f"找到 {len(model_pairs)} 个{model_stage}模型")

    input_file_path = args.input_file
    if not os.path.isfile(input_file_path):
        raise FileNotFoundError(f"未找到指定的光谱数据文件：{input_file_path}")

    input_file_name = os.path.basename(input_file_path)
    output_file_prefix = os.path.splitext(input_file_name)[0]

    output_folder = args.output_dir
    os.makedirs(output_folder, exist_ok=True)

    try:

        try:

            data = pd.read_csv(input_file_path, sep='\t', encoding='utf-8', errors='replace')
        except:

            data = pd.read_csv(input_file_path, sep='\t', encoding='latin1')

        wavelengths = extract_wavelengths_from_header(data.columns.tolist())

        if wavelengths is not None:
            print(f"成功从标题行提取波长信息，共 {len(wavelengths)} 个波长点")

            print(f"波长范围: {min(wavelengths):.2f} - {max(wavelengths):.2f} nm")
        else:
            print("警告: 无法从标题行提取波长信息，将跳过波长过滤")
            wavelength_mask = None

        x = data.iloc[:, 0].values
        y = data.iloc[:, 1].values
        X_new = data.iloc[:, 2:].values

        is_zero_row = np.all(X_new == 0, axis=1)

        predicted_values = np.full(X_new.shape[0], -1.0, dtype=float)

        indices_to_predict = np.where(~is_zero_row)[0]
        if len(indices_to_predict) > 0:
            X_to_predict = X_new[indices_to_predict]

            if args.preproc_method == 'SG':
                X_processed = preprocess_spectra(
                    X_to_predict,
                    method='SG',
                    window_length=args.window_length,
                    polyorder=args.polyorder
                )
                print(f"Savitzky-Golay 滤波已应用，窗口长度: {args.window_length}, 多项式阶数: {args.polyorder}")
            elif args.preproc_method == 'SNV':
                X_processed = preprocess_spectra(X_to_predict, method='SNV')
                print("SNV 预处理已应用。")
            elif args.preproc_method == 'MSC':
                X_processed = preprocess_spectra(X_to_predict, method='MSC')
                print("MSC 预处理已应用。")
            else:
                raise ValueError(f"未知的预处理方法：{args.preproc_method}")

            if wavelengths is not None:

                wavelength_mask = (wavelengths >= 400) & (wavelengths <= 950)
                valid_wavelength_indices = np.where(wavelength_mask)[0]

                if len(valid_wavelength_indices) > 0:

                    X_filtered = X_processed[:, wavelength_mask]
                    print(f"波长过滤: 在400-950 nm范围内保留 {len(valid_wavelength_indices)} 个波长点，占总数的 {len(valid_wavelength_indices)/len(wavelengths)*100:.1f}%")
                    print(f"应用波长过滤后数据形状: {X_filtered.shape}")
                else:
                    X_filtered = X_processed
                    print("警告: 在400-950 nm范围内未找到有效波长点！使用所有光谱数据")
            else:
                X_filtered = X_processed
                print("未应用波长过滤，使用所有光谱数据")

            predictions = predict_with_models(model_pairs, X_filtered, device, batch_size=args.batch_size)

            if len(predictions) >= 3:
                print(f"执行裁剪平均集成: 剔除最大值和最小值，使用剩余{len(predictions)-2}个模型的平均值")

                num_samples = predictions[0]['predictions'].shape[0]
                all_model_predictions = np.zeros((len(predictions), num_samples))

                for i, model_pred in enumerate(predictions):
                    model_preds = model_pred['predictions']

                    if len(model_preds.shape) > 1 and model_preds.shape[1] == 1:
                        model_preds = model_preds.ravel()
                    all_model_predictions[i] = model_preds

                ensemble_predictions = np.zeros(num_samples)
                for j in range(num_samples):
                    sample_predictions = all_model_predictions[:, j]

                    trimmed_predictions = np.sort(sample_predictions)[1:-1]

                    ensemble_predictions[j] = np.mean(trimmed_predictions)
            else:
                print(f"模型数量为{len(predictions)}，少于3个，将使用所有模型的平均值")

                ensemble_predictions = np.zeros_like(predictions[0]['predictions'])
                for model_pred in predictions:
                    model_preds = model_pred['predictions']

                    if len(model_preds.shape) > 1 and model_preds.shape[1] == 1:
                        model_preds = model_preds.ravel()
                    ensemble_predictions += model_preds

                ensemble_predictions /= len(predictions)

            predicted_values[indices_to_predict] = ensemble_predictions

        output_data = pd.DataFrame({
            'x': x,
            'y': y,
            'predicted_value': predicted_values
        })
        output_file = os.path.join(output_folder, f"{output_file_prefix}_{model_stage}_predicted_data.txt")
        output_data.to_csv(output_file, sep='\t', index=False)
        print(f"集成预测结果已保存到：{output_file}")

        predicted_data = output_data.copy()
        x_all = predicted_data['x'].values
        y_all = predicted_data['y'].values
        pred_values_all = predicted_data['predicted_value'].values

        fig_width = 8
        x_range = (max(x_all) - min(x_all)) if len(x_all) else 1
        y_range = (max(y_all) - min(y_all)) if len(y_all) else 1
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

        fig = plt.figure(figsize=(fig_width, fig_height))
        gs = gridspec.GridSpec(1, 2, width_ratios=[1, 0.05], wspace=0.02)
        ax = fig.add_subplot(gs[0])
        cax = fig.add_subplot(gs[1])

        sc = ax.scatter(x_all, y_all, c=pred_values_all,
                        cmap=my_cmap, s=5,
                        vmin=1.0, vmax=8.0,
                        marker='o',
                        alpha=0.9)

        cbar = plt.colorbar(sc, cax=cax)
        cbar.ax.set_ylabel('Predicted value', fontsize=14)
        cbar.ax.set_yticks(np.linspace(1, 8, 15))
        cbar.ax.tick_params(labelsize=10)

        ax.set_aspect('auto')

        plt.suptitle(f'{output_file_prefix} Prediction', fontsize=16, y=0.95)

        plot_file = os.path.join(output_folder, f"{output_file_prefix}_{model_stage}_ensemble_predicted_values_plot.png")
        plt.savefig(plot_file, dpi=1200, bbox_inches='tight')
        plt.close()
        print(f"集成预测图已保存到：{plot_file}")

        non_minus_one_data = predicted_data[predicted_data['predicted_value'] >= 0].copy()
        if not non_minus_one_data.empty:
            points = non_minus_one_data[['x','y','predicted_value']].to_numpy()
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
            cluster_means = filtered_data.groupby('cluster_label')['predicted_value'].mean()

            six_cluster_means_file = os.path.join(output_folder, f"{output_file_prefix}_{model_stage}_six_clusters_means.txt")
            with open(six_cluster_means_file, 'w', encoding='utf-8') as f:
                for cl_label, cl_mean in cluster_means.items():
                    f.write(f"保留连通块 {cl_label} 的平均预测值: {cl_mean}\n")
                mean_of_six = cluster_means.mean()
                f.write(f"这{top_n}个连通块的平均预测值之平均: {mean_of_six}\n")

            print(f"{top_n} 个连通块的均值信息已写入: {six_cluster_means_file}")

            centers_df = filtered_data.groupby('cluster_label')[['x','y']].mean()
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
            ax2.set_xlim(min(x_all), max(x_all))
            ax2.set_ylim(min(y_all), max(y_all))
            ax2.legend(loc='upper left', bbox_to_anchor=(1, 1), title="Blocks")
            ax2.set_xlabel('X')
            ax2.set_ylabel('Y')

            top6_plot_file = os.path.join(output_folder, f"{output_file_prefix}_{model_stage}_top6_blocks_plot.png")
            plt.savefig(top6_plot_file, dpi=1200, bbox_inches='tight')
            plt.close()
            print(f"仅保留{top_n}个连通块的图已保存到：{top6_plot_file}")

            mean_all_non_minus_one = non_minus_one_data['predicted_value'].mean()
            print(f"所有 (predicted_value>=0) 的平均值: {mean_all_non_minus_one}")
        else:
            print("没有 >=0 的预测值，不存在聚集区。")

        print("所有预测和绘图完成。")

    except Exception as e:
        print(f"处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        raise

def predict_with_models(model_pairs, X_data, device, batch_size=1024):

    predictions = []

    for i, (transformer_path, regressor_path, hyperparams) in enumerate(model_pairs):

        fold_name = "unknown_fold"
        if transformer_path:
            match = re.search(r'OuterFold_(\d+)', transformer_path)
            if match:
                fold_name = f"fold_{match.group(1)}"
            else:
                fold_name = f"model_{i+1}"
        else:

            match = re.search(r'OuterFold_(\d+)', regressor_path)
            if match:
                fold_name = f"fold_{match.group(1)}"
            else:
                fold_name = f"model_{i+1}"

        print(f"\n使用{fold_name}进行预测:")
        print(f"- 特征提取器: {transformer_path}")
        print(f"- 回归器: {regressor_path}")

        if transformer_path and os.path.exists(transformer_path):
            transformer_model, _ = load_model(transformer_path, 'transformer', device)

            features = extract_features(transformer_model, X_data, device, batch_size)
            print(f"特征提取完成，特征形状: {features.shape}")
        else:

            print("未找到特征提取器模型，将直接使用原始数据")
            features = X_data

        regressor_model, model_hyperparams = load_model(regressor_path, 'regressor', device)

        try:
            print(f"使用{regressor_path}进行预测...")
            preds = regressor_model.predict(features)

            if len(preds.shape) > 1 and preds.shape[1] == 1:
                preds = preds.ravel()

            print(f"预测完成")
            predictions.append({'fold_name': fold_name, 'predictions': preds})
        except Exception as e:
            print(f"预测失败: {e}")

    return predictions

if __name__ == "__main__":
    main()
