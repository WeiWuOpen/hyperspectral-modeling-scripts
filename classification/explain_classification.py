import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import pickle
import shap
import torch.nn.functional as F
import re
import glob
import seaborn as sns
import warnings
from tqdm import tqdm
from matplotlib import gridspec
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import umap.umap_ as umap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from transformer_model import TransformerClassifier
from bilstm_model import LSTMClassifier
from cnn_model import CNNClassifier
from spectral_preprocessing import preprocess_spectra

from data_utils import load_data_from_csv, filter_wavelength_range

warnings.filterwarnings("ignore")

def parse_arguments():

    parser = argparse.ArgumentParser(description='分类模型SHAP可解释性分析')

    parser.add_argument('--data_file', type=str, required=True, help='输入数据文件路径(CSV/Excel)')
    parser.add_argument('--train_result_dir', type=str, required=True, help='训练模型的结果文件夹')
    parser.add_argument('--model_type', type=str, default='transformer', choices=['transformer', 'bilstm', 'cnn'], help='模型类型')
    parser.add_argument('--preproc_method', type=str, default='SNV', choices=['None', 'SNV', 'MSC', 'SG'], help='预处理方法')

    parser.add_argument('--max_samples', type=int, default=50, help='每个类别分析的最大样本数')
    parser.add_argument('--max_shap_samples', type=int, default=200, help='SHAP背景样本的最大数量')
    parser.add_argument('--batch_size', type=int, default=1024, help='批处理大小')
    parser.add_argument('--shap_nsamples', type=int, default=200, help='SHAP计算的样本数')
    parser.add_argument('--outer_fold', type=int, default=None, help='指定外层fold索引(从0开始)')
    parser.add_argument('--outer_folds', type=int, default=5, help='外层折数')

    parser.add_argument('--window_length', type=int, default=15, help='SG滤波窗口长度')
    parser.add_argument('--polyorder', type=int, default=3, help='SG滤波多项式阶数')
    parser.add_argument('--min_wavelength', type=float, default=400, help='最小波长(nm)')
    parser.add_argument('--max_wavelength', type=float, default=950, help='最大波长(nm)')

    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='运行设备')
    parser.add_argument('--output_dir', type=str, default='./shap_results', help='输出文件夹路径')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')

    return parser.parse_args()

def find_model_paths(model_dir, model_type, preproc_method):

    model_paths = []

    fold_pattern = os.path.join(model_dir, "multi_models_all", f"{model_type}/{preproc_method}/fold_*")
    print(f"查找模型路径: {fold_pattern}")
    fold_dirs = glob.glob(fold_pattern)

    if not fold_dirs:

        fold_pattern = os.path.join(model_dir, f"{model_type}_{preproc_method}/fold_*")
        print(f"尝试备用路径: {fold_pattern}")
        fold_dirs = glob.glob(fold_pattern)

    if not fold_dirs:

        fold_pattern = os.path.join(model_dir, f"{model_type}_all/{model_type}/{preproc_method}/fold_*")
        print(f"尝试备用路径: {fold_pattern}")
        fold_dirs = glob.glob(fold_pattern)

    if not fold_dirs:

        fold_pattern = os.path.join(model_dir, f"{preproc_method}/fold_*")
        print(f"尝试Release简化路径: {fold_pattern}")
        fold_dirs = glob.glob(fold_pattern)

    if not fold_dirs:
        raise FileNotFoundError(f"无法在 {model_dir} 找到符合条件的模型文件夹")

    for fold_dir in sorted(fold_dirs):

        phase_patterns = [
            ("phase1", os.path.join(fold_dir, "phase1_model.pth")),
            ("phase2", os.path.join(fold_dir, "phase2_model.pth")),
            ("phase3", os.path.join(fold_dir, "phase3_model.pth"))
        ]

        for phase_name, phase_path in phase_patterns:
            if os.path.exists(phase_path):
                fold_name = os.path.basename(fold_dir)
                model_paths.append((f"{fold_name}/{phase_name}", phase_path))

    return model_paths

def load_model_for_inference(model_path, prefer_tuned=True, model_phase=None):

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    checkpoint = torch.load(model_path, map_location='cpu')

    model_type = checkpoint.get('model_type', 'transformer')
    phase = checkpoint.get('phase', None)

    if model_phase is not None and phase != model_phase:
        model_dir = os.path.dirname(model_path)
        phase_model_path = os.path.join(model_dir, f"phase{model_phase}_model.pth")

        if os.path.exists(phase_model_path):
            print(f"指定了phase{model_phase}模型，找到对应模型文件，正在加载...")
            return load_model_for_inference(phase_model_path, prefer_tuned=False, model_phase=None)
        else:
            print(f"警告: 指定了phase{model_phase}模型，但未找到对应模型文件，使用当前模型")

    input_dim = checkpoint.get('input_size', checkpoint.get('model_kwargs', {}).get('input_dim', None))
    num_classes = checkpoint.get('num_classes', checkpoint.get('model_kwargs', {}).get('num_classes', None))

    if input_dim is None or num_classes is None:
        raise ValueError("模型文件中缺少关键参数: input_dim 或 num_classes")

    if model_type.lower() == 'transformer':
        d_model = checkpoint.get('d_model', checkpoint.get('model_kwargs', {}).get('d_model', 256))
        nhead = checkpoint.get('nhead', checkpoint.get('model_kwargs', {}).get('nhead', 4))
        num_layers = checkpoint.get('num_layers', checkpoint.get('model_kwargs', {}).get('num_layers', 4))
        dim_feedforward = checkpoint.get('dim_feedforward', checkpoint.get('model_kwargs', {}).get('dim_feedforward', 512))
        dropout = checkpoint.get('dropout', checkpoint.get('model_kwargs', {}).get('dropout', 0.1))
        activation = checkpoint.get('activation', checkpoint.get('model_kwargs', {}).get('activation', 'relu'))

        model = TransformerClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation
        )
    elif model_type.lower() == 'bilstm':
        hidden_size = checkpoint.get('hidden_size', checkpoint.get('model_kwargs', {}).get('hidden_size', 64))
        num_layers = checkpoint.get('num_layers', checkpoint.get('model_kwargs', {}).get('num_layers', 1))
        fc_units = checkpoint.get('fc_units', checkpoint.get('model_kwargs', {}).get('fc_units', [128, 64]))
        dropout_rate = checkpoint.get('dropout_rate', checkpoint.get('model_kwargs', {}).get('dropout_rate', 0.2))

        model = LSTMClassifier(
            input_size=input_dim,
            num_classes=num_classes,
            hidden_size=hidden_size,
            num_layers=num_layers,
            fc_units=fc_units,
            dropout_rate=dropout_rate
        )
    elif model_type.lower() == 'cnn':
        conv_channels = checkpoint.get('conv_channels', checkpoint.get('model_kwargs', {}).get('conv_channels', [32, 64, 128]))
        fc_units = checkpoint.get('fc_units', checkpoint.get('model_kwargs', {}).get('fc_units', [128, 64]))
        kernel_sizes = checkpoint.get('kernel_sizes', checkpoint.get('model_kwargs', {}).get('kernel_sizes', [3, 3, 3]))
        dropout_rate = checkpoint.get('dropout_rate', checkpoint.get('model_kwargs', {}).get('dropout_rate', 0.2))

        model = CNNClassifier(
            input_size=input_dim,
            num_classes=num_classes,
            conv_channels=conv_channels,
            fc_units=fc_units,
            kernel_sizes=kernel_sizes,
            dropout_rate=dropout_rate
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:

        model.load_state_dict(checkpoint)

    label_to_idx = checkpoint.get('label_to_idx', None)

    if label_to_idx is None:
        model_dir = os.path.dirname(model_path)
        mapping_path = os.path.join(model_dir, "label_to_idx_mapping.pkl")
        if os.path.exists(mapping_path):
            with open(mapping_path, 'rb') as f:
                label_to_idx = pickle.load(f)
        else:

            mapping_path = os.path.join(os.path.dirname(model_dir), "label_to_idx_mapping.pkl")
            if os.path.exists(mapping_path):
                with open(mapping_path, 'rb') as f:
                    label_to_idx = pickle.load(f)
            else:
                raise FileNotFoundError(f"找不到标签映射文件: {mapping_path}")

    return model, label_to_idx

def extract_features(model, data, device, model_type):

    model.eval()
    with torch.no_grad():
        data_tensor = torch.tensor(data, dtype=torch.float32).to(device)
        if model_type.lower() == 'transformer':

            if data_tensor.dim() == 2:
                data_tensor = data_tensor.unsqueeze(1)
            src = model.embedding(data_tensor)
            src = model.norm(src)
            src = model.pos_encoder(src)
            transformer_output = model.transformer_encoder(src)
            features = transformer_output.mean(dim=1).cpu().numpy()
        elif model_type.lower() == 'bilstm':

            data_tensor = data_tensor.unsqueeze(-1)
            h_lstm, _ = model.lstm(data_tensor)
            features = h_lstm[:, -1, :].cpu().numpy()
        elif model_type.lower() == 'cnn':

            data_tensor = data_tensor.unsqueeze(1)
            x = model.conv(data_tensor)
            features = x.view(x.size(0), -1).cpu().numpy()
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")

    return features

def perform_umap_analysis(features, labels, label_names, time_labels=None, output_dir=None, title=None):

    reducer = umap.UMAP(n_neighbors=10, n_components=2, random_state=42)
    embedding = reducer.fit_transform(features)

    df = pd.DataFrame()
    df['X'] = embedding[:, 0]
    df['Y'] = embedding[:, 1]
    df['Class'] = [label_names[i] for i in labels]

    plt.figure(figsize=(20, 15))

    if time_labels is not None:

        df['Time'] = [f"{t}d" for t in time_labels]

        unique_time_labels = sorted(set(df['Time']))
        max_styles = 10
        if len(unique_time_labels) > max_styles:
            print(f"警告: 时间标签数量({len(unique_time_labels)})超过最大支持形状数({max_styles})，部分标记将重复使用。")

        predefined_markers = ['o', 's', 'D', '^', 'v', '<', '>', 'p', '*', 'h']

        marker_map = {}
        for i, tm in enumerate(unique_time_labels):
            marker_map[tm] = predefined_markers[i % len(predefined_markers)]

        scatter = sns.scatterplot(
            data=df,
            x='X',
            y='Y',
            hue='Class',
            style='Time',
            palette='bright',
            markers=marker_map,
            s=100,
            alpha=0.7,
            legend=False
        )

        class_unique = sorted(set(df['Class']))
        class_palette = sns.color_palette('bright', n_colors=len(class_unique))
        class_handles = [Patch(facecolor=class_palette[i], edgecolor='k', label=cls) for i, cls in enumerate(class_unique)]

        time_unique = unique_time_labels
        time_handles = [Line2D([0], [0], marker=marker_map[tm], color='w', markerfacecolor='k', markersize=10, label=tm) for tm in time_unique]

        handles = class_handles + time_handles
        labels_combined = [cls for cls in class_unique] + [tm for tm in time_unique]

        plt.legend(handles=handles, labels=labels_combined, title='Class / Time', fontsize=16, title_fontsize=18, loc='upper right', bbox_to_anchor=(1, 1))
    else:

        scatter = sns.scatterplot(
            data=df,
            x='X',
            y='Y',
            hue='Class',
            palette='bright',
            s=100,
            alpha=0.7
        )
        plt.legend(fontsize=16, loc='upper right', bbox_to_anchor=(1, 1))

    plt.xlabel('UMAP Dimension 1', fontsize=20)
    plt.ylabel('UMAP Dimension 2', fontsize=20)
    if title:
        plt.title(title, fontsize=22)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)

    if output_dir:

        umap_image_path = os.path.join(output_dir, 'features_umap.png')
        plt.savefig(umap_image_path, dpi=1200, bbox_inches='tight')
        plt.close()

        umap_data_path = os.path.join(output_dir, 'umap_data.csv')
        df.to_csv(umap_data_path, index=False)

        np.save(os.path.join(output_dir, 'features.npy'), features)
        np.save(os.path.join(output_dir, 'labels.npy'), labels)
        if time_labels is not None:
            np.save(os.path.join(output_dir, 'time_labels.npy'), time_labels)

        print(f"UMAP分析结果已保存：")
        print(f"- 图像: {umap_image_path}")
        print(f"- 数据: {umap_data_path}")

    return embedding, df

def process_single_model(model_name, model_path, data_file_path, args, device, output_dir=None):

    if output_dir is None:

        model_info = os.path.basename(model_name)
        output_dir = os.path.join(args.output_dir, f"{args.preproc_method}_{args.model_type}_{model_info}")

    os.makedirs(output_dir, exist_ok=True)

    print(f"处理模型: {model_name} ({model_path})")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    try:
        model, label_to_idx = load_model_for_inference(model_path)
        model = model.to(device)
        model.eval()
    except Exception as e:
        print(f"加载模型失败: {e}")
        return

    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    class_names = [idx_to_label[i] for i in range(len(idx_to_label))]

    print(f"模型类别: {class_names}")
    print(f"类别映射: {label_to_idx}")

    try:
        print(f"正在使用训练脚本相同的方式加载数据: {data_file_path}")

        wavelength_range = None
        if args.min_wavelength > 0 and args.max_wavelength > 0:
            wavelength_range = (args.min_wavelength, args.max_wavelength)
            print(f"设置波长过滤范围: {wavelength_range}")

        preproc_kwargs = {}
        if args.preproc_method == 'SG':
            preproc_kwargs = {
                'window_length': args.window_length,
                'polyorder': args.polyorder
            }

        try:

            spectra_data, labels, wavelengths, time_labels = load_data_from_csv(
                data_file_path,
                hours=None,
                wavelength_range=wavelength_range,
                preproc_method=args.preproc_method,
                **preproc_kwargs
            )
            print(f"成功使用load_data_from_csv加载数据，形状: {spectra_data.shape}")
        except Exception as e:
            print(f"使用load_data_from_csv加载数据失败: {e}")
            print("尝试替代数据加载方法...")

            try:

                if data_file_path.lower().endswith('.csv'):
                    data = pd.read_csv(data_file_path, encoding='utf-8', errors='replace')
                elif data_file_path.lower().endswith('.xlsx') or data_file_path.lower().endswith('.xls'):
                    data = pd.read_excel(data_file_path, sheet_name=args.preproc_method)
                else:
                    raise ValueError(f"不支持的文件格式: {data_file_path}")

                print(f"成功加载数据，形状: {data.shape}")

                labels = data.iloc[:, 0].tolist()

                labels = [label.split('-')[0] if isinstance(label, str) and '-' in label else label for label in labels]

                spectra_data = data.iloc[:, 1:].values.astype(np.float32)

                try:
                    wavelengths = np.array([float(col) for col in data.columns[1:]])
                except:
                    wavelengths = np.arange(spectra_data.shape[1])
                    print("无法从列名提取波长，使用序号替代")

                time_labels = []
                for label in data.iloc[:, 0]:
                    if isinstance(label, str) and '-' in label:
                        parts = label.split('-')
                        if len(parts) > 1 and 'd' in parts[1]:
                            time_labels.append(int(parts[1].replace('d', '')))
                        else:
                            time_labels.append(0)
                    else:
                        time_labels.append(0)

                if args.preproc_method != 'None':
                    spectra_data = preprocess_spectra(spectra_data, method=args.preproc_method, **preproc_kwargs)
                    print(f"应用{args.preproc_method}预处理")

                if wavelength_range:
                    spectra_data, wavelengths = filter_wavelength_range(
                        spectra_data, wavelengths,
                        wavelength_range[0], wavelength_range[1]
                    )
                    print(f"应用波长过滤后数据形状: {spectra_data.shape}")

            except Exception as e2:
                print(f"替代数据加载方法也失败: {e2}")
                raise ValueError(f"无法加载数据文件: {data_file_path}")

        valid_mask = np.array([label in label_to_idx for label in labels])
        if not np.all(valid_mask):
            print(f"警告: {np.sum(~valid_mask)}个样本的标签在模型的标签映射中不存在，将被过滤")
            spectra_data = spectra_data[valid_mask]
            labels = np.array(labels)[valid_mask]

        numeric_labels = np.array([label_to_idx[label] for label in labels])

        print(f"样本总数: {len(numeric_labels)}")
        print(f"标签分布: {pd.Series(labels).value_counts().to_dict()}")

        feature_names = np.array([f"{w:.2f}" for w in wavelengths])

        print(f"准备与训练脚本匹配的数据划分...")

        outer_fold = args.outer_fold
        if outer_fold is None:

            fold_match = re.search(r'OuterFold_(\d+)|fold_(\d+)', model_name)
            if fold_match:
                outer_fold = int(fold_match.group(1) if fold_match.group(1) else fold_match.group(2))
                print(f"从模型路径自动检测到外层fold: {outer_fold}")
            else:

                outer_fold = 0
                print(f"无法从路径检测fold，默认使用第{outer_fold}个fold")

        cv = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed)
        splits = list(cv.split(spectra_data, numeric_labels))

        if outer_fold >= len(splits):
            print(f"警告: 指定的outer_fold {outer_fold} 超出范围，使用 {0} 作为替代")
            outer_fold = 0

        train_indices, test_indices = splits[outer_fold]

        X_background = spectra_data[train_indices]
        y_background = numeric_labels[train_indices]

        X_test = spectra_data[test_indices]
        y_test = numeric_labels[test_indices]

        print(f"SHAP背景数据: {X_background.shape[0]}个训练样本")
        print(f"SHAP待解释数据: {X_test.shape[0]}个测试样本")

        print("\n开始进行UMAP分析...")

        umap_dir = os.path.join(output_dir, "umap")
        os.makedirs(umap_dir, exist_ok=True)

        try:
            print("从模型提取特征...")

            all_data = np.vstack([X_background, X_test])
            all_labels = np.concatenate([y_background, y_test])

            if isinstance(time_labels, list):
                time_labels = np.array(time_labels)

            if time_labels is not None:
                all_time_labels = time_labels[np.concatenate([train_indices, test_indices])]
            else:
                all_time_labels = None

            features = extract_features(model, all_data, device, args.model_type)
            print(f"特征提取完成，特征形状: {features.shape}")

            title = f"{args.model_type.capitalize()} 特征 UMAP 可视化"
            embedding, df = perform_umap_analysis(
                features,
                all_labels,
                idx_to_label,
                time_labels=all_time_labels,
                output_dir=umap_dir,
                title=title
            )

            for class_idx, class_name in enumerate(class_names):
                class_mask = all_labels == class_idx
                if np.sum(class_mask) > 0:

                    class_dir = os.path.join(umap_dir, f"class_{class_name}")
                    os.makedirs(class_dir, exist_ok=True)

                    class_features = features[class_mask]
                    class_labels = all_labels[class_mask]

                    class_time_labels = None
                    if all_time_labels is not None:
                        class_time_labels = all_time_labels[class_mask]

                    title_class = f"{args.model_type.capitalize()} '{class_name}' 类别特征 UMAP 可视化"
                    class_embedding, class_df = perform_umap_analysis(
                        class_features,
                        class_labels,
                        idx_to_label,
                        time_labels=class_time_labels,
                        output_dir=class_dir,
                        title=title_class
                    )

            print("UMAP分析完成。")
        except Exception as e:
            print(f"UMAP分析失败: {e}")
            import traceback
            traceback.print_exc()

        def model_predict(x):

            x_tensor = torch.tensor(x, dtype=torch.float32).to(device)
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=device=='cuda'):
                    outputs = model(x_tensor)
                    probs = F.softmax(outputs, dim=1)
            return probs.cpu().numpy()

        try:

            max_background_samples = min(args.max_shap_samples, len(X_background))

            from sklearn.cluster import KMeans
            print(f"使用K-means聚类选择{max_background_samples}个有代表性的背景样本...")

            kmeans = KMeans(n_clusters=max_background_samples, random_state=args.seed)
            kmeans.fit(X_background)
            centers = kmeans.cluster_centers_

            X_background_sampled = []
            for center in centers:
                distances = np.linalg.norm(X_background - center, axis=1)
                closest_idx = np.argmin(distances)
                X_background_sampled.append(X_background[closest_idx])

            X_background_sampled = np.array(X_background_sampled)
            print(f"选择了{len(X_background_sampled)}个背景样本用于SHAP分析")

            explainer = shap.KernelExplainer(
                model_predict,
                X_background_sampled,
                link="identity",
                verbose=False,
                l1_reg="num_features(len(X_background_sampled))"
            )
            print("成功创建SHAP解释器")
        except Exception as e:
            print(f"创建SHAP解释器失败: {e}")
            return

        for class_idx, class_name in enumerate(class_names):
            print(f"\n分析类别: {class_name} (索引: {class_idx})")

            class_mask = (y_test == class_idx)
            X_test_class = X_test[class_mask]

            if len(X_test_class) == 0:
                print(f"类别 {class_name} 在测试集中没有样本，跳过")
                continue

            X_test_sampled = X_test_class
            print(f"使用该类别的全部测试样本进行SHAP分析：{len(X_test_sampled)}个样本")

            try:
                print("计算SHAP值...")
                shap_values = explainer.shap_values(
                    X_test_sampled,
                    nsamples=args.shap_nsamples,
                    l1_reg="aic"
                )

                if isinstance(shap_values, list):

                    shap_values_class = shap_values[class_idx]
                else:

                    if shap_values.ndim == 3 and shap_values.shape[2] == len(class_names):
                        shap_values_class = shap_values[:, :, class_idx]
                    else:

                        shap_values_class = shap_values

                print(f"SHAP值计算完成，形状: {shap_values_class.shape}")

                if shap_values_class.ndim > 2:
                    print(f"警告: SHAP值是{shap_values_class.ndim}维的，尝试转换为2D")

                    if shap_values_class.ndim == 3:
                        shap_values_class = shap_values_class[:, :, 0]
                    else:

                        shap_values_class = shap_values_class.reshape(shap_values_class.shape[0], -1)

                shap_df = pd.DataFrame(shap_values_class, columns=feature_names)
                shap_df.to_csv(os.path.join(output_dir, f"shap_values_{class_name}.csv"), index=False)

                plt.figure(figsize=(12, 8))
                shap.summary_plot(
                    shap_values_class,
                    features=X_test_sampled,
                    feature_names=feature_names,
                    plot_type="bar",
                    show=False,
                    max_display=20
                )
                plt.title(f"SHAP Feature Importance Bar Plot - {class_name}", fontsize=16)
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"shap_bar_plot_{class_name}.png"), dpi=1200, bbox_inches='tight')
                plt.close()

                plt.figure(figsize=(12, 8))
                shap.summary_plot(
                    shap_values_class,
                    features=X_test_sampled,
                    feature_names=feature_names,
                    plot_type="dot",
                    show=False
                )
                plt.title(f"SHAP Beeswarm Plot - {class_name}", fontsize=16)
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"shap_beeswarm_plot_{class_name}.png"), dpi=1200, bbox_inches='tight')
                plt.close()

                if len(X_test_sampled) > 0:
                    plt.figure(figsize=(12, 8))
                    shap.decision_plot(
                        explainer.expected_value[class_idx],
                        shap_values_class[0],
                        feature_names=feature_names,
                        show=False
                    )
                    plt.title(f"SHAP Decision Plot - {class_name}", fontsize=16)
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f"shap_decision_plot_{class_name}.png"), dpi=1200, bbox_inches='tight')
                    plt.close()

                feature_importance = np.mean(np.abs(shap_values_class), axis=0)

                top_indices = np.argsort(feature_importance)[-5:]

                for idx in reversed(top_indices):
                    feature_name = feature_names[idx]

                    plt.figure(figsize=(12, 8))
                    shap.dependence_plot(
                        idx,
                        shap_values_class,
                        X_test_sampled,
                        feature_names=feature_names,
                        show=False
                    )
                    plt.title(f"SHAP Dependence Plot: {feature_name} - {class_name}", fontsize=16)
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f"shap_dependence_plot_{class_name}_{feature_name}.png"), dpi=1200, bbox_inches='tight')
                    plt.close()

                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': feature_importance
                })
                importance_df = importance_df.sort_values('Importance', ascending=False)
                importance_df.to_csv(os.path.join(output_dir, f"feature_importance_{class_name}.csv"), index=False)

                print(f"类别 {class_name} 的SHAP分析已完成并保存")

            except Exception as e:
                print(f"计算SHAP值失败: {e}")
                import traceback
                traceback.print_exc()
                continue

    except Exception as e:
        print(f"处理数据时发生错误: {e}")
        import traceback
        traceback.print_exc()
        return

def main():

    args = parse_arguments()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else "cpu")
    print(f"使用设备: {device}")

    model_paths = find_model_paths(args.train_result_dir, args.model_type, args.preproc_method)
    print(f"找到 {len(model_paths)} 个符合条件的模型")

    os.makedirs(args.output_dir, exist_ok=True)

    for model_idx, (model_name, model_path) in enumerate(model_paths):
        print(f"\n{'-'*80}\n处理模型 {model_idx+1}/{len(model_paths)}: {model_name}\n{'-'*80}")

        model_output_dir = os.path.join(args.output_dir, f"{args.model_type}_{args.preproc_method}_{model_name}")

        process_single_model(model_name, model_path, args.data_file, args, device, model_output_dir)

    print("\n所有模型的SHAP分析已完成!")

if __name__ == "__main__":
    main()
