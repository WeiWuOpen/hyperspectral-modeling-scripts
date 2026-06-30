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
import sys
import json
import torch.nn.functional as F

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from spectral_preprocessing import preprocess_spectra
from data_utils import filter_wavelength_range

def parse_arguments():
    parser = argparse.ArgumentParser(description='Spectral Data Classification Prediction.')

    parser.add_argument('--input_file', type=str, required=True,
                      help='Path to the input spectral data file')

    parser.add_argument('--preproc_method', type=str, choices=['SG', 'SNV', 'MSC'], default="SNV",
                        help='Preprocessing method: "SG" for Savitzky-Golay filter, "SNV" for Standard Normal Variate, "MSC" for Multiplicative Scatter Correction.')
    parser.add_argument('--window_length', type=int, default=15, help='Window length for SG filter')
    parser.add_argument('--polyorder', type=int, default=3, help='Polynomial order for SG filter')

    parser.add_argument('--model_dir', type=str,
                      default="./model_results/fenlei/",
                      help='Base directory for model files')
    parser.add_argument('--output_dir', type=str,
                      default="./predict_results/",
                      help='Directory for prediction outputs')

    parser.add_argument('--batch_size', type=int, default=1024,
                      help='Batch size for prediction to manage GPU memory usage')

    parser.add_argument('--model_type', type=str,
                      choices=['transformer', 'bilstm', 'cnn', 'all'],
                      default='all',
                      help='Model type to use for prediction: "transformer", "bilstm", "cnn" or "all" for all models')

    parser.add_argument('--num_folds', type=int, default=5,
                      help='Number of folds to use for each model type (default: 5)')

    parser.add_argument('--min_wavelength', type=float, default=400,
                      help='Minimum wavelength to use (default: 400 nm)')
    parser.add_argument('--max_wavelength', type=float, default=950,
                      help='Maximum wavelength to use (default: 950 nm)')

    parser.add_argument('--device', type=str, default='cuda',
                      choices=['cuda', 'cpu'],
                      help='Device to use for inference: "cuda" or "cpu"')

    parser.add_argument('--prefer_tuned', action='store_true', default=True,
                      help='Whether to prefer CK-tuned models over regular models')

    parser.add_argument('--model_phase', type=int, choices=[0, 1, 2, 3], default=0,
                      help='Specify which phase model to use: 0=auto (prefer phase3), 1=phase1, 2=phase2, 3=phase3, if the specified phase model does not exist, fallback to available models')

    parser.add_argument('--cascade_prediction', action='store_true',
                      help='Enable cascade prediction: first use phase1 model to distinguish CK from others, then use phase3 model to predict specific types for non-CK samples')

    parser.add_argument('--probability_threshold', type=float, default=0.8,
                      help='Probability threshold for classification. Predictions with max probability below this threshold will be classified as "Unclassified" (default: 0.8)')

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

def find_model_paths(base_folder, model_type, preproc_method, num_folds=5):

    model_paths = []

    model_types = ['transformer', 'bilstm', 'cnn'] if model_type == 'all' else [model_type]

    folder_patterns = [
        "{mt}_all/{mt}/{preproc}",
        "multi_models_all/{mt}/{preproc}",
        "{mt}/{preproc}",
    ]
    if model_type != 'all':
        folder_patterns.append("{preproc}")

    for mt in model_types:
        found = False

        for pattern in folder_patterns:

            folder_path = pattern.format(mt=mt, preproc=preproc_method)
            model_folder = os.path.join(base_folder, folder_path)

            if os.path.exists(model_folder):
                print(f"找到模型目录: {model_folder}")

                fold_dirs = sorted(glob.glob(os.path.join(model_folder, "fold_*")))

                if fold_dirs:

                    fold_dirs = fold_dirs[:num_folds]

                    for fold_dir in fold_dirs:
                        if os.path.exists(fold_dir):
                            model_paths.append((mt, fold_dir))
                            print(f"添加模型: {mt}, 路径: {fold_dir}")
                        else:
                            print(f"警告: 无法访问 {fold_dir}")

                    found = True
                    break

        if not found:
            print(f"警告: 未找到模型类型 {mt} 的预处理方法 {preproc_method} 对应的有效文件夹")
            print(f"尝试的路径:")
            for pattern in folder_patterns:
                folder_path = pattern.format(mt=mt, preproc=preproc_method)
                print(f"  - {os.path.join(base_folder, folder_path)}")

    if not model_paths:
        raise FileNotFoundError(f"未找到任何符合条件的模型文件，请检查路径和模型类型是否正确")

    return model_paths

def load_model_for_inference(model_path, prefer_tuned=True, model_phase=0):

    phase_models = {
        3: os.path.join(model_path, "phase3_model.pth"),
        2: os.path.join(model_path, "phase2_model.pth"),
        1: os.path.join(model_path, "phase1_model.pth")
    }

    standard_model_path = os.path.join(model_path, "model.pth")

    model_file_path = None

    if model_phase > 0:

        if os.path.exists(phase_models[model_phase]):
            model_file_path = phase_models[model_phase]
            print(f"使用指定的阶段{model_phase}模型: {model_file_path}")
        else:
            print(f"警告: 指定的阶段{model_phase}模型不存在，将尝试其他可用模型")

    if model_file_path is None:

        if prefer_tuned:

            for phase in [3, 2, 1]:
                if os.path.exists(phase_models[phase]):
                    model_file_path = phase_models[phase]
                    print(f"使用课程学习阶段{phase}模型: {model_file_path}")
                    break

            if model_file_path is None and os.path.exists(standard_model_path):
                model_file_path = standard_model_path
                print(f"使用标准模型: {model_file_path}")
        else:

            if os.path.exists(standard_model_path):
                model_file_path = standard_model_path
                print(f"使用标准模型: {model_file_path}")

    if model_file_path is None:

        pth_files = [f for f in os.listdir(model_path) if f.endswith('.pth')]
        if pth_files:
            model_file_path = os.path.join(model_path, pth_files[0])
            print(f"找不到标准模型，使用找到的模型文件: {model_file_path}")
        else:
            raise FileNotFoundError(f"在 {model_path} 中未找到任何模型文件")

    checkpoint = torch.load(model_file_path, map_location='cpu')

    model_type = checkpoint.get('model_type')
    if model_type is None:

        if "transformer" in model_path.lower():
            model_type = "transformer"
        elif "bilstm" in model_path.lower():
            model_type = "bilstm"
        elif "cnn" in model_path.lower():
            model_type = "cnn"
        else:
            raise ValueError(f"无法从路径确定模型类型: {model_path}")

    model_kwargs = checkpoint.get('model_kwargs', {})

    if not model_kwargs:
        if model_type == 'transformer':
            from transformer_model import TransformerClassifier
            input_dim = checkpoint.get('input_size', 550)
            num_classes = checkpoint.get('num_classes', 2)
            model = TransformerClassifier(
                input_dim=input_dim,
                num_classes=num_classes,
                d_model=checkpoint.get('d_model', 256),
                nhead=checkpoint.get('nhead', 4),
                num_layers=checkpoint.get('num_layers', 4),
                dim_feedforward=checkpoint.get('dim_feedforward', 512),
                dropout=checkpoint.get('dropout', 0.1),
                activation=checkpoint.get('activation', 'relu')
            )
        elif model_type == 'bilstm':
            from bilstm_model import LSTMClassifier
            input_size = checkpoint.get('input_size', 550)
            num_classes = checkpoint.get('num_classes', 2)
            model = LSTMClassifier(
                input_size=input_size,
                num_classes=num_classes,
                hidden_size=checkpoint.get('hidden_size', 64),
                num_layers=checkpoint.get('num_layers', 1),
                fc_units=[
                    checkpoint.get('fc_units_0', 128),
                    checkpoint.get('fc_units_1', 64)
                ],
                dropout_rate=checkpoint.get('dropout', 0.2)
            )
        elif model_type == 'cnn':
            from cnn_model import CNNClassifier
            input_size = checkpoint.get('input_size', 550)
            num_classes = checkpoint.get('num_classes', 2)
            model = CNNClassifier(
                input_size=input_size,
                num_classes=num_classes,
                conv_channels=[
                    checkpoint.get('conv_channels_0', 32),
                    checkpoint.get('conv_channels_1', 64),
                    checkpoint.get('conv_channels_2', 128)
                ],
                fc_units=[
                    checkpoint.get('fc_units_0', 128),
                    checkpoint.get('fc_units_1', 64)
                ],
                kernel_sizes=[
                    checkpoint.get('kernel_size_0', 3),
                    checkpoint.get('kernel_size_1', 3),
                    checkpoint.get('kernel_size_2', 3)
                ],
                dropout_rate=checkpoint.get('dropout', 0.2)
            )
    else:

        if model_type == 'transformer':
            from transformer_model import TransformerClassifier
            model = TransformerClassifier(**model_kwargs)
        elif model_type == 'bilstm':
            from bilstm_model import LSTMClassifier
            model = LSTMClassifier(**model_kwargs)
        elif model_type == 'cnn':
            from cnn_model import CNNClassifier
            model = CNNClassifier(**model_kwargs)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    label_to_idx = checkpoint.get('label_to_idx')
    if label_to_idx is None:

        label_mapping_path = os.path.join(os.path.dirname(model_path), "label_to_idx_mapping.pkl")
        if os.path.exists(label_mapping_path):
            import pickle
            with open(label_mapping_path, 'rb') as f:
                label_to_idx = pickle.load(f)
        else:
            raise ValueError(f"无法找到标签映射，模型文件中未包含label_to_idx，且目录中不存在mapping文件")

    return model, label_to_idx

def main():

    args = parse_arguments()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else "cpu")
    print(f"使用设备: {device}")

    model_paths = find_model_paths(
        args.model_dir,
        args.model_type,
        args.preproc_method,
        args.num_folds
    )
    print(f"找到 {len(model_paths)} 个符合条件的模型")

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

        x = data.iloc[:, 0].values
        y = data.iloc[:, 1].values
        X_new = data.iloc[:, 2:].values

        is_zero_row = np.all(X_new == 0, axis=1)

        indices_to_predict = np.where(~is_zero_row)[0]
        if len(indices_to_predict) == 0:
            print("没有有效的非零光谱数据，无需进行预测")
            return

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
            X_filtered, _ = filter_wavelength_range(X_processed, wavelengths, args.min_wavelength, args.max_wavelength)
            print(f"波长过滤已应用，范围: {args.min_wavelength}-{args.max_wavelength} nm")
        else:
            X_filtered = X_processed
            print("未应用波长过滤，使用所有光谱数据")

        all_predictions = {}
        all_probabilities = {}
        all_classes = {}

        if args.cascade_prediction:
            print("\n使用级联预测模式：首先用phase1模型区分CK与非CK，然后用phase3模型进一步预测非CK样本")

            model_paths_by_type = {}
            for model_type, model_path in model_paths:
                if model_type not in model_paths_by_type:
                    model_paths_by_type[model_type] = []
                model_paths_by_type[model_type].append(model_path)

            all_fold_predictions = {}
            all_fold_classes = {}
            model_paths_for_output = []

            fold_idx = 0
            for model_type, type_model_paths in model_paths_by_type.items():
                print(f"\n使用模型类型 {model_type} 进行级联预测，共有 {len(type_model_paths)} 个fold")

                for fold_path in type_model_paths:
                    fold_name = os.path.basename(fold_path)
                    print(f"\n处理 {model_type} 的fold: {fold_name}")

                    try:

                        print(f"阶段1：使用 {model_type} 模型 ({fold_name}) 进行CK/非CK分类")

                        phase1_model, phase1_label_to_idx = load_model_for_inference(
                            fold_path,
                            prefer_tuned=False,
                            model_phase=1
                        )
                        phase1_model.to(device)
                        phase1_model.eval()

                        phase1_idx_to_label = {idx: label for label, idx in phase1_label_to_idx.items()}
                        phase1_classes = [phase1_idx_to_label[i] for i in range(len(phase1_idx_to_label))]
                        print(f"Phase1模型类别: {phase1_classes}")

                        predicted_indices = np.zeros(len(X_new), dtype=int)
                        prediction_probs = np.zeros((len(X_new), len(phase1_classes)))

                        with torch.no_grad():
                            for batch_start in range(0, len(X_filtered), args.batch_size):
                                batch_end = min(batch_start + args.batch_size, len(X_filtered))
                                batch_data = X_filtered[batch_start:batch_end]

                                batch_tensor = torch.tensor(batch_data, dtype=torch.float32).to(device)

                                outputs = phase1_model(batch_tensor)

                                probs = F.softmax(outputs, dim=1)

                                _, pred_indices = torch.max(outputs, 1)

                                batch_indices = indices_to_predict[batch_start:batch_end]
                                predicted_indices[batch_indices] = pred_indices.cpu().numpy()
                                prediction_probs[batch_indices] = probs.cpu().numpy()

                        phase1_predictions = []
                        for i, idx in enumerate(predicted_indices):
                            if i in indices_to_predict:

                                max_prob = np.max(prediction_probs[i])
                                if max_prob >= args.probability_threshold:
                                    phase1_predictions.append(phase1_idx_to_label.get(idx, "unknown"))
                                else:
                                    phase1_predictions.append("Unclassified")
                            else:
                                phase1_predictions.append(phase1_idx_to_label.get(idx, "unknown"))

                        phase1_predictions = np.array(phase1_predictions)

                        non_ck_indices = []
                        for i in indices_to_predict:
                            if not any(ck_label in phase1_predictions[i] for ck_label in ["CK", "ck", "Ck"]):
                                non_ck_indices.append(i)

                        print(f"阶段1预测结果: 总共 {len(indices_to_predict)} 个样本，{len(indices_to_predict) - len(non_ck_indices)} 个CK样本，{len(non_ck_indices)} 个非CK样本")

                        phase3_classes = phase1_classes

                        if non_ck_indices:
                            print(f"阶段2：对 {len(non_ck_indices)} 个非CK样本使用phase3模型进行细分预测")

                            try:

                                phase3_model, phase3_label_to_idx = load_model_for_inference(
                                    fold_path,
                                    prefer_tuned=True,
                                    model_phase=3
                                )
                                phase3_model.to(device)
                                phase3_model.eval()

                                phase3_idx_to_label = {idx: label for label, idx in phase3_label_to_idx.items()}
                                phase3_classes = [phase3_idx_to_label[i] for i in range(len(phase3_idx_to_label))]
                                print(f"Phase3模型类别: {phase3_classes}")

                                original_to_filtered_idx = {original_idx: filtered_idx
                                                          for filtered_idx, original_idx in enumerate(indices_to_predict)}

                                non_ck_filtered_indices = [original_to_filtered_idx[idx] for idx in non_ck_indices
                                                         if idx in original_to_filtered_idx]

                                if non_ck_filtered_indices:
                                    non_ck_features = X_filtered[non_ck_filtered_indices]

                                    phase3_pred_indices = np.zeros(len(non_ck_filtered_indices), dtype=int)
                                    phase3_pred_probs = np.zeros((len(non_ck_filtered_indices), len(phase3_classes)))

                                    with torch.no_grad():
                                        for batch_start in range(0, len(non_ck_features), args.batch_size):
                                            batch_end = min(batch_start + args.batch_size, len(non_ck_features))
                                            batch_data = non_ck_features[batch_start:batch_end]

                                            batch_tensor = torch.tensor(batch_data, dtype=torch.float32).to(device)

                                            outputs = phase3_model(batch_tensor)

                                            probs = F.softmax(outputs, dim=1)

                                            _, pred_indices = torch.max(outputs, 1)

                                            phase3_pred_indices[batch_start:batch_end] = pred_indices.cpu().numpy()
                                            phase3_pred_probs[batch_start:batch_end] = probs.cpu().numpy()

                                    non_ck_to_filtered_idx = {non_ck_idx: filtered_idx for filtered_idx, non_ck_idx in
                                                           enumerate(non_ck_filtered_indices)}

                                    for original_idx in non_ck_indices:
                                        if original_idx in original_to_filtered_idx:
                                            filtered_idx = original_to_filtered_idx[original_idx]
                                            if filtered_idx in non_ck_to_filtered_idx:
                                                non_ck_idx = non_ck_to_filtered_idx[filtered_idx]
                                                phase3_idx = phase3_pred_indices[non_ck_idx]

                                                max_prob = np.max(phase3_pred_probs[non_ck_idx])
                                                if max_prob >= args.probability_threshold:
                                                    phase1_predictions[original_idx] = phase3_idx_to_label.get(phase3_idx, "unknown")
                                                else:
                                                    phase1_predictions[original_idx] = "Unclassified"
                                else:
                                    print("警告: 没有找到有效的非CK样本用于阶段2预测")
                            except Exception as e:
                                print(f"Phase3模型预测失败: {e}，将保留Phase1的预测结果")
                                import traceback
                                traceback.print_exc()

                        all_fold_predictions[fold_idx] = phase1_predictions
                        all_fold_classes[fold_idx] = phase3_classes
                        model_paths_for_output.append((f"{model_type}_cascade", fold_path))
                        fold_idx += 1

                    except Exception as e:
                        print(f"模型 {model_type} ({fold_name}) 级联预测时出错: {e}")
                        import traceback
                        traceback.print_exc()
                        continue

            if all_fold_predictions:

                all_predictions = all_fold_predictions
                all_classes = all_fold_classes

                all_possible_classes = set()
                for classes in all_classes.values():
                    all_possible_classes.update(classes)
                all_possible_classes = sorted(list(all_possible_classes))

                ensemble_votes = {class_name: np.zeros(len(X_new)) for class_name in all_possible_classes}

                for model_idx, predictions in all_predictions.items():
                    for i in range(len(predictions)):
                        if i in indices_to_predict:
                            pred_class = predictions[i]
                            if pred_class in ensemble_votes:
                                ensemble_votes[pred_class][i] += 1

                ensemble_classes = np.array(["unknown"] * len(X_new))
                for i in range(len(X_new)):
                    max_votes = 0
                    max_class = "unknown"
                    for class_name, votes in ensemble_votes.items():
                        if votes[i] > max_votes:
                            max_votes = votes[i]
                            max_class = class_name
                    ensemble_classes[i] = max_class
            else:
                print("级联预测没有成功完成任何fold的预测，回退到标准预测方式...")
                args.cascade_prediction = False

        if not args.cascade_prediction:

            for model_idx, (model_type, model_path) in enumerate(model_paths):
                print(f"\n正在使用模型 {model_idx+1}/{len(model_paths)}: {model_type} ({os.path.basename(model_path)})")

                try:
                    model, label_to_idx = load_model_for_inference(
                        model_path,
                        prefer_tuned=args.prefer_tuned,
                        model_phase=args.model_phase
                    )
                    model.to(device)
                    model.eval()

                    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
                    classes = [idx_to_label[i] for i in range(len(idx_to_label))]
                    all_classes[model_idx] = classes
                    print(f"类别映射: {classes}")

                    predicted_indices = np.zeros(len(X_filtered), dtype=int)
                    prediction_probs = np.zeros((len(X_filtered), len(classes)))

                    with torch.no_grad():
                        for batch_start in range(0, len(X_filtered), args.batch_size):
                            batch_end = min(batch_start + args.batch_size, len(X_filtered))
                            batch_data = X_filtered[batch_start:batch_end]

                            batch_tensor = torch.tensor(batch_data, dtype=torch.float32).to(device)

                            outputs = model(batch_tensor)

                            probs = F.softmax(outputs, dim=1)

                            _, pred_indices = torch.max(outputs, 1)

                            batch_indices = indices_to_predict[batch_start:batch_end]
                            predicted_indices[batch_indices] = pred_indices.cpu().numpy()
                            prediction_probs[batch_indices] = probs.cpu().numpy()

                    predicted_classes = []
                    for i, idx in enumerate(predicted_indices):
                        if i in indices_to_predict:

                            max_prob = np.max(prediction_probs[i])
                            if max_prob >= args.probability_threshold:
                                predicted_classes.append(idx_to_label.get(idx, "unknown"))
                            else:
                                predicted_classes.append("Unclassified")
                        else:
                            predicted_classes.append(idx_to_label.get(idx, "unknown"))

                    predicted_classes = np.array(predicted_classes)

                    all_predictions[model_idx] = predicted_classes
                    all_probabilities[model_idx] = prediction_probs

                    print(f"模型 {model_type} 预测完成")

                except Exception as e:
                    print(f"使用模型 {model_type} 预测时出错: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            if not all_predictions:
                print("没有任何模型成功完成预测，程序退出")
                return

            model_paths_for_output = model_paths

        if not args.cascade_prediction:
            ensemble_votes = np.zeros((len(X_new), max(len(classes) for classes in all_classes.values())))

            for model_idx, predictions in all_predictions.items():
                probs = all_probabilities.get(model_idx, np.ones((len(X_new), len(all_classes[model_idx]))))
                classes = all_classes[model_idx]

                for i in range(len(predictions)):
                    if i in indices_to_predict:

                        pred_class = predictions[i]

                        try:
                            class_idx = classes.index(pred_class)

                            if class_idx < ensemble_votes.shape[1]:
                                if model_idx in all_probabilities:

                                    ensemble_votes[i, class_idx] += probs[i, class_idx]
                                else:

                                    ensemble_votes[i, class_idx] += 1
                        except ValueError:

                            pass

            ensemble_class_indices = np.argmax(ensemble_votes, axis=1)

            first_model_classes = all_classes[list(all_classes.keys())[0]]
            ensemble_classes = np.array([first_model_classes[idx] if idx < len(first_model_classes) else "unknown"
                                       for idx in ensemble_class_indices])
        else:

            ensemble_classes = all_predictions[0]

        prediction_results = pd.DataFrame({
            'x': x,
            'y': y
        })

        for model_idx, predictions in all_predictions.items():
            if args.cascade_prediction:

                model_type, fold_path = model_paths_for_output[model_idx]
                base_model_type = model_type.replace("_cascade", "")
                prediction_results[f'cascade_{base_model_type}_fold{model_idx+1}'] = predictions
            else:
                model_type = model_paths_for_output[model_idx][0]
                prediction_results[f'pred_{model_type}_{model_idx}'] = predictions

        if args.cascade_prediction:
            prediction_results['cascade_ensemble'] = ensemble_classes
        else:
            prediction_results['ensemble_prediction'] = ensemble_classes

        output_file = os.path.join(output_folder, f"{output_file_prefix}_classification_predictions.csv")
        prediction_results.to_csv(output_file, sep='\t', index=False)
        print(f"预测结果已保存到：{output_file}")

        for model_idx, predictions in all_predictions.items():
            if args.cascade_prediction:

                model_type, fold_path = model_paths_for_output[model_idx]
                fold_name = os.path.basename(fold_path)

                base_model_type = model_type.replace("_cascade", "")
            else:
                model_type = model_paths_for_output[model_idx][0]

            classes = all_classes[model_idx]

            color_map = {
                'CK': 'black',
                'Asp': 'yellow',
                'Pen': 'red',
                'Tri': 'blue',
                'Unclassified': '#A0A0A0'
            }

            draw_order = ['Unclassified', 'CK', 'Tri', 'Pen', 'Asp']

            class_map = {}
            for c in classes:
                for standard in ['CK', 'Asp', 'Pen', 'Tri']:
                    if standard.upper() in c.upper():
                        class_map[c] = standard
                        break
                if c not in class_map:
                    class_map[c] = c

            fig_width = 8
            x_range = (max(x) - min(x)) if len(x) > 1 else 1
            y_range = (max(y) - min(y)) if len(y) > 1 else 1
            aspect_ratio = y_range / x_range if x_range != 0 else 1.0
            fig_height = fig_width * aspect_ratio

            fig = plt.figure(figsize=(fig_width, fig_height))
            gs = gridspec.GridSpec(1, 2, width_ratios=[1, 0.05], wspace=0.02)
            ax = fig.add_subplot(gs[0])

            ax.set_facecolor('white')

            legend_handles = []
            legend_labels = []

            allowed_classes = ['CK', 'Asp', 'Pen', 'Tri', 'Unclassified']

            for class_name in draw_order:
                mask = predictions == class_name

                mapped_class = class_map.get(class_name, class_name)

                if mapped_class in allowed_classes or any(allowed_class.upper() in mapped_class.upper() for allowed_class in allowed_classes):
                    if mapped_class in color_map:
                        color = color_map[mapped_class]
                    else:

                        color = 'white'

                    scatter = ax.scatter(x[mask], y[mask], c=color, s=3.5, label=class_name,
                                        edgecolors='none', linewidths=0, marker='.',
                                        alpha=0.8, rasterized=True)
                    if np.any(mask):
                        legend_handles.append(scatter)
                        legend_labels.append(class_name)

            if np.any(is_zero_row):
                zero_scatter = ax.scatter(x[is_zero_row], y[is_zero_row],
                                         c='#FFFFFF', s=5, edgecolors='white', linewidths=0, marker='.',
                                         alpha=1, rasterized=True)

            ax.set_aspect('auto')

            if args.cascade_prediction:
                title = f"{base_model_type} Cascade Fold {model_idx+1} Prediction"
            else:
                title = f"{model_type} Model Prediction"
            ax.set_title(title)

            ax.legend(legend_handles, legend_labels, loc='upper left',
                      bbox_to_anchor=(1, 1), markerscale=10)

            if args.cascade_prediction:
                plot_file = os.path.join(output_folder,
                                      f"{output_file_prefix}_{base_model_type}_cascade_fold{model_idx+1}_prediction.png")
            else:
                plot_file = os.path.join(output_folder,
                                      f"{output_file_prefix}_{model_type}_{model_idx}_prediction.png")
            plt.savefig(plot_file, dpi=2400, bbox_inches='tight')
            plt.close()
            print(f"模型预测图已保存到：{plot_file}")

        if args.cascade_prediction:

            print("\n绘制级联预测的集成结果图")

            fig_width = 8
            fig_height = fig_width * aspect_ratio

            fig = plt.figure(figsize=(fig_width, fig_height))
            gs = gridspec.GridSpec(1, 2, width_ratios=[1, 0.05], wspace=0.02)
            ax = fig.add_subplot(gs[0])

            ax.set_facecolor('white')

            legend_handles = []
            legend_labels = []

            allowed_classes = ['CK', 'Asp', 'Pen', 'Tri', 'Unclassified']

            for class_name in draw_order:
                mask = ensemble_classes == class_name

                mapped_class = class_map.get(class_name, class_name)

                if mapped_class in allowed_classes or any(allowed_class.upper() in mapped_class.upper() for allowed_class in allowed_classes):
                    if mapped_class in color_map:
                        color = color_map[mapped_class]
                    else:

                        color = 'white'

                    scatter = ax.scatter(x[mask], y[mask], c=color, s=3.5, label=class_name,
                                        edgecolors='none', linewidths=0, marker='.',
                                        alpha=0.8, rasterized=True)
                    if np.any(mask):
                        legend_handles.append(scatter)
                        legend_labels.append(class_name)

            if np.any(is_zero_row):
                zero_scatter = ax.scatter(x[is_zero_row], y[is_zero_row],
                                         c='#FFFFFF', s=5, edgecolors='white', linewidths=0, marker='.',
                                         alpha=1, rasterized=True)

            ax.set_aspect('auto')
            ax.set_title("Cascade Ensemble Prediction")

            ax.legend(legend_handles, legend_labels, loc='upper left',
                      bbox_to_anchor=(1, 1), markerscale=10)

            plot_file = os.path.join(output_folder, f"{output_file_prefix}_cascade_ensemble_prediction.png")
            plt.savefig(plot_file, dpi=2400, bbox_inches='tight')
            plt.close()
            print(f"级联集成预测图已保存到：{plot_file}")

        elif not args.cascade_prediction:

            fig_width = 8
            fig_height = fig_width * aspect_ratio

            fig = plt.figure(figsize=(fig_width, fig_height))
            gs = gridspec.GridSpec(1, 2, width_ratios=[1, 0.05], wspace=0.02)
            ax = fig.add_subplot(gs[0])

            ax.set_facecolor('white')

            legend_handles = []
            legend_labels = []

            allowed_classes = ['CK', 'Asp', 'Pen', 'Tri', 'Unclassified']

            for class_name in draw_order:
                mask = ensemble_classes == class_name

                mapped_class = class_map.get(class_name, class_name)

                if mapped_class in allowed_classes or any(allowed_class.upper() in mapped_class.upper() for allowed_class in allowed_classes):
                    if mapped_class in color_map:
                        color = color_map[mapped_class]
                    else:

                        color = 'white'

                    scatter = ax.scatter(x[mask], y[mask], c=color, s=3.5, label=class_name,
                                        edgecolors='none', linewidths=0, marker='.',
                                        alpha=0.8, rasterized=True)
                    if np.any(mask):
                        legend_handles.append(scatter)
                        legend_labels.append(class_name)

            if np.any(is_zero_row):
                zero_scatter = ax.scatter(x[is_zero_row], y[is_zero_row],
                                         c='#FFFFFF', s=5, edgecolors='white', linewidths=0, marker='.',
                                         alpha=1, rasterized=True)

            ax.set_aspect('auto')
            ax.set_title("Ensemble Prediction")

            ax.legend(legend_handles, legend_labels, loc='upper left',
                      bbox_to_anchor=(1, 1), markerscale=10)

            plot_file = os.path.join(output_folder, f"{output_file_prefix}_ensemble_prediction.png")
            plt.savefig(plot_file, dpi=2400, bbox_inches='tight')
            plt.close()
            print(f"集成预测图已保存到：{plot_file}")

        class_counts = {}

        final_predictions = ensemble_classes if not args.cascade_prediction else all_predictions[0]

        for class_name in set(final_predictions):
            if class_name != 'unknown':
                mask = final_predictions == class_name
                count = np.sum(mask)
                percentage = count / len(final_predictions) * 100
                class_counts[class_name] = (count, percentage)

        print("所有预测和可视化完成。")

    except Exception as e:
        print(f"处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    main()
