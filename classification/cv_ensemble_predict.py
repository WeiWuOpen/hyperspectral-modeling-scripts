import os
import glob
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

from spectral_preprocessing import preprocess_spectra
from data_utils import filter_wavelength_range

def parse_arguments():

    parser = argparse.ArgumentParser(
        description='Cross-Validation Ensemble Prediction for Spectral Classification',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--input_file', type=str, required=True,
                        help='新数据集文件路径（CSV格式）')
    parser.add_argument('--model_dir', type=str, required=True,
                        help='训练模型的基础目录路径')
    parser.add_argument('--output_csv', type=str, required=True,
                        help='输出预测结果CSV文件路径')

    parser.add_argument('--model_type', type=str, default='transformer',
                        choices=['transformer', 'bilstm', 'cnn'],
                        help='模型类型（必须与训练时一致）')
    parser.add_argument('--preproc_method', type=str, default='SNV',
                        choices=['SNV', 'MSC', 'SG', 'None'],
                        help='预处理方法（必须与训练时一致）')
    parser.add_argument('--num_folds', type=int, default=5,
                        help='交叉验证fold数量（默认为5）')

    parser.add_argument('--sg_window', type=int, default=15,
                        help='SG滤波窗口长度（必须与训练时一致）')
    parser.add_argument('--sg_polyorder', type=int, default=3,
                        help='SG滤波多项式阶数（必须与训练时一致）')
    parser.add_argument('--sg_deriv', type=int, default=0,
                        help='SG滤波导数阶数（必须与训练时一致）')

    parser.add_argument('--min_wavelength', type=float, default=400,
                        help='最小波长（nm）（必须与训练时一致）')
    parser.add_argument('--max_wavelength', type=float, default=950,
                        help='最大波长（nm）（必须与训练时一致）')

    parser.add_argument('--model_phase', type=int, default=0,
                        choices=[0, 1, 2, 3],
                        help='使用哪个阶段的模型: 0=自动（优先phase3）, 1=phase1, 2=phase2, 3=phase3')

    parser.add_argument('--batch_size', type=int, default=2048,
                        help='预测批次大小')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='使用的设备')

    parser.add_argument('--save_probabilities', action='store_true',
                        help='是否保存每个类别的预测概率')
    parser.add_argument('--save_individual_folds', action='store_true',
                        help='是否保存每个fold的单独预测结果')

    return parser.parse_args()

def extract_wavelengths_from_header(header):

    import re
    wavelengths = []

    for column in header[1:]:
        try:

            wavelength = float(column)
            wavelengths.append(wavelength)
        except ValueError:
            try:

                matches = re.findall(r'(\d+\.?\d*)', column)
                if matches:
                    wavelength = float(matches[0])
                    wavelengths.append(wavelength)
            except:
                continue

    if len(wavelengths) == 0:
        print("警告: 无法从列名提取波长信息")
        return None

    return np.array(wavelengths)

def find_model_files(model_dir, model_type, preproc_method, num_folds):

    model_files = []

    patterns = [
        f"{model_type}_all/{model_type}/{preproc_method}",
        f"multi_models_all/{model_type}/{preproc_method}",
        f"{model_type}/{preproc_method}",
        f"{preproc_method}",
    ]

    for pattern in patterns:
        search_dir = os.path.join(model_dir, pattern)
        if os.path.exists(search_dir):
            print(f"在目录中查找模型: {search_dir}")

            for fold_idx in range(1, num_folds + 1):
                fold_dir = os.path.join(search_dir, f"fold_{fold_idx}")
                if os.path.exists(fold_dir):
                    model_files.append(fold_dir)
                else:
                    print(f"警告: fold_{fold_idx} 不存在")

            if model_files:
                break

    if not model_files:
        raise FileNotFoundError(
            f"未找到模型文件。\n"
            f"搜索路径: {model_dir}\n"
            f"模型类型: {model_type}\n"
            f"预处理方法: {preproc_method}\n"
            f"请检查路径和参数是否正确。"
        )

    print(f"找到 {len(model_files)} 个模型fold")
    return model_files

def load_model_from_fold(fold_dir, model_phase=0, device='cpu'):

    phase_models = {
        3: os.path.join(fold_dir, "phase3_model.pth"),
        2: os.path.join(fold_dir, "phase2_model.pth"),
        1: os.path.join(fold_dir, "phase1_model.pth")
    }
    standard_model = os.path.join(fold_dir, "model.pth")

    model_file = None
    used_phase = None

    if model_phase > 0:
        if os.path.exists(phase_models[model_phase]):
            model_file = phase_models[model_phase]
            used_phase = model_phase
        else:
            print(f"警告: phase{model_phase}模型不存在，尝试其他模型")

    if model_file is None:

        for phase in [3, 2, 1]:
            if os.path.exists(phase_models[phase]):
                model_file = phase_models[phase]
                used_phase = phase
                break

        if model_file is None and os.path.exists(standard_model):
            model_file = standard_model
            used_phase = 0

    if model_file is None:
        raise FileNotFoundError(f"在 {fold_dir} 中未找到任何模型文件")

    print(f"  加载模型: {os.path.basename(model_file)} (Phase {used_phase})")

    checkpoint = torch.load(model_file, map_location='cpu')

    model_type = checkpoint.get('model_type')
    model_kwargs = checkpoint.get('model_kwargs', {})
    label_to_idx = checkpoint.get('label_to_idx')

    if model_type is None or model_kwargs is None or label_to_idx is None:
        raise ValueError(f"模型文件 {model_file} 缺少必要信息")

    from models import get_model
    model = get_model(model_type, **model_kwargs)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    model_info = {
        'model_type': model_type,
        'phase': used_phase,
        'fold': checkpoint.get('fold', 0),
        'label_to_idx': label_to_idx
    }

    return model, label_to_idx, model_info

def predict_with_model(model, data, batch_size, device):

    model.eval()

    predictions = []
    probabilities = []

    with torch.no_grad():
        for i in range(0, len(data), batch_size):
            batch = data[i:i+batch_size]
            batch_tensor = torch.tensor(batch, dtype=torch.float32).to(device)

            outputs = model(batch_tensor)
            probs = F.softmax(outputs, dim=1)

            _, preds = torch.max(outputs, 1)

            predictions.extend(preds.cpu().numpy())
            probabilities.extend(probs.cpu().numpy())

    return np.array(predictions), np.array(probabilities)

def ensemble_predictions(all_fold_predictions, all_fold_probs, all_fold_labels):

    n_samples = len(all_fold_predictions[0])

    all_labels = set()
    for label_to_idx in all_fold_labels:
        all_labels.update(label_to_idx.keys())
    all_labels = sorted(list(all_labels))

    final_label_to_idx = {label: idx for idx, label in enumerate(all_labels)}
    n_classes = len(all_labels)

    ensemble_prob_matrix = np.zeros((n_samples, n_classes))

    for fold_preds, fold_probs, fold_label_to_idx in zip(
        all_fold_predictions, all_fold_probs, all_fold_labels
    ):

        fold_idx_to_label = {idx: label for label, idx in fold_label_to_idx.items()}

        for sample_idx in range(n_samples):
            for class_idx in range(len(fold_idx_to_label)):
                label = fold_idx_to_label[class_idx]
                final_class_idx = final_label_to_idx[label]
                ensemble_prob_matrix[sample_idx, final_class_idx] += fold_probs[sample_idx, class_idx]

    ensemble_prob_matrix /= len(all_fold_predictions)

    ensemble_pred_indices = np.argmax(ensemble_prob_matrix, axis=1)

    idx_to_label = {idx: label for label, idx in final_label_to_idx.items()}
    ensemble_pred = np.array([idx_to_label[idx] for idx in ensemble_pred_indices])

    return ensemble_pred, ensemble_prob_matrix, all_labels

def main():

    args = parse_arguments()

    print("=" * 80)
    print("交叉验证集成预测脚本")
    print("=" * 80)

    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"\n使用设备: {device}")

    print(f"\n正在读取数据: {args.input_file}")
    try:
        data = pd.read_csv(args.input_file)
    except:

        data = pd.read_csv(args.input_file, sep='\t')

    sample_ids = data.iloc[:, 0].values
    X_raw = data.iloc[:, 1:].values

    print(f"数据形状: {X_raw.shape}")
    print(f"样本数: {len(sample_ids)}")

    wavelengths = extract_wavelengths_from_header(data.columns.tolist())
    if wavelengths is not None:
        print(f"波长范围: {wavelengths[0]:.2f} - {wavelengths[-1]:.2f} nm")

    print(f"\n应用预处理方法: {args.preproc_method}")
    if args.preproc_method.upper() == 'SG':
        X_processed = preprocess_spectra(
            X_raw,
            method='SG',
            window_length=args.sg_window,
            polyorder=args.sg_polyorder,
            deriv=args.sg_deriv
        )
    elif args.preproc_method.upper() == 'SNV':
        X_processed = preprocess_spectra(X_raw, method='SNV')
    elif args.preproc_method.upper() == 'MSC':
        X_processed = preprocess_spectra(X_raw, method='MSC')
    else:
        X_processed = X_raw

    if wavelengths is not None:
        X_filtered, filtered_wavelengths = filter_wavelength_range(
            X_processed, wavelengths,
            args.min_wavelength, args.max_wavelength
        )
        print(f"波长过滤后维度: {X_filtered.shape}")
    else:
        X_filtered = X_processed

    print(f"\n查找模型文件...")
    model_files = find_model_files(
        args.model_dir, args.model_type,
        args.preproc_method, args.num_folds
    )

    print(f"\n开始预测...")
    all_fold_predictions = []
    all_fold_probs = []
    all_fold_labels = []
    fold_results = []

    for fold_idx, fold_dir in enumerate(model_files, 1):
        print(f"\nFold {fold_idx}/{len(model_files)}:")

        try:

            model, label_to_idx, model_info = load_model_from_fold(
                fold_dir, args.model_phase, device
            )

            predictions, probabilities = predict_with_model(
                model, X_filtered, args.batch_size, device
            )

            idx_to_label = {idx: label for label, idx in label_to_idx.items()}
            pred_labels = np.array([idx_to_label[idx] for idx in predictions])

            all_fold_predictions.append(predictions)
            all_fold_probs.append(probabilities)
            all_fold_labels.append(label_to_idx)

            fold_results.append({
                'fold': fold_idx,
                'predictions': pred_labels,
                'probabilities': probabilities,
                'labels': list(label_to_idx.keys())
            })

            print(f"  预测完成，类别分布:")
            unique, counts = np.unique(pred_labels, return_counts=True)
            for label, count in zip(unique, counts):
                print(f"    {label}: {count} ({count/len(pred_labels)*100:.1f}%)")

            del model
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  错误: {e}")
            import traceback
            traceback.print_exc()
            continue

    if len(all_fold_predictions) == 0:
        print("\n错误: 没有成功加载任何模型")
        return

    print(f"\n集成 {len(all_fold_predictions)} 个fold的预测结果...")
    ensemble_pred, ensemble_probs, final_labels = ensemble_predictions(
        all_fold_predictions, all_fold_probs, all_fold_labels
    )

    print(f"\n集成预测类别分布:")
    unique, counts = np.unique(ensemble_pred, return_counts=True)
    for label, count in zip(unique, counts):
        print(f"  {label}: {count} ({count/len(ensemble_pred)*100:.1f}%)")

    results_df = pd.DataFrame({'ID': sample_ids})

    if args.save_individual_folds:
        for i, fold_result in enumerate(fold_results, 1):
            results_df[f'Fold{i}_Prediction'] = fold_result['predictions']

    results_df['Ensemble_Prediction'] = ensemble_pred

    if args.save_probabilities:
        for i, label in enumerate(final_labels):
            results_df[f'Prob_{label}'] = ensemble_probs[:, i]

    results_df['Max_Probability'] = np.max(ensemble_probs, axis=1)

    output_dir = os.path.dirname(args.output_csv)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    results_df.to_csv(args.output_csv, index=False)
    print(f"\n预测结果已保存到: {args.output_csv}")

    summary_file = args.output_csv.replace('.csv', '_summary.txt')
    with open(summary_file, 'w') as f:
        f.write("Cross-Validation Ensemble Prediction Summary\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Input file: {args.input_file}\n")
        f.write(f"Total samples: {len(sample_ids)}\n")
        f.write(f"Model type: {args.model_type}\n")
        f.write(f"Preprocessing: {args.preproc_method}\n")
        f.write(f"Number of folds: {len(all_fold_predictions)}\n\n")

        f.write("Class Distribution:\n")
        f.write("-" * 60 + "\n")
        for label, count in zip(unique, counts):
            percentage = count / len(ensemble_pred) * 100
            f.write(f"{label:>10s}: {count:>6d} ({percentage:>5.1f}%)\n")

    print(f"预测汇总已保存到: {summary_file}")
    print("\n预测完成!")

if __name__ == "__main__":
    main()
