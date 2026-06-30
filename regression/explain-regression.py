import os
import torch
import shap
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import joblib
import pickle
import torch.nn as nn
import gc
import sys
import warnings
import argparse
from sklearn.model_selection import train_test_split
import math
from transformer_models import MultiScaleTransformerFeatureExtractor
from spectral_preprocessing import preprocess_spectra
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import glob
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
import re
from sklearn.model_selection import StratifiedKFold, KFold

def parse_arguments():

    parser = argparse.ArgumentParser(description='使用SHAP解释光谱回归模型')

    parser.add_argument('--data_file', type=str,
                      default="",
                      help='输入数据文件路径（CSV格式）')
    parser.add_argument('--sheet_name', type=str, default="SNV",
                      help='预处理方法名称: SNV, MSC, SG')
    parser.add_argument('--output_dir', type=str,
                      default="",
                      help='SHAP分析结果输出目录')
    parser.add_argument('--train_result_dir', type=str,
                      default="",
                      help='训练结果基础目录')

    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'], default='cuda',
                      help='计算设备: cuda或cpu')
    parser.add_argument('--gpu', type=int, default=0,
                      help='指定要使用的GPU编号（例如0、1、2等），仅当device=cuda时有效')
    parser.add_argument('--batch_size', type=int, default=1024,
                      help='批处理大小，用于控制内存使用')

    parser.add_argument('--shap_nsamples', type=int, default=1000,
                      help='SHAP计算中的近似采样数，越大越精确但计算越慢')

    parser.add_argument('--regressor', type=str,
                      choices=['adaboost', 'xgboost', 'randomforest', 'svr', 'pls'],
                      default='adaboost',
                      help='要分析的回归器类型')
    parser.add_argument('--feature_mode', type=str,
                      choices=['all_high_dim_features', 'original_features'],
                      default='all_high_dim_features',
                      help='使用的特征模式: all_high_dim_features或original_features')

    parser.add_argument('--window_length', type=int, default=15,
                      help='SG滤波的窗口长度')
    parser.add_argument('--polyorder', type=int, default=3,
                      help='SG滤波的多项式阶数')

    parser.add_argument('--all_folds', action='store_true', help='处理所有外层fold的模型')

    parser.add_argument('--outer_fold', type=int, default=None,
                      help='要分析的特定外层fold编号（例如0，1，2...）。如果不指定，将尝试自动检测')
    parser.add_argument('--seed', type=int, default=123,
                      help='数据划分的随机种子，默认为123（与训练脚本一致）')
    parser.add_argument('--outer_folds', type=int, default=5,
                      help='外层交叉验证的fold数量，默认为5（与训练脚本一致）')

    return parser.parse_args()

def find_model_directory(base_path, sheet_name):

    possible_patterns = [
        os.path.join(base_path, "*_nestedcv", sheet_name),
        os.path.join(base_path, "transformer_results", sheet_name),
        os.path.join(base_path, sheet_name),

        os.path.join(base_path, "transformer_Regressors_nestedcv", sheet_name),
        os.path.join(base_path, "*_Regressors_nestedcv", sheet_name)
    ]

    for pattern in possible_patterns:
        matching_dirs = glob.glob(pattern)
        if matching_dirs:

            if len(matching_dirs) > 1:

                matching_dirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
            return matching_dirs[0]

    return os.path.join(base_path, "transformer_Regressors_nestedcv", sheet_name)

def find_best_models(best_model_dir, regressor_type, feature_mode):

    feature_model_path = None
    regressor_model_path = None

    outer_fold_dirs = glob.glob(os.path.join(best_model_dir, "OuterFold_*"))
    if outer_fold_dirs:

        model_candidates = []

        for fold_dir in outer_fold_dirs:

            feature_model_candidate = os.path.join(fold_dir, "FeatureEngineering", "FeatureEngineering_Final", "best_feature_model.pth")

            regressor_type_cap = regressor_type.capitalize()
            reg_dir = os.path.join(fold_dir, "Regressors", regressor_type_cap, feature_mode, "Regressor_Final")

            reg_model_path = os.path.join(reg_dir, "best_regressor_model.pkl")

            if os.path.exists(feature_model_candidate) and os.path.exists(reg_model_path):

                perf_file = os.path.join(reg_dir, "regressor_performance.txt")
                if not os.path.exists(perf_file):

                    perf_file = os.path.join(reg_dir, "performance_metrics.txt")

                r2_value = -float('inf')
                if os.path.exists(perf_file):
                    with open(perf_file, 'r') as f:
                        content = f.read()

                        test_r2_match = pd.Series(content.split('\n')).str.contains('Test.*R²:').map(lambda x: bool(x))
                        if test_r2_match.any():
                            r2_line = pd.Series(content.split('\n'))[test_r2_match.idxmax()]
                            try:
                                r2_value = float(r2_line.split('R²:')[1].split(',')[0].strip())
                            except:
                                r2_value = -float('inf')

                model_candidates.append({
                    'fold_dir': fold_dir,
                    'feature_model': feature_model_candidate,
                    'regressor_model': reg_model_path,
                    'r2_value': r2_value
                })

        if model_candidates:
            best_candidate = sorted(model_candidates, key=lambda x: x['r2_value'], reverse=True)[0]
            feature_model_path = best_candidate['feature_model']
            regressor_model_path = best_candidate['regressor_model']
            print(f"已选择性能最佳的模型组合，测试集R²: {best_candidate['r2_value']:.4f}")

    if feature_model_path is None or regressor_model_path is None:
        print(f"警告: 未能找到匹配的模型文件，尝试深度搜索...")

        if feature_model_path is None:
            feature_model_files = glob.glob(os.path.join(best_model_dir, "**", "best_feature_model.pth"), recursive=True)
            if feature_model_files:
                feature_model_path = feature_model_files[0]
                print(f"找到特征提取模型: {feature_model_path}")
            else:
                raise FileNotFoundError(f"无法找到特征提取模型文件")

        if regressor_model_path is None:

            regressor_type_cap = regressor_type.capitalize()
            regressor_pattern = os.path.join(best_model_dir, "**", "Regressors",
                                             regressor_type_cap, feature_mode,
                                             "**", "best_regressor_model.pkl")
            regressor_files = glob.glob(regressor_pattern, recursive=True)

            if regressor_files:
                regressor_model_path = regressor_files[0]
                print(f"找到匹配的回归器模型: {regressor_model_path}")
            else:

                print(f"警告: 未找到特定类型({regressor_type})和特征模式({feature_mode})的回归器模型")
                all_regressor_files = glob.glob(os.path.join(best_model_dir, "**", "best_regressor_model.pkl"), recursive=True)
                if all_regressor_files:
                    regressor_model_path = all_regressor_files[0]
                    print(f"警告: 使用不匹配的回归器模型: {regressor_model_path}")
                else:
                    raise FileNotFoundError(f"无法找到任何回归器模型文件")

    return feature_model_path, regressor_model_path

def main():

    args = parse_arguments()

    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        print(f"使用GPU: cuda:{args.gpu}")
    else:
        device = torch.device("cpu")
        print("使用CPU进行计算")

    data_file_path = args.data_file
    preproc_method = args.sheet_name

    base_model_dir = args.train_result_dir
    preproc_dir = os.path.join(base_model_dir, "transformer_Regressors_nestedcv",preproc_method)

    outer_fold_dirs = []
    for folder in os.listdir(preproc_dir):
        if folder.startswith("OuterFold_"):
            outer_fold_dirs.append(os.path.join(preproc_dir, folder))

    print(f"找到 {len(outer_fold_dirs)} 个外层fold模型")
    if len(outer_fold_dirs) == 0:
        print("未找到任何OuterFold目录，将尝试在根目录查找模型")

        best_model_dir = find_model_directory(
            args.train_result_dir,
            preproc_method
        )

        process_single_model(args, best_model_dir, data_file_path, preproc_method, device)
    else:

        for fold_dir in sorted(outer_fold_dirs):
            fold_name = os.path.basename(fold_dir)
            print(f"\n========== 处理 {fold_name} ==========")

            fold_output_dir = os.path.join(args.output_dir, f"{preproc_method}_{args.regressor}_{fold_name}")
            os.makedirs(fold_output_dir, exist_ok=True)

            process_single_model(args, fold_dir, data_file_path, preproc_method, device, fold_output_dir)

def process_single_model(args, model_dir, data_file_path, preproc_method, device, output_dir=None):

    if output_dir is None:
        output_dir = os.path.join(args.output_dir, f"{preproc_method}_{args.regressor}")

    os.makedirs(output_dir, exist_ok=True)

    feature_model_path, regressor_model_path = find_best_models(
        model_dir, args.regressor, args.feature_mode
    )

    print(f"已选择特征提取模型: {feature_model_path}")
    print(f"已选择回归器模型: {regressor_model_path}")

    seed = 123
    np.random.seed(seed)
    torch.manual_seed(seed)

    try:
        transformer_checkpoint = torch.load(feature_model_path, map_location=device)
        transformer_model_state_dict = transformer_checkpoint['model_state_dict'] if 'model_state_dict' in transformer_checkpoint else transformer_checkpoint.get('transformer_model_state_dict')
        config = transformer_checkpoint.get('config', {})
        params = transformer_checkpoint.get('params', {})

        combined_config = {}

        if params:
            combined_config.update(params)

        if config:
            combined_config.update(config)

        for key in ['input_size', 'd_model', 'nhead', 'num_layers', 'dim_feedforward', 'dropout', 'kernel_sizes']:
            if key in transformer_checkpoint:
                combined_config[key] = transformer_checkpoint[key]

        input_size = combined_config.get('input_size', 300)
        d_model = combined_config.get('d_model', 256)
        nhead = combined_config.get('nhead', 4)
        num_layers = combined_config.get('num_layers', 4)
        dim_feedforward = combined_config.get('dim_feedforward', 512)
        dropout = combined_config.get('dropout', 0.2)
        kernel_sizes = combined_config.get('kernel_sizes', [3, 11, 25])

        feature_extractor = MultiScaleTransformerFeatureExtractor(
            input_dim=1,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            kernel_sizes=kernel_sizes
        )
        feature_extractor = feature_extractor.to(device)

        if transformer_model_state_dict is not None:
            state_dict_to_load = transformer_model_state_dict
        else:

            state_dict_to_load = {k: v for k, v in transformer_checkpoint.items()
                                 if k not in ['params', 'config', 'input_size', 'd_model', 'nhead',
                                             'num_layers', 'dim_feedforward', 'dropout', 'kernel_sizes']}

        if any(k.startswith('feature_extractor.') for k in state_dict_to_load.keys()):

            fixed_state_dict = {}
            for k, v in state_dict_to_load.items():
                if k.startswith('feature_extractor.'):
                    new_key = k.replace('feature_extractor.', '')
                    fixed_state_dict[new_key] = v
            state_dict_to_load = fixed_state_dict

        try:
            feature_extractor.load_state_dict(state_dict_to_load, strict=False)
        except Exception as e:
            print(f"加载特征提取模型时出现警告: {e}")

        feature_extractor.eval()

    except Exception as e:
        print(f"加载特征提取模型失败: {e}")
        raise

    try:
        regressor_type = args.regressor.lower()

        regressor_data = joblib.load(regressor_model_path)

        if isinstance(regressor_data, dict) and 'model' in regressor_data:

            regressor_model = regressor_data['model']
            regressor_hyperparams = regressor_data.get('hyperparams', {})
            print(f"加载的回归器类型: {regressor_type}, 超参数: {regressor_hyperparams}")
        else:

            regressor_model = regressor_data
            print(f"加载的回归器类型: {regressor_type}, 没有超参数信息")

        if hasattr(regressor_model, 'eval'):
            regressor_model.eval()

    except Exception as e:
        print(f"加载回归器模型失败: {e}")

        try:
            print("尝试使用备用方法加载回归器模型...")
            regressor_model = joblib.load(regressor_model_path)
            if hasattr(regressor_model, 'eval'):
                regressor_model.eval()
        except Exception as e2:
            print(f"备用加载方法也失败: {e2}")
            raise

    try:

        data = pd.read_csv(data_file_path)
        print(f"成功读取CSV数据文件: {data_file_path}")
        print(f"数据维度: {data.shape}")
    except Exception as e:
        print(f"读取数据文件失败: {e}")
        sys.exit(1)

    feature_data = data.iloc[:, 2:].values.astype(np.float32)
    y_data = pd.to_numeric(data.iloc[:, 1], errors='coerce').values

    wavelengths = None
    try:

        wavelength_columns = data.columns[2:]
        wavelengths = np.array([float(col) for col in wavelength_columns])
        print(f"成功提取波长信息，共 {len(wavelengths)} 个波长点")
    except Exception as e:
        print(f"无法从列名提取波长信息: {e}")
        print("将使用特征索引作为替代")
        wavelengths = np.arange(feature_data.shape[1])

    feature_names = np.array([str(w) for w in wavelengths])

    valid_indices = ~np.isnan(y_data)
    X_full = feature_data[valid_indices]
    y_full = y_data[valid_indices]

    print(f"有效样本数: {len(X_full)}")

    if preproc_method == 'SG':
        X_full = preprocess_spectra(X_full, method='SG',
                                  window_length=args.window_length,
                                  polyorder=args.polyorder)
        print(f"应用Savitzky-Golay滤波预处理，窗口长度={args.window_length}，多项式阶数={args.polyorder}")
    elif preproc_method == 'SNV':
        X_full = preprocess_spectra(X_full, method='SNV')
        print(f"应用SNV预处理")
    elif preproc_method == 'MSC':
        X_full = preprocess_spectra(X_full, method='MSC')
        print(f"应用MSC预处理")
    else:
        print(f"警告: 未知的预处理方法 '{preproc_method}'，不进行预处理")

    if wavelengths is not None:
        wavelength_mask = (wavelengths >= 400) & (wavelengths <= 950)
        if np.any(wavelength_mask):
            X_full = X_full[:, wavelength_mask]
            feature_names = feature_names[wavelength_mask]
            wavelengths = wavelengths[wavelength_mask]
            print(f"应用波长过滤 (400-950 nm): 数据形状从 {feature_data.shape[1]} 变为 {X_full.shape[1]}")
        else:
            print("警告: 波长过滤后没有数据点，使用全部波长")

    input_dim = X_full.shape[1]
    assert len(feature_names) == input_dim, "特征名称长度与输入维度不匹配!"

    print(f"正在准备与训练脚本匹配的数据划分...")

    outer_fold = args.outer_fold
    if outer_fold is None:

        outer_fold_match = re.search(r'OuterFold_(\d+)', model_dir)
        if outer_fold_match:
            outer_fold = int(outer_fold_match.group(1))
            print(f"从模型路径自动检测到外层fold: {outer_fold}")
        else:

            outer_fold = 0
            print(f"无法从路径检测fold，默认使用第{outer_fold}个fold")

    if not data.empty and len(data.columns) > 0:
        try:
            sample_ids = data.iloc[:, 0].values
            print(f"从数据文件提取样本ID，共 {len(sample_ids)} 个")
        except:
            sample_ids = np.arange(len(X_full))
            print("无法提取样本ID，使用索引作为替代")
    else:
        sample_ids = np.arange(len(X_full))

    from sklearn.model_selection import StratifiedKFold, KFold

    try:

        def extract_group_id(id_str):

            match = re.match(r'([^-]+)', str(id_str))
            if match:
                return match.group(1)
            return str(id_str)

        group_ids = np.array([extract_group_id(id_str) for id_str in sample_ids])
        unique_groups, group_indices = np.unique(group_ids, return_inverse=True)

        print(f"成功提取分组信息，共 {len(unique_groups)} 个不同组")
        cv = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed)
        splits = list(cv.split(X_full, group_indices))
    except:

        print("无法提取分组信息，使用普通KFold")
        cv = KFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed)
        splits = list(cv.split(X_full))

    if outer_fold >= len(splits):
        print(f"警告: 指定的outer_fold {outer_fold} 超出范围，使用 {0} 作为替代")
        outer_fold = 0

    train_indices, test_indices = splits[outer_fold]

    X_train = X_full[train_indices]
    y_train = y_full[train_indices]
    X_test = X_full[test_indices]
    y_test = y_full[test_indices]

    print(f"使用外层Fold {outer_fold}的数据划分:")
    print(f"训练集: {len(X_train)} 个样本")
    print(f"测试集: {len(X_test)} 个样本")

    X_background = X_train
    y_background = y_train

    X_test_total = X_test
    y_test_total = y_test

    print(f"SHAP背景数据: {X_background.shape[0]}个训练样本")
    print(f"SHAP待解释数据: {X_test_total.shape[0]}个测试样本")

    print("准备SHAP背景数据...")
    max_background_samples = X_background.shape[0]

    X_background_sampled = X_background

    print(f"使用全部 {X_background_sampled.shape[0]} 个训练样本作为SHAP背景数据")

    print("创建SHAP解释器...")

    def model_predict(x):

        with torch.no_grad():

            batch_size = args.batch_size

            try:

                def try_extract_features(x_batch, tensor_format):
                    features_list = []
                    for i in range(0, len(x_batch), batch_size):
                        sub_batch = x_batch[i:i+batch_size]
                        if tensor_format == 1:

                            x_tensor = torch.tensor(sub_batch, dtype=torch.float32).unsqueeze(1).to(device)
                        elif tensor_format == 2:

                            x_tensor = torch.tensor(sub_batch, dtype=torch.float32).unsqueeze(2).to(device)
                        elif tensor_format == 3:

                            x_tensor = torch.tensor(sub_batch, dtype=torch.float32).unsqueeze(1).unsqueeze(3).to(device)

                        batch_features = feature_extractor(x_tensor).cpu().numpy()
                        features_list.append(batch_features)
                    return np.vstack(features_list)

                for tensor_format in [2, 1, 3]:
                    try:
                        features = try_extract_features(x, tensor_format)

                        break
                    except Exception as e:
                        if tensor_format == 3:
                            print(f"所有输入格式都失败了: {e}")
                            raise
                        else:
                            print(f"格式 {tensor_format} 失败: {e}")
                            continue

            except Exception as e:
                print(f"特征提取失败: {e}")
                print("使用原始特征作为回退方案")
                features = x

            if hasattr(regressor_model, 'predict'):

                predictions = regressor_model.predict(features)
            else:
                print("警告: 回归器没有标准predict方法，尝试使用__call__")
                predictions = regressor_model(features)

            return predictions

    try:

        print("测试预测函数...")
        test_x = X_background[:5]
        test_pred = model_predict(test_x)
        print(f"预测函数测试成功")

        explainer = shap.KernelExplainer(
            model_predict,
            X_background_sampled,
            link="identity",
            verbose=False
        )
        print("成功创建 shap.KernelExplainer")
    except Exception as e:
        print(f"创建 SHAP KernelExplainer 时发生错误: {e}")
        print("尝试使用替代方法...")

        try:

            def direct_predict(x):
                if hasattr(regressor_model, 'predict'):
                    return regressor_model.predict(x)
                return regressor_model(x)

            print("检查回归器类型...")
            if isinstance(regressor_model, (XGBRegressor, RandomForestRegressor, SVR, AdaBoostRegressor)):
                print("检测到标准回归器，尝试使用原始特征...")

                print("提取背景数据特征...")
                background_features = []
                for i in range(0, len(X_background), batch_size):
                    batch = X_background[i:i+batch_size]
                    x_tensor = torch.tensor(batch, dtype=torch.float32).unsqueeze(2).to(device)
                    with torch.no_grad():
                        batch_features = feature_extractor(x_tensor).cpu().numpy()
                    background_features.append(batch_features)

                X_background_features = np.vstack(background_features)

                max_background_samples = min(args.max_shap_samples, len(X_background_features))
                print(f"随机采样{max_background_samples}个特征样本作为SHAP背景数据")
                bg_indices = np.random.choice(len(X_background_features), max_background_samples, replace=False)
                X_background_sampled = X_background_features[bg_indices]

                explainer = shap.KernelExplainer(
                    direct_predict,
                    X_background_sampled,
                    link="identity"
                )
                print("成功创建备用SHAP解释器")
            else:
                raise ValueError("无法确定回归器类型")
        except Exception as e2:
            print(f"备用方法也失败: {e2}")
            sys.exit(1)

    print("在测试集上计算SHAP值...")

    X_shap = X_test_total
    y_shap = y_test_total
    print(f"使用全部{len(X_test_total)}个测试样本进行SHAP分析")

    shap_values = explainer.shap_values(
        X_shap,
        nsamples=args.shap_nsamples,
        l1_reg="aic"
    )

    print("生成SHAP图...")

    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_values,
        features=X_shap,
        feature_names=feature_names,
        plot_type="bar",
        max_display=20,
        show=False
    )
    plt.title(f"SHAP Feature Importance Bar Plot - {preproc_method}", fontsize=16)
    plt.tight_layout()
    bar_path = os.path.join(output_dir, 'shap_bar_plot.png')
    plt.savefig(bar_path, dpi=1200, bbox_inches='tight')
    plt.close()
    print(f"已保存SHAP条形图: {bar_path}")

    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_values,
        features=X_shap,
        feature_names=feature_names,
        plot_type="dot",
        show=False
    )
    plt.title(f"SHAP Beeswarm Plot - {preproc_method}", fontsize=16)
    plt.tight_layout()
    beeswarm_path = os.path.join(output_dir, 'shap_beeswarm_plot.png')
    plt.savefig(beeswarm_path, dpi=1200, bbox_inches='tight')
    plt.close()
    print(f"已保存SHAP蜂巢图: {beeswarm_path}")

    shap_values_abs_mean = np.mean(np.abs(shap_values), axis=0)
    top_indices = np.argsort(shap_values_abs_mean)[-5:]

    for idx in reversed(top_indices):
        feature_name = feature_names[idx]
        plt.figure(figsize=(12, 8))
        shap.dependence_plot(
            idx,
            shap_values,
            X_shap,
            feature_names=feature_names,
            show=False
        )
        plt.title(f"Feature Dependence Plot: {feature_name} - {preproc_method}", fontsize=16)
        plt.tight_layout()
        dependence_path = os.path.join(output_dir, f'shap_dependence_plot_{feature_name}.png')
        plt.savefig(dependence_path, dpi=1200, bbox_inches='tight')
        plt.close()
        print(f"已保存特征依赖图: {dependence_path}")

    if all(w.replace('.', '', 1).isdigit() for w in feature_names):

        wavelengths_numeric = np.array([float(w) for w in feature_names])

        plt.figure(figsize=(14, 6))
        plt.bar(wavelengths_numeric, shap_values_abs_mean, width=1.0)
        plt.xlabel('Wavelength (nm)', fontsize=14)
        plt.ylabel('Mean |SHAP Value|', fontsize=14)
        plt.title(f'Wavelength Feature Importance Distribution - {preproc_method}', fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.7)
        wavelength_plot_path = os.path.join(output_dir, 'wavelength_importance_plot.png')
        plt.savefig(wavelength_plot_path, dpi=1200, bbox_inches='tight')
        plt.close()
        print(f"已保存波长特征重要性图: {wavelength_plot_path}")

    shap_data_df = pd.DataFrame(shap_values, columns=feature_names)
    shap_data_df['actual_value'] = y_shap
    preds_shap = model_predict(X_shap)
    shap_data_df['predicted_value'] = preds_shap

    shap_data_path = os.path.join(output_dir, 'shap_values.csv')
    shap_data_df.to_csv(shap_data_path, index=False)
    print(f"已保存SHAP原始数据: {shap_data_path}")

    shap_bar_df = pd.DataFrame({
        'Feature': feature_names,
        'Wavelength': [float(w) if w.replace('.', '', 1).isdigit() else 0 for w in feature_names],
        'Mean_Abs_SHAP_Value': shap_values_abs_mean
    })

    shap_bar_df = shap_bar_df.sort_values('Mean_Abs_SHAP_Value', ascending=False)

    shap_bar_data_path = os.path.join(output_dir, 'shap_feature_importance.csv')
    shap_bar_df.to_csv(shap_bar_data_path, index=False)
    print(f"已保存特征重要性数据: {shap_bar_data_path}")

    print("完成所有SHAP分析。")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("在训练集和测试集上评估模型性能...")

    train_preds = model_predict(X_train)
    train_mse = mean_squared_error(y_train, train_preds)
    train_r2 = r2_score(y_train, train_preds)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(y_train, train_preds)

    test_preds = model_predict(X_test)
    test_mse = mean_squared_error(y_test, test_preds)
    test_r2 = r2_score(y_test, test_preds)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, test_preds)

    with open(os.path.join(output_dir, 'model_performance.txt'), 'w') as f:
        f.write(f"Model Performance Metrics:\n")
        f.write(f"Regressor Type: {regressor_type}\n")
        f.write(f"Feature Mode: {args.feature_mode}\n\n")
        f.write(f"Training Set - MSE: {train_mse:.6f}, R²: {train_r2:.6f}, RMSE: {train_rmse:.6f}, MAE: {train_mae:.6f}\n")
        f.write(f"Test Set - MSE: {test_mse:.6f}, R²: {test_r2:.6f}, RMSE: {test_rmse:.6f}, MAE: {test_mae:.6f}\n")

    print(f"已保存性能指标到: {os.path.join(output_dir, 'model_performance.txt')}")
    print(f"测试集性能 - R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}")

    plt.figure(figsize=(10, 8))
    plt.scatter(y_test, test_preds, alpha=0.7, edgecolors='k', linewidths=0.5)

    data_min = min(min(y_test), min(test_preds))
    data_max = max(max(y_test), max(test_preds))
    padding = (data_max - data_min) * 0.05
    plt.xlim(data_min - padding, data_max + padding)
    plt.ylim(data_min - padding, data_max + padding)

    plt.plot([data_min - padding, data_max + padding],
             [data_min - padding, data_max + padding],
             'r--', linewidth=1.5)

    textstr = f'R²: {test_r2:.4f}\nRMSE: {test_rmse:.4f}\nMAE: {test_mae:.4f}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top', bbox=props)

    plt.xlabel('Actual Value', fontsize=14)
    plt.ylabel('Predicted Value', fontsize=14)
    plt.title(f'Test Set Prediction Scatter Plot - {preproc_method}', fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.3)

    scatter_path = os.path.join(output_dir, 'test_prediction_scatter.png')
    plt.savefig(scatter_path, dpi=1200, bbox_inches='tight')
    plt.close()
    print(f"已保存测试集预测散点图: {scatter_path}")

    print(f"\n分析完成! 所有结果已保存到: {output_dir}")

if __name__ == "__main__":
    main()
