import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
import argparse
import re
from scipy import stats
from collections import Counter
from train_function import prepare_inner_fold_data
import importlib
import glob
import sys

from spectral_preprocessing import preprocess_spectra
from train_firstStage import train_first_stage_transformers
from multi_regressor_training import train_multiple_regressors
from transformer_models import optimize_transformer_hyperparameters
from gpu_utils import GPUManager

parser = argparse.ArgumentParser(description='使用Transformer和AdaBoost进行光谱回归训练（嵌套交叉验证）')
parser.add_argument('--file_path', type=str, default='data/regression_data.csv',
                    help='输入CSV文件的路径')
parser.add_argument('--outputfolder', type=str,
                    default="./results-nestedcv/",
                    help='输出文件夹的路径')
parser.add_argument('--outer_folds', type=int, default=5, help='外层交叉验证折数')
parser.add_argument('--inner_folds', type=int, default=3, help='内层交叉验证折数')
parser.add_argument('--epochs', type=int, default=100, help='训练的总epoch数')
parser.add_argument('--feature_n_trials', type=int, default=48, help='特征工程阶段超参数优化的搜索次数')
parser.add_argument('--regressor_n_trials', type=int, default=100, help='回归器阶段超参数优化的搜索次数')
parser.add_argument('--tuning_epochs', type=int, default=100, help='超参数调优的epochs')
parser.add_argument('--batch_size', type=int, default=1024, help='批处理大小')
parser.add_argument('--initial_lr', type=float, default=4e-4, help='初始学习率')
parser.add_argument('--min_lr', type=float, default=2e-6, help='最小学习率')
parser.add_argument('--n_jobs', type=int, default=1,
                    help='超参数优化的并行作业数量')
parser.add_argument('--augment', action='store_true', help='是否使用数据增强')
parser.add_argument('--augment_methods', type=str, default='mixture,perturb,knn',
                    help='数据增强方法,可选:mixture,perturb,knn (用逗号分隔)')
parser.add_argument('--augment_ratio', type=float, default=0.8,
                    help='增强样本占原始训练集的比例')
parser.add_argument('--method_weights', type=str, default=None,
                   help='各方法权重，例如"0.3,0.3,0.4"，用逗号分隔，默认平均分配')
parser.add_argument('--feature_engineering', type=str, choices=['none', 'transformer'], default='transformer',
                   help='特征工程方法: "none"表示不使用特征工程直接使用原始数据, "transformer"表示使用Transformer模型')
parser.add_argument('--regressor', type=str, default='adaboost,xgboost,randomforest,svr',
                   help='回归器类型: 支持"adaboost"、"xgboost"、"randomforest"、"svr"、"pls"或"none"(仅执行特征工程)，多个回归器用逗号分隔如"adaboost,xgboost"将自动启用多回归器训练')
parser.add_argument('--reuse_feature_params', action='store_true',
                    help='是否复用已有的特征工程最佳超参数，不再进行特征工程超参数调优')
parser.add_argument('--previous_output_dir', type=str, default=None,
                    help='包含之前训练结果的目录，用于提取特征工程超参数')
parser.add_argument('--preprocessing_methods', type=str, default="SNV,MSC,SG",
                    help='要执行的预处理方法，用逗号分隔 (例如: "SNV,MSC,SG" 或 "SNV")')
parser.add_argument('--feature_n_jobs', type=int, default=None,
                    help='特征工程阶段超参数优化的并行作业数量，若不指定则使用--n_jobs的值')
parser.add_argument('--regressor_n_jobs', type=int, default=None,
                    help='回归器阶段超参数优化的并行作业数量，若不指定则使用--n_jobs的值')
parser.add_argument('--feature_mode', type=str, default='all_high_dim_features',
                   choices=['original_features', 'all_high_dim_features'],
                   help='使用的特征模式，默认为all_high_dim_features')
parser.add_argument('--focus_small_values', action='store_true',
                   help='是否重点增强目标值小于阈值的样本')
parser.add_argument('--small_value_threshold', type=float, default=5.0,
                   help='小值样本的阈值，默认为5.0')
parser.add_argument('--small_value_ratio', type=float, default=0.8,
                   help='为小值样本分配的增强比例，默认为0.8')
parser.add_argument('--use_multi_gpu', action='store_true',
                    help='是否使用多GPU并行优化超参数')
parser.add_argument('--gpus', type=str, default=None,
                    help='指定要使用的GPU ID，用逗号分隔，如"0,1,2"。若不指定则使用所有可见GPU')

args = parser.parse_args()

if args.feature_n_trials is None:
    args.feature_n_trials = args.n_trials

if args.regressor_n_trials is None:
    args.regressor_n_trials = args.n_trials

if args.feature_n_jobs is None:
    args.feature_n_jobs = args.n_jobs

if args.regressor_n_jobs is None:
    args.regressor_n_jobs = args.n_jobs

supported_regressors = ['adaboost', 'xgboost', 'randomforest', 'svr', 'pls', 'none']
regressor_list = [r.strip().lower() for r in args.regressor.split(',')]

valid_regressors = []
for regressor in regressor_list:
    if regressor in supported_regressors:
        valid_regressors.append(regressor)
    else:
        print(f"警告: 不支持的回归器类型 '{regressor}'，将被忽略")

regressor_list = valid_regressors
if not regressor_list:
    print("未指定有效的回归器，默认使用adaboost")
    regressor_list = ['adaboost']

is_multi_regressor = len(regressor_list) > 1

args.regressor = regressor_list[0]

torch.backends.cudnn.benchmark = True

torch.set_float32_matmul_precision('high')

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

if is_multi_regressor:

    outputfolder = os.path.join(args.outputfolder, f"{args.feature_engineering}_Regressors_nestedcv")
elif args.regressor == 'none':

    outputfolder = os.path.join(args.outputfolder, f"{args.feature_engineering}_FeatureOnly_nestedcv")
else:

    outputfolder = os.path.join(args.outputfolder, f"{args.feature_engineering}_Regressors_nestedcv")

os.makedirs(outputfolder, exist_ok=True)

log_file = os.path.join(outputfolder, "training_log.txt")
with open(log_file, 'w') as f:
    f.write(f"Outer folds: {args.outer_folds}, Inner folds: {args.inner_folds}\n")
    f.write(f"Feature engineering: {args.feature_engineering}, Regressor: {args.regressor}\n")
    if is_multi_regressor:
        f.write(f"Training multiple regressors: {','.join(regressor_list)}\n")
    f.write(f"Preprocessing methods: SNV, MSC, SG\n\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

data = pd.read_csv(args.file_path)
print(f"成功读取数据文件: {args.file_path}")

sample_ids = data.iloc[:, 0].values
print(f"从第一列提取样本ID，共 {len(sample_ids)} 个")

def extract_group_id(id_str):

    match = re.match(r'([^-]+)', str(id_str))
    if match:
        return match.group(1)
    return "unknown"

def augment_with_id_tracking(X, y, sample_ids, groups=None, methods=['mixture', 'perturb', 'knn'],
                           n_samples_total=None, method_weights=None,
                           focus_small_values=True, small_value_threshold=6.0, small_value_ratio=0.8):

    from spectral_augmentation import augment_spectral_data

    X_aug, y_aug = augment_spectral_data(
        X, y, methods=methods, n_samples_total=n_samples_total, method_weights=method_weights,
        focus_small_values=focus_small_values,
        small_value_threshold=small_value_threshold,
        small_value_ratio=small_value_ratio
    )

    orig_count = len(sample_ids)
    aug_count = len(y_aug) - orig_count

    if aug_count > 0:

        parent_indices = np.random.choice(orig_count, aug_count)
        new_sample_ids = [f"aug_{sample_ids[parent_idx]}_{i+1}"
                          for i, parent_idx in enumerate(parent_indices)]

        sample_ids_aug = np.concatenate([sample_ids, new_sample_ids])

        if groups is not None:

            parent_groups = [groups[parent_idx] for parent_idx in parent_indices]
            groups_aug = np.concatenate([groups, parent_groups])
        else:
            groups_aug = None
    else:

        sample_ids_aug = sample_ids
        groups_aug = groups

    return X_aug, y_aug, sample_ids_aug, groups_aug

def detect_outliers_by_group(df, group_col, target_col, z_threshold=3.0):

    outlier_indices = []
    clean_df = df.copy()

    for group_name, group_data in df.groupby(group_col):

        if len(group_data) >= 5:

            z_scores = np.abs(stats.zscore(group_data[target_col]))

            group_outliers = group_data.index[z_scores > z_threshold]
            outlier_indices.extend(group_outliers)

    if outlier_indices:
        clean_df = clean_df.drop(outlier_indices)
        print(f"共检测到 {len(outlier_indices)} 个异常值，已移除")
    else:
        print("未检测到异常值")

    return clean_df, outlier_indices

data['group_id'] = data.iloc[:, 0].apply(extract_group_id)
print(f"提取分组信息完成，共有 {data['group_id'].nunique()} 个不同的组")

clean_data, outlier_indices = detect_outliers_by_group(data, 'group_id', data.columns[1], z_threshold=3.0)
print(f"数据清洗后剩余 {len(clean_data)} 个样本（原始数据有 {len(data)} 个样本）")

wavelengths_str = clean_data.columns[2:-1].values

wavelengths = np.array([float(w) for w in wavelengths_str])
feature_names = np.array([str(w) for w in wavelengths])

X = clean_data.iloc[:, 2:-1].values
y = pd.to_numeric(clean_data.iloc[:, 1], errors='coerce').values
groups = clean_data['group_id'].values

valid_indices = ~np.isnan(y)
X = X[valid_indices]
y = y[valid_indices]
groups = groups[valid_indices]

print(f"数据形状 - X: {X.shape}, y: {y.shape}, 组数: {np.unique(groups).size}")

preprocessing_methods = [method.strip() for method in args.preprocessing_methods.split(',')]
valid_preprocessing_methods = ['SNV', 'MSC', 'SG']

for method in preprocessing_methods:
    if method not in valid_preprocessing_methods:
        print(f"警告: 未知的预处理方法 '{method}'，将被忽略")
        preprocessing_methods.remove(method)

if not preprocessing_methods:
    print("未指定有效的预处理方法，默认使用SNV")
    preprocessing_methods = ['SNV']

print(f"将执行以下预处理方法: {', '.join(preprocessing_methods)}")

final_results = {}

def create_stratification_labels(groups, y):

    interval_labels = np.zeros_like(y, dtype=int)
    interval_labels[(y >= 0) & (y < 3)] = 0
    interval_labels[(y >= 3) & (y < 6)] = 1
    interval_labels[y >= 6] = 2

    interval_counts = np.bincount(interval_labels)
    total_samples = len(y)
    print(f"目标值区间分布:")
    print(f"  区间 0-3: {interval_counts[0]} 样本 ({interval_counts[0]/total_samples*100:.1f}%)")
    if len(interval_counts) > 1:
        print(f"  区间 3-6: {interval_counts[1]} 样本 ({interval_counts[1]/total_samples*100:.1f}%)")
    if len(interval_counts) > 2:
        print(f"  区间 >6: {interval_counts[2]} 样本 ({interval_counts[2]/total_samples*100:.1f}%)")

    return interval_labels

def load_saved_feature_params(base_dir, preproc_method, outer_fold):

    if args.feature_engineering == 'transformer':

        search_patterns = [

            os.path.join(base_dir, f"{args.feature_engineering}_Regressors_nestedcv",
                       preproc_method, f"OuterFold_{outer_fold}",
                       "FeatureEngineering", "trials", "best_hyperparameters.txt"),

            os.path.join(base_dir, preproc_method, f"OuterFold_{outer_fold}",
                       "FeatureEngineering", "trials", "best_hyperparameters.txt")
        ]

        params_file = None
        for pattern in search_patterns:
            if os.path.exists(pattern):
                params_file = pattern
                break

        if params_file is None:
            print(f"警告: 未找到外层折 {outer_fold} 的特征工程超参数文件")
            return None

        print(f"找到超参数文件: {params_file}")

        best_params = {}
        try:
            with open(params_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    if ':' in line:
                        parts = line.strip().split(':', 1)
                        if len(parts) == 2:
                            key, value = parts[0].strip(), parts[1].strip()

                            try:
                                if value.lower() == 'true':
                                    value = True
                                elif value.lower() == 'false':
                                    value = False
                                elif '.' in value:
                                    value = float(value)
                                else:
                                    value = int(value)
                            except ValueError:

                                pass

                            best_params[key] = value

            return best_params
        except Exception as e:
            print(f"读取超参数文件出错: {e}")
            return None
    else:
        print(f"不支持的特征工程方法: {args.feature_engineering}")
        return None

def train_regressor_pipeline(regressor_type, feature_model, features_data,
                            X_train_outer, y_train_outer, X_test_outer, y_test_outer,
                            device, outer_fold_dir, inner_splits, args,
                            is_multi_regressor, regressor_list, outer_fold_results,
                            wavelengths=None):

    regressor_name = regressor_type.capitalize()

    feature_mode_results = {}

    if features_data is not None:

        print(f"使用特征工程提取的特征训练{regressor_name}回归器")

        regressors_folder = os.path.join(outer_fold_dir, "Regressors")
        os.makedirs(regressors_folder, exist_ok=True)

        if is_multi_regressor and features_data is not None:
            print(f"开始多回归器训练过程...")

            print(f"将训练以下回归器: {regressor_list}")

            trained_models, performance_metrics = train_multiple_regressors(
                feature_model, features_data, X_train_outer, y_train_outer, X_test_outer, y_test_outer,
                device, regressors_folder, inner_splits,
                regressor_types=regressor_list,
                n_trials=args.regressor_n_trials,
                n_jobs=args.regressor_n_jobs,
                wavelengths=wavelengths
            )

            for regressor_type, metrics in performance_metrics.items():

                outer_fold_results[regressor_type]['train_mse'].append(metrics['train_mse'])
                outer_fold_results[regressor_type]['train_r2'].append(metrics['train_r2'])
                outer_fold_results[regressor_type]['train_rmse'].append(metrics['train_rmse'])
                outer_fold_results[regressor_type]['train_mae'].append(metrics['train_mae'])
                outer_fold_results[regressor_type]['test_mse'].append(metrics['test_mse'])
                outer_fold_results[regressor_type]['test_r2'].append(metrics['test_r2'])
                outer_fold_results[regressor_type]['test_rmse'].append(metrics['test_rmse'])
                outer_fold_results[regressor_type]['test_mae'].append(metrics['test_mae'])
        else:

            regressor_folder = os.path.join(regressors_folder, regressor_name)
            os.makedirs(regressor_folder, exist_ok=True)

            if features_data is not None:
                print(f"开始进行第三阶段：使用特征工程提取的特征训练{regressor_name}回归器模型")

                X_train_features = features_data['train_features']
                y_train_features = features_data['train_targets']
                X_test_features = features_data['test_features']
                y_test_features = features_data['test_targets']

                from train_thirdStage import train_regressor_stage

                model, params, train_mse, train_r2, train_rmse, train_mae, test_mse, test_r2, test_rmse, test_mae, _, mode_results = train_regressor_stage(
                    device=device,
                    method_outputfolder=regressor_folder,
                    regressor_type=regressor_type,
                    n_trials=args.regressor_n_trials,
                    n_jobs=args.regressor_n_jobs,
                    features_data=features_data,
                    transformer_model=feature_model,
                    wavelengths=wavelengths,
                    X_train=X_train_features,
                    y_train=y_train_features,
                    X_test=X_test_features,
                    y_test=y_test_features
                )

                if mode_results:
                    feature_mode_results = mode_results

                outer_fold_results[regressor_type]['train_mse'].append(train_mse)
                outer_fold_results[regressor_type]['train_r2'].append(train_r2)
                outer_fold_results[regressor_type]['train_rmse'].append(train_rmse)
                outer_fold_results[regressor_type]['train_mae'].append(train_mae)
                outer_fold_results[regressor_type]['test_mse'].append(test_mse)
                outer_fold_results[regressor_type]['test_r2'].append(test_r2)
                outer_fold_results[regressor_type]['test_rmse'].append(test_rmse)
                outer_fold_results[regressor_type]['test_mae'].append(test_mae)
            else:
                print("警告：未能从第二阶段获取特征数据，跳过第三阶段训练")
    else:

        print(f"在原始预处理数据上训练{regressor_name}回归器")

        regressors_folder = os.path.join(outer_fold_dir, "Regressors")
        os.makedirs(regressors_folder, exist_ok=True)
        regressor_folder = os.path.join(regressors_folder, regressor_name)
        os.makedirs(regressor_folder, exist_ok=True)

        train_func = getattr(importlib.import_module('train_thirdStage'), f'train_third_stage_{regressor_type.lower()}')

        model, params, train_mse, train_r2, train_rmse, train_mae, test_mse, test_r2, test_rmse, test_mae, _, mode_results = train_func(
            X_train_outer, y_train_outer, X_test_outer, y_test_outer,
            device, regressor_folder,
            n_trials=args.regressor_n_trials,
            n_jobs=args.regressor_n_jobs,
            inner_splits=inner_splits,
            features_data=None,
            transformer_model=None
        )

        if mode_results:
            feature_mode_results = mode_results

        outer_fold_results[regressor_type]['train_mse'].append(train_mse)
        outer_fold_results[regressor_type]['train_r2'].append(train_r2)
        outer_fold_results[regressor_type]['train_rmse'].append(train_rmse)
        outer_fold_results[regressor_type]['train_mae'].append(train_mae)
        outer_fold_results[regressor_type]['test_mse'].append(test_mse)
        outer_fold_results[regressor_type]['test_r2'].append(test_r2)
        outer_fold_results[regressor_type]['test_rmse'].append(test_rmse)
        outer_fold_results[regressor_type]['test_mae'].append(test_mae)

for preproc_method in preprocessing_methods:
    print(f"\n========== 应用 {preproc_method} 预处理 ==========")

    method_outputfolder = os.path.join(outputfolder, preproc_method)
    os.makedirs(method_outputfolder, exist_ok=True)

    if preproc_method == 'SG':

        X_preprocessed = preprocess_spectra(X, method='SG', window_length=15, polyorder=3)
        print(f"应用Savitzky-Golay滤波预处理，窗口长度=15，多项式阶数=3")
    elif preproc_method == 'SNV':
        X_preprocessed = preprocess_spectra(X, method='SNV')
        print(f"应用SNV预处理")
    elif preproc_method == 'MSC':
        X_preprocessed = preprocess_spectra(X, method='MSC')
        print(f"应用MSC预处理")
    else:
        import warnings
        warnings.warn(f"未知的预处理方法 '{preproc_method}'，默认使用SNV预处理")
        X_preprocessed = preprocess_spectra(X, method='SNV')
        print(f"未知预处理方法 '{preproc_method}'，默认应用SNV预处理")

    outer_fold_results = {
        'feature_engineering': {'train_r2': [], 'train_mse': [], 'train_rmse': [], 'train_mae': [],
                        'test_r2': [], 'test_mse': [], 'test_rmse': [], 'test_mae': []}
    }

    for regressor_type in regressor_list:
        outer_fold_results[regressor_type] = {
            'train_r2': [], 'train_mse': [], 'train_rmse': [], 'train_mae': [],
            'test_r2': [], 'test_mse': [], 'test_rmse': [], 'test_mae': []
        }

    outer_strat_labels = create_stratification_labels(groups, y)
    print(f"目标值区间标签创建完成，标签数量: {len(outer_strat_labels)}，数据样本数: {len(X_preprocessed)}")
    assert len(outer_strat_labels) == len(X_preprocessed), "标签数量与数据样本数不匹配!"

    outer_skf = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=123)

    for outer_fold, (train_idx, test_idx) in enumerate(outer_skf.split(X_preprocessed, outer_strat_labels)):
        print(f"\n==== 外层折 {outer_fold+1}/{args.outer_folds} ====")
        print(f"训练集样本数: {len(train_idx)}, 测试集样本数: {len(test_idx)}")

        train_interval_dist = np.bincount(outer_strat_labels[train_idx])
        test_interval_dist = np.bincount(outer_strat_labels[test_idx])

        print("目标值区间分布情况:")
        interval_names = ["0-3", "3-6", ">6"]
        for interval_idx in range(max(len(train_interval_dist), len(test_interval_dist))):
            if interval_idx < len(interval_names):
                interval_name = interval_names[interval_idx]
            else:
                interval_name = f"区间{interval_idx}"

            train_count = train_interval_dist[interval_idx] if interval_idx < len(train_interval_dist) else 0
            test_count = test_interval_dist[interval_idx] if interval_idx < len(test_interval_dist) else 0
            total = train_count + test_count

            if total > 0:
                train_pct = 100 * train_count / total
                test_pct = 100 * test_count / total
                print(f"  区间 {interval_name}: 训练集 {train_count}/{total} ({train_pct:.1f}%), 测试集 {test_count}/{total} ({test_pct:.1f}%)")

        X_train_outer, X_test_outer = X_preprocessed[train_idx], X_preprocessed[test_idx]
        y_train_outer, y_test_outer = y[train_idx], y[test_idx]
        groups_train = groups[train_idx]

        if args.augment:
            print(f"\n开始在训练集上进行数据增强...")

            augment_methods = args.augment_methods.split(',')
            print(f"使用以下增强方法: {augment_methods}")

            method_weights = None
            if args.method_weights:
                weights = [float(w) for w in args.method_weights.split(',')]
                if len(weights) != len(augment_methods):
                    print(f"警告: 方法权重数量 ({len(weights)}) 与方法数量 ({len(augment_methods)}) 不匹配，将使用均等权重")
                else:
                    method_weights = weights

            original_train_size = len(X_train_outer)

            augment_total = int(original_train_size * args.augment_ratio)
            print(f"将增强 {augment_total} 个新样本 (比例: {args.augment_ratio})")

            X_train_outer, y_train_outer, ids_train_outer, groups_train = augment_with_id_tracking(
                X_train_outer, y_train_outer, sample_ids[train_idx],
                groups=groups_train,
                methods=augment_methods,
                n_samples_total=augment_total,
                method_weights=method_weights,
                focus_small_values=args.focus_small_values,
                small_value_threshold=args.small_value_threshold,
                small_value_ratio=args.small_value_ratio
            )

            sample_ids_train = ids_train_outer
            sample_ids_test = sample_ids[test_idx]
        else:

            sample_ids_train = sample_ids[train_idx]
            sample_ids_test = sample_ids[test_idx]

        outer_fold_dir = os.path.join(method_outputfolder, f"OuterFold_{outer_fold+1}")
        os.makedirs(outer_fold_dir, exist_ok=True)

        inner_strat_labels = create_stratification_labels(groups_train, y_train_outer)
        print(f"内层目标值区间标签创建完成，标签数量: {len(inner_strat_labels)}，训练数据样本数: {len(X_train_outer)}")
        assert len(inner_strat_labels) == len(X_train_outer), "内层标签数量与训练数据样本数不匹配!"

        inner_skf = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=456)
        inner_splits = list(inner_skf.split(X_train_outer, inner_strat_labels))

        X_train_folds, y_train_folds, X_val_folds, y_val_folds = prepare_inner_fold_data(
            X_train_outer, y_train_outer, inner_splits
        )

        features_data = None
        feature_model = None

        if args.feature_engineering == 'transformer':
            print(f"开始特征工程阶段: 使用特征工程模型，外层折 {outer_fold+1}")

            feature_eng_trials_dir = os.path.join(outer_fold_dir, "FeatureEngineering", "trials")
            os.makedirs(feature_eng_trials_dir, exist_ok=True)

            if args.reuse_feature_params and args.previous_output_dir:
                print(f"尝试从之前的训练结果加载特征工程超参数...")
                feature_eng_best_params = load_saved_feature_params(
                    args.previous_output_dir, preproc_method, outer_fold+1
                )

                if feature_eng_best_params:
                    print(f"成功加载特征工程最佳超参数: {feature_eng_best_params}")

                    with open(os.path.join(feature_eng_trials_dir, 'best_hyperparameters.txt'), 'w') as f:
                        f.write("Feature Engineering Best Hyperparameters (Loaded):\n")
                        for param_name, param_value in feature_eng_best_params.items():
                            f.write(f"{param_name}: {param_value}\n")
                else:
                    print(f"未能加载特征工程超参数，将进行新的超参数优化")

                    print(f"开始特征工程超参数优化，共{args.feature_n_trials}次尝试...")
                    feature_eng_best_params = optimize_transformer_hyperparameters(
                        X_train_folds, y_train_folds, X_val_folds, y_val_folds,
                        device, args.initial_lr, args.min_lr, args.tuning_epochs, args.batch_size,
                        n_trials=args.feature_n_trials,
                        n_jobs=args.feature_n_jobs,
                        output_dir=feature_eng_trials_dir
                    )
            else:

                print(f"开始特征工程超参数优化，共{args.feature_n_trials}次尝试...")
                feature_eng_best_params = optimize_transformer_hyperparameters(
                    X_train_folds, y_train_folds, X_val_folds, y_val_folds,
                    device, args.initial_lr, args.min_lr, args.tuning_epochs, args.batch_size,
                    n_trials=args.feature_n_trials,
                    n_jobs=args.feature_n_jobs,
                    output_dir=feature_eng_trials_dir
                )

            print(f"特征工程最佳超参数: {feature_eng_best_params}")

            models, features_data, best_idx, train_mse, train_r2, train_rmse, train_mae, test_mse, test_r2, test_rmse, test_mae = train_first_stage_transformers(
                X_train_outer, y_train_outer, X_test_outer, y_test_outer, device,
                outer_fold_dir, feature_eng_best_params, inner_splits,
                args.initial_lr, args.min_lr, args.epochs, args.batch_size,
                wavelengths=wavelengths,
                feature_importance_threshold=0.3,
                min_features_to_keep=30,
                sample_ids_train=sample_ids_train,
                sample_ids_test=sample_ids_test
            )

            outer_fold_results['feature_engineering']['train_mse'].append(train_mse)
            outer_fold_results['feature_engineering']['train_r2'].append(train_r2)
            outer_fold_results['feature_engineering']['train_rmse'].append(train_rmse)
            outer_fold_results['feature_engineering']['train_mae'].append(train_mae)
            outer_fold_results['feature_engineering']['test_mse'].append(test_mse)
            outer_fold_results['feature_engineering']['test_r2'].append(test_r2)
            outer_fold_results['feature_engineering']['test_rmse'].append(test_rmse)
            outer_fold_results['feature_engineering']['test_mae'].append(test_mae)

            features_data = features_data[best_idx]
            feature_model = models[best_idx]
        else:
            print(f"跳过特征工程阶段，将直接使用原始预处理数据")

            for metric in ['train_mse', 'train_r2', 'train_rmse', 'train_mae',
                           'test_mse', 'test_r2', 'test_rmse', 'test_mae']:
                outer_fold_results['feature_engineering'][metric].append(float('nan'))

        train_regressor_pipeline(
            args.regressor, feature_model, features_data,
            X_train_outer, y_train_outer, X_test_outer, y_test_outer,
            device, outer_fold_dir, inner_splits, args,
            is_multi_regressor, regressor_list, outer_fold_results,
            wavelengths=wavelengths
        )

    final_results[preproc_method] = {
        'feature_engineering': {
            'mean_train_r2': np.mean(outer_fold_results['feature_engineering']['train_r2']),
            'std_train_r2': np.std(outer_fold_results['feature_engineering']['train_r2']),
            'mean_train_mse': np.mean(outer_fold_results['feature_engineering']['train_mse']),
            'std_train_mse': np.std(outer_fold_results['feature_engineering']['train_mse']),
            'mean_train_rmse': np.mean(outer_fold_results['feature_engineering']['train_rmse']),
            'std_train_rmse': np.std(outer_fold_results['feature_engineering']['train_rmse']),
            'mean_train_mae': np.mean(outer_fold_results['feature_engineering']['train_mae']),
            'std_train_mae': np.std(outer_fold_results['feature_engineering']['train_mae']),
            'mean_test_r2': np.mean(outer_fold_results['feature_engineering']['test_r2']),
            'std_test_r2': np.std(outer_fold_results['feature_engineering']['test_r2']),
            'mean_test_mse': np.mean(outer_fold_results['feature_engineering']['test_mse']),
            'std_test_mse': np.std(outer_fold_results['feature_engineering']['test_mse']),
            'mean_test_rmse': np.mean(outer_fold_results['feature_engineering']['test_rmse']),
            'std_test_rmse': np.std(outer_fold_results['feature_engineering']['test_rmse']),
            'mean_test_mae': np.mean(outer_fold_results['feature_engineering']['test_mae']),
            'std_test_mae': np.std(outer_fold_results['feature_engineering']['test_mae']),
        }
    }

    for regressor_type in regressor_list:
        if regressor_type in outer_fold_results and len(outer_fold_results[regressor_type]['train_r2']) > 0:
            final_results[preproc_method][regressor_type] = {
                'mean_train_r2': np.mean(outer_fold_results[regressor_type]['train_r2']),
                'std_train_r2': np.std(outer_fold_results[regressor_type]['train_r2']),
                'mean_train_mse': np.mean(outer_fold_results[regressor_type]['train_mse']),
                'std_train_mse': np.std(outer_fold_results[regressor_type]['train_mse']),
                'mean_train_rmse': np.mean(outer_fold_results[regressor_type]['train_rmse']),
                'std_train_rmse': np.std(outer_fold_results[regressor_type]['train_rmse']),
                'mean_train_mae': np.mean(outer_fold_results[regressor_type]['train_mae']),
                'std_train_mae': np.std(outer_fold_results[regressor_type]['train_mae']),
                'mean_test_r2': np.mean(outer_fold_results[regressor_type]['test_r2']),
                'std_test_r2': np.std(outer_fold_results[regressor_type]['test_r2']),
                'mean_test_mse': np.mean(outer_fold_results[regressor_type]['test_mse']),
                'std_test_mse': np.std(outer_fold_results[regressor_type]['test_mse']),
                'mean_test_rmse': np.mean(outer_fold_results[regressor_type]['test_rmse']),
                'std_test_rmse': np.std(outer_fold_results[regressor_type]['test_rmse']),
                'mean_test_mae': np.mean(outer_fold_results[regressor_type]['test_mae']),
                'std_test_mae': np.std(outer_fold_results[regressor_type]['test_mae']),
            }

    max_folds = 0
    for model_type in ['feature_engineering'] + regressor_list:
        for metric in ['train_mse', 'train_r2', 'test_mse', 'test_r2', 'train_rmse', 'train_mae', 'test_rmse', 'test_mae']:
            if model_type in outer_fold_results and metric in outer_fold_results[model_type]:
                if len(outer_fold_results[model_type][metric]) > max_folds:
                    max_folds = len(outer_fold_results[model_type][metric])

    for model_type in ['feature_engineering'] + regressor_list:
        if model_type in outer_fold_results:
            for metric in ['train_mse', 'train_r2', 'test_mse', 'test_r2', 'train_rmse', 'train_mae', 'test_rmse', 'test_mae']:
                while len(outer_fold_results[model_type][metric]) < max_folds:
                    outer_fold_results[model_type][metric].append(float('nan'))

    method_csv_path = os.path.join(method_outputfolder, f'{preproc_method}_FeatureEngineering_nested_cv_summary.csv')
    with open(method_csv_path, 'w') as f:

        f.write("OuterFold,")
        f.write("FeatureEngineering_Train_R2,FeatureEngineering_Train_MSE,FeatureEngineering_Train_RMSE,FeatureEngineering_Train_MAE,")
        f.write("FeatureEngineering_Test_R2,FeatureEngineering_Test_MSE,FeatureEngineering_Test_RMSE,FeatureEngineering_Test_MAE,")
        f.write("\n")

        for i in range(max_folds):
            f.write(f"{i+1},")

            f.write(f"{outer_fold_results['feature_engineering']['train_r2'][i]:.6f},")
            f.write(f"{outer_fold_results['feature_engineering']['train_mse'][i]:.6f},")
            f.write(f"{outer_fold_results['feature_engineering']['train_rmse'][i]:.6f},")
            f.write(f"{outer_fold_results['feature_engineering']['train_mae'][i]:.6f},")

            f.write(f"{outer_fold_results['feature_engineering']['test_r2'][i]:.6f},")
            f.write(f"{outer_fold_results['feature_engineering']['test_mse'][i]:.6f},")
            f.write(f"{outer_fold_results['feature_engineering']['test_rmse'][i]:.6f},")
            f.write(f"{outer_fold_results['feature_engineering']['test_mae'][i]:.6f},")

            f.write("\n")

        f.write("Average,")
        f.write(f"{final_results[preproc_method]['feature_engineering']['mean_train_r2']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['mean_train_mse']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['mean_train_rmse']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['mean_train_mae']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['mean_test_r2']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['mean_test_mse']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['mean_test_rmse']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['mean_test_mae']:.6f},")

        f.write("\n")

        f.write("StdDev,")
        f.write(f"{final_results[preproc_method]['feature_engineering']['std_train_r2']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['std_train_mse']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['std_train_rmse']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['std_train_mae']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['std_test_r2']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['std_test_mse']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['std_test_rmse']:.6f},")
        f.write(f"{final_results[preproc_method]['feature_engineering']['std_test_mae']:.6f},")

        f.write("\n")

    print(f"已完成 {preproc_method} 预处理方法的训练与评估，摘要已保存到: {method_csv_path}")

    print(f"开始合并 {preproc_method} 预处理方法的特征模式结果...")

    target_dir = os.path.join(outputfolder, preproc_method)
    print(f"特征模式结果目标目录: {target_dir}")

    mode_results = {}
    for mode_name in ['original_features', 'all_high_dim_features']:
        mode_results[mode_name] = {}

    for outer_fold_dir in glob.glob(os.path.join(outputfolder, preproc_method, "OuterFold_*")):

        fold_name = os.path.basename(outer_fold_dir)
        fold_num = fold_name.replace("OuterFold_", "")

        for regressor_dir_path in glob.glob(os.path.join(outer_fold_dir, "Regressors", "*")):
            regressor_name = os.path.basename(regressor_dir_path)

            feature_modes_dir = os.path.join(regressor_dir_path, "FeatureModeResults")
            if not os.path.exists(feature_modes_dir):
                continue

            for mode_name in ['original_features', 'all_high_dim_features']:
                mode_files = glob.glob(os.path.join(feature_modes_dir, f"*_{mode_name}_*.csv"))

                if mode_files:

                    file_path = mode_files[0]
                    try:

                        df = pd.read_csv(file_path)

                        if fold_num not in mode_results[mode_name]:
                            mode_results[mode_name][fold_num] = {}

                        for col in df.columns:
                            if col != 'OuterFold':

                                new_col_name = col.replace(regressor_name, regressor_name) if regressor_name in col else f"{regressor_name}_{col}"

                                if len(df) > 0:
                                    value = df.iloc[0][col]

                                    mode_results[mode_name][fold_num][new_col_name] = value
                    except Exception as e:
                        print(f"处理文件 {file_path} 时出错: {e}")

    for mode_name, fold_results in mode_results.items():
        if not fold_results:
            print(f"未找到特征模式 {mode_name} 的结果")
            continue

        rows = []
        for fold_num, metrics in fold_results.items():
            row = {'OuterFold': fold_num}
            row.update(metrics)
            rows.append(row)

        if rows:

            merged_df = pd.DataFrame(rows)

            output_file_name = os.path.join(target_dir, f"{preproc_method}_{mode_name}_nested_cv_summary.csv")

            avg_row = {'OuterFold': 'Average'}
            std_row = {'OuterFold': 'StdDev'}

            for col in merged_df.columns:
                if col != 'OuterFold':
                    try:
                        values = pd.to_numeric(merged_df[col], errors='coerce')
                        avg_row[col] = values.mean()
                        std_row[col] = values.std()
                    except:
                        avg_row[col] = 'NA'
                        std_row[col] = 'NA'

            merged_df = pd.concat([merged_df, pd.DataFrame([avg_row, std_row])], ignore_index=True)

            merged_df.to_csv(output_file_name, index=False)
            print(f"已生成特征模式 {mode_name} 的合并结果: {output_file_name}")
        else:
            print(f"特征模式 {mode_name} 没有有效数据可合并")

    print(f"已完成 {preproc_method} 预处理方法的训练、评估与特征模式结果合并")

def main():

    if args.use_multi_gpu:

        gpu_manager = GPUManager()
        available_gpus = gpu_manager.available_gpus

        if args.gpus:

            user_gpus = [int(gpu_id.strip()) for gpu_id in args.gpus.split(',') if gpu_id.strip()]

            valid_user_gpus = [gpu_id for gpu_id in user_gpus if gpu_id in available_gpus]
            if valid_user_gpus:
                available_gpus = valid_user_gpus
                print(f"将使用用户指定的GPU: {valid_user_gpus}")
            else:
                print(f"警告: 用户指定的GPU {user_gpus} 无效，将使用所有可用GPU")

        if available_gpus:
            print(f"检测到{len(available_gpus)}个可用GPU，将并行执行超参数优化: {available_gpus}")

            if args.n_jobs > len(available_gpus) or args.n_jobs == -1:
                args.n_jobs = len(available_gpus)
                print(f"设置并行任务数量为GPU数量: {args.n_jobs}")
        else:
            print("警告: 未检测到可用GPU，将在CPU上运行")
            args.use_multi_gpu = False
