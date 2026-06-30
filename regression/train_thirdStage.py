import os
import importlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import KFold
import torch

from train_function import prepare_inner_fold_data, create_scatter_plot, save_predictions_to_file, filter_wavelength_range

def import_regressor_module(regressor_type):

    try:
        if regressor_type.lower() == 'adaboost':
            return importlib.import_module('adaboost_models')
        elif regressor_type.lower() == 'xgboost':
            return importlib.import_module('xgboost_models')
        elif regressor_type.lower() == 'randomforest':
            return importlib.import_module('random_forest_models')
        elif regressor_type.lower() == 'svr':
            return importlib.import_module('svr_models')
        elif regressor_type.lower() == 'pls':
            return importlib.import_module('pls_models')
        else:
            raise ValueError(f"不支持的回归器类型: {regressor_type}")
    except ImportError as e:
        raise ImportError(f"无法导入回归器模块 {regressor_type}: {e}")

def train_regressor_stage(device, method_outputfolder,
                        regressor_type='adaboost', n_trials=30, tuning_estimators=20,
                        training_estimators=50, inner_folds=3, n_jobs=4, inner_splits=None,
                        X_train=None, y_train=None, X_test=None, y_test=None,
                        features_data=None, transformer_model=None, wavelengths=None,
                        **kwargs):

    print(f"开始训练 {regressor_type.upper()} 回归器...")

    if wavelengths is not None and features_data is not None:

        if not features_data.get('wavelength_filtered', False):
            print("应用波长范围过滤 (400-950 nm)")
            features_data = filter_wavelength_range(features_data, wavelengths, 400, 950)

            features_data['wavelength_filtered'] = True
        else:
            print("数据已在特征工程阶段经过波长范围过滤，跳过重复过滤")

    regressor_output_folder = method_outputfolder
    os.makedirs(regressor_output_folder, exist_ok=True)

    if X_train is None or y_train is None or X_test is None or y_test is None:
        raise ValueError("必须提供训练和测试数据")

    if inner_splits is None:
        print(f"创建内层交叉验证分割，折数: {inner_folds}")
        inner_cv = KFold(n_splits=inner_folds, shuffle=True, random_state=456)
        inner_splits = list(inner_cv.split(X_train, y_train))

    X_train_folds, y_train_folds, X_val_folds, y_val_folds = prepare_inner_fold_data(
        X_train, y_train, inner_splits)

    regressor_module = import_regressor_module(regressor_type)

    feature_modes = []

    if ('train_original' in features_data and features_data['train_original'] is not None and
        'test_original' in features_data and features_data['test_original'] is not None):

        print(f"添加原始光谱特征模式 - 维度: {features_data['train_original'].shape[1]}")
        feature_modes.append({
            'name': 'original_features',
            'display_name': 'Original Spectral Features',
            'X_train': features_data['train_original'],
            'y_train': features_data['train_targets'],
            'X_test': features_data['test_original'],
            'y_test': features_data['test_targets']
        })

    if ('train_features' in features_data and features_data['train_features'] is not None and
        'test_features' in features_data and features_data['test_features'] is not None):

        print(f"添加全部高维特征模式 - 维度: {features_data['train_features'].shape[1]}")
        feature_modes.append({
            'name': 'all_high_dim_features',
            'display_name': 'All High Dimensional Features',
            'X_train': features_data['train_features'],
            'y_train': features_data['train_targets'],
            'X_test': features_data['test_features'],
            'y_test': features_data['test_targets']
        })

    if len(feature_modes) == 0:
        print("未找到任何有效的特征数据")

    print(f"将使用{len(feature_modes)}种不同的特征输入模式进行训练:")
    for i, mode in enumerate(feature_modes):
        print(f"  {i+1}. {mode['display_name']} - 训练集维度: {mode['X_train'].shape}")

    all_mode_results = {}

    best_model = None
    best_params = None
    best_metrics = None
    best_mode = None
    best_test_r2 = -float('inf')

    feature_mode_results = {}
    for mode in feature_modes:
        print(f"\n开始使用 {mode['display_name']} 训练 {regressor_type.upper()} 回归器...")

        X_train_data = mode['X_train']
        y_train_data = mode['y_train']
        X_test_data = mode['X_test']
        y_test_data = mode['y_test']

        mode_folder = os.path.join(regressor_output_folder, mode['name'])
        os.makedirs(mode_folder, exist_ok=True)

        trials_dir = os.path.join(mode_folder, "trials")
        os.makedirs(trials_dir, exist_ok=True)

        mode_train_folds = []
        mode_val_folds = []

        for fold_idx, (train_idx, val_idx) in enumerate(inner_splits):
            mode_train_folds.append(X_train_data[train_idx])
            mode_val_folds.append(X_train_data[val_idx])

        is_original_mode = mode['name'] == 'original_features'

        print(f"开始进行 {regressor_type.upper()} 超参数优化，共{n_trials}次尝试...")
        best_params_for_mode = None

        if regressor_type.lower() == 'adaboost':
            best_params_for_mode = regressor_module.optimize_adaboost_hyperparameters(
                mode_train_folds, y_train_folds, mode_val_folds, y_val_folds,
                n_trials=n_trials, n_jobs=n_jobs,
                output_dir=trials_dir,
                is_original_mode=is_original_mode
            )
        elif regressor_type.lower() == 'xgboost':
            best_params_for_mode = regressor_module.optimize_xgboost_hyperparameters(
                mode_train_folds, y_train_folds, mode_val_folds, y_val_folds,
                n_trials=n_trials, n_jobs=n_jobs,
                output_dir=trials_dir,
                is_original_mode=is_original_mode
            )
        elif regressor_type.lower() == 'randomforest':
            best_params_for_mode = regressor_module.optimize_randomforest_hyperparameters(
                mode_train_folds, y_train_folds, mode_val_folds, y_val_folds,
                n_trials=n_trials, n_jobs=n_jobs,
                output_dir=trials_dir,
                is_original_mode=is_original_mode
            )
        elif regressor_type.lower() == 'svr':
            best_params_for_mode = regressor_module.optimize_svr_hyperparameters(
                mode_train_folds, y_train_folds, mode_val_folds, y_val_folds,
                n_trials=n_trials, n_jobs=n_jobs,
                output_dir=trials_dir,
                is_original_mode=is_original_mode
            )
        elif regressor_type.lower() == 'pls':
            best_params_for_mode = regressor_module.optimize_pls_hyperparameters(
                mode_train_folds, y_train_folds, mode_val_folds, y_val_folds,
                n_trials=n_trials, n_jobs=n_jobs,
                output_dir=trials_dir,
                is_original_mode=is_original_mode
            )

        print(f"{mode['display_name']} - {regressor_type.upper()} 最佳超参数: {best_params_for_mode}")

        final_model_folder = os.path.join(mode_folder, "Regressor_Final")
        os.makedirs(final_model_folder, exist_ok=True)

        if best_params_for_mode and trials_dir:

            with open(os.path.join(trials_dir, 'best_hyperparameters.txt'), 'w') as f:
                f.write(f"{regressor_type.capitalize()} Regressor Best Hyperparameters:\n")

                for param_name, param_value in best_params_for_mode.items():
                    f.write(f"{param_name}: {param_value}\n")

                if regressor_type == 'adaboost':
                    f.write("\n--- 损失函数配置 ---\n")
                    f.write(f"损失函数类型: {best_params_for_mode.get('loss_function', 'linear')}\n")
                    if best_params_for_mode.get('use_custom_weights', False):
                        f.write(f"使用自定义样本权重: 是\n")
                        f.write(f"小值阈值: {best_params_for_mode.get('weight_threshold', 5.0)}\n")
                        f.write(f"小值权重倍数: {best_params_for_mode.get('small_value_weight', 2.0)}\n")
                    else:
                        f.write("使用自定义样本权重: 否\n")

                elif regressor_type == 'randomforest':
                    f.write("\n--- 权重策略配置 ---\n")
                    if best_params_for_mode.get('use_sample_weights', False):
                        f.write(f"使用样本权重: 是\n")
                        f.write(f"小值阈值: {best_params_for_mode.get('weight_threshold', 5.0)}\n")
                        f.write(f"小值权重倍数: {best_params_for_mode.get('small_value_weight', 2.0)}\n")
                    else:
                        f.write("使用样本权重: 否\n")

                elif regressor_type == 'svr':
                    f.write("\n--- 回归策略配置 ---\n")
                    if best_params_for_mode.get('use_quantile', False):
                        f.write(f"使用分位数分段回归: 是\n")
                        f.write(f"分箱数量: {best_params_for_mode.get('n_bins', 5)}\n")
                        f.write(f"小值epsilon比例: {best_params_for_mode.get('small_epsilon_ratio', 0.5)}\n")
                        f.write(f"小值C放大比例: {best_params_for_mode.get('large_c_ratio', 2.0)}\n")
                    else:
                        f.write("使用分位数分段回归: 否\n")

                elif regressor_type == 'xgboost':
                    f.write("\n--- 目标函数配置 ---\n")
                    f.write(f"目标函数类型: {best_params_for_mode.get('objective', 'reg:squarederror')}\n")
                    if best_params_for_mode.get('objective') == 'reg:quantileerror':
                        f.write(f"分位数alpha: {best_params_for_mode.get('quantile_alpha', 0.5)}\n")

                    f.write("\n--- 目标变换配置 ---\n")
                    transform_type = best_params_for_mode.get('target_transform', 'none')
                    f.write(f"目标变换类型: {transform_type}\n")

                elif regressor_type == 'pls':
                    f.write("\n--- 目标变换配置 ---\n")
                    transform_type = best_params_for_mode.get('target_transform', 'none')
                    f.write(f"目标变换类型: {transform_type}\n")

        model_for_mode = None
        metrics_for_mode = None

        print(f"使用{mode['display_name']}数据训练最终模型 - 训练集: {X_train_data.shape}, 测试集: {X_test_data.shape}")

        if regressor_type.lower() == 'adaboost':

            current_feature_data = {
                'train_features': X_train_data,
                'train_targets': y_train_data,
                'test_features': X_test_data,
                'test_targets': y_test_data
            }

            model_for_mode, metrics_for_mode = regressor_module.train_adaboost_regressor(
                X_train_data, y_train_data, X_test_data, y_test_data,
                hyperparams=best_params_for_mode, output_folder=final_model_folder,
                random_state=123,
                is_feature_based=True,
                feature_data=current_feature_data,
                stage_name=f"{mode['name']}_regressor",
                transformer_model=transformer_model
            )
        elif regressor_type.lower() == 'xgboost':
            model_for_mode, metrics_for_mode = regressor_module.train_xgboost_regressor(
                X_train_data, y_train_data, X_test_data, y_test_data,
                hyperparams=best_params_for_mode, output_folder=final_model_folder,
                n_estimators=training_estimators, random_state=123,
                stage_name="regressor",
                transformer_model=transformer_model,
                device=device
            )
        elif regressor_type.lower() == 'randomforest':
            model_for_mode, metrics_for_mode = regressor_module.train_randomforest_regressor(
                X_train_data, y_train_data, X_test_data, y_test_data,
                hyperparams=best_params_for_mode, output_folder=final_model_folder,
                n_estimators=training_estimators, random_state=123,
                stage_name="regressor",
                transformer_model=transformer_model,
                device=device
            )
        elif regressor_type.lower() == 'svr':
            model_for_mode, metrics_for_mode = regressor_module.train_svr_regressor(
                X_train_data, y_train_data, X_test_data, y_test_data,
                hyperparams=best_params_for_mode, output_folder=final_model_folder,
                n_estimators=training_estimators, random_state=123,
                stage_name="regressor",
                transformer_model=transformer_model,
                device=device
            )
        elif regressor_type.lower() == 'pls':
            model_for_mode, metrics_for_mode = regressor_module.train_pls_regressor(
                X_train_data, y_train_data, X_test_data, y_test_data,
                hyperparams=best_params_for_mode, output_folder=final_model_folder,
                n_estimators=training_estimators, random_state=123,
                stage_name="regressor",
                transformer_model=transformer_model,
                device=device
            )

        train_mse = metrics_for_mode['train_mse']
        train_r2 = metrics_for_mode['train_r2']
        train_rmse = metrics_for_mode['train_rmse']
        train_mae = metrics_for_mode['train_mae']
        test_mse = metrics_for_mode['test_mse']
        test_r2 = metrics_for_mode['test_r2']
        test_rmse = metrics_for_mode['test_rmse']
        test_mae = metrics_for_mode['test_mae']
        train_preds = metrics_for_mode['train_preds']
        test_preds = metrics_for_mode['test_preds']

        create_scatter_plot(
            y_train_data, train_preds,
            save_path=os.path.join(final_model_folder, 'train_scatter.png'),
            pre_computed_r2=train_r2, pre_computed_mse=train_mse,
            pre_computed_rmse=train_rmse, pre_computed_mae=train_mae
        )

        save_predictions_to_file(
            y_train_data, train_preds,
            save_path=os.path.join(final_model_folder, 'train_predictions.txt')
        )

        create_scatter_plot(
            y_test_data, test_preds,
            save_path=os.path.join(final_model_folder, 'test_scatter.png'),
            pre_computed_r2=test_r2, pre_computed_mse=test_mse,
            pre_computed_rmse=test_rmse, pre_computed_mae=test_mae
        )

        save_predictions_to_file(
            y_test_data, test_preds,
            save_path=os.path.join(final_model_folder, 'test_predictions.txt')
        )

        feature_mode_results[mode['name']] = {
            'train_mse': train_mse,
            'train_r2': train_r2,
            'train_rmse': train_rmse,
            'train_mae': train_mae,
            'test_mse': test_mse,
            'test_r2': test_r2,
            'test_rmse': test_rmse,
            'test_mae': test_mae
        }

        mode_results = {
            'model': model_for_mode,
            'params': best_params_for_mode,
            'metrics': {
                'train_mse': train_mse,
                'train_r2': train_r2,
                'train_rmse': train_rmse,
                'train_mae': train_mae,
                'test_mse': test_mse,
                'test_r2': test_r2,
                'test_rmse': test_rmse,
                'test_mae': test_mae
            }
        }
        all_mode_results[mode['name']] = mode_results

        if test_r2 > best_test_r2:
            best_test_r2 = test_r2
            best_model = model_for_mode
            best_params = best_params_for_mode
            best_metrics = metrics_for_mode
            best_mode = mode['name']

    folder_parts = regressor_output_folder.split(os.sep)
    if "Regressors" in folder_parts:
        regressors_index = folder_parts.index("Regressors")

        if regressors_index + 1 >= len(folder_parts) or folder_parts[regressors_index + 1] != regressor_type.capitalize():
            print(f"调整特征模式结果保存位置，确保包含回归器名称: {regressor_type.capitalize()}")
            regressor_output_folder = os.path.join("/".join(folder_parts[:regressors_index+1]),
                                                 regressor_type.capitalize(),
                                                 "/".join(folder_parts[regressors_index+1:]) if regressors_index+1 < len(folder_parts) else "")
            os.makedirs(regressor_output_folder, exist_ok=True)

    comparison_folder = os.path.join(regressor_output_folder, "FeatureModeComparison")
    os.makedirs(comparison_folder, exist_ok=True)

    comparison_file = os.path.join(comparison_folder, "feature_modes_comparison.txt")

    with open(comparison_file, 'w') as f:
        f.write(f"{regressor_type.capitalize()} Performance Comparison Across Feature Modes:\n\n")

        f.write(f"{'Feature Mode':<30} {'Train R²':<12} {'Test R²':<12} {'Train RMSE':<12} {'Test RMSE':<12} {'Train MAE':<12} {'Test MAE':<12}\n")
        f.write("-" * 100 + "\n")

        for mode in feature_modes:
            mode_name = mode['name']
            mode_display = mode['display_name']
            if mode_name in all_mode_results:
                results = all_mode_results[mode_name]['metrics']

                best_marker = " (Best)" if mode_name == best_mode else ""

                f.write(f"{mode_display + best_marker:<30} ")
                f.write(f"{results['train_r2']:<12.4f} {results['test_r2']:<12.4f} ")
                f.write(f"{results['train_rmse']:<12.4f} {results['test_rmse']:<12.4f} ")
                f.write(f"{results['train_mae']:<12.4f} {results['test_mae']:<12.4f}\n")

    plt.figure(figsize=(12, 8))
    modes = [mode['display_name'] for mode in feature_modes]
    train_r2_values = [all_mode_results[mode['name']]['metrics']['train_r2'] for mode in feature_modes]
    test_r2_values = [all_mode_results[mode['name']]['metrics']['test_r2'] for mode in feature_modes]

    x = np.arange(len(modes))
    width = 0.35

    plt.bar(x - width/2, train_r2_values, width, label='Train R²', color='skyblue')
    plt.bar(x + width/2, test_r2_values, width, label='Test R²', color='red')

    plt.xlabel('Feature Mode', fontsize=14)
    plt.ylabel('R² Score', fontsize=14)
    plt.xticks(x, modes, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    plt.savefig(os.path.join(comparison_folder, 'feature_modes_r2_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(12, 8))
    train_rmse_values = [all_mode_results[mode['name']]['metrics']['train_rmse'] for mode in feature_modes]
    test_rmse_values = [all_mode_results[mode['name']]['metrics']['test_rmse'] for mode in feature_modes]

    plt.bar(x - width/2, train_rmse_values, width, label='Train RMSE', color='lightgreen')
    plt.bar(x + width/2, test_rmse_values, width, label='Test RMSE', color='salmon')

    plt.xlabel('Feature Mode', fontsize=14)
    plt.ylabel('RMSE Value', fontsize=14)
    plt.title(f'RMSE Comparison of {regressor_type.capitalize()} with Different Feature Inputs', fontsize=16)
    plt.xticks(x, modes, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    plt.savefig(os.path.join(comparison_folder, 'feature_modes_rmse_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    folder_parts = method_outputfolder.split(os.sep)
    preproc_method = folder_parts[-2] if len(folder_parts) >= 2 else "unknown"

    feature_modes_dir = os.path.join(regressor_output_folder, "FeatureModeResults")
    os.makedirs(feature_modes_dir, exist_ok=True)

    for mode in feature_modes:
        mode_name = mode['name']
        if mode_name in feature_mode_results:

            mode_csv_path = os.path.join(feature_modes_dir, f"{preproc_method}_{mode_name}_nested_cv_summary.csv")

            with open(mode_csv_path, 'w') as f:

                f.write("OuterFold,")
                f.write(f"{regressor_type.capitalize()}_Train_R2,{regressor_type.capitalize()}_Train_MSE,")
                f.write(f"{regressor_type.capitalize()}_Train_RMSE,{regressor_type.capitalize()}_Train_MAE,")
                f.write(f"{regressor_type.capitalize()}_Test_R2,{regressor_type.capitalize()}_Test_MSE,")
                f.write(f"{regressor_type.capitalize()}_Test_RMSE,{regressor_type.capitalize()}_Test_MAE\n")

                outer_fold_num = folder_parts[-1].replace("OuterFold_", "") if "OuterFold_" in folder_parts[-1] else "1"
                metrics = feature_mode_results[mode_name]

                f.write(f"{outer_fold_num},")
                f.write(f"{metrics['train_r2']:.6f},{metrics['train_mse']:.6f},")
                f.write(f"{metrics['train_rmse']:.6f},{metrics['train_mae']:.6f},")
                f.write(f"{metrics['test_r2']:.6f},{metrics['test_mse']:.6f},")
                f.write(f"{metrics['test_rmse']:.6f},{metrics['test_mae']:.6f}\n")

            print(f"已为特征模式 {mode_name} 生成结果CSV：{mode_csv_path}")

    return best_model, best_params, train_mse, train_r2, train_rmse, train_mae, test_mse, test_r2, test_rmse, test_mae, [best_model], feature_mode_results

def train_third_stage_adaboost(X_train=None, y_train=None, X_test=None, y_test=None, device=None,
                              method_outputfolder=None, features_data=None, transformer_model=None, **kwargs):

    if (isinstance(X_train, torch.device) or X_train is None) and\
       (isinstance(y_train, str) or y_train is None) and\
       device is None and method_outputfolder is None:

        return train_regressor_stage(
            device=X_train,
            method_outputfolder=y_train,
            regressor_type='adaboost',
            X_train=X_test,
            y_train=y_test,
            X_test=device,
            y_test=method_outputfolder,
            features_data=features_data,
            transformer_model=transformer_model,
            **kwargs
        )
    else:

        return train_regressor_stage(
            device=device,
            method_outputfolder=method_outputfolder,
            regressor_type='adaboost',
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            features_data=features_data,
            transformer_model=transformer_model,
            **kwargs
        )

def train_third_stage_xgboost(X_train=None, y_train=None, X_test=None, y_test=None, device=None, method_outputfolder=None, **kwargs):

    if (isinstance(X_train, torch.device) or X_train is None) and\
       (isinstance(y_train, str) or y_train is None) and\
       device is None and method_outputfolder is None:

        return train_regressor_stage(
            device=X_train,
            method_outputfolder=y_train,
            regressor_type='xgboost',
            X_train=X_test,
            y_train=y_test,
            X_test=device,
            y_test=method_outputfolder,
            **kwargs
        )
    else:

        return train_regressor_stage(
            device=device,
            method_outputfolder=method_outputfolder,
            regressor_type='xgboost',
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            **kwargs
        )

def train_third_stage_randomforest(X_train=None, y_train=None, X_test=None, y_test=None, device=None, method_outputfolder=None, **kwargs):

    if (isinstance(X_train, torch.device) or X_train is None) and\
       (isinstance(y_train, str) or y_train is None) and\
       device is None and method_outputfolder is None:

        return train_regressor_stage(
            device=X_train,
            method_outputfolder=y_train,
            regressor_type='randomforest',
            X_train=X_test,
            y_train=y_test,
            X_test=device,
            y_test=method_outputfolder,
            **kwargs
        )
    else:

        return train_regressor_stage(
            device=device,
            method_outputfolder=method_outputfolder,
            regressor_type='randomforest',
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            **kwargs
        )

def train_third_stage_svr(X_train=None, y_train=None, X_test=None, y_test=None, device=None, method_outputfolder=None, **kwargs):

    if (isinstance(X_train, torch.device) or X_train is None) and\
       (isinstance(y_train, str) or y_train is None) and\
       device is None and method_outputfolder is None:

        return train_regressor_stage(
            device=X_train,
            method_outputfolder=y_train,
            regressor_type='svr',
            X_train=X_test,
            y_train=y_test,
            X_test=device,
            y_test=method_outputfolder,
            **kwargs
        )
    else:

        return train_regressor_stage(
            device=device,
            method_outputfolder=method_outputfolder,
            regressor_type='svr',
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            **kwargs
        )

def train_third_stage_pls(X_train=None, y_train=None, X_test=None, y_test=None, device=None, method_outputfolder=None, **kwargs):

    if (isinstance(X_train, torch.device) or X_train is None) and\
       (isinstance(y_train, str) or y_train is None) and\
       device is None and method_outputfolder is None:

        return train_regressor_stage(
            device=X_train,
            method_outputfolder=y_train,
            regressor_type='pls',
            X_train=X_test,
            y_train=y_test,
            X_test=device,
            y_test=method_outputfolder,
            **kwargs
        )
    else:

        return train_regressor_stage(
            device=device,
            method_outputfolder=method_outputfolder,
            regressor_type='pls',
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            **kwargs
        )
