import os
import torch
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import gc

from train_function import evaluate_model
from transformer_models import train_model_on_outer_fold
from train_function import create_scatter_plot
from train_function import save_predictions_to_file

def plot_training_metrics(metrics_history, lr_history, output_folder):

    plt.figure(figsize=(10, 6))
    epochs = metrics_history['epoch']

    plt1 = plt.gca()
    plt1.plot(epochs, metrics_history['train_mse'], label='MSE', color='green', linewidth=2)
    plt1.plot(epochs, metrics_history['train_rmse'], label='RMSE', color='red', linewidth=2)
    plt1.plot(epochs, metrics_history['train_mae'], label='MAE', color='orange', linewidth=2)
    plt1.set_xlabel('Epoch')
    plt1.set_ylabel('Error Metrics', labelpad=15)

    plt2 = plt1.twinx()
    plt2.plot(epochs, metrics_history['train_r2'], label='R²', color='purple', linewidth=2.5)
    plt2.set_ylabel('R² Value', labelpad=15)

    lines1, labels1 = plt1.get_legend_handles_labels()
    lines2, labels2 = plt2.get_legend_handles_labels()
    plt1.legend(lines1 + lines2, labels1 + labels2, loc='center right', frameon=True, framealpha=0.9)

    plt.tight_layout(pad=2.0)
    metrics_plot_path = os.path.join(output_folder, 'performance_metrics_history.png')
    plt.savefig(metrics_plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(lr_history['epoch'], lr_history['learning_rate'], color='blue', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    plt.tight_layout(pad=2.0)

    lr_plot_path = os.path.join(output_folder, 'learning_rate_history.png')
    plt.savefig(lr_plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    metrics_data_path = os.path.join(output_folder, 'performance_metrics_history.txt')
    with open(metrics_data_path, 'w') as f:
        f.write("Epoch,Loss,MSE,R2,RMSE,MAE\n")
        for i in range(len(epochs)):
            f.write(f"{epochs[i]},{metrics_history['train_loss'][i]:.6f},{metrics_history['train_mse'][i]:.6f},{metrics_history['train_r2'][i]:.6f},{metrics_history['train_rmse'][i]:.6f},{metrics_history['train_mae'][i]:.6f}\n")

    lr_data_path = os.path.join(output_folder, 'learning_rate_history.txt')
    with open(lr_data_path, 'w') as f:
        f.write("Epoch,LearningRate\n")
        for i in range(len(lr_history['epoch'])):
            f.write(f"{lr_history['epoch'][i]},{lr_history['learning_rate'][i]:.8f}\n")

def save_model_and_extract_features(model, X_train, y_train, X_test, y_test, device,
                                  params, output_folder, train_preds, test_preds,
                                  train_mse, train_r2, train_rmse, train_mae,
                                  test_mse, test_r2, test_rmse, test_mae, wavelengths=None,
                                  feature_importance_threshold=0.3, min_features_to_keep=30,
                                  sample_ids_train=None, sample_ids_test=None):

    create_scatter_plot(
        y_train, train_preds,
        save_path=os.path.join(output_folder, 'model_train_scatter.png'),
        pre_computed_r2=train_r2, pre_computed_mse=train_mse,
        pre_computed_rmse=train_rmse, pre_computed_mae=train_mae
    )

    save_predictions_to_file(
        y_train, train_preds,
        save_path=os.path.join(output_folder, 'model_train_predictions.txt')
    )

    create_scatter_plot(
        y_test, test_preds,
        save_path=os.path.join(output_folder, 'model_test_scatter.png'),
        pre_computed_r2=test_r2, pre_computed_mse=test_mse,
        pre_computed_rmse=test_rmse, pre_computed_mae=test_mae
    )

    save_predictions_to_file(
        y_test, test_preds,
        save_path=os.path.join(output_folder, 'model_test_predictions.txt')
    )

    with open(os.path.join(output_folder, 'model_performance.txt'), 'w') as f:
        f.write("Model Performance:\n")
        f.write(f"Training MSE: {train_mse:.6f}, R²: {train_r2:.6f}, RMSE: {train_rmse:.6f}, MAE: {train_mae:.6f}\n")
        f.write(f"Test MSE: {test_mse:.6f}, R²: {test_r2:.6f}, RMSE: {test_rmse:.6f}, MAE: {test_mae:.6f}\n")

    model_type = model.__class__.__name__

    best_model_path = os.path.join(output_folder, "best_feature_model.pth")

    config = params.copy() if params else {}

    if hasattr(model, 'feature_extractor') and hasattr(model.feature_extractor, 'conv_scales'):

        try:
            kernel_sizes = []
            for conv_block in model.feature_extractor.conv_scales:

                kernel_size = conv_block[0].kernel_size[0]
                kernel_sizes.append(kernel_size)

            config['kernel_sizes'] = kernel_sizes
            print(f"成功提取并保存卷积核配置: {kernel_sizes}")
        except Exception as e:
            print(f"提取卷积核配置时出错: {e}")

    torch.save({
        'model_state_dict': model.state_dict(),
        'params': params,
        'config': config,
        'train_mse': train_mse,
        'train_r2': train_r2,
        'train_rmse': train_rmse,
        'train_mae': train_mae,
        'test_mse': test_mse,
        'test_r2': test_r2,
        'test_rmse': test_rmse,
        'test_mae': test_mae,

        'kernel_config': config.get('kernel_config', 'default'),
        'input_size': X_train.shape[1] if X_train is not None else None,
    }, best_model_path)

    print(f"模型和完整配置已保存到: {best_model_path}")

    features_data = None

    if hasattr(model, 'feature_extractor'):
        print("使用特征提取器提取特征...")

        model.eval()
        with torch.no_grad():
            X_train_tensor = torch.tensor(X_train, dtype=torch.float32).unsqueeze(2).to(device)
            X_test_tensor = torch.tensor(X_test, dtype=torch.float32).unsqueeze(2).to(device)

            train_features = model.feature_extractor(X_train_tensor).cpu().numpy()
            test_features = model.feature_extractor(X_test_tensor).cpu().numpy()

            features_data = {

                'train_targets': y_train,
                'test_targets': y_test,

                'train_original': X_train,
                'test_original': X_test,

                'train_features': train_features,
                'test_features': test_features,

                'train_all_features': train_features,
                'test_all_features': test_features,
            }

            print(f"- 原始光谱数据: {features_data['train_original'].shape}")
            print(f"- 高维特征: {features_data['train_features'].shape}")

            if sample_ids_train is None:
                sample_ids_train = [f"Train_{i+1}" for i in range(len(X_train))]
            if sample_ids_test is None:
                sample_ids_test = [f"Test_{i+1}" for i in range(len(X_test))]

            features_csv_dir = os.path.join(output_folder, 'feature_data')
            os.makedirs(features_csv_dir, exist_ok=True)

            original_train_df = pd.DataFrame(features_data['train_original'])
            original_train_df['target'] = features_data['train_targets']
            original_train_df['sample_id'] = sample_ids_train
            original_train_csv_path = os.path.join(features_csv_dir, 'original_spectral_train.csv')
            original_train_df.to_csv(original_train_csv_path, index=False)

            original_test_df = pd.DataFrame(features_data['test_original'])
            original_test_df['target'] = features_data['test_targets']
            original_test_df['sample_id'] = sample_ids_test
            original_test_csv_path = os.path.join(features_csv_dir, 'original_spectral_test.csv')
            original_test_df.to_csv(original_test_csv_path, index=False)

            all_features_train_df = pd.DataFrame(features_data['train_all_features'],
                                             columns=[f'feature_{i+1}' for i in range(features_data['train_all_features'].shape[1])])
            all_features_train_df['target'] = features_data['train_targets']
            all_features_train_df['sample_id'] = sample_ids_train
            all_features_train_csv_path = os.path.join(features_csv_dir, 'all_high_dim_features_train.csv')
            all_features_train_df.to_csv(all_features_train_csv_path, index=False)

            all_features_test_df = pd.DataFrame(features_data['test_all_features'],
                                            columns=[f'feature_{i+1}' for i in range(features_data['test_all_features'].shape[1])])
            all_features_test_df['target'] = features_data['test_targets']
            all_features_test_df['sample_id'] = sample_ids_test
            all_features_test_csv_path = os.path.join(features_csv_dir, 'all_high_dim_features_test.csv')
            all_features_test_df.to_csv(all_features_test_csv_path, index=False)

            print(f"特征数据已保存到目录: {features_csv_dir}")
            print(f"所有CSV文件均包含样本ID列")

            if wavelengths is not None:

                features_data['wavelength_filtered'] = True

    else:
        print("警告: 模型没有feature_extractor属性，无法提取特征")
        features_data = None

    return features_data

def train_first_stage_transformers(X_train, y_train, X_test, y_test, device,
                                  method_outputfolder, transformer_params,
                                  inner_splits, initial_lr, min_lr, epoch, batch_size,
                                  wavelengths=None, feature_importance_threshold=0.3,
                                  min_features_to_keep=30, sample_ids_train=None, sample_ids_test=None):

    feature_stage_folder = os.path.join(method_outputfolder, "FeatureEngineering")
    os.makedirs(feature_stage_folder, exist_ok=True)

    final_outputfolder = os.path.join(feature_stage_folder, "FeatureEngineering_Final")
    os.makedirs(final_outputfolder, exist_ok=True)

    filtered_X_train = X_train.copy()
    filtered_X_test = X_test.copy()
    filtered_wavelengths = wavelengths

    if wavelengths is not None:
        print("特征工程阶段应用波长范围过滤 (400-950 nm)")
        wavelength_mask = (wavelengths >= 400) & (wavelengths <= 950)
        if np.any(wavelength_mask):
            filtered_X_train = X_train[:, wavelength_mask]
            filtered_X_test = X_test[:, wavelength_mask]
            filtered_wavelengths = wavelengths[wavelength_mask]
            print(f"过滤原始数据: {X_train.shape[1]} -> {filtered_X_train.shape[1]} 波长")
        else:
            print("警告: 波长过滤后没有数据，使用原始波长")

    print(f"## 使用特征工程模型提取特征")

    model, metrics_history, lr_history = train_model_on_outer_fold(
        filtered_X_train, y_train, device, transformer_params,
        initial_lr, min_lr, epoch, batch_size
    )

    plot_training_metrics(metrics_history, lr_history, final_outputfolder)

    train_mse, train_r2, train_rmse, train_mae, train_preds = evaluate_model(model, filtered_X_train, y_train, device)
    print(f"训练集评估 - MSE: {train_mse:.6f}, R²: {train_r2:.6f}, RMSE: {train_rmse:.6f}, MAE: {train_mae:.6f}")

    test_mse, test_r2, test_rmse, test_mae, test_preds = evaluate_model(model, filtered_X_test, y_test, device)
    print(f"测试集评估 - MSE: {test_mse:.6f}, R²: {test_r2:.6f}, RMSE: {test_rmse:.6f}, MAE: {test_mae:.6f}")

    features_data = save_model_and_extract_features(
        model, filtered_X_train, y_train, filtered_X_test, y_test, device,
        transformer_params, final_outputfolder,
        train_preds, test_preds,
        train_mse, train_r2, train_rmse, train_mae,
        test_mse, test_r2, test_rmse, test_mae,
        wavelengths=filtered_wavelengths,
        feature_importance_threshold=feature_importance_threshold,
        min_features_to_keep=min_features_to_keep,
        sample_ids_train=sample_ids_train,
        sample_ids_test=sample_ids_test
    )

    return [model], [features_data], 0, train_mse, train_r2, train_rmse, train_mae, test_mse, test_r2, test_rmse, test_mae
