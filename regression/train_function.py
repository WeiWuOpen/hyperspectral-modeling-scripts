import torch
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def filter_wavelength_range(features_data, wavelengths, min_wavelength=400, max_wavelength=950):

    if features_data is None or wavelengths is None:
        print("Error: 没有可用的特征数据或波长信息")
        return features_data

    wavelength_mask = (wavelengths >= min_wavelength) & (wavelengths <= max_wavelength)
    valid_indices = np.where(wavelength_mask)[0]

    if len(valid_indices) == 0:
        print(f"警告: 在 {min_wavelength} - {max_wavelength} 范围内没有找到有效波长")
        return features_data

    print(f"应用波长过滤: 原始波长数: {len(wavelengths)}, 过滤后: {len(valid_indices)} (范围: {min_wavelength} - {max_wavelength})")

    filtered_data = {}

    if 'train_original' in features_data and features_data['train_original'] is not None:

        if features_data['train_original'].shape[1] == len(wavelengths):
            filtered_data['train_original'] = features_data['train_original'][:, wavelength_mask]
            print(f"过滤原始训练数据: {features_data['train_original'].shape} -> {filtered_data['train_original'].shape}")
        else:

            filtered_data['train_original'] = features_data['train_original']
            print(f"训练数据列数({features_data['train_original'].shape[1]})与波长数({len(wavelengths)})不匹配，保持原数据不变")

    if 'test_original' in features_data and features_data['test_original'] is not None:

        if features_data['test_original'].shape[1] == len(wavelengths):
            filtered_data['test_original'] = features_data['test_original'][:, wavelength_mask]
            print(f"过滤原始测试数据: {features_data['test_original'].shape} -> {filtered_data['test_original'].shape}")
        else:

            filtered_data['test_original'] = features_data['test_original']
            print(f"测试数据列数({features_data['test_original'].shape[1]})与波长数({len(wavelengths)})不匹配，保持原数据不变")

    for key in features_data:
        if key not in ['train_original', 'test_original']:
            filtered_data[key] = features_data[key]

    return filtered_data

def evaluate_model(model, X, y, device):

    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(2).to(device)
        y_tensor = torch.tensor(y, dtype=torch.float32).to(device)

        outputs = model(X_tensor)
        preds = outputs.cpu().numpy()

        mse = mean_squared_error(y, preds)
        r2 = r2_score(y, preds)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y, preds)

    return mse, r2, rmse, mae, preds

def create_scatter_plot(y_true, y_pred, xlabel='Actual', ylabel='Predicted', save_path=None,
                        alpha=0.7, fig_size=(10, 8), pre_computed_r2=None, pre_computed_mse=None,
                        pre_computed_rmse=None, pre_computed_mae=None):

    r2 = pre_computed_r2 if pre_computed_r2 is not None else r2_score(y_true, y_pred)
    mse = pre_computed_mse if pre_computed_mse is not None else mean_squared_error(y_true, y_pred)
    rmse = pre_computed_rmse if pre_computed_rmse is not None else np.sqrt(mse)
    mae = pre_computed_mae if pre_computed_mae is not None else mean_absolute_error(y_true, y_pred)

    plt.figure(figsize=fig_size)

    plt.scatter(y_true, y_pred, alpha=alpha, edgecolors='k', linewidths=0.5)

    data_min = min(min(y_true), min(y_pred))
    data_max = max(max(y_true), max(y_pred))
    padding = (data_max - data_min) * 0.05
    plt.xlim(data_min - padding, data_max + padding)
    plt.ylim(data_min - padding, data_max + padding)

    plt.plot([data_min - padding, data_max + padding],
             [data_min - padding, data_max + padding],
             'r--', linewidth=1.5)

    textstr = f'R²: {r2:.4f}\nMSE: {mse:.4f}\nRMSE: {rmse:.4f}\nMAE: {mae:.4f}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top', bbox=props)

    plt.xlabel(xlabel, fontsize=14)
    plt.ylabel(ylabel, fontsize=14)

    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

    return r2, mse, rmse, mae

def save_predictions_to_file(y_true, y_pred, save_path):

    with open(save_path, 'w') as f:
        f.write("Actual,Predicted\n")
        for actual, predicted in zip(y_true, y_pred):
            f.write(f"{actual:.6f},{predicted:.6f}\n")

def prepare_inner_fold_data(X_train, y_train, inner_splits):

    X_train_folds = []
    y_train_folds = []
    X_val_folds = []
    y_val_folds = []

    for train_indices, val_indices in inner_splits:
        X_train_folds.append(X_train[train_indices])
        y_train_folds.append(y_train[train_indices])
        X_val_folds.append(X_train[val_indices])
        y_val_folds.append(y_train[val_indices])

    return X_train_folds, y_train_folds, X_val_folds, y_val_folds
