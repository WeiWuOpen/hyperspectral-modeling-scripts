import os
import numpy as np
import optuna
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
import torch
from gpu_utils import get_trial_device, release_trial_gpu

def train_randomforest_regressor(X_train, y_train, X_test, y_test,
                              hyperparams=None, output_folder=None,
                              n_estimators=100, random_state=123,
                              is_feature_based=False, feature_data=None,
                              stage_name="Regressor", transformer_model=None, device=None):

    if hyperparams is None:
        hyperparams = {
            'max_depth': 20,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'max_features': 'sqrt',
            'bootstrap': True,
            'n_estimators': n_estimators
        }

    if is_feature_based and feature_data is not None:

        X_train_data = feature_data['train_features']
        y_train_data = feature_data['train_targets']
        X_test_data = feature_data['test_features']
        y_test_data = feature_data['test_targets']
    else:

        X_train_data = X_train
        y_train_data = y_train
        X_test_data = X_test
        y_test_data = y_test

    use_sample_weights = hyperparams.get('use_sample_weights', False)

    if use_sample_weights:

        threshold = hyperparams.get('weight_threshold', 5.0)
        small_value_weight = hyperparams.get('small_value_weight', 2.0)

        sample_weights = np.ones(len(y_train_data))

        small_value_indices = y_train_data < threshold
        sample_weights[small_value_indices] = small_value_weight

        sample_weights = sample_weights / np.sum(sample_weights) * len(sample_weights)

        print(f"使用样本权重: 小值(<{threshold})权重为{small_value_weight}倍")
    else:
        sample_weights = None

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=hyperparams.get('max_depth', None),
        min_samples_split=hyperparams.get('min_samples_split', 2),
        min_samples_leaf=hyperparams.get('min_samples_leaf', 1),
        max_features=hyperparams.get('max_features', 'sqrt'),
        bootstrap=hyperparams.get('bootstrap', True),
        random_state=random_state,
        n_jobs=-1
    )

    model.fit(X_train_data, y_train_data, sample_weight=sample_weights)

    train_preds = model.predict(X_train_data)
    train_mse = mean_squared_error(y_train_data, train_preds)
    train_r2 = r2_score(y_train_data, train_preds)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(y_train_data, train_preds)

    test_preds = model.predict(X_test_data)
    test_mse = mean_squared_error(y_test_data, test_preds)
    test_r2 = r2_score(y_test_data, test_preds)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test_data, test_preds)

    if output_folder is not None:
        os.makedirs(output_folder, exist_ok=True)

        model_filename = f'best_{stage_name.lower()}_model.pkl'
        model_path = os.path.join(output_folder, model_filename)

        model_with_config = {
            'model': model,
            'hyperparams': hyperparams,
            'n_estimators': n_estimators,
            'model_type': 'randomforest'
        }

        joblib.dump(model_with_config, model_path)

        with open(os.path.join(output_folder, 'regressor_performance.txt'), 'w') as f:
            f.write(f"{stage_name} Regressor Performance:\n")
            f.write(f"Training - MSE: {train_mse:.6f}, R²: {train_r2:.6f}, RMSE: {train_rmse:.6f}, MAE: {train_mae:.6f}\n")
            f.write(f"Test - MSE: {test_mse:.6f}, R²: {test_r2:.6f}, RMSE: {test_rmse:.6f}, MAE: {test_mae:.6f}\n")

    metrics = {
        'train_mse': train_mse,
        'train_r2': train_r2,
        'train_rmse': train_rmse,
        'train_mae': train_mae,
        'test_mse': test_mse,
        'test_r2': test_r2,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'train_preds': train_preds,
        'test_preds': test_preds
    }

    return model, metrics

def optimize_randomforest_hyperparameters(X_train_folds, y_train_folds, X_val_folds, y_val_folds,
                                       n_trials=30, n_estimators=100, n_jobs=1, output_dir=None, is_original_mode=False):

    def objective(trial):

        trial_device, gpu_id = get_trial_device(trial)
        print(f"RandomForest参数优化 Trial {trial.number} 使用设备: {trial_device}")

        try:

            if is_original_mode:

                use_max_depth = trial.suggest_categorical('use_max_depth', [True])
                max_depth = trial.suggest_int('max_depth', 4, 8) if use_max_depth else None
                min_samples_split = trial.suggest_int('min_samples_split', 10, 20)
                min_samples_leaf = trial.suggest_int('min_samples_leaf', 5, 15)
                max_features = trial.suggest_categorical('max_features', ['sqrt', 0.3])
            else:

                use_max_depth = trial.suggest_categorical('use_max_depth', [True, False])
                max_depth = trial.suggest_int('max_depth', 4, 8) if use_max_depth else None
                min_samples_split = trial.suggest_int('min_samples_split', 10, 20)
                min_samples_leaf = trial.suggest_int('min_samples_leaf', 5, 15)
                max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.3, 0.5])

            bootstrap = trial.suggest_categorical('bootstrap', [True])

            use_sample_weights = trial.suggest_categorical('use_sample_weights', [True])

            if use_sample_weights:
                weight_threshold = trial.suggest_float('weight_threshold', 4.0, 5.5)
                small_value_weight = trial.suggest_float('small_value_weight', 1.5, 3.0)
            else:
                weight_threshold = 5.0
                small_value_weight = 2.0

            fold_val_mses = []
            fold_val_r2s = []
            fold_weighted_rmses = []

            for fold_idx in range(len(X_train_folds)):
                X_train = X_train_folds[fold_idx]
                y_train = y_train_folds[fold_idx]
                X_val = X_val_folds[fold_idx]
                y_val = y_val_folds[fold_idx]

                if use_sample_weights:
                    sample_weights = np.ones(len(y_train))
                    small_value_indices = y_train < weight_threshold
                    sample_weights[small_value_indices] = small_value_weight
                    sample_weights = sample_weights / np.sum(sample_weights) * len(sample_weights)
                else:
                    sample_weights = None

                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    bootstrap=bootstrap,
                    random_state=123,
                    n_jobs=-1
                )

                model.fit(X_train, y_train, sample_weight=sample_weights)

                val_preds = model.predict(X_val)
                val_mse = mean_squared_error(y_val, val_preds)
                val_r2 = r2_score(y_val, val_preds)

                def weighted_rmse(y_true, y_pred, threshold=weight_threshold, weight=small_value_weight):
                    errors = (y_true - y_pred) ** 2
                    weights = np.ones_like(y_true)
                    weights[y_true < threshold] = weight
                    return np.sqrt(np.mean(weights * errors))

                val_weighted_rmse = weighted_rmse(y_val, val_preds)

                fold_val_mses.append(val_mse)
                fold_val_r2s.append(val_r2)
                fold_weighted_rmses.append(val_weighted_rmse)

            avg_val_mse = sum(fold_val_mses) / len(fold_val_mses)
            avg_val_r2 = sum(fold_val_r2s) / len(fold_val_r2s)
            avg_weighted_rmse = sum(fold_weighted_rmses) / len(fold_weighted_rmses)

            trial.set_user_attr('fold_mses', fold_val_mses)
            trial.set_user_attr('fold_r2s', fold_val_r2s)
            trial.set_user_attr('fold_weighted_rmses', fold_weighted_rmses)
            trial.set_user_attr('avg_r2', avg_val_r2)
            trial.set_user_attr('avg_weighted_rmse', avg_weighted_rmse)

            return avg_weighted_rmse

        finally:

            release_trial_gpu(gpu_id)
            torch.cuda.empty_cache()

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        log_file = os.path.join(output_dir, 'optimization_trials.csv')

        with open(log_file, 'w') as f:
            f.write("trial_id,max_depth,min_samples_split,min_samples_leaf,max_features,bootstrap,")
            for i in range(len(X_train_folds)):
                f.write(f"mse_fold_{i+1},r2_fold_{i+1},")
            f.write("mean_mse,mean_r2\n")
    else:
        log_file = None

    def logging_callback(study, trial):
        if log_file:
            params = trial.params
            fold_mses = trial.user_attrs.get('fold_mses', [])
            fold_r2s = trial.user_attrs.get('fold_r2s', [])
            avg_mse = trial.value
            avg_r2 = trial.user_attrs.get('avg_r2', 0.0)

            with open(log_file, 'a') as f:
                f.write(f"{trial.number},{params.get('max_depth', 'None')},{params['min_samples_split']},")
                f.write(f"{params['min_samples_leaf']},{params['max_features']},{params['bootstrap']},")

                for i in range(len(X_train_folds)):
                    if i < len(fold_mses) and i < len(fold_r2s):
                        f.write(f"{fold_mses[i]:.6f},{fold_r2s[i]:.6f},")
                    else:
                        f.write("NA,NA,")

                f.write(f"{avg_mse:.6f},{avg_r2:.6f}\n")

    study = optuna.create_study(direction="minimize")
    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=n_jobs,
        callbacks=[logging_callback]
    )

    best_params = study.best_params

    if output_dir:
        with open(os.path.join(output_dir, 'best_hyperparameters.txt'), 'w') as f:
            f.write("Regressor Best Hyperparameters:\n")
            for param_name, param_value in best_params.items():
                f.write(f"{param_name}: {param_value}\n")

    return best_params
