import os
import numpy as np
import optuna
import joblib
import matplotlib.pyplot as plt
import torch
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from train_function import create_scatter_plot
from gpu_utils import get_trial_device, release_trial_gpu

ADABOOST_TUNING_ESTIMATORS = 50
ADABOOST_TRAINING_ESTIMATORS = 50

def train_adaboost_regressor(X_train, y_train, X_test, y_test,
                            hyperparams=None, output_folder=None,
                            n_estimators=None, random_state=123,
                            is_feature_based=False, feature_data=None,
                            stage_name="Regressor", transformer_model=None, device=None):

    if hyperparams is None:
        hyperparams = {
            'max_depth': 3,
            'learning_rate_boost': 0.1,
            'min_samples_split': 5,
            'min_samples_leaf': 3,
            'max_features': 0.7
        }

    if n_estimators is None:
        n_estimators = ADABOOST_TRAINING_ESTIMATORS

    if is_feature_based and feature_data is not None:

        X_train_data = feature_data['train_features']
        y_train_data = feature_data['train_targets']
        X_test_data = feature_data['test_features']
        y_test_data = feature_data['test_targets']

        print(f"使用特征工程的特征训练AdaBoost，特征维度: {X_train_data.shape[1]}")
    else:

        X_train_data = X_train
        y_train_data = y_train
        X_test_data = X_test
        y_test_data = y_test
        print(f"使用原始数据训练AdaBoost，特征维度: {X_train_data.shape[1]}")

    y_mean = np.mean(y_train_data)
    y_std = np.std(y_train_data)
    y_min = np.min(y_train_data)
    y_max = np.max(y_train_data)

    print(f"目标值统计: 均值={y_mean:.2f}, 标准差={y_std:.2f}, 最小值={y_min:.2f}, 最大值={y_max:.2f}")

    use_custom_weights = hyperparams.get('use_custom_weights', False)

    if use_custom_weights:

        threshold = hyperparams.get('weight_threshold', 5.0)
        small_value_weight = hyperparams.get('small_value_weight', 2.0)

        sample_weights = np.ones(len(y_train_data))

        small_value_indices = y_train_data < threshold
        sample_weights[small_value_indices] = small_value_weight

        sample_weights = sample_weights / np.sum(sample_weights) * len(sample_weights)

        print(f"使用自定义样本权重: 小值(<{threshold})权重为{small_value_weight}倍")
    else:
        sample_weights = None

    model = AdaBoostRegressor(
        estimator=DecisionTreeRegressor(
            max_depth=hyperparams.get('max_depth', 3),
            min_samples_split=hyperparams.get('min_samples_split', 5),
            min_samples_leaf=hyperparams.get('min_samples_leaf', 3),
            max_features=hyperparams.get('max_features', 0.7)
        ),
        n_estimators=n_estimators,
        learning_rate=hyperparams.get('learning_rate_boost', 0.1),
        random_state=random_state,
        loss=hyperparams.get('loss_function', 'linear')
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

    if output_folder:
        os.makedirs(output_folder, exist_ok=True)

        model_path = os.path.join(output_folder, "best_regressor_model.pkl")

        model_with_config = {
            'model': model,
            'hyperparams': hyperparams,
            'n_estimators': n_estimators,
            'model_type': 'adaboost'
        }

        joblib.dump(model_with_config, model_path)

        with open(os.path.join(output_folder, 'performance_metrics.txt'), 'w') as f:
            f.write("Performance Metrics:\n")
            f.write(f"Training MSE: {train_mse:.6f}, R²: {train_r2:.6f}, RMSE: {train_rmse:.6f}, MAE: {train_mae:.6f}\n")
            f.write(f"Test MSE: {test_mse:.6f}, R²: {test_r2:.6f}, RMSE: {test_rmse:.6f}, MAE: {test_mae:.6f}\n")

        create_scatter_plot(
            y_train_data, train_preds,
            save_path=os.path.join(output_folder, 'train_scatter.png'),
            pre_computed_r2=train_r2, pre_computed_mse=train_mse,
            pre_computed_rmse=train_rmse, pre_computed_mae=train_mae
        )

        create_scatter_plot(
            y_test_data, test_preds,
            save_path=os.path.join(output_folder, 'test_scatter.png'),
            pre_computed_r2=test_r2, pre_computed_mse=test_mse,
            pre_computed_rmse=test_rmse, pre_computed_mae=test_mae
        )

    return model, metrics

def optimize_adaboost_hyperparameters(X_train_folds, y_train_folds, X_val_folds, y_val_folds,
                                     n_trials=30, n_jobs=1, output_dir=None, is_original_mode=False):

    def objective(trial):

        trial_device, gpu_id = get_trial_device(trial)
        print(f"AdaBoost参数优化 Trial {trial.number} 使用设备: {trial_device}")

        try:

            if is_original_mode:

                max_depth = trial.suggest_int('max_depth', 1, 2)
                learning_rate_boost = trial.suggest_float('learning_rate_boost', 0.001, 0.05, log=True)
                min_samples_split = trial.suggest_int('min_samples_split', 5, 20)
                min_samples_leaf = trial.suggest_int('min_samples_leaf', 3, 15)
                max_features = trial.suggest_float('max_features', 0.3, 0.5)
            else:

                max_depth = trial.suggest_int('max_depth', 1, 4)
                learning_rate_boost = trial.suggest_float('learning_rate_boost', 0.005, 0.1, log=True)
                min_samples_split = trial.suggest_int('min_samples_split', 2, 15)
                min_samples_leaf = trial.suggest_int('min_samples_leaf', 2, 10)
                max_features = trial.suggest_float('max_features', 0.3, 0.8)

            loss_function = trial.suggest_categorical('loss_function', ['linear', 'square', 'exponential'])

            use_custom_weights = trial.suggest_categorical('use_custom_weights', [True])
            weight_threshold = trial.suggest_float('weight_threshold', 4.0, 5.5) if use_custom_weights else 5.0
            small_value_weight = trial.suggest_float('small_value_weight', 1.5, 3.0) if use_custom_weights else 2.0

            n_estimators = ADABOOST_TUNING_ESTIMATORS

            fold_val_mses = []
            fold_val_r2s = []
            fold_weighted_rmses = []

            for fold_idx in range(len(X_train_folds)):
                X_train = X_train_folds[fold_idx]
                y_train = y_train_folds[fold_idx]
                X_val = X_val_folds[fold_idx]
                y_val = y_val_folds[fold_idx]

                if use_custom_weights:
                    sample_weights = np.ones(len(y_train))
                    small_value_indices = y_train < weight_threshold
                    sample_weights[small_value_indices] = small_value_weight
                    sample_weights = sample_weights / np.sum(sample_weights) * len(sample_weights)
                else:
                    sample_weights = None

                model = AdaBoostRegressor(
                    estimator=DecisionTreeRegressor(
                        max_depth=max_depth,
                        min_samples_split=min_samples_split,
                        min_samples_leaf=min_samples_leaf,
                        max_features=max_features
                    ),
                    n_estimators=n_estimators,
                    learning_rate=learning_rate_boost,
                    loss=loss_function,
                    random_state=123
                )

                model.fit(X_train, y_train, sample_weight=sample_weights)

                val_preds = model.predict(X_val)

                def weighted_rmse(y_true, y_pred, threshold=weight_threshold, weight=small_value_weight):
                    errors = (y_true - y_pred) ** 2
                    weights = np.ones_like(y_true)
                    weights[y_true < threshold] = weight
                    return np.sqrt(np.mean(weights * errors))

                val_mse = mean_squared_error(y_val, val_preds)
                val_r2 = r2_score(y_val, val_preds)

                val_weighted_rmse = weighted_rmse(y_val, val_preds)

                fold_val_mses.append(val_mse)
                fold_val_r2s.append(val_r2)
                fold_weighted_rmses.append(val_weighted_rmse)

            avg_weighted_rmse = sum(fold_weighted_rmses) / len(fold_weighted_rmses)
            avg_val_mse = sum(fold_val_mses) / len(fold_val_mses)
            avg_val_r2 = sum(fold_val_r2s) / len(fold_val_r2s)

            trial.set_user_attr('fold_mses', fold_val_mses)
            trial.set_user_attr('fold_r2s', fold_val_r2s)
            trial.set_user_attr('fold_weighted_rmses', fold_weighted_rmses)
            trial.set_user_attr('avg_r2', avg_val_r2)
            trial.set_user_attr('avg_weighted_rmse', avg_weighted_rmse)

            return avg_weighted_rmse

        finally:

            release_trial_gpu(gpu_id)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        log_file = os.path.join(output_dir, 'optimization_trials.csv')

        with open(log_file, 'w') as f:
            f.write("trial_id,max_depth,learning_rate_boost,min_samples_split,min_samples_leaf,max_features,")
            for i in range(len(X_train_folds)):
                f.write(f"mse_fold_{i+1},r2_fold_{i+1},weighted_rmse_fold_{i+1},")
            f.write("mean_mse,mean_r2,mean_weighted_rmse\n")
    else:
        log_file = None

    def logging_callback(study, trial):
        if log_file:
            params = trial.params
            fold_mses = trial.user_attrs.get('fold_mses', [])
            fold_r2s = trial.user_attrs.get('fold_r2s', [])
            fold_weighted_rmses = trial.user_attrs.get('fold_weighted_rmses', [])
            avg_mse = trial.value
            avg_r2 = trial.user_attrs.get('avg_r2', 0.0)
            avg_weighted_rmse = trial.user_attrs.get('avg_weighted_rmse', 0.0)

            with open(log_file, 'a') as f:
                f.write(f"{trial.number},{params['max_depth']},{params['learning_rate_boost']:.6f},")
                f.write(f"{params['min_samples_split']},{params['min_samples_leaf']},{params['max_features']:.6f},")

                for i in range(len(X_train_folds)):
                    if i < len(fold_mses) and i < len(fold_r2s) and i < len(fold_weighted_rmses):
                        f.write(f"{fold_mses[i]:.6f},{fold_r2s[i]:.6f},{fold_weighted_rmses[i]:.6f},")
                    else:
                        f.write("NA,NA,NA,")

                f.write(f"{avg_mse:.6f},{avg_r2:.6f},{avg_weighted_rmse:.6f}\n")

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

def optimize_adaboost_estimator_count(X_train, y_train, X_val, y_val, hyperparams,
                                    min_estimators=10, max_estimators=100, steps=10):

    performance_data = []

    num_candidates = min(15, max(6, int((max_estimators - min_estimators) / 10)))

    if max_estimators > min_estimators:
        estimator_counts = np.linspace(
            start=min_estimators,
            stop=max_estimators,
            num=num_candidates,
            dtype=int
        )
    else:

        estimator_counts = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=int)
        estimator_counts = estimator_counts[estimator_counts <= max_estimators]

    estimator_counts = np.unique(estimator_counts)

    print(f"Testing {len(estimator_counts)} different estimator counts: {estimator_counts}")

    max_depth = hyperparams.get('max_depth', 3)
    learning_rate = hyperparams.get('learning_rate_boost', 0.1)
    min_samples_split = hyperparams.get('min_samples_split', 5)
    min_samples_leaf = hyperparams.get('min_samples_leaf', 3)
    max_features = hyperparams.get('max_features', 0.7)

    for n_estimators in estimator_counts:

        model = AdaBoostRegressor(
            estimator=DecisionTreeRegressor(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features
            ),
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=123
        )

        model.fit(X_train, y_train)

        val_preds = model.predict(X_val)
        val_r2 = r2_score(y_val, val_preds)
        val_mse = mean_squared_error(y_val, val_preds)

        performance_data.append((n_estimators, val_r2, val_mse))
        print(f"  Estimators: {n_estimators}, Validation R²: {val_r2:.6f}, MSE: {val_mse:.6f}")

    best_n_estimators = max(performance_data, key=lambda x: x[1])[0]
    print(f"Best estimator count: {best_n_estimators}")

    return best_n_estimators, performance_data
