import os
import numpy as np
import optuna
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.svm import SVR
import torch
from gpu_utils import get_trial_device, release_trial_gpu
import concurrent.futures

def train_svr_regressor(X_train, y_train, X_test, y_test,
                      hyperparams=None, output_folder=None,
                      n_estimators=None, random_state=123,
                      is_feature_based=False, feature_data=None,
                      stage_name="Regressor", transformer_model=None, device=None):

    if hyperparams is None:
        hyperparams = {
            'kernel': 'rbf',
            'C': 1.0,
            'epsilon': 0.1,
            'gamma': 'scale'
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

    max_train_samples = 2000
    if len(X_train_data) > max_train_samples:
        print(f"SVR训练: 数据集过大，进行随机抽样 {len(X_train_data)} -> {max_train_samples}")
        idx = np.random.choice(len(X_train_data), max_train_samples, replace=False)
        X_train_sampled = X_train_data[idx]
        y_train_sampled = y_train_data[idx]
    else:
        X_train_sampled = X_train_data
        y_train_sampled = y_train_data

    model = SVR(
        kernel=hyperparams.get('kernel', 'rbf'),
        C=hyperparams.get('C', 1.0),
        epsilon=hyperparams.get('epsilon', 0.1),
        gamma=hyperparams.get('gamma', 'scale'),
        cache_size=2000,
        verbose=False,
        max_iter=10000
    )

    print(f"训练SVR模型: 样本数={len(X_train_sampled)}, 特征数={X_train_sampled.shape[1]}")
    try:

        import signal

        class TimeoutException(Exception):
            pass

        def timeout_handler(signum, frame):
            raise TimeoutException("SVR训练超时")

        timeout_seconds = 60

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout_seconds)

        try:
            model.fit(X_train_sampled, y_train_sampled)
            signal.alarm(0)
        except TimeoutException:
            print(f"警告: SVR训练超时（{timeout_seconds}秒）。尝试使用线性核代替。")

            model = SVR(
                kernel='linear',
                C=hyperparams.get('C', 1.0),
                epsilon=hyperparams.get('epsilon', 0.1),
                cache_size=2000,
                verbose=False,
                max_iter=5000
            )
            model.fit(X_train_sampled, y_train_sampled)
    except Exception as e:
        print(f"SVR训练失败: {str(e)}. 回退到线性核.")

        model = SVR(
            kernel='linear',
            C=1.0,
            epsilon=0.1,
            cache_size=2000,
            verbose=False,
            max_iter=5000
        )
        model.fit(X_train_sampled, y_train_sampled)

    train_preds = model.predict(X_train_data)
    test_preds = model.predict(X_test_data)

    train_mse = mean_squared_error(y_train_data, train_preds)
    train_r2 = r2_score(y_train_data, train_preds)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(y_train_data, train_preds)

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
            'model_type': 'svr'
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

    return model_with_config, metrics

def optimize_svr_hyperparameters(X_train_folds, y_train_folds, X_val_folds, y_val_folds,
                               n_trials=30, n_estimators=None, n_jobs=1, output_dir=None, is_original_mode=False):

    def objective(trial):

        trial_device, gpu_id = get_trial_device(trial)
        print(f"SVR参数优化 Trial {trial.number} 使用设备: {trial_device}")

        try:

            if is_original_mode:

                kernel = trial.suggest_categorical('kernel', ['linear', 'rbf'])
                C = trial.suggest_float('C', 0.5, 5.0, log=True)
                epsilon = trial.suggest_float('epsilon', 0.05, 0.2)

                gamma = trial.suggest_categorical('gamma', ['scale']) if kernel == 'rbf' else 'scale'
            else:

                kernel = trial.suggest_categorical('kernel', ['linear', 'rbf', 'poly'])
                C = trial.suggest_float('C', 0.1, 10.0, log=True)
                epsilon = trial.suggest_float('epsilon', 0.01, 0.5)

                if kernel == 'rbf':
                    gamma = trial.suggest_categorical('gamma', ['scale', 'auto'])
                elif kernel == 'poly':
                    gamma = trial.suggest_categorical('gamma', ['scale'])
                    degree = trial.suggest_int('degree', 2, 3)
                else:
                    gamma = 'scale'

            use_quantile = trial.suggest_categorical('use_quantile', [False])
            if use_quantile:
                quantile = trial.suggest_float('quantile', 0.1, 0.4)

            fold_val_mses = []
            fold_val_r2s = []
            fold_weighted_rmses = []

            for fold_idx in range(len(X_train_folds)):
                X_train = X_train_folds[fold_idx]
                y_train = y_train_folds[fold_idx]
                X_val = X_val_folds[fold_idx]
                y_val = y_val_folds[fold_idx]

                def fit_and_predict_fold():

                    if kernel == 'poly':
                        model = SVR(
                            kernel=kernel,
                            C=C,
                            epsilon=epsilon,
                            gamma=gamma,
                            degree=degree,
                            cache_size=2000,
                            max_iter=10000
                        )
                    else:
                        model = SVR(
                            kernel=kernel,
                            C=C,
                            epsilon=epsilon,
                            gamma=gamma,
                            cache_size=2000,
                            max_iter=10000
                        )

                    max_train_samples = 2000
                    if len(X_train) > max_train_samples:
                        idx = np.random.choice(len(X_train), max_train_samples, replace=False)
                        X_train_sample = X_train[idx]
                        y_train_sample = y_train[idx]
                    else:
                        X_train_sample = X_train
                        y_train_sample = y_train

                    model.fit(X_train_sample, y_train_sample)

                    val_preds = model.predict(X_val)

                    val_mse = mean_squared_error(y_val, val_preds)
                    val_r2 = r2_score(y_val, val_preds)

                    def weighted_rmse(y_true, y_pred, threshold=5.0, weight=2.0):
                        errors = (y_true - y_pred) ** 2
                        weights = np.ones_like(y_true)
                        weights[y_true < threshold] = weight
                        return np.sqrt(np.mean(weights * errors))

                    val_weighted_rmse = weighted_rmse(y_val, val_preds)

                    return val_mse, val_r2, val_weighted_rmse

                timeout = 60

                try:
                    with concurrent.futures.ThreadPoolExecutor() as executor:

                        future = executor.submit(fit_and_predict_fold)
                        try:
                            val_mse, val_r2, val_weighted_rmse = future.result(timeout=timeout)

                            fold_val_mses.append(val_mse)
                            fold_val_r2s.append(val_r2)
                            fold_weighted_rmses.append(val_weighted_rmse)
                        except concurrent.futures.TimeoutError:
                            print(f"警告: SVR训练在fold {fold_idx+1}超时（超过{timeout}秒）。")
                            print(f"参数: kernel={kernel}, C={C}, epsilon={epsilon}, gamma={gamma}")

                            fold_val_mses.append(float('inf'))
                            fold_val_r2s.append(-float('inf'))
                            fold_weighted_rmses.append(float('inf'))

                            future.cancel()
                except Exception as e:
                    print(f"警告: 在fold {fold_idx+1}执行SVR时发生错误: {e}")

                    fold_val_mses.append(float('inf'))
                    fold_val_r2s.append(-float('inf'))
                    fold_weighted_rmses.append(float('inf'))

            if all(mse == float('inf') for mse in fold_val_mses):
                avg_weighted_rmse = float('inf')
                avg_val_mse = float('inf')
                avg_val_r2 = -float('inf')
            else:

                valid_mses = [mse for mse in fold_val_mses if mse != float('inf')]
                valid_r2s = [r2 for r2 in fold_val_r2s if r2 != -float('inf')]
                valid_rmses = [rmse for rmse in fold_weighted_rmses if rmse != float('inf')]

                avg_val_mse = sum(valid_mses) / len(valid_mses) if valid_mses else float('inf')
                avg_val_r2 = sum(valid_r2s) / len(valid_r2s) if valid_r2s else -float('inf')
                avg_weighted_rmse = sum(valid_rmses) / len(valid_rmses) if valid_rmses else float('inf')

            trial.set_user_attr('fold_mses', fold_val_mses)
            trial.set_user_attr('fold_r2s', fold_val_r2s)
            trial.set_user_attr('fold_weighted_rmses', fold_weighted_rmses)
            trial.set_user_attr('avg_r2', avg_val_r2)
            trial.set_user_attr('avg_weighted_rmse', avg_weighted_rmse)

            return avg_weighted_rmse

        finally:

            release_trial_gpu(gpu_id)
            torch.cuda.empty_cache()

    optuna_timeout = n_trials * 90

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        log_file = os.path.join(output_dir, 'optimization_trials.csv')

        with open(log_file, 'w') as f:
            f.write("trial_id,kernel,C,epsilon,gamma,degree,")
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
                f.write(f"{trial.number},{params['kernel']},{params['C']:.6f},{params['epsilon']:.6f},")

                if 'gamma' in params:
                    f.write(f"{params['gamma']},")
                else:
                    f.write("NA,")

                if 'degree' in params:
                    f.write(f"{params['degree']},")
                else:
                    f.write("NA,")

                for i in range(len(X_train_folds)):
                    if i < len(fold_mses) and i < len(fold_r2s):
                        f.write(f"{fold_mses[i]:.6f},{fold_r2s[i]:.6f},")
                    else:
                        f.write("NA,NA,")

                f.write(f"{avg_mse:.6f},{avg_r2:.6f}\n")

    study = optuna.create_study(direction="minimize")
    try:
        study.optimize(
            objective,
            n_trials=n_trials,
            n_jobs=n_jobs,
            callbacks=[logging_callback],
            timeout=optuna_timeout
        )
    except Exception as e:
        print(f"SVR超参数优化过程中发生异常: {e}")

        if len(study.trials) == 0:
            print("没有完成任何优化尝试，将使用默认SVR参数")
            best_params = {
                'kernel': 'rbf',
                'C': 1.0,
                'epsilon': 0.1,
                'gamma': 'scale',
                'use_quantile': False
            }

            if output_dir:
                with open(os.path.join(output_dir, 'best_hyperparameters.txt'), 'w') as f:
                    f.write("Regressor Best Hyperparameters (Default due to optimization failure):\n")
                    for param_name, param_value in best_params.items():
                        f.write(f"{param_name}: {param_value}\n")

            return best_params

    if study.best_params:
        best_params = study.best_params
    else:

        print("没有找到有效的SVR参数组合，将使用默认参数")
        best_params = {
            'kernel': 'rbf',
            'C': 1.0,
            'epsilon': 0.1,
            'gamma': 'scale',
            'use_quantile': False
        }

    if output_dir:
        with open(os.path.join(output_dir, 'best_hyperparameters.txt'), 'w') as f:
            f.write("Regressor Best Hyperparameters:\n")
            for param_name, param_value in best_params.items():
                f.write(f"{param_name}: {param_value}\n")

    return best_params
