import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_thirdStage import train_regressor_stage

def train_multiple_regressors(
        feature_model, features_data, X_train, y_train, X_test, y_test,
        device, method_outputfolder, inner_splits,
        regressor_types=['adaboost', 'randomforest', 'xgboost', 'svr', 'pls'],
        n_trials=30, n_jobs=1, wavelengths=None):

    if features_data is None:
        print("Error: No feature data available")
        return {}, {}

    X_train_features = features_data['train_features']
    y_train_features = features_data['train_targets']
    X_test_features = features_data['test_features']
    y_test_features = features_data['test_targets']

    trained_models = {}
    performance_metrics = {}

    for regressor_type in regressor_types:
        print(f"\nStarting training for {regressor_type.upper()} regressor...")

        regressor_folder = os.path.join(method_outputfolder, f"{regressor_type.capitalize()}")
        os.makedirs(regressor_folder, exist_ok=True)

        try:

            model, best_params, train_mse, train_r2, train_rmse, train_mae, test_mse, test_r2, test_rmse, test_mae, model_list, feature_mode_results = train_regressor_stage(
                device=device,
                method_outputfolder=regressor_folder,
                regressor_type=regressor_type,
                n_trials=n_trials,
                inner_splits=inner_splits,
                n_jobs=n_jobs,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                features_data=features_data,
                transformer_model=feature_model,
                wavelengths=wavelengths
            )

            trained_models[regressor_type] = model
            performance_metrics[regressor_type] = {
                'train_mse': train_mse,
                'train_r2': train_r2,
                'train_rmse': train_rmse,
                'train_mae': train_mae,
                'test_mse': test_mse,
                'test_r2': test_r2,
                'test_rmse': test_rmse,
                'test_mae': test_mae
            }

            print(f"{regressor_type.capitalize()} Regressor - Test R²: {test_r2:.6f}, MSE: {test_mse:.6f}")

        except Exception as e:
            print(f"Error training {regressor_type} regressor: {e}")
            import traceback
            traceback.print_exc()

    return trained_models, performance_metrics
