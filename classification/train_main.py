import torch
import argparse
import pandas as pd
import numpy as np
import os
import gc
import sys
import multiprocessing
import optuna
import warnings
import json
from functools import partial
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from models import get_model
from data_utils import (
    prepare_dataset, create_nested_cv_splits, prepare_nested_cv_data,
    load_data_from_csv
)
from train_utils import (
    get_criterion, get_optimizer, get_scheduler, train_model, optimize_hyperparameters,
    plot_training_metrics, plot_learning_rate_history, create_output_directory,
    freeze_layers, create_curriculum_dataloaders, train_curriculum_model, plot_curriculum_training_metrics
)
from eval_utils import (
    evaluate_and_save, plot_confusion_matrix_from_txt, save_confusion_matrix_to_txt,
    plot_nested_cv_accuracy, plot_nested_cv_metrics, plot_nested_cv_confusion_matrix,
    generate_nested_cv_summary_report
)

warnings.filterwarnings('ignore')

def parse_arguments():
    parser = argparse.ArgumentParser(description='分类模型训练主程序 - 嵌套交叉验证版')

    parser.add_argument('--input_file', type=str, default="data/classification_data.csv",
                        help='输入数据文件路径，CSV(.csv)格式')
    parser.add_argument('--output_dir', type=str, default="results/classification/",
                        help='输出结果保存路径')
    parser.add_argument('--time', type=str, default=None, nargs='+',
                        help='需要筛选的时间，可以是"all"、"None"、空值或者任意整数')
    parser.add_argument('--seed', type=int, default=42, help='random seed')

    parser.add_argument('--gpu', type=str, default='1',
                        help='指定要使用的GPU ID (例如: "0"表示使用第一张GPU, "0,1"表示使用前两张GPU)')
    parser.add_argument('--cpu', action='store_true',
                        help='强制使用CPU进行训练，即使有可用的GPU')

    parser.add_argument('--wavelength_filter', action='store_true',
                        help='是否启用波长过滤')
    parser.add_argument('--min_wavelength', type=float, default=400,
                        help='最小波长值(nm)，默认为400')
    parser.add_argument('--max_wavelength', type=float, default=950,
                        help='最大波长值(nm)，默认为950')

    parser.add_argument('--preproc_method', type=str, nargs='+', default=['SNV', 'MSC', 'SG'],
                       help='光谱预处理方法: None(不处理), SNV(标准正态变量变换), MSC(乘法散射校正), SG(Savitzky-Golay滤波)。可指定多个方法，如 --preproc_method SNV MSC SG')
    parser.add_argument('--sg_window', type=int, default=15,
                       help='SG滤波的窗口长度，必须为奇数，默认为15')
    parser.add_argument('--sg_polyorder', type=int, default=3,
                       help='SG滤波的多项式阶数，默认为3')
    parser.add_argument('--sg_deriv', type=int, default=0,
                       help='SG滤波的导数阶数，默认为0(不求导)')

    parser.add_argument('--model', type=str, nargs='+', default=['transformer', 'bilstm', 'cnn'],
                        choices=['transformer', 'bilstm', 'cnn'],
                        help='要使用的模型类型，可指定多个模型，如 --model transformer bilstm cnn')

    parser.add_argument('--optim_trials', type=int, default=10,
                        help='超参数优化的尝试次数')
    parser.add_argument('--optim_epochs', type=int, default=80,
                        help='超参数优化过程中每次尝试的训练轮数')

    parser.add_argument('--lr', type=float, default=4e-4, help='初始学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减系数，会被超参数优化覆盖')
    parser.add_argument('--batch_size', type=int, default=2048, help='批量大小')
    parser.add_argument('--label_smoothing', type=float, default=0.01, help='标签平滑参数，会被超参数优化覆盖')

    parser.add_argument('--eta_min', type=float, default=1e-5,
                       help='预热加余弦退火调度器的最小学习率')
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                       help='预热期比例，默认为总轮数的10%')
    parser.add_argument('--max_grad_norm', type=float, default=5.0,
                       help='梯度裁剪的最大范数')

    parser.add_argument('--outer_folds', type=int, default=5, help='外层交叉验证折数')
    parser.add_argument('--inner_folds', type=int, default=3, help='内层交叉验证折数')

    parser.add_argument('--hard_sample_threshold', type=int, default=2,
                       help='时间标签小于或等于此阈值的样本将被视为困难样本，默认为2')

    parser.add_argument('--epochs', type=int, default=200, help='训练的总epoch数')
    parser.add_argument('--n_jobs', type=int, default=1, help='Optuna并行搜索作业数')
    parser.add_argument('--num_workers', type=int, default=32,
                       help='数据加载器使用的工作线程数')

    return parser.parse_args()

def main():
    args = parse_arguments()

    if not args.cpu and args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        print(f"已设置CUDA_VISIBLE_DEVICES={args.gpu}")

    if args.cpu:
        device = torch.device("cpu")
        print(f"强制使用CPU进行训练")
    else:
        if torch.cuda.is_available():

            available_gpus = torch.cuda.device_count()
            print(f"系统检测到 {available_gpus} 个可用GPU")

            if available_gpus == 0:
                print("警告: 未检测到可用的GPU，将使用CPU进行训练")
                device = torch.device("cpu")
            else:
                try:

                    gpu_id = 0
                    torch.cuda.set_device(gpu_id)
                    device = torch.device(f"cuda:{gpu_id}")

                    gpu_name = torch.cuda.get_device_name(gpu_id)
                    gpu_mem = round(torch.cuda.get_device_properties(gpu_id).total_memory / (1024**3), 2)

                    original_gpu_id = args.gpu.split(',')[0]
                    print(f"使用GPU: {gpu_name} (物理设备ID: {original_gpu_id}, 内存: {gpu_mem}GB)")
                    print(f"CUDA版本: {torch.version.cuda}")

                except Exception as e:
                    print(f"GPU初始化出错: {e}")
                    print("尝试使用默认GPU 0")

                    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
                    torch.cuda.set_device(0)
                    device = torch.device("cuda:0")
                    gpu_name = torch.cuda.get_device_name(0)
                    gpu_mem = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
                    print(f"使用GPU: {gpu_name} (内存: {gpu_mem}GB)")
        else:
            device = torch.device("cpu")
            print("警告: 未检测到可用的GPU，将使用CPU进行训练")

    if device.type == 'cuda':
        print("启用CUDA优化设置")
        torch.backends.cudnn.benchmark = True

        torch.set_float32_matmul_precision('high')

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"嵌套交叉验证执行: 外层折数={args.outer_folds}, 内层折数={args.inner_folds}")

    if args.time is None:
        hours_to_select = []
    elif len(args.time) == 1 and args.time[0].lower() in ["none", "all"]:
        hours_to_select = []
    elif all(t.isdigit() for t in args.time):
        hours_to_select = [int(t) for t in args.time]
    else:
        raise ValueError("无效的输入，请输入 'all'、'None' 或整数")

    if hours_to_select:
        hours_str = "_".join(map(str, hours_to_select))
    else:
        hours_str = "all"

    print(f"Processing time: {hours_to_select}")

    sheet_names = ["default"]

    wavelength_range = None
    if args.wavelength_filter:
        wavelength_range = (args.min_wavelength, args.max_wavelength)
        print(f"启用波长过滤，范围: {args.min_wavelength} - {args.max_wavelength} nm")

    valid_preproc_methods = ['None', 'SNV', 'MSC', 'SG']
    preproc_methods = []
    for method in args.preproc_method:
        if method not in valid_preproc_methods:
            print(f"警告: 无效的预处理方法 '{method}'，将被忽略")
        else:
            preproc_methods.append(method)

    if not preproc_methods:
        preproc_methods = ['None']

    print(f"将训练以下模型: {', '.join(args.model)}")

    run_name = f"multi_models_{hours_str}" if len(args.model) > 1 else f"{args.model[0]}_{hours_str}"
    base_output_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(base_output_dir, exist_ok=True)

    with open(os.path.join(base_output_dir, "run_params.json"), "w") as f:
        json.dump(vars(args), f, indent=4)

    all_models_summary = []

    for current_model in args.model:
        print(f"\n{'='*80}")
        print(f"开始训练模型: {current_model}")
        print(f"{'='*80}")

        model_dir = os.path.join(base_output_dir, current_model)
        os.makedirs(model_dir, exist_ok=True)

        summary_results = []

        for preproc_method in preproc_methods:
            print(f"\n{'-'*60}")
            print(f"开始处理预处理方法: {preproc_method} (模型: {current_model})")
            print(f"{'-'*60}")

            current_preproc = None if preproc_method == 'None' else preproc_method
            preproc_kwargs = {}

            if current_preproc == 'SG':
                preproc_kwargs = {
                    'window_length': args.sg_window,
                    'polyorder': args.sg_polyorder,
                    'deriv': args.sg_deriv
                }
                print(f"使用SG滤波预处理，窗口长度: {args.sg_window}，多项式阶数: {args.sg_polyorder}，导数阶数: {args.sg_deriv}")
            elif current_preproc:
                print(f"使用 {current_preproc} 预处理")
            else:
                print("不使用预处理")

            preproc_dir = os.path.join(model_dir, preproc_method)
            os.makedirs(preproc_dir, exist_ok=True)

            sheet = sheet_names[0]
            print(f"\n开始处理数据集 (模型: {current_model}, 预处理方法: {preproc_method})...")

            print(f"加载数据，波长过滤: {wavelength_range}，预处理方法: {current_preproc}")
            try:

                spectra_data, labels, wavelengths, time_labels, sample_ids, original_data = load_data_from_csv(
                    args.input_file,
                    hours=hours_to_select,
                    wavelength_range=wavelength_range,
                    preproc_method=current_preproc,
                    hard_sample_threshold=args.hard_sample_threshold,
                    **preproc_kwargs
                )
                print(f"加载完成，数据形状: {spectra_data.shape}，标签数量: {len(labels)}")
            except Exception as e:
                print(f"处理数据集时出错: {e}")
                continue

            dataset, unique_labels, label_to_idx = prepare_dataset(
                spectra_data,
                labels,
                time_labels,
                preproc_dir,
                hard_sample_threshold=args.hard_sample_threshold,
                sample_ids=sample_ids,
                wavelengths=wavelengths,
                original_data=original_data
            )
            print(f"类别数量: {len(unique_labels)}，类别: {unique_labels}")

            outer_splits, inner_splits_dict = create_nested_cv_splits(
                dataset, n_outer_splits=args.outer_folds, n_inner_splits=args.inner_folds,
                test_size=0.1, seed=args.seed
            )

            outer_fold_results = {
                'train_accuracy': [],
                'test_accuracy': [],
                'test_precision': [],
                'test_recall': [],
                'test_f1': [],
                'test_roc_auc': [],
                'test_pr_auc': []
            }

            total_cm = np.zeros((len(unique_labels), len(unique_labels)), dtype=int)

            for outer_fold_idx in range(args.outer_folds):
                print(f"\n=== 外层折 {outer_fold_idx+1}/{args.outer_folds} ===")

                outer_fold_dir = os.path.join(preproc_dir, f"fold_{outer_fold_idx+1}")
                os.makedirs(outer_fold_dir, exist_ok=True)

                best_params = optimize_hyperparameters(
                    current_model, dataset, outer_fold_idx, inner_splits_dict, outer_splits,
                    device, n_trials=args.optim_trials, batch_size=args.batch_size,
                    num_workers=args.num_workers, seed=args.seed, args=args,
                    optim_epochs=args.optim_epochs
                )

                with open(os.path.join(outer_fold_dir, "best_params.txt"), "w") as f:
                    for key, value in best_params.items():
                        f.write(f"{key}: {value}\n")

                train_loader, _, test_loader, train_indices, _, test_indices = prepare_nested_cv_data(
                    dataset, outer_fold_idx, None, outer_splits, inner_splits_dict,
                    args.batch_size, args.num_workers
                )

                input_size = dataset.data.shape[1]
                num_classes = len(unique_labels)

                if current_model == 'transformer':
                    model_kwargs = {
                        'input_dim': input_size,
                        'num_classes': num_classes,
                        'd_model': best_params.get('d_model', 256),
                        'nhead': best_params.get('nhead', 4),
                        'num_layers': best_params.get('num_layers', 4),
                        'dim_feedforward': best_params.get('dim_feedforward', 512),
                        'dropout': best_params.get('dropout', 0.1),
                        'activation': best_params.get('activation', 'relu')
                    }
                elif current_model == 'bilstm':
                    model_kwargs = {
                        'input_size': input_size,
                        'num_classes': num_classes,
                        'hidden_size': best_params.get('hidden_size', 128),
                        'num_layers': best_params.get('num_layers', 2),
                        'fc_units': [
                            best_params.get('fc_units_0', 256),
                            best_params.get('fc_units_1', 128)
                        ],
                        'dropout_rate': best_params.get('dropout', 0.3)
                    }
                elif current_model == 'cnn':
                    model_kwargs = {
                        'input_size': input_size,
                        'num_classes': num_classes,
                        'conv_channels': [
                            best_params.get('conv_channels_0', 64),
                            best_params.get('conv_channels_1', 128),
                            best_params.get('conv_channels_2', 256)
                        ],
                        'fc_units': [
                            best_params.get('fc_units_0', 256),
                            best_params.get('fc_units_1', 128)
                        ],
                        'kernel_sizes': [
                            best_params.get('kernel_size_0', 3),
                            best_params.get('kernel_size_1', 3),
                            best_params.get('kernel_size_2', 3)
                        ],
                        'dropout_rate': best_params.get('dropout', 0.3)
                    }

                model = get_model(current_model, **model_kwargs).to(device)
                criterion = get_criterion(label_smoothing=best_params.get('label_smoothing', args.label_smoothing))
                optimizer = get_optimizer(
                    model,
                    lr=best_params.get('lr', args.lr),
                    weight_decay=best_params.get('weight_decay', args.weight_decay)
                )
                scheduler = get_scheduler(
                    optimizer, scheduler_type='warmup_cosine',
                    total_epochs=args.epochs,
                    warmup_ratio=args.warmup_ratio,
                    min_lr=args.eta_min
                )

                if hasattr(dataset, 'time_labels'):
                    current_time_labels = dataset.time_labels

                    hard_sample_count = sum(1 for t in current_time_labels if t <= args.hard_sample_threshold)
                    print(f"检测到 {hard_sample_count} 个困难样本（时间标签小于或等于{args.hard_sample_threshold}）")

                    if hard_sample_count > 0:
                        print(f"将使用课程学习策略")

                        model_info = {
                            'model_type': current_model,
                            'input_size': input_size,
                            'num_classes': num_classes,
                            'model_kwargs': model_kwargs,
                            'label_to_idx': label_to_idx,
                            'fold': outer_fold_idx + 1,
                            'params': best_params,
                            'hard_sample_threshold': args.hard_sample_threshold
                        }

                        metrics_history, lr_history = train_curriculum_model(
                            model, dataset, current_time_labels, criterion, optimizer, device, scheduler,
                            args.epochs, batch_size=args.batch_size, num_workers=args.num_workers,
                            max_grad_norm=args.max_grad_norm,
                            phase1_ratio=0.3,
                            phase3_ratio=0.4,
                            output_dir=outer_fold_dir,
                            model_info=model_info,
                            test_loader=test_loader,
                            unique_labels=unique_labels,
                            verbose=True
                        )

                        plot_curriculum_training_metrics(metrics_history, outer_fold_dir)
                        plot_learning_rate_history(lr_history, outer_fold_dir)

                        final_indices = [i for i, phase in enumerate(metrics_history['phase']) if phase == max(metrics_history['phase'])]
                        train_loss = metrics_history['train_loss'][final_indices[-1]] if final_indices else 0
                        train_acc = metrics_history['train_acc'][final_indices[-1]] if final_indices else 0

                    else:
                        print("未检测到困难样本，将使用标准训练流程")

                        train_loss, train_acc, _, metrics_history, lr_history, _, _ = train_model(
                            model, train_loader, criterion, optimizer, device, scheduler,
                            args.epochs, max_grad_norm=args.max_grad_norm,
                            early_stopping_patience=20
                        )

                        plot_training_metrics(metrics_history, outer_fold_dir)
                        plot_learning_rate_history(lr_history, outer_fold_dir)
                else:
                    print("数据集中未找到时间标签信息，将使用标准训练流程")

                    train_loss, train_acc, _, metrics_history, lr_history, _, _ = train_model(
                        model, train_loader, criterion, optimizer, device, scheduler,
                        args.epochs, max_grad_norm=args.max_grad_norm,
                        early_stopping_patience=20
                    )

                    plot_training_metrics(metrics_history, outer_fold_dir)
                    plot_learning_rate_history(lr_history, outer_fold_dir)

                print(f"\n保存Fold {outer_fold_idx+1}的数据集分割...")
                from data_utils import save_split_data_to_csv
                save_split_data_to_csv(dataset, train_indices, "train", outer_fold_dir, wavelengths)
                save_split_data_to_csv(dataset, test_indices, "test", outer_fold_dir, wavelengths)

                train_metrics = evaluate_and_save(model, train_loader, criterion, device, unique_labels, outer_fold_dir, "train")
                test_metrics = evaluate_and_save(model, test_loader, criterion, device, unique_labels, outer_fold_dir, "test")

                print(f"\n按天数分组评估Fold {outer_fold_idx+1}...")
                from eval_utils import evaluate_by_time_groups
                train_time_metrics = evaluate_by_time_groups(
                    model, train_loader, dataset, train_indices, device,
                    unique_labels, outer_fold_dir, "train"
                )
                test_time_metrics = evaluate_by_time_groups(
                    model, test_loader, dataset, test_indices, device,
                    unique_labels, outer_fold_dir, "test"
                )

                total_cm += test_metrics['confusion_matrix']

                outer_fold_results['train_accuracy'].append(train_metrics['accuracy'])
                outer_fold_results['test_accuracy'].append(test_metrics['accuracy'])
                outer_fold_results['test_precision'].append(test_metrics['precision_macro'])
                outer_fold_results['test_recall'].append(test_metrics['recall_macro'])
                outer_fold_results['test_f1'].append(test_metrics['f1_macro'])
                outer_fold_results['test_roc_auc'].append(test_metrics['roc_auc_macro'])
                outer_fold_results['test_pr_auc'].append(test_metrics['pr_auc_macro'])

                model_save_path = os.path.join(outer_fold_dir, "model.pth")
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'fold': outer_fold_idx + 1,
                    'params': best_params,
                    'model_type': current_model,
                    'input_size': input_size,
                    'num_classes': num_classes,
                    'model_kwargs': model_kwargs,
                    'label_to_idx': label_to_idx
                }, model_save_path)

                del model, optimizer, scheduler, criterion, train_loader, test_loader
                torch.cuda.empty_cache()
                gc.collect()

            save_confusion_matrix_to_txt(total_cm, unique_labels, os.path.join(preproc_dir, "total_confusion_matrix.txt"))
            plot_nested_cv_confusion_matrix(
                total_cm, unique_labels,
                os.path.join(preproc_dir, "total_confusion_matrix.png"),
                title=f"{sheet} ({preproc_method}) Total Confusion Matrix (All {args.outer_folds} folds)"
            )

            train_acc_mean = np.mean(outer_fold_results['train_accuracy'])
            train_acc_std = np.std(outer_fold_results['train_accuracy'])
            test_acc_mean = np.mean(outer_fold_results['test_accuracy'])
            test_acc_std = np.std(outer_fold_results['test_accuracy'])
            test_prec_mean = np.mean(outer_fold_results['test_precision'])
            test_prec_std = np.std(outer_fold_results['test_precision'])
            test_rec_mean = np.mean(outer_fold_results['test_recall'])
            test_rec_std = np.std(outer_fold_results['test_recall'])
            test_f1_mean = np.mean(outer_fold_results['test_f1'])
            test_f1_std = np.std(outer_fold_results['test_f1'])
            test_roc_auc_mean = np.mean(outer_fold_results['test_roc_auc'])
            test_roc_auc_std = np.std(outer_fold_results['test_roc_auc'])
            test_pr_auc_mean = np.mean(outer_fold_results['test_pr_auc'])
            test_pr_auc_std = np.std(outer_fold_results['test_pr_auc'])

            summary_results.append({
                'Sheet': sheet,
                'Preprocessing': preproc_method,
                'Train_Accuracy': f"{train_acc_mean:.4f} ± {train_acc_std:.4f}",
                'Test_Accuracy': f"{test_acc_mean:.4f} ± {test_acc_std:.4f}",
                'Test_Precision': f"{test_prec_mean:.4f} ± {test_prec_std:.4f}",
                'Test_Recall': f"{test_rec_mean:.4f} ± {test_rec_std:.4f}",
                'Test_F1': f"{test_f1_mean:.4f} ± {test_f1_std:.4f}",
                'Test_ROC_AUC': f"{test_roc_auc_mean:.4f} ± {test_roc_auc_std:.4f}",
                'Test_PR_AUC': f"{test_pr_auc_mean:.4f} ± {test_pr_auc_std:.4f}",
                'Numeric_Test_Accuracy': test_acc_mean,
                'Numeric_Test_F1': test_f1_mean,
                'Numeric_Test_ROC_AUC': test_roc_auc_mean,
                'Numeric_Test_PR_AUC': test_pr_auc_mean
            })

            with open(os.path.join(preproc_dir, "nested_cv_summary.txt"), "w") as f:
                f.write(f"{sheet} Cross-Validation Results Summary (Preprocessing: {preproc_method}, Outer Folds: {args.outer_folds})\n\n")

                f.write(f"Training Accuracy: {train_acc_mean:.4f} ± {train_acc_std:.4f}\n")

                f.write(f"Test Accuracy: {test_acc_mean:.4f} ± {test_acc_std:.4f}\n")

                f.write(f"Test Precision (Macro avg): {test_prec_mean:.4f} ± {test_prec_std:.4f}\n")

                f.write(f"Test Recall (Macro avg): {test_rec_mean:.4f} ± {test_rec_std:.4f}\n")

                f.write(f"Test F1 Score (Macro avg): {test_f1_mean:.4f} ± {test_f1_std:.4f}\n")

                f.write(f"Test ROC AUC (Macro avg): {test_roc_auc_mean:.4f} ± {test_roc_auc_std:.4f}\n")

                f.write(f"Test PR AUC (Macro avg): {test_pr_auc_mean:.4f} ± {test_pr_auc_std:.4f}\n\n")

                f.write("Per-fold Performance Details:\n")
                for i in range(args.outer_folds):
                    f.write(f"Fold {i+1}: ")
                    f.write(f"Train Accuracy={outer_fold_results['train_accuracy'][i]:.4f}, ")
                    f.write(f"Test Accuracy={outer_fold_results['test_accuracy'][i]:.4f}, ")
                    f.write(f"Test Precision={outer_fold_results['test_precision'][i]:.4f}, ")
                    f.write(f"Test Recall={outer_fold_results['test_recall'][i]:.4f}, ")
                    f.write(f"Test F1={outer_fold_results['test_f1'][i]:.4f}\n")

            plot_nested_cv_accuracy(
                outer_fold_results,
                os.path.join(preproc_dir, "cv_accuracy_comparison.png"),
                title=f"{sheet} ({preproc_method}) Fold Accuracy Comparison"
            )

            plot_nested_cv_metrics(
                outer_fold_results,
                os.path.join(preproc_dir, "cv_metrics_boxplot.png"),
                title=f"{sheet} ({preproc_method}) Nested CV Performance Metrics"
            )

            print(f"Processing completed for {sheet} worksheet (Preprocessing method: {preproc_method}).")

        for result in summary_results:
            result['Model'] = current_model
            all_models_summary.append(result)

    if all_models_summary:
        df_all_summary = pd.DataFrame(all_models_summary)
        all_summary_path = os.path.join(base_output_dir, "all_models_comparison.csv")
        df_all_summary.to_csv(all_summary_path, index=False)
        print(f"所有模型的比较汇总表已保存至 {all_summary_path}")

        for sheet in sheet_names:
            sheet_results = df_all_summary[df_all_summary['Sheet'] == sheet]
            if len(sheet_results) > 1:

                plt.figure(figsize=(14, 8))
                accuracy_data = []
                labels = []

                for _, row in sheet_results.iterrows():

                    acc_parts = row['Test_Accuracy'].split('±')
                    mean_acc = float(acc_parts[0].strip())
                    std_acc = float(acc_parts[1].strip())
                    accuracy_data.append(mean_acc)
                    labels.append(row['Preprocessing'])

                bars = plt.bar(labels, accuracy_data, yerr=[0]*len(accuracy_data),
                        capsize=5, alpha=0.7, color='skyblue')

                for i, bar in enumerate(bars):
                    height = bar.get_height()
                    plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                            f'{accuracy_data[i]:.4f}',
                            ha='center', va='bottom', rotation=0, fontsize=10)

                plt.ylim(0, 1.05)
                plt.ylabel('Test Accuracy')
                plt.title(f'{sheet} Preprocessing Method Accuracy Comparison')
                plt.grid(True, linestyle='--', alpha=0.3, axis='y')
                plt.tight_layout()
                plt.savefig(os.path.join(base_output_dir, f"{sheet}_preproc_accuracy_comparison.png"), dpi=300)
                plt.close()

                plt.figure(figsize=(14, 8))
                f1_data = []

                for _, row in sheet_results.iterrows():

                    f1_parts = row['Test_F1'].split('±')
                    mean_f1 = float(f1_parts[0].strip())
                    std_f1 = float(f1_parts[1].strip())
                    f1_data.append(mean_f1)

                bars = plt.bar(labels, f1_data, yerr=[0]*len(f1_data),
                        capsize=5, alpha=0.7, color='lightgreen')

                for i, bar in enumerate(bars):
                    height = bar.get_height()
                    plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                            f'{f1_data[i]:.4f}',
                            ha='center', va='bottom', rotation=0, fontsize=10)

                plt.ylim(0, 1.05)
                plt.ylabel('Test F1 Score')
                plt.title(f'{sheet} Preprocessing Method F1 Score Comparison')
                plt.grid(True, linestyle='--', alpha=0.3, axis='y')
                plt.tight_layout()
                plt.savefig(os.path.join(base_output_dir, f"{sheet}_preproc_f1_comparison.png"), dpi=300)
                plt.close()

    print("Training completed for all models with all preprocessing methods.")

if __name__ == "__main__":
    main()
    gc.collect()
    torch.cuda.empty_cache()
    sys.exit(0)
