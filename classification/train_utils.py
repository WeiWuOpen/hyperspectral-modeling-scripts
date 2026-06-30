import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import gc
import optuna
import math
import os
from models import get_model
from torch.utils.data import Subset, DataLoader
from eval_utils import evaluate_and_save

from data_utils import prepare_nested_cv_data

def get_criterion(label_smoothing=0.0):

    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

def get_optimizer(model, lr=1e-4, weight_decay=1e-4):

    return optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

def get_scheduler(optimizer, scheduler_type='warmup_cosine', **kwargs):

    if scheduler_type.lower() == 'warmup_cosine':

        total_epochs = kwargs.get('total_epochs', 100)
        initial_lr = kwargs.get('initial_lr', optimizer.param_groups[0]['lr'])
        min_lr = kwargs.get('min_lr', 1e-6)
        warmup_ratio = kwargs.get('warmup_ratio', 0.1)

        warmup_epochs = int(total_epochs * warmup_ratio)

        def lr_lambda(epoch):
            if epoch < warmup_epochs:

                return min_lr / initial_lr + (1 - min_lr / initial_lr) * epoch / warmup_epochs
            else:

                progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
                return min_lr / initial_lr + (1 - min_lr / initial_lr) * 0.5 * (1 + math.cos(math.pi * progress))

        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        raise ValueError(f"不支持的调度器类型: {scheduler_type}")

def validate_model(model, val_loader, criterion, device):

    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_data, batch_labels in val_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            with autocast():
                outputs = model(batch_data)
                loss = criterion(outputs, batch_labels)
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)
    accuracy = correct / total
    avg_loss = total_loss / len(val_loader)
    return avg_loss, accuracy

def train_model(model, train_loader, criterion, optimizer, device, scheduler,
                epochs, max_grad_norm=1.0, trial=None, early_stopping_patience=15):

    verbose = True
    is_hyperopt = trial is not None

    if not is_hyperopt:
        print("开始训练模型...")

    scaler = GradScaler()

    metrics_history = {
        'epoch': [],
        'train_loss': [],
        'train_acc': []

    }

    lr_history = {
        'epoch': [],
        'learning_rate': []
    }

    best_train_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    for epoch in range(epochs):

        output_epoch = (epoch == 0 or (epoch + 1) % 10 == 0 or epoch == epochs - 1)
        if output_epoch:
            if is_hyperopt:

                print(f"Trial {trial.number} - Epoch {epoch + 1}/{epochs}", end="")
            else:
                print(f"Epoch {epoch + 1}/{epochs}")

        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_data, batch_labels in train_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            optimizer.zero_grad()

            with autocast():
                outputs = model(batch_data)
                loss = criterion(outputs, batch_labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = correct / total

        if output_epoch:
            if is_hyperopt:

                print(f" - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
            else:
                print(f"训练集 - Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")

        metrics_history['epoch'].append(epoch + 1)
        metrics_history['train_loss'].append(train_loss)
        metrics_history['train_acc'].append(train_acc)

        current_lr = optimizer.param_groups[0]['lr']
        lr_history['epoch'].append(epoch + 1)
        lr_history['learning_rate'].append(current_lr)

        scheduler.step()

        if train_loss < best_train_loss:
            best_train_loss = train_loss
            patience_counter = 0

            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= early_stopping_patience:
            if not is_hyperopt:
                print(f"早停触发：{early_stopping_patience}个epoch未改善，在epoch {epoch+1}停止训练")

            if best_model_state is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
            break

        if trial is not None:

            trial.report(-train_acc, epoch)

            if trial.should_prune():
                if not is_hyperopt:
                    print(f"Trial {trial.number} 在epoch {epoch+1}被剪枝")
                raise optuna.exceptions.TrialPruned()

    del scaler
    if best_model_state is not None:
        del best_model_state
    torch.cuda.empty_cache()
    if not is_hyperopt:
        print(f"模型训练完成。实际训练{epoch+1}个epoch")
    return train_loss, train_acc, epoch, metrics_history, lr_history, None, None

def plot_training_metrics(metrics_history, output_folder, title_prefix=""):

    import matplotlib.pyplot as plt
    import os
    import numpy as np

    os.makedirs(output_folder, exist_ok=True)

    plt.figure(figsize=(12, 6))
    plt.plot(metrics_history['epoch'], metrics_history['train_loss'], 'b-', label='Training Loss')
    if 'val_loss' in metrics_history and len(metrics_history['val_loss']) > 0:
        plt.plot(metrics_history['epoch'], metrics_history['val_loss'], 'r-', label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{title_prefix}Loss During Training')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'loss_history.png'), dpi=1200)
    plt.close()

    plt.figure(figsize=(12, 6))
    plt.plot(metrics_history['epoch'], metrics_history['train_acc'], 'b-', label='Training Accuracy')
    if 'val_acc' in metrics_history and len(metrics_history['val_acc']) > 0:
        plt.plot(metrics_history['epoch'], metrics_history['val_acc'], 'r-', label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'{title_prefix}Accuracy During Training')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'accuracy_history.png'), dpi=1200)
    plt.close()

    with open(os.path.join(output_folder, 'performance_metrics_history.csv'), 'w') as f:

        f.write('Epoch,TrainLoss,TrainAccuracy')
        if 'val_loss' in metrics_history and len(metrics_history['val_loss']) > 0:
            f.write(',ValidationLoss,ValidationAccuracy')
        f.write('\n')

        for i, epoch in enumerate(metrics_history['epoch']):
            f.write(f"{epoch},{metrics_history['train_loss'][i]:.6f},{metrics_history['train_acc'][i]:.6f}")
            if 'val_loss' in metrics_history and i < len(metrics_history['val_loss']):
                f.write(f",{metrics_history['val_loss'][i]:.6f},{metrics_history['val_acc'][i]:.6f}")
            f.write('\n')

def plot_learning_rate_history(lr_history, output_folder, title_prefix=""):

    import matplotlib.pyplot as plt
    import os

    os.makedirs(output_folder, exist_ok=True)

    plt.figure(figsize=(12, 6))
    plt.plot(lr_history['epoch'], lr_history['learning_rate'], 'g-')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title(f'{title_prefix}Learning Rate During Training')
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'learning_rate_history.png'), dpi=1200)
    plt.close()

    with open(os.path.join(output_folder, 'learning_rate_history.csv'), 'w') as f:
        f.write('Epoch,LearningRate\n')
        for i, epoch in enumerate(lr_history['epoch']):
            f.write(f"{epoch},{lr_history['learning_rate'][i]:.8f}\n")

def optimize_hyperparameters(model_type, dataset, outer_fold_idx, inner_splits_dict, outer_splits,
                           device, n_trials=20, batch_size=64, num_workers=4, seed=123, args=None,
                           optim_epochs=None):

    lr = args.lr if args is not None else 1e-4
    eta_min = args.eta_min if args is not None else 1e-6
    warmup_ratio = args.warmup_ratio if args is not None else 0.1
    label_smoothing = args.label_smoothing if args is not None else 0.01

    if optim_epochs is None and args is not None and hasattr(args, 'optim_epochs'):
        optim_epochs = args.optim_epochs
    elif optim_epochs is None:
        optim_epochs = 20

    epochs = args.epochs if args is not None else 100

    n_jobs = args.n_jobs if args is not None and hasattr(args, 'n_jobs') else 1

    print(f"超参数优化将使用 {optim_epochs} epochs (主训练: {epochs}), 并行任务数: {n_jobs}")

    fixed_batch_size = args.batch_size if args is not None else batch_size

    trial_results = []

    trial_csv_path = None
    if args is not None and hasattr(args, 'output_dir'):

        if hasattr(args, 'model') and isinstance(args.model, list) and len(args.model) > 0:
            model_dir_name = "multi_models_all" if len(args.model) > 1 else args.model[0] +"_all"
        else:
            model_dir_name = model_type +"_all"

        if hasattr(args, 'preproc_method') and isinstance(args.preproc_method, list):
            preproc_dir_name = None
            for preproc in args.preproc_method:
                expected_path = os.path.join(args.output_dir, model_dir_name, model_type, preproc)
                if os.path.exists(expected_path) or preproc in str(args.output_dir):
                    preproc_dir_name = preproc
                    break
            if preproc_dir_name is None and args.preproc_method:
                preproc_dir_name = args.preproc_method[0]
        else:
            preproc_dir_name = "None"

        fold_dir = os.path.join(args.output_dir, model_dir_name, model_type, preproc_dir_name, f"fold_{outer_fold_idx+1}")
        os.makedirs(fold_dir, exist_ok=True)
        trial_csv_path = os.path.join(fold_dir, "trials_progress.csv")

        import pandas as pd
        if not os.path.exists(trial_csv_path):
            header_df = pd.DataFrame(columns=['trial_number', 'accuracy', 'status', 'duration'])
            header_df.to_csv(trial_csv_path, index=False)
            print(f"创建trial进度文件: {trial_csv_path}")

    def objective(trial):

        if model_type == 'transformer':

            d_model = trial.suggest_categorical('d_model', [256, 384, 512, 768, 1024])

            ff_multiplier = trial.suggest_categorical('ff_multiplier', [2, 4])
            dim_feedforward = d_model * ff_multiplier

            valid_nheads = [h for h in [2, 4] if d_model % h == 0]
            if not valid_nheads:
                valid_nheads = [2]

            params = {
                'd_model': d_model,
                'nhead': trial.suggest_categorical('nhead', valid_nheads),
                'num_layers': trial.suggest_int('num_layers', 1, 4),
                'dim_feedforward': dim_feedforward,
                'dropout': trial.suggest_float('dropout', 0.3, 0.5),
                'activation': trial.suggest_categorical('activation', ['relu', 'gelu']),
                'weight_decay': trial.suggest_float('weight_decay', 1e-4, 1e-2, log=True),
                'label_smoothing': trial.suggest_float('label_smoothing', 0.05, 0.2),

                'lr': lr,
                'eta_min': eta_min,
                'warmup_ratio': warmup_ratio

            }
        elif model_type == 'bilstm':

            params = {
                'hidden_size': trial.suggest_categorical('hidden_size', [64, 96, 128, 192]),
                'num_layers': trial.suggest_int('num_layers', 1, 3),
                'fc_units': [
                    trial.suggest_categorical('fc_units_0', [32, 64, 96, 128]),
                    trial.suggest_categorical('fc_units_1', [16, 32, 48, 64])
                ],
                'dropout': trial.suggest_float('dropout', 0.3, 0.5),
                'weight_decay': trial.suggest_float('weight_decay', 1e-4, 1e-2, log=True),
                'label_smoothing': trial.suggest_float('label_smoothing', 0.05, 0.2),

                'lr': lr,
                'eta_min': eta_min,
                'warmup_ratio': warmup_ratio

            }
        elif model_type == 'cnn':

            params = {
                'conv_channels': [
                    trial.suggest_categorical('conv_channels_0', [8, 16, 24]),
                    trial.suggest_categorical('conv_channels_1', [16, 24, 32]),
                    trial.suggest_categorical('conv_channels_2', [24, 32, 48])
                ],
                'fc_units': [
                    trial.suggest_categorical('fc_units_0', [16, 24, 32]),
                    trial.suggest_categorical('fc_units_1', [8, 16, 24])
                ],
                'kernel_sizes': [
                    trial.suggest_categorical('kernel_size_0', [3, 5, 7]),
                    trial.suggest_categorical('kernel_size_1', [3, 5, 7]),
                    trial.suggest_categorical('kernel_size_2', [3, 5, 7])
                ],
                'dropout': trial.suggest_float('dropout', 0.3, 0.5),
                'weight_decay': trial.suggest_float('weight_decay', 1e-4, 1e-2, log=True),
                'label_smoothing': trial.suggest_float('label_smoothing', 0.05, 0.2),

                'lr': lr,
                'eta_min': eta_min,
                'warmup_ratio': warmup_ratio
            }

        inner_scores = []
        for inner_fold_idx in range(len(inner_splits_dict[outer_fold_idx])):

            train_loader, _, _, _, _, _ = prepare_nested_cv_data(
                dataset, outer_fold_idx, inner_fold_idx,
                outer_splits, inner_splits_dict, fixed_batch_size, num_workers
            )

            input_size = dataset.data.shape[1]
            num_classes = len(torch.unique(dataset.labels))

            if model_type == 'transformer':
                model_kwargs = {
                    'input_dim': input_size,
                    'num_classes': num_classes,
                    'd_model': params['d_model'],
                    'nhead': params['nhead'],
                    'num_layers': params['num_layers'],
                    'dim_feedforward': params['dim_feedforward'],
                    'dropout': params['dropout'],
                    'activation': params['activation']
                }
            elif model_type == 'bilstm':
                model_kwargs = {
                    'input_size': input_size,
                    'num_classes': num_classes,
                    'hidden_size': params['hidden_size'],
                    'num_layers': params['num_layers'],
                    'fc_units': params['fc_units'],
                    'dropout_rate': params['dropout'],
                }
            elif model_type == 'cnn':
                model_kwargs = {
                    'input_size': input_size,
                    'num_classes': num_classes,
                    'conv_channels': params['conv_channels'],
                    'fc_units': params['fc_units'],
                    'kernel_sizes': params['kernel_sizes'],
                    'dropout_rate': params['dropout'],
                }

            model = get_model(model_type, **model_kwargs).to(device)

            criterion = get_criterion(label_smoothing=params['label_smoothing'])
            optimizer = get_optimizer(
                model,
                lr=params['lr'],
                weight_decay=params['weight_decay']
            )

            scheduler = get_scheduler(
                optimizer, scheduler_type='warmup_cosine',
                total_epochs=optim_epochs,
                warmup_ratio=params['warmup_ratio'],
                min_lr=params['eta_min']
            )

            train_loss, train_acc, _, metrics_history, lr_history, _, _ = train_model(
                model, train_loader, criterion, optimizer, device, scheduler,
                optim_epochs, max_grad_norm=args.max_grad_norm, trial=trial
            )

            inner_scores.append(train_acc)

            del model, optimizer, criterion, scheduler
            torch.cuda.empty_cache()

        avg_score = sum(inner_scores) / len(inner_scores)

        import time
        trial_result = {
            'trial_number': trial.number,
            'accuracy': avg_score,
            'loss': 1.0 - avg_score,
        }

        trial_result.update(trial.params)
        trial_results.append(trial_result)

        if trial_csv_path is not None:
            import pandas as pd
            try:

                current_trial_df = pd.DataFrame([trial_result])

                if os.path.exists(trial_csv_path):

                    existing_df = pd.read_csv(trial_csv_path)

                    updated_df = pd.concat([existing_df, current_trial_df], ignore_index=True)
                else:
                    updated_df = current_trial_df

                updated_df.to_csv(trial_csv_path, index=False)
            except Exception as e:
                print(f"警告: 保存trial结果时出错: {e}")

        return 1.0 - avg_score

    import tempfile
    import os

    storage_name = f"sqlite:///{tempfile.gettempdir()}/optuna_{model_type}_fold{outer_fold_idx}_{os.getpid()}.db"

    study = optuna.create_study(
        direction="minimize",
        storage=storage_name,
        study_name=f"{model_type}_fold{outer_fold_idx}",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=10,
            interval_steps=5
        )
    )

    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs)

    best_params = study.best_params
    print(f"最佳超参数: {best_params}")

    import pandas as pd
    import os

    for trial in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE]):
        trial_result = {
            'trial_number': trial.number,
            'accuracy': 1.0 - trial.value
        }

        trial_result.update(trial.params)
        trial_results.append(trial_result)

    if args is not None and hasattr(args, 'output_dir'):

        if hasattr(args, 'model') and isinstance(args.model, list) and len(args.model) > 0:
            model_dir_name = "multi_models_all" if len(args.model) > 1 else args.model[0] +"_all"
        else:
            model_dir_name = model_type +"_all"

        if hasattr(args, 'preproc_method') and isinstance(args.preproc_method, list):

            preproc_dir_name = None
            for preproc in args.preproc_method:

                expected_path = os.path.join(args.output_dir, model_dir_name, model_type, preproc)
                if os.path.exists(expected_path) or preproc in str(args.output_dir):
                    preproc_dir_name = preproc
                    break

            if preproc_dir_name is None and args.preproc_method:
                preproc_dir_name = args.preproc_method[0]
        else:
            preproc_dir_name = "None"

        fold_dir = os.path.join(args.output_dir, model_dir_name, model_type, preproc_dir_name, f"fold_{outer_fold_idx+1}")
        os.makedirs(fold_dir, exist_ok=True)

        df_trials = pd.DataFrame(trial_results)
        csv_path = os.path.join(fold_dir, "all_trials_results.csv")
        df_trials.to_csv(csv_path, index=False)
        print(f"所有trial结果已保存至: {csv_path}")

    return best_params

def create_output_directory(base_dir, model_type=None, preproc_method=None):

    import os
    from datetime import datetime

    if not os.path.exists(base_dir):
        os.makedirs(base_dir)

    if model_type:
        if preproc_method:
            output_dir = os.path.join(base_dir, f"{model_type}_{preproc_method}")
        else:
            output_dir = os.path.join(base_dir, f"{model_type}")
    else:
        output_dir = os.path.join(base_dir, f"run")

    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def summarize_nested_cv_results(results_dir, model_type, n_outer_splits, labels):

    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    summary = {
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'confusion_matrices': []
    }

    total_cm = np.zeros((len(labels), len(labels)), dtype=int)

    for fold in range(1, n_outer_splits + 1):
        fold_dir = os.path.join(results_dir, f"fold_{fold}")

        metrics_file = os.path.join(fold_dir, "test_classification_report.txt")
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r') as f:
                lines = f.readlines()

                for line in lines:
                    if "accuracy" in line:
                        parts = line.strip().split()
                        summary['accuracy'].append(float(parts[-1]))

                    if "macro avg" in line:
                        parts = line.strip().split()
                        summary['precision'].append(float(parts[-3]))
                        summary['recall'].append(float(parts[-2]))
                        summary['f1'].append(float(parts[-1]))

        cm_file = os.path.join(fold_dir, "test_confusion_matrix.txt")
        if os.path.exists(cm_file):
            cm = np.loadtxt(cm_file, skiprows=1)
            summary['confusion_matrices'].append(cm)
            total_cm += cm

    summary['avg_accuracy'] = np.mean(summary['accuracy'])
    summary['std_accuracy'] = np.std(summary['accuracy'])
    summary['avg_precision'] = np.mean(summary['precision'])
    summary['std_precision'] = np.std(summary['precision'])
    summary['avg_recall'] = np.mean(summary['recall'])
    summary['std_recall'] = np.std(summary['recall'])
    summary['avg_f1'] = np.mean(summary['f1'])
    summary['std_f1'] = np.std(summary['f1'])
    summary['total_confusion_matrix'] = total_cm

    summary_file = os.path.join(results_dir, "nested_cv_summary.txt")
    with open(summary_file, 'w') as f:
        f.write(f"Nested Cross-Validation Results Summary - Model: {model_type}, Outer Folds: {n_outer_splits}\n\n")
        f.write("Average Performance Metrics:\n")
        f.write(f"Accuracy: {summary['avg_accuracy']:.4f} ± {summary['std_accuracy']:.4f}\n")
        f.write(f"Precision (Macro avg): {summary['avg_precision']:.4f} ± {summary['std_precision']:.4f}\n")
        f.write(f"Recall (Macro avg): {summary['avg_recall']:.4f} ± {summary['std_recall']:.4f}\n")
        f.write(f"F1 (Macro avg): {summary['avg_f1']:.4f} ± {summary['std_f1']:.4f}\n\n")

        f.write("Per-fold Performance Metrics:\n")
        for i in range(len(summary['accuracy'])):
            f.write(f"Fold {i+1}: Accuracy={summary['accuracy'][i]:.4f}, Precision={summary['precision'][i]:.4f}, Recall={summary['recall'][i]:.4f}, F1={summary['f1'][i]:.4f}\n")

    plt.figure(figsize=(10, 8))
    cm_norm = total_cm.astype('float') / total_cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=total_cm, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.title('Total Confusion Matrix')
    plt.savefig(os.path.join(results_dir, "total_confusion_matrix.png"), dpi=1200)
    plt.close()

    metrics_df = pd.DataFrame({
        'Accuracy': summary['accuracy'],
        'Precision': summary['precision'],
        'Recall': summary['recall'],
        'F1 Score': summary['f1']
    })

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=metrics_df)
    plt.title('Cross-Validation Performance Metrics')
    plt.ylim(0, 1)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(results_dir, "cv_metrics_boxplot.png"), dpi=1200)
    plt.close()

    return summary

def freeze_layers(model, freeze_names=None, unfreeze_names=None):

    if freeze_names == 'all':
        for param in model.parameters():
            param.requires_grad = False
        print("已冻结所有层")

    elif freeze_names:
        frozen_count = 0
        for name, param in model.named_parameters():
            if any(n in name for n in freeze_names):
                param.requires_grad = False
                frozen_count += 1
        print(f"已冻结 {frozen_count} 个参数")

    if unfreeze_names:
        unfrozen_count = 0
        for name, param in model.named_parameters():
            if any(n in name for n in unfreeze_names):
                param.requires_grad = True
                unfrozen_count += 1
        print(f"已解冻 {unfrozen_count} 个参数")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"可训练参数: {trainable_params}/{total_params} ({trainable_params/total_params:.2%})")

def create_curriculum_dataloaders(dataset, batch_size, num_workers, time_labels, device=None, hard_sample_threshold=2):

    easy_indices = [i for i, t in enumerate(time_labels) if t > hard_sample_threshold]
    hard_indices = [i for i, t in enumerate(time_labels) if t <= hard_sample_threshold]

    print(f"使用时间标签阈值 {hard_sample_threshold}: 容易样本={len(easy_indices)}个, 困难样本={len(hard_indices)}个")

    easy_subset = Subset(dataset, easy_indices)
    hard_subset = Subset(dataset, hard_indices)

    easy_loader = DataLoader(
        easy_subset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=(device is not None)
    )

    hard_loader = DataLoader(
        hard_subset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=(device is not None)
    )

    def create_mixed_loader(hard_ratio=0.5):

        import torch
        from torch.utils.data import ConcatDataset, DataLoader, Sampler
        import random

        total_samples = int(len(easy_subset) / (1 - hard_ratio)) if hard_ratio < 1.0 else len(hard_subset)
        num_hard = min(int(total_samples * hard_ratio), len(hard_subset))
        num_easy = min(total_samples - num_hard, len(easy_subset))

        print(f"创建混合数据加载器: 困难样本比例 {hard_ratio:.2f}, 容易样本 {num_easy}个, 困难样本 {num_hard}个")

        if num_hard == 0:
            return DataLoader(
                easy_subset, batch_size=batch_size,
                shuffle=True, num_workers=num_workers, pin_memory=(device is not None)
            )
        elif num_easy == 0:
            return DataLoader(
                hard_subset, batch_size=batch_size,
                shuffle=True, num_workers=num_workers, pin_memory=(device is not None)
            )

        class MixedSampler(Sampler):
            def __init__(self, easy_size, hard_size, easy_indices, hard_indices):
                self.easy_size = easy_size
                self.hard_size = hard_size
                self.easy_indices = easy_indices
                self.hard_indices = hard_indices

            def __iter__(self):

                selected_easy = random.sample(self.easy_indices, self.easy_size)
                selected_hard = random.sample(self.hard_indices, self.hard_size)

                combined = selected_easy + selected_hard
                random.shuffle(combined)
                return iter(combined)

            def __len__(self):
                return self.easy_size + self.hard_size

        sampler = MixedSampler(num_easy, num_hard, easy_indices, hard_indices)
        mixed_loader = DataLoader(
            dataset, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=(device is not None)
        )

        return mixed_loader

    return easy_loader, hard_loader, create_mixed_loader

def train_curriculum_model(model, dataset, time_labels, criterion, optimizer, device, scheduler,
                        total_epochs, batch_size=64, num_workers=4, max_grad_norm=1.0,
                        phase1_ratio=0.3, phase3_ratio=0.4, output_dir=None, model_info=None,
                        test_loader=None, unique_labels=None, verbose=True):

    hard_sample_threshold = model_info.get('hard_sample_threshold', 2) if model_info else 2

    easy_loader, hard_loader, create_mixed_loader = create_curriculum_dataloaders(
        dataset, batch_size, num_workers, time_labels, device, hard_sample_threshold
    )

    phase1_epochs = int(total_epochs * phase1_ratio)
    phase3_epochs = int(total_epochs * phase3_ratio)
    phase2_epochs = total_epochs - phase1_epochs - phase3_epochs

    if verbose:
        print(f"阶段1(基础学习): {phase1_epochs}轮")
        print(f"阶段2(混合学习): {phase2_epochs}轮")
        print(f"阶段3(精调学习): {phase3_epochs}轮")

    scaler = GradScaler()

    metrics_history = {
        'epoch': [],
        'train_loss': [],
        'train_acc': [],
        'phase': []
    }

    lr_history = {
        'epoch': [],
        'learning_rate': []
    }

    initial_lr = optimizer.param_groups[0]['lr']
    min_lr = initial_lr * 0.05

    if verbose:
        print("\n=== 阶段1: 基础学习 (仅容易样本) ===")

    phase1_warmup_ratio = 0.2

    def phase1_lr_lambda(epoch):
        if epoch < int(phase1_epochs * phase1_warmup_ratio):

            return 0.5 + 0.5 * (epoch / int(phase1_epochs * phase1_warmup_ratio))
        else:

            progress = (epoch - int(phase1_epochs * phase1_warmup_ratio)) / (phase1_epochs - int(phase1_epochs * phase1_warmup_ratio))
            return 0.5 + 0.5 * (1 + math.cos(math.pi * progress)) / 2

    phase1_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, phase1_lr_lambda)

    best_phase1_acc = 0.0
    best_phase1_loss = float('inf')
    phase1_patience = 0
    phase1_patience_limit = min(10, max(5, phase1_epochs // 5))

    for epoch in range(phase1_epochs):
        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch == phase1_epochs - 1):
            print(f"Epoch {epoch + 1}/{phase1_epochs}")

        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_data, batch_labels in easy_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            optimizer.zero_grad()

            with autocast():
                outputs = model(batch_data)
                loss = criterion(outputs, batch_labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)

        train_loss = total_loss / len(easy_loader)
        train_acc = correct / total

        if train_loss < best_phase1_loss:
            best_phase1_loss = train_loss
            best_phase1_acc = train_acc
            phase1_patience = 0
        else:
            phase1_patience += 1

        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch == phase1_epochs - 1):
            print(f"阶段1 - Epoch {epoch+1} - Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")

        metrics_history['epoch'].append(epoch + 1)
        metrics_history['train_loss'].append(train_loss)
        metrics_history['train_acc'].append(train_acc)
        metrics_history['phase'].append(1)

        current_lr = optimizer.param_groups[0]['lr']
        lr_history['epoch'].append(epoch + 1)
        lr_history['learning_rate'].append(current_lr)

        phase1_scheduler.step()

        if phase1_patience >= phase1_patience_limit:
            if verbose:
                print(f"阶段1早停: {phase1_patience_limit}个epoch未改善，在epoch {epoch+1}停止")
            break

    if output_dir is not None:
        phase1_dir = os.path.join(output_dir, "phase1")
        os.makedirs(phase1_dir, exist_ok=True)

    if test_loader is not None and unique_labels is not None and output_dir is not None:
        print("\n评估阶段1模型在测试集上的性能...")
        phase1_metrics = evaluate_and_save(model, test_loader, criterion, device, unique_labels, phase1_dir, "test")

        if model_info is not None:
            model_info['phase1_test_acc'] = phase1_metrics['accuracy']
            model_info['phase1_test_f1'] = phase1_metrics['f1_macro']

    if output_dir is not None:
        phase1_model_path = os.path.join(output_dir, "phase1_model.pth")
        if model_info is not None:

            model_info['phase'] = 1
            model_info['phase_acc'] = best_phase1_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                **model_info
            }, phase1_model_path)
        else:
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'phase': 1,
                'phase_acc': best_phase1_acc
            }, phase1_model_path)
        if verbose:
            print(f"阶段1模型已保存至 {phase1_model_path}")

    if verbose:
        print("\n=== 阶段2: 混合学习 (逐步引入困难样本) ===")

    def phase2_lr_lambda(epoch):

        decay_ratio = 1.0 - epoch / phase2_epochs * 0.5
        return decay_ratio

    for param_group in optimizer.param_groups:
        param_group['lr'] = initial_lr * 0.8

    phase2_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, phase2_lr_lambda)

    best_phase2_acc = 0.0
    best_phase2_loss = float('inf')
    phase2_patience = 0
    phase2_patience_limit = min(10, max(5, phase2_epochs // 5))

    for epoch in range(phase2_epochs):
        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch == phase2_epochs - 1):
            print(f"Epoch {epoch + 1}/{phase2_epochs}")

        total_hard_ratio = len(hard_loader.dataset) / (len(dataset))

        current_progress = epoch / max(1, phase2_epochs - 1)
        hard_ratio = total_hard_ratio * current_progress

        mixed_loader = create_mixed_loader(hard_ratio)

        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_data, batch_labels in mixed_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            optimizer.zero_grad()

            with autocast():
                outputs = model(batch_data)
                loss = criterion(outputs, batch_labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)

        train_loss = total_loss / len(mixed_loader)
        train_acc = correct / total

        if train_loss < best_phase2_loss:
            best_phase2_loss = train_loss
            best_phase2_acc = train_acc
            phase2_patience = 0
        else:
            phase2_patience += 1

        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch == phase2_epochs - 1):
            print(f"阶段2 - Epoch {epoch+1} - 困难样本比例: {hard_ratio:.2f} - Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")

        metrics_history['epoch'].append(phase1_epochs + epoch + 1)
        metrics_history['train_loss'].append(train_loss)
        metrics_history['train_acc'].append(train_acc)
        metrics_history['phase'].append(2)

        current_lr = optimizer.param_groups[0]['lr']
        lr_history['epoch'].append(phase1_epochs + epoch + 1)
        lr_history['learning_rate'].append(current_lr)

        phase2_scheduler.step()

        if phase2_patience >= phase2_patience_limit:
            if verbose:
                print(f"阶段2早停: {phase2_patience_limit}个epoch未改善，在epoch {epoch+1}停止")
            break

    if output_dir is not None:
        phase2_dir = os.path.join(output_dir, "phase2")
        os.makedirs(phase2_dir, exist_ok=True)

    if test_loader is not None and unique_labels is not None and output_dir is not None:
        print("\n评估阶段2模型在测试集上的性能...")
        phase2_metrics = evaluate_and_save(model, test_loader, criterion, device, unique_labels, phase2_dir, "test")

        if model_info is not None:
            model_info['phase2_test_acc'] = phase2_metrics['accuracy']
            model_info['phase2_test_f1'] = phase2_metrics['f1_macro']

    if output_dir is not None:
        phase2_model_path = os.path.join(output_dir, "phase2_model.pth")
        if model_info is not None:

            model_info['phase'] = 2
            model_info['phase_acc'] = best_phase2_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                **model_info
            }, phase2_model_path)
        else:
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'phase': 2,
                'phase_acc': best_phase2_acc
            }, phase2_model_path)
        if verbose:
            print(f"阶段2模型已保存至 {phase2_model_path}")

    if phase3_epochs > 0 and len(hard_loader) > 0:
        if verbose:
            print("\n=== 阶段3: 精调学习 (混合样本微调) ===")

        for param in model.parameters():
            param.requires_grad = False

        if hasattr(model, 'fc'):

            for param in model.fc.parameters():
                param.requires_grad = True

            if hasattr(model.transformer_encoder, 'layers'):
                num_layers = len(model.transformer_encoder.layers)
                layers_to_unfreeze = max(num_layers // 2, 1)

                for i in range(num_layers - layers_to_unfreeze, num_layers):
                    for param in model.transformer_encoder.layers[i].parameters():
                        param.requires_grad = True

                print(f"解冻Transformer最后{layers_to_unfreeze}层编码器 (共{num_layers}层) 和全连接分类层")

        elif hasattr(model, 'fc_layers'):

            for param in model.fc_layers.parameters():
                param.requires_grad = True

            if hasattr(model, 'conv'):

                if hasattr(model.conv, '_modules'):
                    conv_modules = list(model.conv._modules.values())
                    num_modules = len(conv_modules)
                    modules_to_unfreeze = max(int(num_modules * 0.3), 2)

                    for i in range(num_modules - modules_to_unfreeze, num_modules, 2):
                        if i < num_modules:
                            for param in conv_modules[i].parameters():
                                param.requires_grad = True

                    print(f"解冻CNN最后{modules_to_unfreeze//2}个卷积块 (共{num_modules//2}个) 和所有全连接层")

            else:

                if hasattr(model, 'lstm'):

                    for name, param in model.lstm.named_parameters():
                        if 'weight_hh' in name or 'bias' in name:
                            param.requires_grad = True

                    print(f"解冻BiLSTM的隐藏层权重和偏置项，以及所有全连接层")

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_ratio = trainable_params/total_params*100
        print(f"可训练参数: {trainable_params}/{total_params} ({trainable_ratio:.2f}%)")

        if trainable_ratio < 10.0:
            print(f"警告: 可训练参数比例过低({trainable_ratio:.2f}%)，增加解冻参数量...")

            if hasattr(model, 'fc'):

                if hasattr(model.transformer_encoder, 'layers'):
                    additional_layers = min(2, len(model.transformer_encoder.layers) - layers_to_unfreeze)
                    for i in range(num_layers - layers_to_unfreeze - additional_layers, num_layers - layers_to_unfreeze):
                        if i >= 0:
                            for param in model.transformer_encoder.layers[i].parameters():
                                param.requires_grad = True
                    print(f"额外解冻了{additional_layers}层Transformer编码器")

            elif hasattr(model, 'conv'):

                if hasattr(model.conv, '_modules'):
                    conv_modules = list(model.conv._modules.values())
                    additional_modules = min(4, len(conv_modules) - modules_to_unfreeze)
                    for i in range(num_modules - modules_to_unfreeze - additional_modules, num_modules - modules_to_unfreeze, 2):
                        if i >= 0 and i < num_modules:
                            for param in conv_modules[i].parameters():
                                param.requires_grad = True
                    print(f"额外解冻了{additional_modules//2}个CNN卷积块")

            elif hasattr(model, 'lstm'):

                for name, param in model.lstm.named_parameters():
                    param.requires_grad = True
                print("解冻所有LSTM参数")

            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            trainable_ratio = trainable_params/total_params*100
            print(f"调整后可训练参数: {trainable_params}/{total_params} ({trainable_ratio:.2f}%)")

        phase3_learning_rate = initial_lr * 0.3

        for param_group in optimizer.param_groups:
            param_group['lr'] = phase3_learning_rate

        def phase3_lr_lambda(epoch):

            return 0.7 + 0.3 * math.cos(math.pi * epoch / phase3_epochs)

        phase3_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, phase3_lr_lambda)

        num_hard_samples = len(hard_loader.dataset)
        hard_indices = [i for i, t in enumerate(time_labels) if t <= hard_sample_threshold]
        easy_indices = [i for i, t in enumerate(time_labels) if t > hard_sample_threshold]

        import random
        num_easy_to_use = int(num_hard_samples * 0.5)
        selected_easy_indices = random.sample(easy_indices, min(num_easy_to_use, len(easy_indices)))

        combined_indices = hard_indices + selected_easy_indices
        random.shuffle(combined_indices)

        from torch.utils.data import Subset, DataLoader
        final_subset = Subset(dataset, combined_indices)
        final_loader = DataLoader(
            final_subset, batch_size=batch_size,
            shuffle=True, num_workers=num_workers, pin_memory=(device.type != 'cpu')
        )

        if verbose:
            print(f"第三阶段使用的样本: 困难样本 {len(hard_indices)}个, 容易样本 {len(selected_easy_indices)}个, 总计 {len(combined_indices)}个")

        best_phase3_acc = 0.0
        best_phase3_loss = float('inf')
        phase3_patience = 0
        phase3_patience_limit = min(15, max(8, phase3_epochs // 5))

        for epoch in range(phase3_epochs):
            if verbose and (epoch == 0 or (epoch + 1) % 5 == 0 or epoch == phase3_epochs - 1):
                print(f"Epoch {epoch + 1}/{phase3_epochs}")

            model.train()
            total_loss = 0
            correct = 0
            total = 0

            for batch_data, batch_labels in final_loader:
                batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
                optimizer.zero_grad()

                with autocast():
                    outputs = model(batch_data)
                    loss = criterion(outputs, batch_labels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()

                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == batch_labels).sum().item()
                total += batch_labels.size(0)

            train_loss = total_loss / len(final_loader)
            train_acc = correct / total

            if train_loss < best_phase3_loss:
                best_phase3_loss = train_loss
                best_phase3_acc = train_acc
                phase3_patience = 0
            else:
                phase3_patience += 1

            if verbose and (epoch == 0 or (epoch + 1) % 5 == 0 or epoch == phase3_epochs - 1):
                print(f"阶段3 - Epoch {epoch+1} - Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")

            metrics_history['epoch'].append(phase1_epochs + phase2_epochs + epoch + 1)
            metrics_history['train_loss'].append(train_loss)
            metrics_history['train_acc'].append(train_acc)
            metrics_history['phase'].append(3)

            current_lr = optimizer.param_groups[0]['lr']
            lr_history['epoch'].append(phase1_epochs + phase2_epochs + epoch + 1)
            lr_history['learning_rate'].append(current_lr)

            phase3_scheduler.step()

            if phase3_patience >= phase3_patience_limit:
                if verbose:
                    print(f"阶段3早停: {phase3_patience_limit}个epoch未改善，在epoch {epoch+1}停止")
                break

        if output_dir is not None:
            phase3_dir = os.path.join(output_dir, "phase3")
            os.makedirs(phase3_dir, exist_ok=True)

        if test_loader is not None and unique_labels is not None and output_dir is not None:
            print("\n评估阶段3模型在测试集上的性能...")
            phase3_metrics = evaluate_and_save(model, test_loader, criterion, device, unique_labels, phase3_dir, "test")

            if model_info is not None:
                model_info['phase3_test_acc'] = phase3_metrics['accuracy']
                model_info['phase3_test_f1'] = phase3_metrics['f1_macro']

        if output_dir is not None:
            phase3_model_path = os.path.join(output_dir, "phase3_model.pth")
            if model_info is not None:

                model_info['phase'] = 3
                model_info['phase_acc'] = best_phase3_acc
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    **model_info
                }, phase3_model_path)
            else:
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'phase': 3,
                    'phase_acc': best_phase3_acc
                }, phase3_model_path)
            if verbose:
                print(f"阶段3模型已保存至 {phase3_model_path}")

    del scaler
    torch.cuda.empty_cache()

    if verbose:
        print("课程学习训练完成。")

    return metrics_history, lr_history

def plot_curriculum_training_metrics(metrics_history, output_folder, title_prefix=""):

    import matplotlib.pyplot as plt
    import os
    import numpy as np

    os.makedirs(output_folder, exist_ok=True)

    phase_colors = {1: 'blue', 2: 'green', 3: 'red'}

    plt.figure(figsize=(12, 6))

    for phase in sorted(set(metrics_history['phase'])):
        phase_indices = [i for i, p in enumerate(metrics_history['phase']) if p == phase]
        if phase_indices:
            plt.plot(
                [metrics_history['epoch'][i] for i in phase_indices],
                [metrics_history['train_loss'][i] for i in phase_indices],
                color=phase_colors[phase],
                label=f'Phase {phase} Training Loss'
            )

    phase_boundaries = []
    prev_phase = None
    for i, phase in enumerate(metrics_history['phase']):
        if phase != prev_phase:
            if prev_phase is not None:
                phase_boundaries.append(metrics_history['epoch'][i])
            prev_phase = phase

    for boundary in phase_boundaries:
        plt.axvline(x=boundary, color='gray', linestyle='--')

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{title_prefix}Curriculum Learning Training Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'curriculum_loss_history.png'), dpi=1200)
    plt.close()

    plt.figure(figsize=(12, 6))

    for phase in sorted(set(metrics_history['phase'])):
        phase_indices = [i for i, p in enumerate(metrics_history['phase']) if p == phase]
        if phase_indices:
            plt.plot(
                [metrics_history['epoch'][i] for i in phase_indices],
                [metrics_history['train_acc'][i] for i in phase_indices],
                color=phase_colors[phase],
                label=f'Phase {phase} Training Accuracy'
            )

    for boundary in phase_boundaries:
        plt.axvline(x=boundary, color='gray', linestyle='--')

    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'{title_prefix}Curriculum Learning Training Accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'curriculum_accuracy_history.png'), dpi=1200)
    plt.close()

    with open(os.path.join(output_folder, 'curriculum_metrics_history.csv'), 'w') as f:

        f.write('Epoch,Phase,TrainLoss,TrainAccuracy\n')

        for i, epoch in enumerate(metrics_history['epoch']):
            f.write(f"{epoch},{metrics_history['phase'][i]},{metrics_history['train_loss'][i]:.6f},{metrics_history['train_acc'][i]:.6f}\n")
