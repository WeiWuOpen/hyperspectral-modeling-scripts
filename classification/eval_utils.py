import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import (
    classification_report, confusion_matrix, cohen_kappa_score,
    matthews_corrcoef, precision_score, recall_score, f1_score,
    roc_curve, auc, precision_recall_curve
)
from sklearn.preprocessing import label_binarize
from torch.cuda.amp import autocast
import pandas as pd
from collections import defaultdict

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

def test_model(model, test_loader, device, return_probabilities=False):

    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for batch_data, batch_labels in test_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            with autocast():
                outputs = model(batch_data)
            if return_probabilities:
                probs = torch.nn.functional.softmax(outputs, dim=1)
                all_probs.extend(probs.cpu().numpy())
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())
    accuracy = correct / total
    if return_probabilities:
        return accuracy, all_labels, all_preds, all_probs
    else:
        return accuracy, all_labels, all_preds

def save_confusion_matrix_to_txt(cm, labels, file_path):

    with open(file_path, 'w') as f:
        f.write("\t" + "\t".join(labels) + "\n")
        for i, label in enumerate(labels):
            f.write(f"{label}\t" + "\t".join(map(str, cm[i])) + "\n")

def plot_confusion_matrix(y_true, y_pred, labels, file_path, dpi=1200):

    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_perc = np.divide(cm, cm_sum, where=cm_sum != 0) * 100
    annot = np.empty_like(cm).astype(str)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm_sum[i, 0] != 0:
                annot[i, j] = f'{cm[i, j]}\n{cm_perc[i, j]:.1f}%'
            else:
                annot[i, j] = f'{cm[i, j]}\n0.0%'

    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.ylabel('Actual class')
    plt.xlabel('Predicted class')
    plt.savefig(file_path, dpi=dpi)
    plt.close()

def read_confusion_matrix_from_txt(file_path):

    with open(file_path, 'r') as f:
        lines = f.readlines()

    if lines[0].startswith("\t") or lines[0].startswith(" "):
        labels = lines[0].strip().split("\t")
    else:
        labels = lines[0].strip().split("\t")[1:]
    cm = np.array([list(map(int, line.strip().split("\t")[1:])) for line in lines[1:]])
    return cm, labels

def plot_confusion_matrix_from_txt(txt_file, labels, png_file, dpi=1200):

    cm, labels = read_confusion_matrix_from_txt(txt_file)
    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_perc = np.divide(cm, cm_sum, where=cm_sum != 0) * 100
    annot = np.empty_like(cm).astype(str)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm_sum[i, 0] != 0:
                annot[i, j] = f'{cm[i, j]}\n{cm_perc[i, j]:.1f}%'
            else:
                annot[i, j] = f'{cm[i, j]}\n0.0%'
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.ylabel('Actual class')
    plt.xlabel('Predicted class')
    plt.savefig(png_file, dpi=dpi)
    plt.close()

def plot_roc_curve(fpr, tpr, roc_auc, labels, output_path, dpi=1200):

    plt.figure(figsize=(10, 8))

    n_classes = len(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, n_classes))

    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'{labels[i]} (AUC = {roc_auc[i]:.2f})')

    plt.plot(fpr["micro"], tpr["micro"],
             label=f'Micro-average (AUC = {roc_auc["micro"]:.2f})',
             color='deeppink', linestyle=':', linewidth=4)

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.savefig(output_path, dpi=dpi)
    plt.close()

def plot_pr_curve(precision, recall, average_precision, labels, output_path, dpi=1200):

    plt.figure(figsize=(10, 8))

    n_classes = len(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, n_classes))

    for i, color in zip(range(n_classes), colors):
        plt.plot(recall[i], precision[i], color=color, lw=2,
                 label=f'{labels[i]} (AP = {average_precision[i]:.2f})')

    plt.plot(recall["micro"], precision["micro"],
             label=f'Micro-average (AP = {average_precision["micro"]:.2f})',
             color='deeppink', linestyle=':', linewidth=4)

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.savefig(output_path, dpi=dpi)
    plt.close()

def save_classification_report(report, file_path):

    with open(file_path, "w") as f:
        f.write(report)

def evaluate_and_save(model, data_loader, criterion, device, labels, output_dir, prefix):

    print(f"Evaluating and saving results for {prefix} set...")
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch_data, batch_labels in data_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            with autocast():
                outputs = model(batch_data)
                loss = criterion(outputs, batch_labels)
                probs = torch.nn.functional.softmax(outputs, dim=1)

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(data_loader)
    accuracy = correct / total

    cohen_kappa = cohen_kappa_score(all_labels, all_preds)
    mcc = matthews_corrcoef(all_labels, all_preds)
    precision_macro = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall_macro = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    precision_micro = precision_score(all_labels, all_preds, average='micro', zero_division=0)
    recall_micro = recall_score(all_labels, all_preds, average='micro', zero_division=0)
    f1_micro = f1_score(all_labels, all_preds, average='micro', zero_division=0)
    precision_weighted = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall_weighted = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    cm = confusion_matrix(all_labels, all_preds, labels=range(len(labels)))

    save_confusion_matrix_to_txt(cm, labels, os.path.join(output_dir, f"{prefix}_confusion_matrix.txt"))
    plot_confusion_matrix(all_labels, all_preds, labels, os.path.join(output_dir, f"{prefix}_confusion_matrix.png"))

    report = classification_report(all_labels, all_preds, target_names=labels, zero_division=0)
    save_classification_report(report, os.path.join(output_dir, f"{prefix}_classification_report.txt"))

    print(f"Plotting ROC and PR curves for {prefix} set...")
    y_true_binarized = label_binarize(all_labels, classes=range(len(labels)))
    y_score = np.array(all_probs)

    n_classes = len(labels)

    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    precision = dict()
    recall = dict()
    average_precision = dict()

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_binarized[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        precision[i], recall[i], _ = precision_recall_curve(y_true_binarized[:, i], y_score[:, i])
        average_precision[i] = auc(recall[i], precision[i])

    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_binarized.ravel(), y_score.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    precision["micro"], recall["micro"], _ = precision_recall_curve(y_true_binarized.ravel(), y_score.ravel())
    average_precision["micro"] = auc(recall["micro"], precision["micro"])

    roc_auc_macro = sum(roc_auc[i] for i in range(n_classes)) / n_classes
    pr_auc_macro = sum(average_precision[i] for i in range(n_classes)) / n_classes

    plot_roc_curve(fpr, tpr, roc_auc, labels, os.path.join(output_dir, f"{prefix}_roc_curve.png"))

    plot_pr_curve(precision, recall, average_precision, labels, os.path.join(output_dir, f"{prefix}_pr_curve.png"))

    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'cohen_kappa': cohen_kappa,
        'mcc': mcc,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_micro': precision_micro,
        'recall_micro': recall_micro,
        'f1_micro': f1_micro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'roc_auc_micro': roc_auc["micro"],
        'roc_auc_macro': roc_auc_macro,
        'pr_auc_micro': average_precision["micro"],
        'pr_auc_macro': pr_auc_macro,
        'roc_auc_per_class': {labels[i]: roc_auc[i] for i in range(n_classes)},
        'pr_auc_per_class': {labels[i]: average_precision[i] for i in range(n_classes)},
        'confusion_matrix': cm
    }

    with open(os.path.join(output_dir, f"{prefix}_metrics_summary.txt"), "w") as f:
        f.write(f"{prefix} Set Evaluation Metrics Summary:\n\n")
        f.write(f"Loss: {avg_loss:.6f}\n")
        f.write(f"Accuracy: {accuracy:.6f}\n")
        f.write(f"Cohen's Kappa: {cohen_kappa:.6f}\n")
        f.write(f"MCC: {mcc:.6f}\n\n")

        f.write("Macro average metrics:\n")
        f.write(f"  Precision: {precision_macro:.6f}\n")
        f.write(f"  Recall: {recall_macro:.6f}\n")
        f.write(f"  F1 Score: {f1_macro:.6f}\n")
        f.write(f"  ROC AUC: {roc_auc_macro:.6f}\n")
        f.write(f"  PR AUC: {pr_auc_macro:.6f}\n\n")

        f.write("Micro average metrics:\n")
        f.write(f"  Precision: {precision_micro:.6f}\n")
        f.write(f"  Recall: {recall_micro:.6f}\n")
        f.write(f"  F1 Score: {f1_micro:.6f}\n")
        f.write(f"  ROC AUC: {roc_auc['micro']:.6f}\n")
        f.write(f"  PR AUC: {average_precision['micro']:.6f}\n\n")

        f.write("Weighted average metrics:\n")
        f.write(f"  Precision: {precision_weighted:.6f}\n")
        f.write(f"  Recall: {recall_weighted:.6f}\n")
        f.write(f"  F1 Score: {f1_weighted:.6f}\n\n")

        f.write("Per-class ROC AUC:\n")
        for i in range(n_classes):
            f.write(f"  {labels[i]}: {roc_auc[i]:.6f}\n")
        f.write("\n")

        f.write("Per-class PR AUC:\n")
        for i in range(n_classes):
            f.write(f"  {labels[i]}: {average_precision[i]:.6f}\n")

    print(f"Evaluation and results saving completed for {prefix} set.")
    return metrics

def plot_nested_cv_accuracy(outer_fold_results, output_path, title="Nested Cross-Validation Accuracy", dpi=1200):

    train_acc = outer_fold_results['train_accuracy']
    test_acc = outer_fold_results['test_accuracy']

    fold_indices = np.arange(1, len(train_acc) + 1)
    df_line = pd.DataFrame({
        'Fold': np.concatenate([fold_indices, fold_indices]),
        'Accuracy': np.concatenate([train_acc, test_acc]),
        'Type': ['Train'] * len(train_acc) + ['Test'] * len(test_acc)
    })

    plt.figure(figsize=(10, 6))

    sns.lineplot(data=df_line, x='Fold', y='Accuracy', hue='Type', marker='o', linewidth=2)

    plt.xlabel('Fold', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(title='Dataset', fontsize=10)
    plt.xticks(fold_indices)
    plt.ylim(0, 1.05)

    avg_train = np.mean(train_acc)
    avg_test = np.mean(test_acc)
    plt.axhline(y=avg_train, color='blue', linestyle='--', alpha=0.5)
    plt.axhline(y=avg_test, color='orange', linestyle='--', alpha=0.5)
    plt.text(fold_indices[-1] + 0.1, avg_train, f'Mean: {avg_train:.4f}', va='center', color='blue')
    plt.text(fold_indices[-1] + 0.1, avg_test, f'Mean: {avg_test:.4f}', va='center', color='orange')

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()

def plot_nested_cv_metrics(outer_fold_results, output_path, title="Nested Cross-Validation Performance Metrics", dpi=1200):

    metrics_df = pd.DataFrame({
        'Train Accuracy': outer_fold_results['train_accuracy'],
        'Test Accuracy': outer_fold_results['test_accuracy'],
        'Test Precision': outer_fold_results['test_precision'],
        'Test Recall': outer_fold_results['test_recall'],
        'Test F1': outer_fold_results['test_f1']
    })

    plt.figure(figsize=(12, 6))
    ax = sns.boxplot(data=metrics_df)

    plt.ylabel('Performance Value', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0, 1.05)

    for i, metric in enumerate(metrics_df.columns):
        sns.swarmplot(y=metrics_df[metric], x=[i] * len(metrics_df), color='black', alpha=0.5, size=4)

    for i, col in enumerate(metrics_df.columns):
        mean_val = metrics_df[col].mean()
        plt.text(i, mean_val + 0.03, f'Mean: {mean_val:.4f}', ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()

def plot_nested_cv_confusion_matrix(total_cm, labels, output_path, title="Total Confusion Matrix", dpi=1200):

    plt.figure(figsize=(10, 8))

    cm_norm = total_cm.astype('float') / total_cm.sum(axis=1)[:, np.newaxis]

    sns.heatmap(cm_norm, annot=total_cm, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, cbar=True)

    plt.ylabel('True Class', fontsize=12)
    plt.xlabel('Predicted Class', fontsize=12)
    plt.title(title, fontsize=14)

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()

def plot_nested_cv_roc_curve(fpr, tpr, roc_auc, output_path, title="ROC Curve Comparison", dpi=1200):

    plt.figure(figsize=(10, 6))

    colors = plt.cm.rainbow(np.linspace(0, 1, len(fpr)))

    for i, (fold, fp_rate) in enumerate(fpr.items()):
        plt.plot(fp_rate, tpr[fold], lw=1.5, color=colors[i],
                 label=f'Fold {fold} (AUC = {roc_auc[fold]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1)

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()

def generate_nested_cv_summary_report(summary, output_path, model_type, n_outer_splits):

    with open(output_path, 'w') as f:
        f.write(f"Nested Cross-Validation Results Summary - Model: {model_type}, Outer Folds: {n_outer_splits}\n\n")

        f.write("Average Performance Metrics:\n")
        f.write(f"Accuracy: {summary['avg_accuracy']:.4f} ± {summary['std_accuracy']:.4f}\n")
        f.write(f"Precision (Macro avg): {summary['avg_precision']:.4f} ± {summary['std_precision']:.4f}\n")
        f.write(f"Recall (Macro avg): {summary['avg_recall']:.4f} ± {summary['std_recall']:.4f}\n")
        f.write(f"F1 (Macro avg): {summary['avg_f1']:.4f} ± {summary['std_f1']:.4f}\n\n")

        f.write("Per-fold Performance Metrics:\n")
        for i, acc in enumerate(summary['accuracy']):
            f.write(f"Fold {i+1}:\n")
            f.write(f"  Accuracy: {acc:.4f}\n")
            f.write(f"  Precision: {summary['precision'][i]:.4f}\n")
            f.write(f"  Recall: {summary['recall'][i]:.4f}\n")
            f.write(f"  F1: {summary['f1'][i]:.4f}\n\n")

def evaluate_by_time_groups(model, data_loader, dataset, indices, device, unique_labels, output_dir, split_name):

    if not hasattr(dataset, 'time_labels') or not hasattr(dataset, 'sample_ids'):
        print(f"警告: 数据集缺少time_labels或sample_ids，无法进行时间分组评估")
        return None

    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch_data, batch_labels in data_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            with autocast():
                outputs = model(batch_data)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    time_labels_subset = [dataset.time_labels[i] for i in indices]
    sample_ids_subset = [dataset.sample_ids[i] for i in indices]

    time_groups = defaultdict(list)
    for i, time_label in enumerate(time_labels_subset):
        time_groups[time_label].append(i)

    time_metrics = {}
    results_list = []

    for time_label in sorted(time_groups.keys()):
        group_indices = time_groups[time_label]
        group_preds = all_preds[group_indices]
        group_labels = all_labels[group_indices]
        group_probs = all_probs[group_indices]

        accuracy = np.mean(group_preds == group_labels)

        try:
            precision = precision_score(group_labels, group_preds, average='macro', zero_division=0)
            recall = recall_score(group_labels, group_preds, average='macro', zero_division=0)
            f1 = f1_score(group_labels, group_preds, average='macro', zero_division=0)
        except:
            precision = recall = f1 = 0.0

        cm = confusion_matrix(group_labels, group_preds, labels=range(len(unique_labels)))

        time_metrics[time_label] = {
            'n_samples': len(group_indices),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm
        }

        results_list.append({
            'Time_Label': f"d{time_label}",
            'N_Samples': len(group_indices),
            'Accuracy': f"{accuracy:.4f}",
            'Precision': f"{precision:.4f}",
            'Recall': f"{recall:.4f}",
            'F1_Score': f"{f1:.4f}"
        })

    results_df = pd.DataFrame(results_list)
    csv_path = os.path.join(output_dir, f"{split_name}_metrics_by_time.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"已保存{split_name}集按天数分组的性能指标到: {csv_path}")

    txt_path = os.path.join(output_dir, f"{split_name}_metrics_by_time.txt")
    with open(txt_path, 'w') as f:
        f.write(f"Performance Metrics by Time Groups - {split_name.upper()} Set\n")
        f.write("=" * 80 + "\n\n")

        for time_label in sorted(time_metrics.keys()):
            metrics = time_metrics[time_label]
            f.write(f"Time Label: d{time_label}\n")
            f.write(f"  Number of Samples: {metrics['n_samples']}\n")
            f.write(f"  Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"  Precision (Macro): {metrics['precision']:.4f}\n")
            f.write(f"  Recall (Macro): {metrics['recall']:.4f}\n")
            f.write(f"  F1 Score (Macro): {metrics['f1']:.4f}\n")
            f.write("\n  Confusion Matrix:\n")
            f.write("  " + "\t".join(unique_labels) + "\n")
            for i, label in enumerate(unique_labels):
                f.write(f"  {label}\t" + "\t".join(map(str, metrics['confusion_matrix'][i])) + "\n")
            f.write("\n" + "-" * 80 + "\n\n")

        f.write("Overall Summary:\n")
        f.write(f"  Total Time Groups: {len(time_metrics)}\n")
        f.write(f"  Total Samples: {sum(m['n_samples'] for m in time_metrics.values())}\n")
        avg_accuracy = np.mean([m['accuracy'] for m in time_metrics.values()])
        f.write(f"  Average Accuracy Across Time Groups: {avg_accuracy:.4f}\n")

    print(f"已保存{split_name}集按天数分组的详细报告到: {txt_path}")

    return time_metrics
