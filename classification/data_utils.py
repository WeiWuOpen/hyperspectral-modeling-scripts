import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader, Subset
import os
import pickle
from collections import Counter

from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.model_selection import StratifiedKFold

class SpectraDataset(Dataset):

    def __init__(self, data, labels):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def filter_wavelength_range(spectra_data, wavelengths, min_wavelength=400, max_wavelength=950):

    wavelength_mask = (wavelengths >= min_wavelength) & (wavelengths <= max_wavelength)
    valid_indices = np.where(wavelength_mask)[0]

    if len(valid_indices) == 0:
        print(f"Warning: No valid wavelengths found in range {min_wavelength} - {max_wavelength}")
        return spectra_data, wavelengths

    print(f"Applying wavelength filter: Original wavelengths: {len(wavelengths)}, After filtering: {len(valid_indices)} (Range: {min_wavelength} - {max_wavelength} nm)")

    filtered_data = spectra_data[:, wavelength_mask]
    filtered_wavelengths = wavelengths[wavelength_mask]

    return filtered_data, filtered_wavelengths

def load_data_from_csv(file_path, hours=None, wavelength_range=None, preproc_method=None, hard_sample_threshold=2, **preproc_kwargs):

    print(f"正在从CSV文件 {file_path} 加载数据...")
    data = pd.read_csv(file_path, delimiter=',')

    id_column = data.columns[0]
    sample_ids = data[id_column]

    labels = sample_ids.apply(lambda x: x.split('-')[0])

    time_labels = []
    try:

        for sample_id in sample_ids:
            parts = sample_id.split('-')
            if len(parts) > 1:

                time_str = parts[1]

                time_str = time_str.replace("d", "").replace("h", "")
                try:
                    time_labels.append(int(time_str))
                except ValueError:
                    time_labels.append(0)
            else:
                time_labels.append(0)
    except:
        print("无法从ID中提取天数信息，所有样本将被设置为容易样本（时间标签=0）。")
        time_labels = [0 for _ in range(len(sample_ids))]

    time_distribution = dict([(t, time_labels.count(t)) for t in set(time_labels)])
    print(f"时间标签分布: {time_distribution}")
    print(f"总样本数: {len(time_labels)}")

    if hours:
        hour_mask = [t in hours for t in time_labels]
    else:
        hour_mask = [True] * len(time_labels)

    filtered_indices = np.where(hour_mask)[0]
    filtered_labels = labels[filtered_indices].values
    filtered_time_labels = [time_labels[i] for i in filtered_indices]

    spectral_columns = data.columns[1:]
    spectra_data = data[spectral_columns].values[filtered_indices]

    try:
        wavelengths = np.array([float(col) for col in spectral_columns])
    except:
        wavelengths = np.arange(spectra_data.shape[1])
        print("无法从列名提取波长信息，使用索引作为波长值")

    print(f"成功提取波长信息，波长范围: {wavelengths[0]} - {wavelengths[-1]}，波长数量: {len(wavelengths)}")

    if preproc_method is not None and preproc_method.upper() != 'NONE':
        from spectral_preprocessing import preprocess_spectra
        print(f"应用 {preproc_method} 预处理方法...")
        spectra_data = preprocess_spectra(spectra_data, method=preproc_method, **preproc_kwargs)

    if wavelength_range is not None:
        min_wl, max_wl = wavelength_range
        spectra_data, wavelengths = filter_wavelength_range(spectra_data, wavelengths, min_wl, max_wl)

    hard_samples = sum(1 for t in filtered_time_labels if t <= hard_sample_threshold)
    easy_samples = len(filtered_time_labels) - hard_samples
    print(f"筛选后样本分布: 容易样本={easy_samples}个, 困难样本={hard_samples}个")
    print("数据加载和预处理完成。")

    filtered_sample_ids = sample_ids.iloc[filtered_indices].tolist()

    original_filtered_data = data.iloc[filtered_indices].copy()

    return spectra_data, filtered_labels, wavelengths, filtered_time_labels, filtered_sample_ids, original_filtered_data

def prepare_dataset(spectra_data, labels, time_labels=None, output_dir=None, hard_sample_threshold=2,
                   sample_ids=None, wavelengths=None, original_data=None):

    unique_labels = sorted(set(labels))

    if 'CK' in unique_labels:
        unique_labels.remove('CK')
        unique_labels = ['CK'] + unique_labels

    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    labels_idx = [label_to_idx[label] for label in labels]

    if output_dir is not None:
        with open(os.path.join(output_dir, "label_to_idx_mapping.txt"), "w") as f:
            for label, idx in label_to_idx.items():
                f.write(f"{label}: {idx}\n")

        with open(os.path.join(output_dir, "label_to_idx_mapping.pkl"), "wb") as f:
            pickle.dump(label_to_idx, f)

        with open(os.path.join(output_dir, "idx_to_label_mapping.pkl"), "wb") as f:
            idx_to_label = {idx: label for label, idx in label_to_idx.items()}
            pickle.dump(idx_to_label, f)

        if time_labels is not None:
            time_stats = dict([(t, time_labels.count(t)) for t in set(time_labels)])
            with open(os.path.join(output_dir, "time_labels_stats.txt"), "w") as f:
                f.write("时间标签统计信息:\n")
                for t, count in time_stats.items():
                    f.write(f"  时间点 {t}: {count} 样本\n")
                hard_samples = sum(1 for t in time_labels if t <= hard_sample_threshold)
                f.write(f"\n困难样本总数: {hard_samples}\n")
                f.write(f"容易样本总数: {len(time_labels) - hard_samples}\n")

    dataset = SpectraDataset(spectra_data, labels_idx)

    if time_labels is not None:
        dataset.time_labels = time_labels
    if sample_ids is not None:
        dataset.sample_ids = sample_ids
    if wavelengths is not None:
        dataset.wavelengths = wavelengths
    if original_data is not None:
        dataset.original_data = original_data

    return dataset, unique_labels, label_to_idx

def save_split_data_to_csv(dataset, indices, split_name, output_dir, wavelengths=None):

    if not hasattr(dataset, 'sample_ids') or not hasattr(dataset, 'original_data'):
        print(f"警告: 数据集缺少必要的元数据，无法保存{split_name}数据")
        return

    split_ids = [dataset.sample_ids[i] for i in indices]

    original_df = dataset.original_data
    id_column = original_df.columns[0]
    split_df = original_df[original_df[id_column].isin(split_ids)].copy()

    output_file = os.path.join(output_dir, f"{split_name}_data.csv")
    split_df.to_csv(output_file, index=False)
    print(f"已保存{split_name}数据集到: {output_file} ({len(split_df)}个样本)")

    id_list_file = os.path.join(output_dir, f"{split_name}_sample_ids.txt")
    with open(id_list_file, 'w') as f:
        for sample_id in split_ids:
            f.write(f"{sample_id}\n")
    print(f"已保存{split_name}样本ID列表到: {id_list_file}")

def create_data_loaders(dataset, batch_size, num_workers, fold_idx=None, n_splits=10, test_size=0.1, seed=123):

    if fold_idx is not None:

        outer_split = StratifiedShuffleSplit(
            n_splits=n_splits, test_size=test_size, random_state=seed
        )

        splits = list(outer_split.split(dataset.data.numpy(), dataset.labels.numpy()))
        train_val_idx, test_idx = splits[fold_idx]

        inner_split = StratifiedShuffleSplit(
            n_splits=1, test_size=0.1111, random_state=seed + fold_idx
        )

        X_train_val = dataset.data.numpy()[train_val_idx]
        y_train_val = dataset.labels.numpy()[train_val_idx]

        train_idx_fold, val_idx_fold = next(inner_split.split(X_train_val, y_train_val))

        train_indices = train_val_idx[train_idx_fold]
        val_indices = train_val_idx[val_idx_fold]
        test_indices = test_idx
    else:

        indices = np.arange(len(dataset))
        train_indices, test_indices = train_test_split(
            indices, test_size=test_size,
            stratify=dataset.labels.numpy(), random_state=seed
        )

        train_indices, val_indices = train_test_split(
            train_indices, test_size=0.1111,
            stratify=dataset.labels.numpy()[train_indices], random_state=seed
        )

    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)
    test_subset = Subset(dataset, test_indices)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True
    )

    val_loader = DataLoader(
        val_subset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True
    )

    test_loader = DataLoader(
        test_subset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader, train_indices, val_indices, test_indices

def create_nested_cv_splits(dataset, n_outer_splits=5, n_inner_splits=5, test_size=0.1, seed=123):

    labels = dataset.labels.numpy()

    if hasattr(dataset, 'time_labels'):
        time_labels = np.array(dataset.time_labels)

        composite_labels = np.array([f"{labels[i]}_{time_labels[i]}" for i in range(len(labels))])

        label_counts = Counter(composite_labels)

        stratify_labels = []
        for i, comp_label in enumerate(composite_labels):
            if label_counts[comp_label] >= n_outer_splits:
                stratify_labels.append(comp_label)
            else:

                stratify_labels.append(str(labels[i]))
        stratify_labels = np.array(stratify_labels)

        print(f"使用复合分层（类别+天数）进行数据划分，确保每个fold包含所有天数的数据")
        print(f"共有 {len(set(stratify_labels))} 个不同的分层组")
    else:
        stratify_labels = labels
        print("警告: 数据集缺少时间标签，仅使用类别进行分层")

    outer_skf = StratifiedKFold(n_splits=n_outer_splits, shuffle=True, random_state=seed)
    outer_splits = list(outer_skf.split(np.zeros(len(stratify_labels)), stratify_labels))

    for fold_idx, (train_idx, test_idx) in enumerate(outer_splits):
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]
        if hasattr(dataset, 'time_labels'):
            train_times = time_labels[train_idx]
            test_times = time_labels[test_idx]
            print(f"Fold {fold_idx+1}: 训练集-类别分布{dict(Counter(train_labels))}, 天数分布{dict(Counter(train_times))}")
            print(f"         测试集-类别分布{dict(Counter(test_labels))}, 天数分布{dict(Counter(test_times))}")

    inner_splits_dict = {}
    for i, (train_idx, _) in enumerate(outer_splits):
        inner_stratify = stratify_labels[train_idx]
        inner_skf = StratifiedKFold(n_splits=n_inner_splits, shuffle=True, random_state=seed+i)
        inner_splits = list(inner_skf.split(np.zeros(len(train_idx)), inner_stratify))

        mapped_inner_splits = []
        for inner_train, inner_val in inner_splits:
            mapped_inner_train = train_idx[inner_train]
            mapped_inner_val = train_idx[inner_val]
            mapped_inner_splits.append((mapped_inner_train, mapped_inner_val))

        inner_splits_dict[i] = mapped_inner_splits

    return outer_splits, inner_splits_dict

def prepare_nested_cv_data(dataset, outer_fold_idx, inner_fold_idx, outer_splits, inner_splits_dict, batch_size, num_workers):

    outer_train_idx, outer_test_idx = outer_splits[outer_fold_idx]

    if inner_fold_idx is not None:

        inner_train_idx, inner_val_idx = inner_splits_dict[outer_fold_idx][inner_fold_idx]

        train_subset = Subset(dataset, inner_train_idx)
        val_subset = Subset(dataset, inner_val_idx)
        test_subset = Subset(dataset, outer_test_idx)
    else:

        inner_train_idx = outer_train_idx
        inner_val_idx = None
        train_subset = Subset(dataset, outer_train_idx)
        val_subset = None
        test_subset = Subset(dataset, outer_test_idx)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True
    )

    val_loader = None
    if val_subset is not None:
        val_loader = DataLoader(
            val_subset, batch_size=batch_size,
            shuffle=False, num_workers=num_workers, pin_memory=True
        )

    test_loader = DataLoader(
        test_subset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader, inner_train_idx, inner_val_idx, outer_test_idx

def load_data(file_path, sheet_name=None, hours=None, wavelength_range=None, preproc_method=None, **preproc_kwargs):

    return load_data_from_csv(file_path, hours, wavelength_range, preproc_method, **preproc_kwargs)
