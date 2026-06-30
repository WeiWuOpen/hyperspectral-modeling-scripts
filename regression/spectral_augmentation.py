import numpy as np
from sklearn.neighbors import NearestNeighbors
from imblearn.over_sampling import SMOTE

def spectral_mixture_augmentation(X, y, n_mixtures=500, alpha_range=(0.6, 0.8)):

    n_samples, n_features = X.shape

    n_neighbors = min(6, n_samples - 1)
    knn = NearestNeighbors(n_neighbors=n_neighbors)
    knn.fit(X)

    X_new = np.zeros((n_mixtures, n_features))
    y_new = np.zeros(n_mixtures)

    for i in range(n_mixtures):

        idx1 = np.random.randint(0, n_samples)

        _, indices = knn.kneighbors(X[idx1].reshape(1, -1))

        neighbor_idx = np.random.choice(indices[0][1:])

        alpha = np.random.uniform(alpha_range[0], alpha_range[1])

        X_new[i] = alpha * X[idx1] + (1 - alpha) * X[neighbor_idx]
        y_new[i] = alpha * y[idx1] + (1 - alpha) * y[neighbor_idx]

    X_augmented = np.vstack((X, X_new))
    y_augmented = np.hstack((y, y_new))

    return X_augmented, y_augmented

def micro_perturbation_augmentation(X, y, n_perturb=500, perturbation_scale=0.003):

    n_samples, n_features = X.shape

    X_new = np.zeros((n_perturb, n_features))
    y_new = np.zeros(n_perturb)

    for i in range(n_perturb):

        idx = np.random.randint(0, n_samples)

        spectrum_range = np.max(X[idx]) - np.min(X[idx])

        perturbation = np.random.normal(0, perturbation_scale * spectrum_range, n_features)

        X_new[i] = X[idx] + perturbation
        y_new[i] = y[idx]

    X_augmented = np.vstack((X, X_new))
    y_augmented = np.hstack((y, y_new))

    return X_augmented, y_augmented

def smote_augmentation(X, y, sampling_strategy=0.8):

    n_bins = min(10, len(np.unique(y)))
    y_bins = np.floor(n_bins * (y - np.min(y)) / (np.max(y) - np.min(y) + 1e-8)).astype(int)

    bin_counts = np.bincount(y_bins)

    if min(bin_counts) < 2:
        print("SMOTE需要每个分箱至少有2个样本，返回原始数据")
        return X, y

    avg_samples = np.mean(bin_counts)

    smote_targets = {}
    for bin_idx in range(len(bin_counts)):
        if bin_counts[bin_idx] < avg_samples:
            target_samples = int(avg_samples * sampling_strategy)
            if target_samples > bin_counts[bin_idx]:
                smote_targets[bin_idx] = target_samples

    if not smote_targets:
        print("SMOTE未找到需要增强的分箱，返回原始数据")
        return X, y

    k_neighbors = max(1, min(5, min(bin_counts)-1))

    try:
        smote = SMOTE(sampling_strategy=smote_targets, k_neighbors=k_neighbors)
        X_resampled, y_bins_resampled = smote.fit_resample(X, y_bins)

        bin_width = (np.max(y) - np.min(y)) / n_bins
        y_resampled = np.min(y) + (y_bins_resampled + 0.5) * bin_width

        original_indices = np.arange(len(y))
        new_indices = np.arange(len(y), len(y_resampled))

        if len(new_indices) > 0:

            knn = NearestNeighbors(n_neighbors=min(2, len(y)))
            knn.fit(X)

            for idx in new_indices:
                _, neighbors = knn.kneighbors(X_resampled[idx].reshape(1, -1))
                n1, n2 = neighbors[0][0], neighbors[0][min(1, len(neighbors[0])-1)]

                alpha = 0.5
                y_resampled[idx] = alpha * y[n1] + (1 - alpha) * y[n2]

        return X_resampled, y_resampled

    except Exception as e:
        print(f"SMOTE生成样本失败: {e}")
        return X, y

def knn_interpolation_augmentation(X, y, n_samples=500, k=5):

    n_original = X.shape[0]

    k_plus_1 = min(k + 1, n_original)
    knn = NearestNeighbors(n_neighbors=k_plus_1)
    knn.fit(X)

    X_new = np.zeros((n_samples, X.shape[1]))
    y_new = np.zeros(n_samples)

    for i in range(n_samples):

        base_idx = np.random.randint(0, n_original)

        distances, indices = knn.kneighbors(X[base_idx].reshape(1, -1))

        distances = distances[0][1:]
        indices = indices[0][1:]

        if np.max(distances) == np.min(distances):
            weights = np.ones(len(distances)) / len(distances)
        else:
            weights = 1.0 / (distances + 1e-8)
            weights = weights / np.sum(weights)

        X_new[i] = np.zeros(X.shape[1])
        for j, (idx, weight) in enumerate(zip(indices, weights)):
            X_new[i] += weight * X[idx]

        y_new[i] = np.sum(weights * y[indices])

    X_augmented = np.vstack((X, X_new))
    y_augmented = np.hstack((y, y_new))

    return X_augmented, y_augmented

def augment_spectral_data(X, y, methods=['mixture', 'perturb', 'knn'],
                         n_samples_total=None, method_weights=None,
                         focus_small_values=True, small_value_threshold=6.0,
                         small_value_ratio=0.8):

    if n_samples_total is None:
        n_samples_total = int(X.shape[0] * 0.8)

    if method_weights is None:
        method_weights = [1.0/len(methods)] * len(methods)
    else:

        total_weight = sum(method_weights)
        method_weights = [w/total_weight for w in method_weights]

    X_aug = X.copy()
    y_aug = y.copy()

    print(f"原始数据: {X.shape[0]} 样本")
    print(f"计划增强: {n_samples_total} 个新样本 (原始数据的{n_samples_total/X.shape[0]*100:.1f}%)")

    if focus_small_values:

        small_indices = np.where(y < small_value_threshold)[0]
        large_indices = np.where(y >= small_value_threshold)[0]

        n_small = len(small_indices)
        n_large = len(large_indices)

        print(f"原始数据中: 小值样本(<{small_value_threshold}): {n_small}个, 大值样本(>={small_value_threshold}): {n_large}个")

        n_small_augment = int(n_samples_total * small_value_ratio)
        n_large_augment = n_samples_total - n_small_augment

        print(f"增强分配: 小值样本将增强 {n_small_augment}个 ({small_value_ratio*100:.1f}%), 大值样本将增强 {n_large_augment}个 ({(1-small_value_ratio)*100:.1f}%)")

        if n_small > 0 and n_small_augment > 0:
            X_small = X[small_indices]
            y_small = y[small_indices]

            X_small_aug, y_small_aug = _augment_subset(
                X_small, y_small, methods, n_small_augment, method_weights
            )

            X_small_aug = X_small_aug[len(X_small):]
            y_small_aug = y_small_aug[len(y_small):]

            print(f"成功增强小值样本: {len(y_small_aug)}个新样本")
        else:
            X_small_aug = np.empty((0, X.shape[1]))
            y_small_aug = np.empty(0)

        if n_large > 0 and n_large_augment > 0:
            X_large = X[large_indices]
            y_large = y[large_indices]

            X_large_aug, y_large_aug = _augment_subset(
                X_large, y_large, methods, n_large_augment, method_weights
            )

            X_large_aug = X_large_aug[len(X_large):]
            y_large_aug = y_large_aug[len(y_large):]

            print(f"成功增强大值样本: {len(y_large_aug)}个新样本")
        else:
            X_large_aug = np.empty((0, X.shape[1]))
            y_large_aug = np.empty(0)

        if len(X_small_aug) > 0 or len(X_large_aug) > 0:
            X_new = np.vstack([X_small_aug, X_large_aug]) if len(X_small_aug) > 0 and len(X_large_aug) > 0 else (X_small_aug if len(X_small_aug) > 0 else X_large_aug)
            y_new = np.hstack([y_small_aug, y_large_aug]) if len(y_small_aug) > 0 and len(y_large_aug) > 0 else (y_small_aug if len(y_small_aug) > 0 else y_large_aug)

            X_aug = np.vstack((X_aug, X_new))
            y_aug = np.hstack((y_aug, y_new))
    else:

        valid_methods = []
        valid_weights = []
        for i, method in enumerate(methods):
            if method.lower() != 'smote':
                valid_methods.append(method)
                if i < len(method_weights):
                    valid_weights.append(method_weights[i])

        if valid_weights and sum(valid_weights) > 0:
            total = sum(valid_weights)
            method_weights = [w/total for w in valid_weights]
        else:
            method_weights = [1.0/len(valid_methods)] * len(valid_methods)

        methods = valid_methods

        if 'smote' in [m.lower() for m in methods]:
            print("警告: SMOTE方法已被系统禁用，将被跳过")

        samples_per_method = [int(n_samples_total * weight) for weight in method_weights]

        remainder = n_samples_total - sum(samples_per_method)
        if remainder > 0 and samples_per_method:

            samples_per_method[0] += remainder

        for i, method in enumerate(methods):
            n_samples = samples_per_method[i]
            if n_samples <= 0:
                continue

            X_temp, y_temp = X.copy(), y.copy()

            try:
                if method.lower() == 'mixture':
                    X_new, y_new = spectral_mixture_augmentation(
                        X_temp, y_temp, n_mixtures=n_samples)

                    X_new, y_new = X_new[len(X_temp):], y_new[len(y_temp):]
                    print(f"混合增强: 生成 {len(y_new)} 个新样本")

                elif method.lower() == 'perturb':
                    X_new, y_new = micro_perturbation_augmentation(
                        X_temp, y_temp, n_perturb=n_samples)

                    X_new, y_new = X_new[len(X_temp):], y_new[len(y_temp):]
                    print(f"微扰动增强: 生成 {len(y_new)} 个新样本")

                elif method.lower() == 'smote':

                    print(f"跳过SMOTE方法，该方法已禁用")
                    continue

                elif method.lower() == 'knn':
                    X_new, y_new = knn_interpolation_augmentation(
                        X_temp, y_temp, n_samples=n_samples)

                    X_new, y_new = X_new[len(X_temp):], y_new[len(y_temp):]
                    print(f"KNN插值增强: 生成 {len(y_new)} 个新样本")

                if len(X_new) > 0:
                    X_aug = np.vstack((X_aug, X_new))
                    y_aug = np.hstack((y_aug, y_new))

            except Exception as e:
                print(f"{method}方法增强失败: {e}，跳过此方法")
                continue

    if focus_small_values:
        final_small = np.sum(y_aug < small_value_threshold)
        final_large = len(y_aug) - final_small
        print(f"增强后数据分布: 小值样本(<{small_value_threshold}): {final_small}个 ({final_small/len(y_aug)*100:.1f}%), 大值样本: {final_large}个 ({final_large/len(y_aug)*100:.1f}%)")

    print(f"增强后总数据量: {X_aug.shape[0]} 样本 (增加了{X_aug.shape[0]-X.shape[0]}个样本)")
    return X_aug, y_aug

def _augment_subset(X_subset, y_subset, methods, n_samples, method_weights):

    samples_per_method = [int(n_samples * weight) for weight in method_weights]

    remainder = n_samples - sum(samples_per_method)
    if remainder > 0:
        samples_per_method[0] += remainder

    X_result = X_subset.copy()
    y_result = y_subset.copy()

    for i, method in enumerate(methods):
        n_method_samples = samples_per_method[i]
        if n_method_samples <= 0:
            continue

        try:
            if method.lower() == 'mixture':
                X_new, y_new = spectral_mixture_augmentation(
                    X_subset, y_subset, n_mixtures=n_method_samples)

                X_new = X_new[len(X_subset):]
                y_new = y_new[len(y_subset):]

            elif method.lower() == 'perturb':
                X_new, y_new = micro_perturbation_augmentation(
                    X_subset, y_subset, n_perturb=n_method_samples)

                X_new = X_new[len(X_subset):]
                y_new = y_new[len(y_subset):]

            elif method.lower() == 'knn':
                X_new, y_new = knn_interpolation_augmentation(
                    X_subset, y_subset, n_samples=n_method_samples)

                X_new = X_new[len(X_subset):]
                y_new = y_new[len(y_subset):]
            else:

                continue

            if len(X_new) > 0:
                X_result = np.vstack((X_result, X_new))
                y_result = np.hstack((y_result, y_new))

        except Exception as e:
            print(f"子集增强失败({method}): {e}")
            continue

    return X_result, y_result
