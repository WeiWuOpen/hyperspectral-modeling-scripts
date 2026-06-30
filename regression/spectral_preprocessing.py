import numpy as np
from scipy.signal import savgol_filter

def snv_preprocessing(spectra):

    X_mean = np.mean(spectra, axis=1, keepdims=True)

    X_std = np.std(spectra, axis=1, ddof=1, keepdims=True)

    X_std[X_std < 1e-10] = 1.0

    return (spectra - X_mean) / X_std

def msc_preprocessing(spectra, reference=None):

    if reference is None:
        reference = np.mean(spectra, axis=0)

    n_samples, n_wavelengths = spectra.shape
    result = np.zeros_like(spectra)

    for i in range(n_samples):

        fit = np.polyfit(reference, spectra[i], 1)
        a, b = fit[0], fit[1]

        result[i] = (spectra[i] - b) / a

    return result

def sg_preprocessing(spectra, window_length=15, polyorder=3, deriv=0, delta=1.0):

    if window_length % 2 == 0:
        window_length += 1

    if window_length > spectra.shape[1]:
        window_length = (spectra.shape[1]
                         if spectra.shape[1] % 2 != 0
                         else spectra.shape[1] - 1)

    return savgol_filter(spectra, window_length=window_length,
                          polyorder=polyorder, deriv=deriv,
                          delta=delta, axis=1)

def preprocess_spectra(spectra, method='SNV', **kwargs):

    if method.upper() == 'SNV':
        return snv_preprocessing(spectra)
    elif method.upper() == 'MSC':
        return msc_preprocessing(spectra, **kwargs)
    elif method.upper() == 'SG':
        return sg_preprocessing(spectra, **kwargs)
    else:
        raise ValueError(f"未支持的预处理方法: {method}，"
                         f"请使用 'SNV'、'MSC' 或 'SG'")

def feature_selection_and_enhancement(features, importance_threshold=0.01):

    return features
