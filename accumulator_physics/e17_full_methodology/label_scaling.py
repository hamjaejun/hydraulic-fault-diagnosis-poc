"""Training-only label normalization for the E17 multi-output regressors."""
import numpy as np


def fit_label_scale(training_labels):
    observed = np.where(np.isfinite(training_labels), training_labels, np.nan)
    if not np.isfinite(observed).any(axis=0).all():
        raise ValueError("Each regression output requires an observed training label")
    scale = np.nanstd(observed, axis=0)
    return np.nanmean(observed, axis=0), np.where(scale > 0, scale, 1.0)


def masked_mse(prediction, target):
    observed = target.isfinite()
    return ((prediction[observed] - target[observed]) ** 2).mean()
