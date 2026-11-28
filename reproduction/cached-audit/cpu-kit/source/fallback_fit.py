import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier

def fit_weighted(x, y, groups, is_historical, config):
    weights = np.array([1 / np.sum(groups == g) for g in groups])
    weights[is_historical] *= config['historical_weight']
    active = weights > 0
    x, y, weights = x[active], y[active], weights[active]
    for label in [0, 1]:
        weights[y == label] *= len(y) / (2 * weights[y == label].sum())
    # Preserve the intended regularization strength when excluding historical data.
    weights *= len(y) / weights.sum()
    scaler = StandardScaler()
    scaler.mean_ = np.average(x, axis=0, weights=weights)
    scaler.var_ = np.average((x - scaler.mean_) ** 2, axis=0, weights=weights)
    scaler.scale_ = np.sqrt(np.maximum(scaler.var_, 0))
    scaler.scale_[np.ptp(x, axis=0) < 1e-12] = 1.0
    scaler.n_features_in_ = x.shape[1]
    scaler.n_samples_seen_ = float(weights.sum())
    if config['method'] == 'forest':
        estimator = ExtraTreesClassifier(n_estimators=256, max_depth=3, min_samples_leaf=3,
                                         max_features=0.7, random_state=42, n_jobs=2)
    else:
        estimator = LogisticRegression(C=config['C'], max_iter=3000, random_state=42)
    estimator.fit(scaler.transform(x), y, sample_weight=weights)
    return scaler, estimator
