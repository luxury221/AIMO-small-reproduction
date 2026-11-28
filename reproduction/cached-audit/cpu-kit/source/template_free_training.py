"""One fixed train-only standardization and C=1 logistic fit; no model selection."""
import hashlib
import warnings

from template_free_readout import FEATURE_NAMES, SCHEMA, decision, finite_number, validate


def fit_readout(rows, feature_names, arm):
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if not rows or any(type(row.get('is_robust')) is not bool for row in rows):
        raise ValueError('Training rows require explicit boolean official labels.')
    ids = [row['pair_id'] for row in rows]
    if any(not isinstance(value, str) or not value for value in ids):
        raise ValueError('Nonempty training identities are required.')
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate training records.')
    arms = {'probability_only': FEATURE_NAMES[:2], 'internal_only': FEATURE_NAMES[2:], 'combined': FEATURE_NAMES}
    if arm not in arms or feature_names != arms[arm]:
        raise ValueError('The exact registered ablation feature order is required.')
    if any(not finite_number(row.get('features', {}).get(name)) for row in rows for name in feature_names):
        raise ValueError('Training features must be finite numeric values, excluding bool and strings.')
    x = np.array([[row['features'][name] for name in feature_names] for row in rows], dtype=np.float64)
    y = np.array([int(row['is_robust']) for row in rows], dtype=np.int64)
    if not np.isfinite(x).all() or set(y.tolist()) != {0, 1}:
        raise ValueError('Finite measurements and both training classes are required.')
    scaler = StandardScaler().fit(x)
    standardized = scaler.transform(x)
    fitted = LogisticRegression(C=1.0, solver='lbfgs', class_weight=None,
                                max_iter=1000, tol=1e-8, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        fitted.fit(standardized, y)
    if list(fitted.classes_) != [0, 1] or int(fitted.n_iter_[0]) >= 1000:
        raise RuntimeError('The fixed classifier did not converge with the required label orientation.')
    artifact = {'schema': SCHEMA, 'target': 'official_is_robust', 'arm': arm,
                'feature_names': list(feature_names), 'mean': scaler.mean_.tolist(),
                'scale': scaler.scale_.tolist(), 'weights': fitted.coef_[0].tolist(),
                'bias': float(fitted.intercept_[0]), 'threshold_logit': 0.0,
                'training_pair_ids': ids, 'training_rows': len(rows), 'converged': True,
                'iterations': int(fitted.n_iter_[0]), 'classes': [0, 1],
                'training_support_sha256': hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                'config': {'C': 1.0, 'solver': 'lbfgs', 'class_weight': None,
                           'max_iter': 1000, 'tol': 1e-8},
                'data_role': 'previously_exposed_official_training_only',
                'independent_generalization_established': False}
    validate(artifact)
    replay = np.array([decision(row['features'], artifact) for row in rows])
    error = float(np.max(np.abs(replay - fitted.decision_function(standardized))))
    if error > 1e-10:
        raise RuntimeError('Portable readout differs from the fitted classifier.')
    artifact['portable_logit_max_error'] = error
    return artifact
