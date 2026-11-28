"""Numpy-only inference for exported, fold-trained classifiers."""
import numpy as np


def decision(features, artifact):
    if artifact['config']['method'] == 'ensemble':
        values = []
        for member in artifact['members']:
            score = decision(features, member)
            values.append(float(np.tanh(score / 2)) if member['config']['method'] == 'logistic' else score)
        return float(np.mean(values))
    x = np.array([features[name] for name in artifact['feature_names']], dtype=np.float64)
    x = (x - np.array(artifact['mean'])) / np.array(artifact['scale'])
    if not np.isfinite(x).all():
        raise RuntimeError('Invalid classifier feature')
    if artifact['config']['method'] in {'logistic', 'linear_regression'}:
        weights = np.asarray(artifact['weights'])
        if x.shape != weights.shape:
            raise RuntimeError('Classifier dimension mismatch')
        return float(np.dot(x, weights) + artifact['bias'])
    if artifact['config']['method'] == 'forest':
        x = x.astype(np.float32)
        probabilities = []
        for tree in artifact['trees']:
            node = 0
            while tree['left'][node] != -1:
                node = tree['left'][node] if x[tree['feature'][node]] <= tree['threshold'][node] else tree['right'][node]
            probabilities.append(tree['positive'][node])
        return 2 * float(np.mean(probabilities)) - 1
    support = np.array(artifact['support_vectors'])
    kernels = np.exp(-artifact['gamma'] * ((support - x) ** 2).sum(1))
    return float(kernels @ np.array(artifact['dual_coef']) + artifact['bias'])
