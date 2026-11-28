import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def fit(x, y, groups, offset, c):
    if set(y) != {0,1}:
        raise RuntimeError('Eligible correction training fold lacks a class.')
    weight = np.array([1/np.sum(groups == g) for g in groups], dtype=float)
    for label in [0,1]:
        weight[y == label] *= len(y)/(2*weight[y == label].sum())
    weight *= len(y)/weight.sum()
    mean = np.average(x, axis=0, weights=weight)
    variance = np.average((x-mean)**2, axis=0, weights=weight)
    scale = np.sqrt(variance)
    scale[np.ptp(x,axis=0)<1e-12] = 1
    matrix = np.column_stack([np.ones(len(x)), (x-mean)/scale])

    def objective(theta):
        margin = offset + matrix @ theta
        loss = np.dot(weight, np.logaddexp(0,margin) - y*margin) + np.dot(theta,theta)/(2*c)
        gradient = matrix.T @ (weight*(expit(margin)-y)) + theta/c
        return loss, gradient

    result = minimize(objective, np.zeros(matrix.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter':2000,'ftol':1e-12,'gtol':1e-8})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError('Fixed correction optimizer failed.')
    return mean, scale, result.x
