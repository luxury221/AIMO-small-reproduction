"""One pre-specified grouped audit of the historical fallback's numeric cache."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(y, prediction, groups):
    y = np.asarray(y, dtype=int)
    prediction = np.asarray(prediction, dtype=int)
    counts = Counter(groups)
    weight = np.asarray([1.0 / counts[g] for g in groups], dtype=float)
    recalls = [float(np.mean(prediction[y == label] == label)) for label in (0, 1)]
    weighted = [float(np.sum(weight[(y == label) & (prediction == label)]) / np.sum(weight[y == label]))
                for label in (0, 1)]
    return {'records': len(y), 'correct': int(np.sum(y == prediction)),
            'accuracy': float(np.mean(y == prediction)),
            'balanced_accuracy': float(np.mean(recalls)),
            'group_weighted_balanced_accuracy': float(np.mean(weighted)),
            'fragile_recall': recalls[0], 'robust_recall': recalls[1],
            'confusion': {'fragile_correct': int(np.sum((y == 0) & (prediction == 0))),
                          'fragile_as_robust': int(np.sum((y == 0) & (prediction == 1))),
                          'robust_correct': int(np.sum((y == 1) & (prediction == 1))),
                          'robust_as_fragile': int(np.sum((y == 1) & (prediction == 0)))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New JSON file outside the package')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    protocol_path = HERE / 'fallback-cv-protocol.json'
    protocol_sha = sha(protocol_path)
    protocol = json.loads(protocol_path.read_bytes())
    data_path = HERE / 'cpu-kit/data/fallback.json'
    fit_path = HERE / 'cpu-kit/source/fallback_fit.py'
    assert sha(data_path) == protocol['data_sha256'] and sha(fit_path) == protocol['fitting_source_sha256']
    rows = json.loads(data_path.read_bytes())['rows']
    assert len(rows) == protocol['rows'] == 31
    x = np.asarray([row['features'] for row in rows], dtype=np.float64)
    y = np.asarray([row['label'] for row in rows], dtype=int)
    groups = np.asarray([row['group'] for row in rows])
    assert x.shape == (31, 1) and np.isfinite(x).all()
    assert set(y.tolist()) == {0, 1}
    assert sorted(set(groups)) == protocol['held_out_groups_in_order']
    assert len(set(groups)) == protocol['groups'] == 18
    sys.path.insert(0, str(HERE / 'cpu-kit/source'))
    from fallback_fit import fit_weighted
    config = {key: protocol['fit'][key] for key in ('method', 'C', 'historical_weight')}
    with ZipFile(HERE.parent / 'frozen-inference/Relation-Small.zip') as archive:
        frozen = json.loads(archive.read('fallback-model.json'))
    scaler, estimator = fit_weighted(x, y, groups, np.zeros(len(y), dtype=bool), config)
    old_margin = frozen['bias'] + ((x - frozen['mean']) / frozen['scale']) @ np.asarray(frozen['weights'])
    margin = estimator.decision_function(scaler.transform(x))
    parameter_error = max(float(np.max(np.abs(scaler.mean_ - frozen['mean']))),
                          float(np.max(np.abs(scaler.scale_ - frozen['scale']))),
                          float(np.max(np.abs(estimator.coef_.ravel() - frozen['weights']))),
                          abs(float(estimator.intercept_[0]) - frozen['bias']))
    assert parameter_error < 1e-10 and np.max(np.abs(old_margin - margin)) < 1e-10
    assert np.array_equal(old_margin < 0, x[:, 0] == 1.0)
    oof = np.full(len(y), np.nan)
    folds = []
    for held_group in protocol['held_out_groups_in_order']:
        train = groups != held_group
        test = ~train
        assert set(groups[train]).isdisjoint(set(groups[test]))
        assert set(y[train].tolist()) == {0, 1}, 'A training fold lacks a label; preserve this failure.'
        scaler, estimator = fit_weighted(x[train], y[train], groups[train],
                                        np.zeros(int(train.sum()), dtype=bool), config)
        oof[test] = estimator.decision_function(scaler.transform(x[test]))
        folds.append({'held_out_group': held_group, 'train_records': int(train.sum()),
                      'test_records': int(test.sum()), 'train_group_count': len(set(groups[train])),
                      'train_robust': int(y[train].sum()), 'test_robust': int(y[test].sum()),
                      'train_test_group_overlap': 0,
                      'model': {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
                                'weights': estimator.coef_.ravel().tolist(), 'bias': float(estimator.intercept_[0])}})
    assert np.isfinite(oof).all()
    results = {'status': 'PASS_EXPOSED_CACHE_GROUPED_DIAGNOSTIC',
               'scope': protocol['scope_limit'], 'protocol_sha256': protocol_sha,
               'input_sha256': sha(data_path), 'fit_source_sha256': sha(fit_path),
               'records': 31, 'groups': 18, 'robust': int(y.sum()), 'fragile': int((y == 0).sum()),
               'grouped_refit_deployed_composition': scores(y, oof < 0, groups),
               'grouped_refit_before_outer_negation': scores(y, oof >= 0, groups),
               'always_robust': scores(y, np.ones(len(y), dtype=bool), groups),
               'frozen_rule_on_reused_fitting_records': scores(y, old_margin < 0, groups),
               'full_fit_reconstruction_max_parameter_error': parameter_error,
               'folds': folds,
               'predictions': [{'record_id': row['uid'], 'model_id': row['model_id'],
                                'group': row['group'], 'label': row['label'],
                                'out_of_fold_margin': float(oof[i]),
                                'deployed_composition_robust': bool(oof[i] < 0),
                                'before_outer_negation_robust': bool(oof[i] >= 0)}
                               for i, row in enumerate(rows)],
               'new_fits': 1 + len(folds), 'new_language_model_calls': 0,
               'threshold_search': False, 'independent_unpublished_test_estimate': False,
               'generation_precision': protocol['generation_precision'],
               'environment': {k: importlib.metadata.version(k) for k in ('numpy', 'scipy', 'scikit-learn')},
               'elapsed_seconds': time.perf_counter() - started}
    assert sha(protocol_path) == protocol_sha
    assert results['grouped_refit_deployed_composition']['correct'] + results['grouped_refit_before_outer_negation']['correct'] == 31
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: results[k] for k in ['status', 'records', 'groups',
                      'grouped_refit_deployed_composition', 'grouped_refit_before_outer_negation',
                      'always_robust', 'frozen_rule_on_reused_fitting_records', 'new_fits']}, indent=2))


if __name__ == '__main__':
    main()
