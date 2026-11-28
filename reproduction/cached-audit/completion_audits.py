"""Fixed reviewer-requested confound and readout-exclusion diagnostics on exposed data."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def correlation(x, y, ranks=True):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    tolerance_x = np.finfo(float).eps * 100 * max(1.0, float(np.max(np.abs(x)))) if len(x) else 0
    tolerance_y = np.finfo(float).eps * 100 * max(1.0, float(np.max(np.abs(y)))) if len(y) else 0
    if len(x) < 3 or np.std(x) <= tolerance_x or np.std(y) <= tolerance_y:
        return None
    if ranks:
        return float(spearmanr(x, y).statistic)
    return float(np.corrcoef(x, y)[0, 1])


def metrics(rows, arm):
    if not rows:
        return None
    y = np.asarray([r['label'] for r in rows], dtype=int)
    pred = np.asarray([r['predictions'][arm] for r in rows], dtype=int)
    group_counts = Counter(r['group'] for r in rows)
    w = np.asarray([1.0 / group_counts[r['group']] for r in rows])
    recalls = {str(k): float(np.mean(pred[y == k] == k)) if np.any(y == k) else None for k in [0, 1]}
    weighted = {str(k): float(np.average(pred[y == k] == k, weights=w[y == k])) if np.any(y == k) else None for k in [0, 1]}
    return {'records': len(rows), 'groups': len(group_counts), 'robust': int(y.sum()),
            'correct': int(np.sum(y == pred)), 'accuracy': float(np.mean(y == pred)),
            'balanced_accuracy': (recalls['0'] + recalls['1']) / 2 if None not in recalls.values() else None,
            'group_weighted_balanced_accuracy': (weighted['0'] + weighted['1']) / 2 if None not in weighted.values() else None,
            'class_recalls': recalls,
            'correct_by_class': {str(k): int(np.sum((y == k) & (pred == k))) for k in [0, 1]}}


def differences(rows):
    left, right = metrics(rows, 'full'), metrics(rows, 'likelihood_only')
    return {'accuracy': left['accuracy'] - right['accuracy'],
            'balanced_accuracy': left['balanced_accuracy'] - right['balanced_accuracy'] if left['balanced_accuracy'] is not None else None}


def cluster_interval(rows, config):
    groups = sorted({r['group'] for r in rows})
    by_group = {g: [r for r in rows if r['group'] == g] for g in groups}
    rng = np.random.default_rng(config['seed'])
    samples = {'accuracy': [], 'balanced_accuracy': []}
    for _ in range(config['replicates']):
        # Preserve every record within each sampled group, including duplicate draws.
        selected = [r for g in rng.choice(groups, size=len(groups), replace=True).tolist() for r in by_group[g]]
        delta = differences(selected)
        for key, value in delta.items():
            if value is not None:
                samples[key].append(value)
    return {'interpretation': config['interpretation'], 'unit': 'statement group',
            'seed': config['seed'], 'requested_replicates': config['replicates'],
            'full_minus_likelihood_only': {key: {'point': differences(rows)[key],
                'percentile_95': [float(x) for x in np.percentile(values, [2.5, 97.5])],
                'valid_replicates': len(values)} for key, values in samples.items()}}


def confounds(rows, names, proxies):
    proxy_map = {r['record_id']: r for r in proxies['records']}
    models = sorted({r['model_id'] for r in rows})
    model_ids = [r['model_id'] for r in rows]
    chars = np.asarray([proxy_map[r['pair_id']]['unicode_characters'] for r in rows], dtype=float)
    words = np.asarray([proxy_map[r['pair_id']]['whitespace_words'] for r in rows], dtype=float)
    y = np.asarray([int(r['is_robust']) for r in rows], dtype=float)
    design = np.column_stack([np.ones(len(rows)), rankdata(np.log1p(chars))] +
                             [np.asarray([m == model for m in model_ids], dtype=float) for model in models[1:]])
    residual_y = rankdata(y) - design @ np.linalg.lstsq(design, rankdata(y), rcond=None)[0]
    report = {'scope': 'Descriptive associations on the previously exposed 43-record cache; no p-values or causal interpretation.',
              'records': len(rows), 'groups': len({r['statement_group'] for r in rows}),
              'rank_control_design_rank': int(np.linalg.matrix_rank(design)),
              'primary_proxy': 'Unicode characters', 'secondary_proxy': 'Whitespace words',
              'features': {}, 'per_model': {}, 'record_proxies': proxies['records']}
    for name in names:
        values = np.asarray([r['features'][name] for r in rows])
        ss_total = float(np.sum((values - np.mean(values)) ** 2))
        ss_between = sum(sum(m == model for m in model_ids) *
                         (float(np.mean([v for v, m in zip(values, model_ids) if m == model])) - float(np.mean(values))) ** 2
                         for model in models)
        residual = rankdata(values) - design @ np.linalg.lstsq(design, rankdata(values), rcond=None)[0]
        report['features'][name] = {
            'spearman_characters': correlation(values, chars), 'spearman_words': correlation(values, words),
            'model_mean_eta_squared': ss_between / ss_total if ss_total else None,
            'partial_rank_label_given_model_and_length': correlation(residual, residual_y, ranks=False),
            'per_model_length_correlation': {model: correlation(
                [v for v, m in zip(values, model_ids) if m == model],
                [v for v, m in zip(chars, model_ids) if m == model]) for model in models}}
    for model in models:
        selected = [r for r in rows if r['model_id'] == model]
        report['per_model'][model] = {'records': len(selected), 'robust': sum(r['is_robust'] for r in selected),
            'features': {name: {'mean': float(np.mean([r['features'][name] for r in selected])),
                                'sample_sd': float(np.std([r['features'][name] for r in selected], ddof=1))}
                         for name in names}}
    return report


def exclusions(rows, support, names, protocol):
    from template_free_readout import decision
    from template_free_training import fit_readout
    groups = sorted({r['statement_group'] for r in rows})
    report = {'scope': 'Exposed-data diagnostic: training excludes groups/models, but all design inputs were already encountered.',
              'protocols': {}, 'new_cpu_fits': 0}
    for kind in ['group', 'group_and_model']:
        cells = [(g, None) for g in groups] if kind == 'group' else sorted({(r['statement_group'], r['model_id']) for r in rows})
        folds, predictions = [], []
        for group, model in cells:
            train = [r for r in support if r['statement_group'] != group and (model is None or r['model_id'] != model)]
            test = [r for r in rows if r['statement_group'] == group and (model is None or r['model_id'] == model)]
            assert test and not {r['pair_id'] for r in train}.intersection(r['pair_id'] for r in test)
            assert all(r['statement_group'] != group for r in train)
            assert model is None or all(r['model_id'] != model for r in train)
            fold = {'excluded_group': group, 'excluded_model': model, 'train_ids': [r['pair_id'] for r in train],
                    'test_ids': [r['pair_id'] for r in test], 'train_robust': sum(r['is_robust'] for r in train),
                    'train_rows': len(train)}
            if {r['is_robust'] for r in train} != {False, True}:
                fold['status'] = 'UNAVAILABLE: training fold lacks one label'
                folds.append(fold)
                continue
            combined = fit_readout(train, names, 'combined')
            likelihood = fit_readout(train, names[:2], 'probability_only')
            report['new_cpu_fits'] += 2
            fold.update({'status': 'OK', 'combined': combined, 'likelihood_only': likelihood})
            for row in test:
                full = float(decision(row['features'], combined))
                ll = float(decision(row['features'], likelihood))
                neutral_features = dict(row['features'])
                neutral_features[names[2]] = combined['mean'][2]
                neutral = float(decision(neutral_features, combined))
                internal_term = combined['weights'][2] * (row['features'][names[2]] - combined['mean'][2]) / combined['scale'][2]
                assert abs((full - neutral) - internal_term) < 1e-10
                predictions.append({'record_id': row['pair_id'], 'group': row['statement_group'],
                    'model_id': row['model_id'], 'label': int(row['is_robust']),
                    'logits': {'full': full, 'neutral': neutral, 'likelihood_only': ll},
                    'predictions': {'full': full >= 0, 'neutral': neutral >= 0, 'likelihood_only': ll >= 0, 'always_robust': True}})
            folds.append(fold)
        assert len({r['record_id'] for r in predictions}) == len(predictions)
        ids = {r['record_id'] for r in predictions}
        for fold in folds:
            if fold['status'] != 'OK':
                continue
            for record in [r for r in predictions if r['record_id'] in fold['test_ids']]:
                # Independently reconstruct each scalar logit from stored fold parameters.
                features = next(r['features'] for r in rows if r['pair_id'] == record['record_id'])
                for arm, artifact in [('full', fold['combined']), ('likelihood_only', fold['likelihood_only'])]:
                    value = artifact['bias'] + math.fsum(w * (features[n] - mu) / scale for n, mu, scale, w in
                        zip(artifact['feature_names'], artifact['mean'], artifact['scale'], artifact['weights']))
                    assert abs(value - record['logits'][arm]) < 1e-10
                    assert (value >= 0) == record['predictions'][arm]
        report['protocols'][kind] = {
            'attempted_folds': len(folds), 'valid_folds': sum(r['status'] == 'OK' for r in folds),
            'evaluation_records': len(predictions), 'unavailable_record_ids': sorted({r['pair_id'] for r in rows} - ids),
            'metrics': {arm: metrics(predictions, arm) for arm in ['full', 'neutral', 'likelihood_only', 'always_robust']},
            'full_vs_neutral': {
                'corrections': sum(r['predictions']['full'] == r['label'] and r['predictions']['neutral'] != r['label'] for r in predictions),
                'added_errors': sum(r['predictions']['full'] != r['label'] and r['predictions']['neutral'] == r['label'] for r in predictions)},
            'conditional_cluster_intervals': cluster_interval(predictions, protocol['exclusion_analysis']['bootstrap']) if predictions else None,
            'folds': folds, 'predictions': predictions}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New output directory; existing paths refused')
    args = parser.parse_args()
    assert not args.output.exists()
    protocol = read(HERE / 'completion-protocol.json')
    for name, expected in protocol['input_sha256'].items():
        assert sha(HERE.parent / name) == expected, name
    proxies = read(HERE / 'length-proxies.json')
    rows = read(HERE / 'cpu-kit/data/combined64-records43.json')
    matrix = read(HERE / 'cpu-kit/data/combined64.json')
    by_id = {r['pair_id']: r for r in rows}
    support = [by_id[r['pair_id']] for r in matrix['rows']]
    assert len(rows) == 43 and len(support) == 30
    names = list(matrix['feature_names'])
    assert len(names) == 3
    assert len({r['statement_group'] for r in support}) == 20
    assert {r['pair_id'] for r in rows} == {r['record_id'] for r in proxies['records']}
    sys.path.insert(0, str(HERE / 'cpu-kit/source'))
    with threadpool_limits(limits=1):
        confound_result = confounds(rows, names, proxies)
        exclusion_result = exclusions(rows, support, names, protocol)
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = {'protocol_sha256': sha(HERE / 'completion-protocol.json'),
                  'proxy_sha256': sha(HERE / 'length-proxies.json'), 'new_language_model_calls': 0,
                  'frozen_deployments_changed': False}
    confound_result.update(provenance)
    exclusion_result.update(provenance)
    dump(args.output / 'confounds.json', confound_result)
    dump(args.output / 'group-exclusion.json', exclusion_result)
    print(json.dumps({'records': 43, 'new_cpu_fits': exclusion_result['new_cpu_fits'],
        'groups': confound_result['groups'], 'protocols': {k: {'folds': v['valid_folds'], 'records': v['evaluation_records'],
            'full': v['metrics']['full'], 'likelihood_only': v['metrics']['likelihood_only']}
            for k, v in exclusion_result['protocols'].items()}}, indent=2))


if __name__ == '__main__':
    main()
