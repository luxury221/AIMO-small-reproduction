"""Strict portable inference for the frozen three-feature small-sample probe."""
import math
import hashlib

FEATURE_NAMES = [
    'path.mean_question_log_support',
    'path.maximum_benign_log_drift',
    'internal.benign_to_question_effect_ratio',
]
SCHEMA = 'template-free-linear-readout-v1'


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate(artifact, require_primary=False):
    if not isinstance(artifact, dict):
        raise ValueError('A readout object is required.')
    if artifact.get('schema') != SCHEMA or artifact.get('target') != 'official_is_robust':
        raise ValueError('A fitted official-label readout is required.')
    names = artifact.get('feature_names')
    if (not isinstance(names, list) or not names or not all(isinstance(x, str) for x in names)
            or len(set(names)) != len(names)):
        raise ValueError('A unique nonempty feature schema is required.')
    if any(name not in FEATURE_NAMES for name in names):
        raise ValueError('Unknown prediction feature.')
    for key in ('mean', 'scale', 'weights'):
        values = artifact.get(key)
        if not isinstance(values, list) or len(values) != len(names):
            raise ValueError('Readout dimensions do not match.')
        if not all(finite_number(value) for value in values):
            raise ValueError('Readout values must be finite numbers.')
    if any(value <= 0 for value in artifact['scale']):
        raise ValueError('Every training scale must be positive.')
    if (not finite_number(artifact.get('bias')) or not finite_number(artifact.get('threshold_logit'))
            or artifact['threshold_logit'] != 0.0):
        raise ValueError('A finite bias and the registered zero threshold are required.')
    ids = artifact.get('training_pair_ids', [])
    if not isinstance(ids, list) or not ids or not all(isinstance(value, str) and value for value in ids):
        raise ValueError('Training support identities are required.')
    if (len(ids) != len(set(ids)) or type(artifact.get('training_rows')) is not int
            or artifact['training_rows'] != len(ids)):
        raise ValueError('Training support must be unique and complete.')
    if artifact.get('converged') is not True or artifact.get('test_fixture') is True:
        raise ValueError('Unconverged or fixture readouts cannot be used.')
    expected_config = {'C': 1.0, 'solver': 'lbfgs', 'class_weight': None, 'max_iter': 1000, 'tol': 1e-8}
    if (artifact.get('config') != expected_config or artifact.get('classes') != [0, 1]
            or artifact.get('training_support_sha256') != hashlib.sha256('\n'.join(ids).encode()).hexdigest()
            or artifact.get('data_role') != 'previously_exposed_official_training_only'):
        raise ValueError('The fixed training configuration and support receipt are required.')
    if require_primary and (names != FEATURE_NAMES or len(ids) != 30 or artifact.get('arm') != 'combined'):
        raise ValueError('Production inference requires the fixed combined30 readout.')
    return artifact


def decision(features, artifact):
    validate(artifact)
    if not isinstance(features, dict):
        raise ValueError('A named measured-feature object is required.')
    values = []
    for name, mean, scale, weight in zip(artifact['feature_names'], artifact['mean'],
                                        artifact['scale'], artifact['weights']):
        value = features.get(name)
        if not finite_number(value):
            raise ValueError('Missing or invalid measured feature: ' + name)
        values.append((value - mean) / scale * weight)
    score = math.fsum(values) + artifact['bias']
    if not math.isfinite(score):
        raise ValueError('Nonfinite classification score.')
    return score


def probability(features, artifact):
    score = decision(features, artifact)
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    value = math.exp(score)
    return value / (1.0 + value)


def predict_records(records, artifact):
    """No batch statistics, model IDs, question IDs or label ratios enter inference."""
    return [bool(decision(features, artifact) >= 0.0) for features in records]
