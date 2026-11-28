"""Retain absolute theorem support alongside its question-dependent change."""
import math
from relation_equivalence_solution.competition import (
    FEATURE_NAMES as BASE_NAMES, extract, feature_map as original_features,
    question_layout, ids_sha,
)

FEATURE_NAMES = BASE_NAMES + ['equivalence.mean_present_relation_support']


def feature_map(record):
    features = original_features(record)
    if features is None:
        return None
    profiles = record['profiles']
    support = math.fsum(math.fsum(profiles[name + '.T0']) - math.fsum(profiles[name + '.T1'])
                        for name in ['present.canonical', 'present.swapped']) / 2
    if not math.isfinite(support):
        raise RuntimeError('Absolute native theorem support must be finite.')
    return {**features, FEATURE_NAMES[-1]: support}
