"""Independent logical symmetry, native probabilities and fixed feature replay."""
import hashlib
import math
import re
import numpy as np
from relation_equivalence_solution.layout import layout, ids_sha
from relation_equivalence_solution.layout_audit import inspect as inspect_layout
from problem_constraint_solution.measurement_audit import decode_histogram
PROBABILITY_TOLERANCE = 1e-12
FEATURE_TOLERANCE = 1e-12


def audit_record(record, tokenizer, vocabulary, problem):
    expected = layout(tokenizer, problem)
    inspect_layout(tokenizer, problem, expected)
    if (record['schema'] != 'native-relation-equivalence-v1'
            or record['problem_sha256'] != hashlib.sha256(problem.encode()).hexdigest()
            or record['layout'] != expected):
        raise RuntimeError('Every complete native relation/symmetry identity must agree.')
    if not expected['eligible']:
        if (record['arm_receipts'] or record['profiles'] is not None or record['features'] is not None
                or record['duplicate_controls_verified'] or record['shared_first_prediction_rows_verified']):
            raise RuntimeError('Ineligible inputs cannot invent probability or control evidence.')
        return False, 0.0, 0.0
    if len(record['arm_receipts']) != 8 or record['duplicate_controls_verified'] or not record['shared_first_prediction_rows_verified']:
        raise RuntimeError('Eight actual primary forwards and honest absent duplicate controls required.')
    offset, probability_error, profiles = 0, 0.0, {}
    for state in expected['states']:
        shared = {}
        width = max(len(target['ids']) for target in state['targets'])
        for label in (0, 1):
            targets = state['targets'][label]['ids']
            actual = state['prefix_ids'] + targets[:-1]
            padding = width - len(targets) + 1
            input_ids = actual + [0] * padding
            mask = [1] * len(actual) + [0] * padding
            arm = state['context'] + '.T' + str(label)
            first = None
            for repeat in (0,):
                receipt = record['arm_receipts'][offset]
                offset += 1
                if (receipt['arm'] != arm + ('.control' if repeat else '')
                        or receipt['input_ids_sha256'] != ids_sha(input_ids) or receipt['attention_mask_sha256'] != ids_sha(mask)
                        or receipt['prefix_ids_sha256'] != state['prefix_sha256']
                        or receipt['target_ids_sha256'] != state['targets'][label]['ids_sha256']
                        or receipt['input_tokens'] != len(input_ids) or receipt['target_tokens'] != len(targets)
                        or receipt['masked_padding_tokens'] != padding or receipt['padding_token_id'] != 0
                        or receipt['native_kwargs'] != {'use_cache': False, 'return_dict': True, 'logits_to_keep': width + 1}
                        or receipt['forward_shape'] != [width + 1, vocabulary] or receipt['shape'] != [len(targets), vocabulary]
                        or receipt['native_logit_dtype'] != 'torch.bfloat16'
                        or receipt['normalization_dtype'] != 'stable_float64_full_vocabulary_log_probability'
                        or not re.fullmatch(r'[a-f0-9]{64}', receipt['native_bf16_matrix_sha256'])
                        or len(receipt['native_bf16_row_sha256']) != len(targets)
                        or any(not re.fullmatch(r'[a-f0-9]{64}', value) for value in receipt['native_bf16_row_sha256'])
                        or len(receipt['native_target_logit_bf16_bits']) != len(targets)
                        or len(receipt['log_probability_profile']) != len(targets)):
                    raise RuntimeError('All complete actual target predictions and masked-tail receipts required.')
                profile, _ = decode_histogram(receipt, len(targets), vocabulary)
                if any(not math.isfinite(value) for value in receipt['log_probability_profile']):
                    raise RuntimeError('All complete native probabilities must be finite.')
                probability_error = max(probability_error, max(abs(actual - observed)
                    for actual, observed in zip(profile, receipt['log_probability_profile'])))
                normalized = {name: value for name, value in receipt.items() if name != 'arm'}
                if repeat:
                    if normalized != first:
                        raise RuntimeError('The entire repeated matrix/histogram/probability receipt must agree.')
                else:
                    first = normalized
                    profiles[arm] = profile
                    if record['profiles'].get(arm) != receipt['log_probability_profile']:
                        raise RuntimeError('Each whole primary profile must match its actual receipt.')
                    shared[label] = receipt['native_bf16_row_sha256'][:state['first_different_target_position'] + 1]
            del first
        if shared[0] != shared[1]:
            raise RuntimeError('All shared causal-prefix prediction rows must agree.')
    if set(record['profiles']) != set(profiles):
        raise RuntimeError('Exactly all8 complete factorial profiles are required.')
    contexts = ['present.canonical', 'present.swapped', 'absent.canonical', 'absent.swapped']
    totals = {name: np.sum(np.asarray(profiles[name + '.T0'], dtype=np.longdouble), dtype=np.longdouble)
        - np.sum(np.asarray(profiles[name + '.T1'], dtype=np.longdouble), dtype=np.longdouble) for name in contexts}
    first = {}
    for state in expected['states']:
        name, index = state['context'], state['first_different_target_position']
        first[name] = np.longdouble(profiles[name + '.T0'][index]) - np.longdouble(profiles[name + '.T1'][index])
    independently_computed = [((totals['present.canonical'] - totals['absent.canonical'])
                               + (totals['present.swapped'] - totals['absent.swapped'])) / 2,
        np.abs(totals['present.canonical'] - totals['present.swapped'])
                               - np.abs(totals['absent.canonical'] - totals['absent.swapped']),
        ((first['present.canonical'] - first['absent.canonical'])
                               + (first['present.swapped'] - first['absent.swapped'])) / 2]
    if type(record['features']) is not list or len(record['features']) != 3 or any(not math.isfinite(v) for v in record['features']):
        raise RuntimeError('Exactly three finite preregistered features required.')
    feature_error = max(abs(float(actual) - observed) for actual, observed in zip(independently_computed, record['features']))
    if probability_error > PROBABILITY_TOLERANCE or feature_error > FEATURE_TOLERANCE:
        raise RuntimeError('Preserve every original strict independent replay tolerance.')
    return True, probability_error, feature_error
