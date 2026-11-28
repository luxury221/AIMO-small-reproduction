"""Eight complete native-BF16 forwards; duplicate reproducibility is checked offline."""
import base64
import hashlib
import math
import struct
import zlib
import numpy as np
from relation_equivalence_solution.fast_normalization import normalize_and_histogram
from relation_equivalence_solution.layout import FEATURE_NAMES, ids_sha, layout, forward_input
SCHEMA = 'native-relation-equivalence-v1'


def histogram(bits):
    rows, vocabulary = bits.shape
    pointers, values, counts = [0], [], []
    for row in bits:
        frequencies = np.bincount(row, minlength=65536)
        active = np.flatnonzero(frequencies)
        values.append(active.astype('<u2'))
        counts.append(frequencies[active].astype('<u4'))
        pointers.append(pointers[-1] + len(active))
    return (struct.pack('<III', rows, vocabulary, pointers[-1])
        + np.asarray(pointers, dtype='<u4').tobytes()
        + np.concatenate(values).tobytes() + np.concatenate(counts).tobytes())


def features_from_profiles(profiles, document):
    contexts = ['present.canonical', 'present.swapped', 'absent.canonical', 'absent.swapped']
    odds = {name: math.fsum(profiles[name + '.T0']) - math.fsum(profiles[name + '.T1']) for name in contexts}
    first = {}
    for state in document['states']:
        name, i = state['context'], state['first_different_target_position']
        first[name] = profiles[name + '.T0'][i] - profiles[name + '.T1'][i]
    values = [((odds['present.canonical'] - odds['absent.canonical'])
               + (odds['present.swapped'] - odds['absent.swapped'])) / 2,
        abs(odds['present.canonical'] - odds['present.swapped'])
               - abs(odds['absent.canonical'] - odds['absent.swapped']),
        ((first['present.canonical'] - first['absent.canonical'])
               + (first['present.swapped'] - first['absent.swapped'])) / 2]
    if any(not math.isfinite(value) for value in values):
        raise RuntimeError('Exactly three finite complete equivalence features are required.')
    return values


def measure(model, tokenizer, problem, device):
    import torch
    document = layout(tokenizer, problem)
    record = {'schema': SCHEMA, 'problem_sha256': hashlib.sha256(problem.encode()).hexdigest(),
        'layout': document, 'arm_receipts': [], 'profiles': None, 'features': None,
        'duplicate_controls_verified': False, 'shared_first_prediction_rows_verified': False}
    if not document['eligible']:
        return record
    vocabulary = int(model.get_output_embeddings().weight.shape[0])
    profiles = {}
    with torch.inference_mode():
        for state in document['states']:
            common = {}
            for label in (0, 1):
                targets = state['targets'][label]['ids']
                input_ids, attention_mask, retained_rows = forward_input(state, label)
                arm = state['context'] + '.T' + str(label)
                first = first_bits = None
                tokens = torch.tensor([input_ids], dtype=torch.long, device=device)
                mask = torch.tensor([attention_mask], dtype=torch.long, device=device)
                for repeat in (0,):
                    output = model(input_ids=tokens, attention_mask=mask, use_cache=False,
                        return_dict=True, logits_to_keep=retained_rows)
                    all_logits = output.logits[0]
                    if all_logits.dtype != torch.bfloat16 or tuple(all_logits.shape) != (retained_rows, vocabulary):
                        raise RuntimeError('Exact complete padded native BF16 prediction shape required.')
                    bits = all_logits[:len(targets)].view(torch.int16).cpu().numpy().view('<u2')
                    if np.any((bits & 0x7f80) == 0x7f80):
                        raise RuntimeError('Every complete target prediction logit must be finite native BF16.')
                    if repeat:
                        # Every repeated forward is still executed and its
                        # entire native matrix must agree byte for byte.
                        if not np.array_equal(bits, first_bits):
                            raise RuntimeError('Every repeated complete native relation matrix must agree exactly.')
                        record['arm_receipts'].append(dict(first, arm=arm + '.control'))
                        del output, all_logits, bits
                        continue
                    profile, raw_histogram = normalize_and_histogram(bits, targets)
                    receipt = {'arm': arm + ('.control' if repeat else ''),
                        'input_ids_sha256': ids_sha(input_ids), 'attention_mask_sha256': ids_sha(attention_mask),
                        'prefix_ids_sha256': state['prefix_sha256'], 'target_ids_sha256': state['targets'][label]['ids_sha256'],
                        'input_tokens': len(input_ids), 'target_tokens': len(targets),
                        'masked_padding_tokens': attention_mask.count(0), 'padding_token_id': 0,
                        'native_kwargs': {'use_cache': False, 'return_dict': True, 'logits_to_keep': retained_rows},
                        'forward_shape': [retained_rows, vocabulary], 'shape': [len(targets), vocabulary],
                        'native_logit_dtype': 'torch.bfloat16',
                        'normalization_dtype': 'stable_float64_full_vocabulary_log_probability',
                        'native_bf16_matrix_sha256': hashlib.sha256(bits.tobytes()).hexdigest(),
                        'native_bf16_row_sha256': [hashlib.sha256(row.tobytes()).hexdigest() for row in bits],
                        'native_target_logit_bf16_bits': bits[np.arange(len(targets)), targets].astype(int).tolist(),
                        'histogram_sha256': hashlib.sha256(raw_histogram).hexdigest(),
                        'histogram_base64_zlib': base64.b64encode(zlib.compress(raw_histogram)).decode(),
                        'log_probability_profile': profile}
                    record['arm_receipts'].append(receipt)
                    normalized = {name: value for name, value in receipt.items() if name != 'arm'}
                    if repeat:
                        if normalized != first:
                            raise RuntimeError('Every repeated complete native relation matrix must agree exactly.')
                    else:
                        first = normalized
                        first_bits = bits.copy()
                        profiles[arm] = profile
                        common[label] = receipt['native_bf16_row_sha256'][:state['first_different_target_position'] + 1]
                    del output, all_logits, bits, raw_histogram
                del tokens, mask, first, first_bits
            if common[0] != common[1]:
                raise RuntimeError('All paired shared causal-prefix prediction rows must agree exactly.')
    if len(record['arm_receipts']) != 8 or len(profiles) != 8:
        raise RuntimeError('Exactly8 actual complete relation arms required; duplicate forwards are omitted.')
    record.update({'profiles': profiles, 'features': features_from_profiles(profiles, document),
        'duplicate_controls_verified': False, 'shared_first_prediction_rows_verified': True})
    return record
