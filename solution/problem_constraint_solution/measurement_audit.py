"""Independent input reconstruction and histogram replay for the fixed contrast."""
import base64
import hashlib
import json
import math
import re
import struct
import zlib

import numpy as np

PROBABILITY_TOLERANCE = 1e-12
FEATURE_TOLERANCE = 1e-12


def ids_sha(values):
    return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()


def independent_layout(tokenizer, problem):
    from certificates import derive
    from certificate_audit import audit
    certificate = derive(problem)
    if certificate['eligible']:
        proof = audit(problem, certificate)
        if not proof['certified']:
            raise RuntimeError('Every measured relation needs an independent exact certificate.')
    encoded = tokenizer(problem, add_special_tokens=False, return_offsets_mapping=True)
    question_ids = list(encoded['input_ids'])
    offsets = [list(pair) for pair in encoded['offset_mapping']]
    patterns = [r'(?<!\\)\$\$.*?(?:\$\$|\Z)|(?<!\\)\$.*?(?:(?<!\\)\$|\Z)|\\\(.*?(?:\\\)|\Z)|\\\[.*?(?:\\\]|\Z)',
                r'(?<![\w.])[+-]?\d+(?:\.\d+)?(?:/\d+)?(?![\w.])']
    math_mask = set()
    for pattern in patterns:
        for match in re.finditer(pattern, problem, re.DOTALL):
            math_mask.update(i for i in range(match.start(),match.end()) if not problem[i].isspace())
    ownership = {'math': [], 'prose': []}
    for i, (left,right) in enumerate(offsets):
        if left<right:
            if any(j in math_mask for j in range(left,right)):
                ownership['math'].append(i)
            elif any(c.isalpha() for c in problem[left:right]):
                ownership['prose'].append(i)
    target = {'target_ids': question_ids, 'target_ids_sha256': ids_sha(question_ids), 'offsets': offsets,
              'math_positions': ownership['math'], 'prose_positions': ownership['prose'],
              'tokens': len(question_ids), 'text_sha256': hashlib.sha256(problem.encode()).hexdigest()}
    reasons = []
    if not certificate['eligible']:
        return {'eligible': False, 'reasons': [certificate['reason']], 'certificate': certificate,
                'question_target': target, 'states': []}
    if len(question_ids)<1 or len(question_ids)>2048:
        reasons.append('original_question_outside_complete2048_limit')
    states = []
    for context in ('present','absent'):
        instruction = 'State a necessary mathematical relation implied by the problem conditions.'
        content = (problem+'\n\n' if context=='present' else '')+instruction
        prompt = tokenizer.apply_chat_template([dict(role='user',content=content)],tokenize=False,
                                               add_generation_prompt=True,enable_thinking=True)
        prompt += certificate['definitions']+'\nA necessary mathematical relation is:'
        if content not in prompt:
            raise RuntimeError('Complete native user content must remain present.')
        prefix = list(tokenizer.encode(prompt,add_special_tokens=False))
        if not 1<=len(prefix)<=2048:
            reasons.append(context+'_prefix_outside2048')
        labels = {}
        for label,key in [('valid','true_target'),('invalid','false_target')]:
            sequence = list(tokenizer.encode(prompt+certificate[key],add_special_tokens=False))
            preserved = sequence[:len(prefix)]==prefix
            continuation = sequence[len(prefix):] if preserved else []
            if not preserved:
                reasons.append(context+'_'+label+'_prefix_retokenized')
            if len(continuation)<1 or len(continuation)>256 or len(sequence)>4096:
                reasons.append(context+'_'+label+'_target_outside_limits')
            labels[label] = {'prefix_preserved': preserved, 'target_ids': continuation,
                'target_sha256': ids_sha(continuation), 'sequence_sha256': ids_sha(sequence),
                'whole_sequence_tokens': len(sequence)}
        true,false = labels['valid']['target_ids'],labels['invalid']['target_ids']
        positions = [i for i in range(min(len(true),len(false))) if true[i]!=false[i]]
        if len(true)!=len(false) or not positions:
            reasons.append(context+'_relation_targets_not_distinct_equal_length')
        states.append({'context': context, 'prompt': prompt, 'prefix_ids': prefix,
            'prefix_sha256': ids_sha(prefix), 'targets': labels,
            'first_changed_target_position': min(positions) if positions else None,
            'changed_target_positions': positions})
    if any(states[0]['targets'][label]['target_ids']!=states[1]['targets'][label]['target_ids']
           for label in ('valid','invalid')):
        reasons.append('relation_target_tokenization_varies_by_context')
    return {'eligible': not reasons, 'reasons': reasons, 'certificate': certificate,
            'question_target': target, 'states': states}


def decode_histogram(receipt, rows, vocabulary):
    raw = zlib.decompress(base64.b64decode(receipt['histogram_base64_zlib'], validate=True))
    if hashlib.sha256(raw).hexdigest() != receipt['histogram_sha256'] or len(raw) < 12:
        raise RuntimeError('Every complete histogram must have its original bytes and SHA256.')
    actual_rows, actual_vocabulary, nonzero = struct.unpack_from('<III', raw)
    if (actual_rows != rows or actual_vocabulary != vocabulary
            or not rows <= nonzero <= rows * 65536
            or len(raw) != 12 + 4 * (rows + 1) + 6 * nonzero):
        raise RuntimeError('Exact complete vocabulary histogram dimensions required.')
    pointers = np.frombuffer(raw, dtype='<u4', count=rows + 1, offset=12)
    bits = np.frombuffer(raw, dtype='<u2', count=nonzero, offset=12 + 4 * (rows + 1))
    counts = np.frombuffer(raw, dtype='<u4', count=nonzero, offset=12 + 4 * (rows + 1) + 2 * nonzero)
    if pointers[0] != 0 or pointers[-1] != nonzero or np.any(pointers[1:] <= pointers[:-1]) or np.any(counts == 0):
        raise RuntimeError('Every complete histogram row must contain unique nonempty bins.')
    result = []
    for position in range(rows):
        left, right = int(pointers[position]), int(pointers[position + 1])
        values, multiplicities = bits[left:right], counts[left:right]
        if np.any(values[1:].astype(np.int64) <= values[:-1].astype(np.int64)):
            raise RuntimeError('Every BF16 bin must be in strictly increasing bit order.')
        if sum(int(value) for value in multiplicities) != vocabulary:
            raise RuntimeError('The entire native vocabulary must be counted once at each token.')
        logits = (values.astype('<u4') << 16).view('<f4').astype(np.longdouble)
        target_bit = receipt['native_target_logit_bf16_bits'][position]
        if type(target_bit) is not int or not 0 <= target_bit <= 65535 or target_bit not in set(values.tolist()):
            raise RuntimeError('The native target value must be present in the complete vocabulary.')
        target_logit = np.longdouble(struct.unpack('<f', struct.pack('<I', target_bit << 16))[0])
        if not np.isfinite(logits).all() or not np.isfinite(target_logit):
            raise RuntimeError('Nonfinite native values fail the complete experiment.')
        maximum = logits.max()
        partition = np.sum(np.exp(logits - maximum) * multiplicities.astype(np.longdouble), dtype=np.longdouble)
        log_probability = target_logit - maximum - np.log(partition)
        if not np.isfinite(log_probability) or log_probability > np.longdouble('1e-14'):
            raise RuntimeError('Every independent complete log probability must be finite and valid.')
        result.append(float(log_probability))
    first_end = int(pointers[1])
    first_signature = hashlib.sha256(bits[:first_end].tobytes() + counts[:first_end].tobytes()).hexdigest()
    return result, first_signature


def audit_record(record, tokenizer, vocabulary, problem):
    document = independent_layout(tokenizer, problem)
    if (record['schema'] != 'native-problem-constraint-v1'
            or record['problem_sha256'] != hashlib.sha256(problem.encode()).hexdigest()
            or record['layout'] != document):
        raise RuntimeError('Independently reconstructed complete native input layouts must agree.')
    if not document['eligible']:
        if (record['arm_receipts'] or record['profiles'] is not None or record['features'] is not None
                or record['duplicate_controls_verified'] or record['shared_first_prediction_rows_verified']):
            raise RuntimeError('Explicit input ineligibility cannot invent observations.')
        return False, 0.0, 0.0
    if (len(record['arm_receipts']) != 8 or not record['duplicate_controls_verified']
            or not record['shared_first_prediction_rows_verified']):
        raise RuntimeError('All8 complete native label/control forwards are required.')
    profiles, first_predictions = {}, {}
    maximum_probability_error = 0.0
    offset = 0
    for state in document['states']:
        for label in ('valid', 'invalid'):
            key = f'{state["context"]}.{label}'
            targets = state['targets'][label]['target_ids']
            input_ids = state['prefix_ids'] + targets[:-1]
            first = None
            for repeat in range(2):
                receipt = record['arm_receipts'][offset]
                offset += 1
                if (receipt['arm'] != key + ('.control' if repeat else '')
                        or receipt['input_ids_sha256'] != ids_sha(input_ids)
                        or receipt['prefix_ids_sha256'] != state['prefix_sha256']
                        or receipt['target_ids_sha256'] != state['targets'][label]['target_sha256']
                        or receipt['native_kwargs'] != {'use_cache': False, 'return_dict': True, 'logits_to_keep': len(targets)}
                        or receipt['shape'] != [len(targets), vocabulary]
                        or receipt['native_logit_dtype'] != 'torch.bfloat16'
                        or receipt['normalization_dtype'] != 'stable_float64_full_vocabulary_log_probability'
                        or not re.fullmatch(r'[a-f0-9]{64}', receipt['native_bf16_matrix_sha256'])
                        or len(receipt['native_bf16_row_sha256']) != len(targets)
                        or any(not re.fullmatch(r'[a-f0-9]{64}', value) for value in receipt['native_bf16_row_sha256'])
                        or len(receipt['native_target_logit_bf16_bits']) != len(targets)
                        or len(receipt['log_probability_profile']) != len(targets)):
                    raise RuntimeError('Exact complete native prediction inputs and receipts required.')
                profile, marginal = decode_histogram(receipt, len(targets), vocabulary)
                for actual, observed in zip(profile, receipt['log_probability_profile']):
                    if not math.isfinite(observed):
                        raise RuntimeError('Nonfinite exported log probability fails the whole measurement.')
                    maximum_probability_error = max(maximum_probability_error, abs(actual - observed))
                if repeat:
                    if {name: value for name, value in receipt.items() if name != 'arm'} != first:
                        raise RuntimeError('Every exact repeated native matrix, histogram and target must agree.')
                else:
                    first = {name: value for name, value in receipt.items() if name != 'arm'}
                    profiles[key] = profile
                    if record['profiles'].get(key) != receipt['log_probability_profile']:
                        raise RuntimeError('Every production label profile must match its complete observation.')
                    first_predictions[(state['context'], label)] = (
                        receipt['native_bf16_row_sha256'][:state['first_changed_target_position']+1], marginal)
        yes = first_predictions[(state['context'], 'valid')]
        no = first_predictions[(state['context'], 'invalid')]
        if yes != no:
            raise RuntimeError('Identical label prefixes must have the same complete first row and marginal.')
    if set(record['profiles']) != set(profiles):
        raise RuntimeError('Exactly four complete primary relation profiles are required.')
    complete, first = {}, {}
    for state in document['states']:
        context = state['context']
        good = np.asarray(profiles[context+'.valid'],dtype=np.longdouble)
        bad = np.asarray(profiles[context+'.invalid'],dtype=np.longdouble)
        complete[context] = np.sum(good,dtype=np.longdouble)-np.sum(bad,dtype=np.longdouble)
        index = state['first_changed_target_position']
        first[context] = good[index]-bad[index]
    expected_features = [complete['present'],complete['present']-complete['absent'],first['present']-first['absent']]
    if len(record['features']) != 3 or any(not math.isfinite(value) for value in record['features']):
        raise RuntimeError('Exactly three finite fixed features are required.')
    feature_error = max(abs(float(actual) - observed) for actual, observed in zip(expected_features, record['features']))
    if maximum_probability_error > PROBABILITY_TOLERANCE or feature_error > FEATURE_TOLERANCE:
        raise RuntimeError('Independent complete longdouble replay must meet both fixed tolerances.')
    return True, maximum_probability_error, feature_error
