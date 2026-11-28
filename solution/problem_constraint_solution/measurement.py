"""Fixed native BF16 recognition of auxiliary integer consistency."""
import base64
import hashlib
import json
import math
import re
import struct
import zlib

import numpy as np

SCHEMA = 'native-problem-constraint-v1'
FEATURE_NAMES = ['constraint.native_entailment', 'constraint.context_grounding', 'constraint.first_difference_grounding']
MATH = re.compile(r'(?<!\\)\$\$.*?(?:\$\$|\Z)|(?<!\\)\$.*?(?:(?<!\\)\$|\Z)|\\\(.*?(?:\\\)|\Z)|\\\[.*?(?:\\\]|\Z)', re.DOTALL)
NUMBER = re.compile(r'(?<![\w.])[+-]?\d+(?:\.\d+)?(?:/\d+)?(?![\w.])')


def ids_sha(values):
    return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()


def question_target(tokenizer, problem):
    encoded = tokenizer(problem, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(encoded['input_ids']), [list(pair) for pair in encoded['offset_mapping']]
    mask = set()
    for pattern in (MATH, NUMBER):
        for match in pattern.finditer(problem):
            mask.update(index for index in range(match.start(), match.end()) if not problem[index].isspace())
    math_positions, prose_positions = [], []
    for index, (left, right) in enumerate(offsets):
        if left >= right:
            continue
        if any(position in mask for position in range(left, right)):
            math_positions.append(index)
        elif any(character.isalpha() for character in problem[left:right]):
            prose_positions.append(index)
    return {'target_ids': ids, 'target_ids_sha256': ids_sha(ids), 'offsets': offsets,
            'math_positions': math_positions, 'prose_positions': prose_positions,
            'tokens': len(ids), 'text_sha256': hashlib.sha256(problem.encode()).hexdigest()}


def layout(tokenizer, problem):
    from certificates import derive
    certificate = derive(problem)
    target = question_target(tokenizer, problem)
    reasons = []
    if not certificate['eligible']:
        reasons.append(certificate['reason'])
        return {'eligible': False, 'reasons': reasons, 'certificate': certificate,
                'question_target': target, 'states': []}
    if not target['tokens'] or target['tokens'] > 2048:
        reasons.append('original_question_outside_complete2048_limit')
    states = []
    for context in ('present', 'absent'):
        instruction = 'State a necessary mathematical relation implied by the problem conditions.'
        content = problem + '\n\n' + instruction if context == 'present' else instruction
        prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': content}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=True)
        prompt += certificate['definitions'] + '\nA necessary mathematical relation is:'
        if content not in prompt:
            raise RuntimeError('The complete original user content must be retained.')
        prefix = list(tokenizer.encode(prompt, add_special_tokens=False))
        if not prefix or len(prefix) > 2048:
            reasons.append(context + '_prefix_outside2048')
        labels = {}
        for label, text in [('valid', certificate['true_target']), ('invalid', certificate['false_target'])]:
            full = list(tokenizer.encode(prompt + text, add_special_tokens=False))
            preserved = full[:len(prefix)] == prefix
            continuation = full[len(prefix):] if preserved else []
            if not preserved:
                reasons.append(context + '_' + label + '_prefix_retokenized')
            if not 1 <= len(continuation) <= 256 or len(full) > 4096:
                reasons.append(context + '_' + label + '_target_outside_limits')
            labels[label] = {'prefix_preserved': preserved, 'target_ids': continuation,
                'target_sha256': ids_sha(continuation), 'sequence_sha256': ids_sha(full),
                'whole_sequence_tokens': len(full)}
        left, right = labels['valid']['target_ids'], labels['invalid']['target_ids']
        differences = [i for i, (a,b) in enumerate(zip(left,right)) if a!=b]
        if len(left)!=len(right) or not differences:
            reasons.append(context + '_relation_targets_not_distinct_equal_length')
        states.append({'context': context, 'prompt': prompt, 'prefix_ids': prefix,
                       'prefix_sha256': ids_sha(prefix), 'targets': labels,
                       'first_changed_target_position': differences[0] if differences else None,
                       'changed_target_positions': differences})
    if any(states[0]['targets'][name]['target_ids'] != states[1]['targets'][name]['target_ids']
           for name in ('valid','invalid')):
        reasons.append('relation_target_tokenization_varies_by_context')
    return {'eligible': not reasons, 'reasons': reasons, 'certificate': certificate,
            'question_target': target, 'states': states}


def features_from_profiles(profiles, document):
    complete, first = {}, {}
    for state in document['states']:
        context = state['context']
        valid, invalid = profiles[context+'.valid'], profiles[context+'.invalid']
        if len(valid)!=len(invalid) or any(not math.isfinite(v) for v in valid+invalid):
            raise RuntimeError('Every complete theorem profile must be finite and aligned.')
        complete[context] = math.fsum(valid)-math.fsum(invalid)
        i = state['first_changed_target_position']
        first[context] = valid[i]-invalid[i]
    values = [complete['present'], complete['present']-complete['absent'],
              first['present']-first['absent']]
    if any(not math.isfinite(v) for v in values):
        raise RuntimeError('Finite complete and first-difference grounding features required.')
    return values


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


def measure(model, tokenizer, problem, device):
    import torch
    document = layout(tokenizer, problem)
    record = {'schema': SCHEMA, 'problem_sha256': hashlib.sha256(problem.encode()).hexdigest(),
              'layout': document, 'arm_receipts': [], 'profiles': None, 'features': None,
              'duplicate_controls_verified': False, 'shared_first_prediction_rows_verified': False}
    if not document['eligible']:
        return record
    profiles = {}
    with torch.inference_mode():
        for state in document['states']:
            first_rows = {}
            for label in ('valid', 'invalid'):
                targets = state['targets'][label]['target_ids']
                input_ids = state['prefix_ids'] + targets[:-1]
                arm = f'{state["context"]}.{label}'
                previous = None
                for repeat in range(2):
                    tokens = torch.tensor([input_ids], dtype=torch.long, device=device)
                    output = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                   use_cache=False, return_dict=True, logits_to_keep=len(targets))
                    logits = output.logits[0]
                    vocabulary = int(model.get_output_embeddings().weight.shape[0])
                    if logits.dtype != torch.bfloat16 or logits.shape != (len(targets), vocabulary):
                        raise RuntimeError('The complete original BF16 vocabulary is required at every label token.')
                    exported = logits.float().cpu().numpy()
                    words = exported.view('<u4')
                    if not np.isfinite(exported).all() or np.any(words & 0xffff):
                        raise RuntimeError('Every native logit must be finite and exactly represented BF16.')
                    bits = (words >> 16).astype('<u2')
                    target_bits = bits[np.arange(len(targets)), targets].astype(int).tolist()
                    profile = []
                    for position, target in enumerate(targets):
                        row = exported[position].astype(np.float64)
                        maximum = float(row.max())
                        normalization = math.fsum(np.exp(row - maximum).tolist())
                        profile.append(float(row[target] - maximum - math.log(normalization)))
                    if any(not math.isfinite(value) for value in profile):
                        raise RuntimeError('The complete native label log probabilities must be finite.')
                    raw = histogram(bits)
                    receipt = {'arm': arm + ('.control' if repeat else ''),
                        'input_ids_sha256': ids_sha(input_ids), 'prefix_ids_sha256': state['prefix_sha256'],
                        'target_ids_sha256': state['targets'][label]['target_sha256'],
                        'native_kwargs': {'use_cache': False, 'return_dict': True, 'logits_to_keep': len(targets)},
                        'shape': [len(targets), vocabulary], 'native_logit_dtype': 'torch.bfloat16',
                        'normalization_dtype': 'stable_float64_full_vocabulary_log_probability',
                        'native_bf16_matrix_sha256': hashlib.sha256(bits.tobytes()).hexdigest(),
                        'native_bf16_row_sha256': [hashlib.sha256(row.tobytes()).hexdigest() for row in bits],
                        'native_target_logit_bf16_bits': target_bits,
                        'histogram_sha256': hashlib.sha256(raw).hexdigest(),
                        'histogram_base64_zlib': base64.b64encode(zlib.compress(raw)).decode(),
                        'log_probability_profile': profile}
                    record['arm_receipts'].append(receipt)
                    if repeat:
                        for name in ('native_bf16_matrix_sha256', 'native_bf16_row_sha256',
                                     'native_target_logit_bf16_bits', 'histogram_sha256',
                                     'histogram_base64_zlib', 'log_probability_profile'):
                            if receipt[name] != previous[name]:
                                raise RuntimeError('Every repeated native input must produce exactly identical complete matrices.')
                    else:
                        previous = receipt
                        profiles[arm] = profile
                        first_rows[label] = receipt['native_bf16_row_sha256'][:state['first_changed_target_position']+1]
                    del output, logits, exported, words, bits, tokens, raw
                del previous
            if first_rows['valid'] != first_rows['invalid']:
                raise RuntimeError('The first complete prediction row must match for the identical unconditioned label prefix.')
    if len(record['arm_receipts']) != 8 or len(profiles) != 4:
        raise RuntimeError('Both contexts, both complete relation targets and all exact repeated controls are required.')
    record.update({'profiles': profiles, 'features': features_from_profiles(profiles, document),
                   'duplicate_controls_verified': True, 'shared_first_prediction_rows_verified': True})
    return record
