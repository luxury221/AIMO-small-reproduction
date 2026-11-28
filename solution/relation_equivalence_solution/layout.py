"""Two identical-semantic target forms in full question/absent contexts."""
import hashlib
import json

from problem_constraint_solution.measurement import layout as original_layout
from relation_equivalence_solution.symmetry import swap_relation

FEATURE_NAMES = ['equivalence.mean_relation_context_grounding',
                 'equivalence.context_change_in_form_disagreement',
                 'equivalence.mean_first_difference_grounding']


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def layout(tokenizer, problem):
    base = original_layout(tokenizer, problem)
    result = {'eligible': False, 'base': base, 'reasons': list(base['reasons']),
              'symmetries': [], 'states': []}
    if not base['eligible']:
        return result
    certificate = base['certificate']
    try:
        symmetries = [swap_relation(certificate[name]) for name in ['true_target', 'false_target']]
    except ValueError as error:
        result['reasons'].append(str(error))
        return result
    result['symmetries'] = symmetries
    for context in base['states']:
        prompt, prefix = context['prompt'], context['prefix_ids']
        for form in ['canonical', 'swapped']:
            targets = []
            for label in [0, 1]:
                text = symmetries[label]['canonical_target' if form == 'canonical' else 'swapped_target']
                full = list(tokenizer.encode(prompt + text, add_special_tokens=False))
                stable = full[:len(prefix)] == prefix
                target = full[len(prefix):] if stable else []
                if not stable or not 1 <= len(target) <= 256 or len(full) > 4096:
                    result['reasons'].append(context['context'] + '_' + form + '_complete_target_outside_registered_layout')
                targets.append({'ids': target, 'ids_sha256': ids_sha(target),
                    'sequence_sha256': ids_sha(full), 'sequence_tokens': len(full)})
            different = [i for i, (a, b) in enumerate(zip(targets[0]['ids'], targets[1]['ids'])) if a != b]
            if not different:
                result['reasons'].append(context['context'] + '_' + form + '_no_shared_prefix_first_difference')
            result['states'].append({'context': context['context'] + '.' + form,
                'prompt': prompt, 'prefix_ids': prefix, 'prefix_sha256': ids_sha(prefix),
                'targets': targets, 'first_different_target_position': different[0] if different else None})
    for form in range(2):
        for label in range(2):
            if result['states'][form]['targets'][label]['ids'] != result['states'][form + 2]['targets'][label]['ids']:
                result['reasons'].append('relation_target_tokenization_changes_with_context')
    result['eligible'] = not result['reasons']
    return result


def forward_input(state, label):
    prefix = state['prefix_ids']
    width = max(len(target['ids']) for target in state['targets'])
    target = state['targets'][label]['ids']
    actual = prefix + target[:-1]
    padding = width - len(target) + 1
    return actual + [0] * padding, [1] * len(actual) + [0] * padding, width + 1
