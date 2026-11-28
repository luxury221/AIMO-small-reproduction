"""Independent logical target symmetry and complete native token replay."""
import hashlib
import json
import re

from problem_constraint_solution.certificate_audit import audit as mathematical_audit


def symmetry_proof(target, observed):
    if not target.startswith(' $') or not target.endswith('$.'):
        raise RuntimeError('The complete certified relation target must be retained.')
    expression = target[2:-2]
    modulus = ''
    congruence_tail = re.search(r' \\pmod\{[0-9]+\}$', expression)
    if congruence_tail:
        modulus = congruence_tail.group(0)
        expression = expression[:congruence_tail.start()]
    matches = list(re.finditer(r' (=|\\equiv|>|<) ', expression))
    if len(matches) != 1:
        raise RuntimeError('Independent relation symmetry needs one complete binary relation.')
    match = matches[0]
    lhs, rhs, operator = expression[:match.start()], expression[match.end():], match.group(1)
    inverse = '<' if operator == '>' else '>' if operator == '<' else operator
    expected = {'canonical_target': target, 'swapped_target': ' $%s %s %s%s$.' % (rhs, inverse, lhs, modulus),
        'left': lhs, 'right': rhs, 'operator': operator, 'swapped_operator': inverse,
        'modulus_suffix': modulus, 'claim': 'exact_same_truth_value_for_every_admissible_assignment'}
    if (not lhs.strip() or not rhs.strip() or lhs == rhs or bool(modulus) != (operator == r'\equiv')
            or observed != expected):
        raise RuntimeError('Independent exact relation-side symmetry certificate differs.')
    justification = {'=': 'Equality is symmetric over every original expression domain.',
        r'\equiv': 'Divisibility of the difference by the unchanged positive modulus is invariant under negating the difference.',
        '>': 'The same two real expressions satisfy left>right exactly when right<left.',
        '<': 'The same two real expressions satisfy left<right exactly when right>left.'}[operator]
    return {'certified': True, 'operator': operator, 'logical_argument': justification,
            'original_domains_and_expressions_unchanged': True}


def inspect(tokenizer, problem, document):
    from problem_constraint_solution.measurement import layout as parent_layout
    base = parent_layout(tokenizer, problem)
    proof = mathematical_audit(problem, base['certificate'])
    if base != document['base'] or base['certificate']['eligible'] and not proof['certified']:
        raise RuntimeError('The frozen complete original relation layout and proof must agree.')
    if not base['eligible']:
        if document['eligible'] or document['reasons'] != base['reasons'] or document['states'] or document['symmetries']:
            raise RuntimeError('Unsupported original conditions cannot create symmetric target evidence.')
        return {'necessary_relation_proof': proof, 'symmetry_proofs': [], 'complete_source_target_plans': []}
    canonical = [base['certificate']['true_target'], base['certificate']['false_target']]
    # Independently unsupported grammar must lead to the same fixed rejection.
    if not document['symmetries']:
        reasons = []
        for target in canonical:
            if re.fullmatch(r' \$(.+)\$\.', target, flags=re.S) is None:
                reasons = ['relation_outside_complete_single_math_target']; break
            body = target[2:-2]
            suffix = re.search(r' \\pmod\{[0-9]+\}$', body)
            if suffix:
                body = body[:suffix.start()]
            operators = list(re.finditer(r' (=|\\equiv|>|<) ', body))
            if len(operators) != 1:
                reasons = ['one_complete_registered_binary_relation_required']; break
            operator = operators[0]
            lhs, rhs = body[:operator.start()], body[operator.end():]
            if not lhs.strip() or not rhs.strip() or lhs == rhs:
                reasons = ['nontrivial_complete_relation_sides_required']; break
            if bool(suffix) != (operator[1] == r'\equiv'):
                reasons = ['only_registered_integer_congruence_modulus_allowed']; break
        if document['eligible'] or document['states'] or document['reasons'] != reasons or not reasons:
            raise RuntimeError('Independent unsupported target grammar rejection differs.')
        return {'necessary_relation_proof': proof, 'symmetry_proofs': [], 'complete_source_target_plans': []}
    if len(document['symmetries']) != 2:
        raise RuntimeError('Both certified true and incompatible target symmetries are required.')
    symmetries = [symmetry_proof(target, observed)
                  for target, observed in zip(canonical, document['symmetries'], strict=True)]
    reasons, states, plans = [], [], []
    digest = lambda ids: hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
    for context in base['states']:
        prefix, prompt = context['prefix_ids'], context['prompt']
        for form in ['canonical', 'swapped']:
            candidates = []
            for label in [0, 1]:
                text = canonical[label] if form == 'canonical' else document['symmetries'][label]['swapped_target']
                complete = list(tokenizer.encode(prompt + text, add_special_tokens=False))
                stable = complete[:len(prefix)] == prefix
                ids = complete[len(prefix):] if stable else []
                if not stable or not 1 <= len(ids) <= 256 or len(complete) > 4096:
                    reasons.append(context['context'] + '_' + form + '_complete_target_outside_registered_layout')
                candidates.append({'ids': ids, 'ids_sha256': digest(ids),
                    'sequence_sha256': digest(complete), 'sequence_tokens': len(complete)})
            differences = [i for i in range(min(len(candidates[0]['ids']), len(candidates[1]['ids'])))
                           if candidates[0]['ids'][i] != candidates[1]['ids'][i]]
            if not differences:
                reasons.append(context['context'] + '_' + form + '_no_shared_prefix_first_difference')
            states.append({'context': context['context'] + '.' + form, 'prompt': prompt,
                'prefix_ids': prefix, 'prefix_sha256': digest(prefix), 'targets': candidates,
                'first_different_target_position': differences[0] if differences else None})
    for form in [0, 1]:
        for label in [0, 1]:
            if states[form]['targets'][label]['ids'] != states[form + 2]['targets'][label]['ids']:
                reasons.append('relation_target_tokenization_changes_with_context')
    if document['states'] != states or document['reasons'] != reasons or document['eligible'] != (not reasons):
        raise RuntimeError('Independent complete symmetric target tokens or eligibility differ.')
    if document['eligible']:
        for state in states:
            width = max(len(target['ids']) for target in state['targets'])
            for label in [0, 1]:
                target = state['targets'][label]['ids']
                actual = state['prefix_ids'] + target[:-1]
                padding = width - len(target) + 1
                plans.append({'context': state['context'], 'label': label, 'input_ids': actual + [0] * padding,
                    'attention_mask': [1] * len(actual) + [0] * padding, 'kept_rows': width + 1,
                    'complete_target_ids': target, 'target_start': len(state['prefix_ids']) - 1})
    return {'necessary_relation_proof': proof, 'symmetry_proofs': symmetries,
            'complete_source_target_plans': plans}
