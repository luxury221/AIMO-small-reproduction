"""One exact target-side relation symmetry, independent of model and labels."""
import re


def swap_relation(target):
    match = re.fullmatch(r' \$(.+)\$\.', target, flags=re.DOTALL)
    if match is None:
        raise ValueError('relation_outside_complete_single_math_target')
    body = match.group(1)
    modulus = ''
    modular = re.fullmatch(r'(.+)( \\pmod\{[0-9]+\})', body, flags=re.DOTALL)
    if modular:
        body, modulus = modular.groups()
    separators = [(operator, body.count(' ' + operator + ' '))
                  for operator in ['=', r'\equiv', '>', '<']]
    found = [operator for operator, count in separators if count == 1]
    if len(found) != 1 or sum(count for _, count in separators) != 1:
        raise ValueError('one_complete_registered_binary_relation_required')
    operator = found[0]
    left, right = body.split(' ' + operator + ' ')
    if not left.strip() or not right.strip() or left == right:
        raise ValueError('nontrivial_complete_relation_sides_required')
    if bool(modulus) != (operator == r'\equiv'):
        raise ValueError('only_registered_integer_congruence_modulus_allowed')
    inverse = {'=': '=', r'\equiv': r'\equiv', '>': '<', '<': '>'}[operator]
    swapped = ' $' + right + ' ' + inverse + ' ' + left + modulus + '$.'
    return {'canonical_target': target, 'swapped_target': swapped,
            'left': left, 'right': right, 'operator': operator, 'swapped_operator': inverse,
            'modulus_suffix': modulus, 'claim': 'exact_same_truth_value_for_every_admissible_assignment'}
