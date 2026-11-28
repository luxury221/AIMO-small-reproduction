"""Parameter-derived intermediate relations for complete complex statements."""
import hashlib
import math
import re

GRAMMARS = {
    'complex_repeated_blocks': r'Find the (?P<digits>two|three|four|five|six)-digit number \$n\$ such that writing any other (?P=digits)-digit number \$10\^\{(?P<exponent>[0-9]+)\}\$ times in a row and \$10\^\{(?P=exponent)\}\+2\$ times in a row results in two numbers divisible by \$n\$\.',
    'complex_bisector_circle': r'Let \$ABC\$ be a triangle with \$BC=(?P<a>[0-9]+)\$, \$CA=(?P<b>[0-9]+)\$, and \$AB=(?P<c>[0-9]+)\$\. Point \$X\$ lies on segment \$AC\$ such that \$BX\$ bisects \$\\angle CBA\$\. Let \$\\omega\$ be the circumcircle of triangle \$ABX\$\. Let \$Y\$ be a point on \$\\omega\$ different from \$X\$ such that \$CX=CY\$\. Line \$XY\$ meets \$BC\$ at \$E\$\. The length of the segment \$BE\$ can be written as \$\\frac\{m\}\{n\}\$, where \$m\$ and \$n\$ are coprime positive integers\. Find \$m\+n\$\.',
    'complex_nested_digit_sum': r'For a positive integer \$n\$, let \$S\(n\)\$ denote the sum of the digits of \$n\$ in base 10\. Compute \$S\(S\(1\)\+S\(2\)\+\\cdots\+S\(N\)\)\$ with \$N=10\^\{(?P<exponent>[0-9]+)\}-2\$\.',
}

WORDS = dict(zip('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(), range(21)))


def derive(problem):
    source = ' '.join(problem.split())
    matches = [(family, re.fullmatch(grammar, source)) for family, grammar in GRAMMARS.items()]
    matches = [(family, match.groupdict()) for family, match in matches if match is not None]
    if not matches:
        return None
    if len(matches) != 1:
        return {'eligible': False, 'family': None, 'reason': 'ambiguous_complete_complex_grammar'}
    family, raw = matches[0]
    modulus, evidence = None, {}
    try:
        if family == 'complex_erased_average':
            lower, p, q, m = [int(raw[name]) for name in ('lower', 'numerator', 'denominator', 'modulus')]
            k = int(raw['count']) if raw['count'].isdigit() else WORDS[raw['count']]
            if not (1 <= k <= 1000 and k < lower <= 10**6 and 1 <= p <= 10**9 and 1 <= q <= 10**9 and 2 <= m <= 10**9 and raw['alice'] != raw['bob']):
                raise ValueError('valid_average_erasure_domain_required')
            definitions = 'Let n and S be the upper integer and erased sum specified in the problem.'
            lhs = '%d n(n+1) - %d S - %d(n-%d)' % (q, 2*q, 2*p, k)
            proof = ['The sum before erasure is n*(n+1)/2 and the remaining count is n-k.',
                     'Subtract S and equate the result to (p/q)*(n-k); clear the positive denominator.']
            evidence = {'erased_count': k, 'mean_denominator_positive': True}
        elif family == 'complex_repeated_blocks':
            d, e = WORDS[raw['digits']], int(raw['exponent'])
            if not (2 <= d <= 6 and 1 <= e <= 10**6):
                raise ValueError('bounded_block_length_and_positive_exponent_required')
            definitions = 'Let n be the divisor requested in the problem.'
            lhs, modulus = '%d' % (10**d+1), None
            # Divisibility with a variable modulus is rendered as a remainder
            # equality, keeping the existing exact relation-swap contract.
            lhs = '%s \\bmod n' % lhs
            proof = ['Write each repeated block a as a*S_L, where B=10^d and S_L=1+B+...+B^(L-1).',
                     'Among all other d-digit blocks are two consecutive integers. Their coprimality implies n divides both S_L and S_(L+2).',
                     'Subtract B^2*S_L from S_(L+2) to obtain B+1; hence the remainder of B+1 modulo n is zero.']
            evidence = {'block_base': 10**d, 'length_gap': 2, 'minimum_coprime_block_candidates': 5}
        elif family == 'complex_bisector_circle':
            a, b, c = [int(raw[name]) for name in ('a', 'b', 'c')]
            if not (0 < min(a,b,c) and max(a,b,c) <= 10**6 and a+b > c and a+c > b and b+c > a):
                raise ValueError('strict_positive_triangle_required')
            if a == c:
                raise ValueError('nondegenerate_second_circle_intersection_required')
            definitions = 'Let AX be the length of the part of segment AC from A to X.'
            lhs = '%d AX - %d' % (a+c, b*c)
            proof = ['The internal angle bisector gives AX/XC=AB/BC=c/a.',
                     'Since X is on AC, AX+XC=b; eliminate XC and clear the positive denominator.']
            evidence = {'strict_triangle_inequalities': True, 'internal_bisector': True, 'circle_details_retained_in_complete_source': True}
        else:
            e = int(raw['exponent'])
            if not 1 <= e <= 10**6:
                raise ValueError('bounded_positive_decimal_exponent_required')
            definitions = 'Let T be S(1)+S(2)+...+S(N), before applying the outer digit sum.'
            lhs = 'T + %d - %d \\cdot 10^{%d}' % (9*e, 45*e, e-1)
            proof = ['Across all e-digit padded strings each decimal digit occurs 10^(e-1) times at each position.',
                     'The total digit sum from zero through 10^e-1 is 45*e*10^(e-1).',
                     'Remove the final integer 10^e-1 with digit sum 9*e; zero contributes zero. The remaining upper limit is N=10^e-2.']
            evidence = {'outer_sum_not_evaluated': True, 'excluded_upper_endpoint_digit_sum': 9*e}
        pair = tuple(' $%s = %d$.' % (lhs, rhs) for rhs in (0, 1))
    except (ValueError, KeyError, OverflowError) as error:
        return {'eligible': False, 'family': family, 'reason': str(error)}
    return {'eligible': True, 'family': family, 'parameters': raw, 'definitions': definitions,
            'true_target': pair[0], 'false_target': pair[1], 'proof': proof, 'evidence': evidence,
            'problem_sha256': hashlib.sha256(problem.encode()).hexdigest(),
            'claim_kind': 'necessary_consequence_of_original_problem_constraints',
            'counterfactual_kind': 'incompatible_relation_under_the_same_constraints',
            'contains_final_answer': False}
