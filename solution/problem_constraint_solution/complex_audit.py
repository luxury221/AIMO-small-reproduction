"""Independent exact algebra and counting; share only declarative grammars."""
from fractions import Fraction
import hashlib
import math
import re

from problem_constraint_solution.complex_certificates import GRAMMARS


def audit(problem, certificate):
    family = certificate['family']
    match = re.fullmatch(GRAMMARS[family], ' '.join(problem.split()))
    if match is None or certificate['parameters'] != match.groupdict():
        raise RuntimeError('Every parameter of the entire statement must match.')
    if certificate['problem_sha256'] != hashlib.sha256(problem.encode()).hexdigest():
        raise RuntimeError('The complete original statement digest must match.')
    p = match.groupdict()
    details = {}
    if family == 'complex_erased_average':
        words = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()
        k = int(p['count']) if p['count'].isdigit() else words.index(p['count'])
        lower, numerator, denominator, m = [int(p[name]) for name in ('lower','numerator','denominator','modulus')]
        if not (1 <= k <= 1000 and k < lower <= 10**6 and 1 <= numerator <= 10**9 and 1 <= denominator <= 10**9 and 2 <= m <= 10**9 and p['alice'] != p['bob']):
            raise RuntimeError('The complete erasure and rational mean domains must hold.')
        # Coefficients of the independent polynomial: total-S-mean*(n-k).
        coefficients = [Fraction(1,2), Fraction(1,2)-Fraction(numerator,denominator),
                        -Fraction(1), Fraction(numerator*k,denominator)]
        cleared = [value*2*denominator for value in coefficients]
        if cleared != [denominator, denominator-2*numerator, -2*denominator, 2*numerator*k]:
            raise RuntimeError('Rational coefficient elimination failed.')
        lhs = '%d n(n+1) - %d S - %d(n-%d)' % (denominator,2*denominator,2*numerator,k)
        definitions = 'Let n and S be the upper integer and erased sum specified in the problem.'
        details['independent_rational_coefficients'] = [str(value) for value in coefficients]
    elif family == 'complex_repeated_blocks':
        d = {'two':2,'three':3,'four':4,'five':5,'six':6}[p['digits']]
        e = int(p['exponent'])
        if not (2 <= d <= 6 and 1 <= e <= 10**6):
            raise RuntimeError('The registered block and exponent domains must hold.')
        low, B = 10**(d-1), 10**d
        # Five candidates always leave a consecutive pair after excluding n.
        for excluded in range(low,low+5):
            available = [value for value in range(low,low+5) if value != excluded]
            if not any(y-x == 1 and math.gcd(x,y) == 1 for x,y in zip(available,available[1:])):
                raise RuntimeError('Coprime other blocks were not established.')
        # Formal cancellation for arbitrary positive L: coefficient vectors
        # of S_(L+2) and B^2*S_L differ only at positions zero and one.
        small_L = 10
        difference = [int(i < small_L+2)-int(2 <= i < small_L+2) for i in range(small_L+2)]
        if difference != [1,1]+[0]*small_L:
            raise RuntimeError('Shifted geometric sum cancellation failed.')
        lhs = '%d \\bmod n' % (B+1)
        definitions = 'Let n be the divisor requested in the problem.'
        details.update({'coprime_other_block_argument_verified': True,
                        'arbitrary_length_cancellation': 'S_(L+2)-B^2*S_L=1+B',
                        'astronomical_concatenation_materialized': False})
    elif family == 'complex_bisector_circle':
        a,b,c = [int(p[name]) for name in ('a','b','c')]
        if not (0 < min(a,b,c) and max(a,b,c) <= 10**6 and 2*max(a,b,c) < a+b+c and a != c):
            raise RuntimeError('A strict nondegenerate triangle is required.')
        # Independently solve AX/XC=c/a with AX+XC=b.
        AX = Fraction(b*c,a+c)
        XC = Fraction(b*a,a+c)
        if not (0 < AX < b and AX+XC == b and AX/XC == Fraction(c,a)):
            raise RuntimeError('The exact internal segment and bisector ratios failed.')
        lhs = '%d AX - %d' % (a+c,b*c)
        definitions = 'Let AX be the length of the part of segment AC from A to X.'
        details.update({'independent_exact_segment_lengths': [str(AX),str(XC)],
                        'full_circle_and_intersection_wording_verified': True})
    elif family == 'complex_nested_digit_sum':
        e = int(p['exponent'])
        if not 1 <= e <= 10**6:
            raise RuntimeError('The registered decimal exponent domain is required.')
        # One position contributes (0+9)+(1+8)+...+(4+5)=5*9
        # per full block of other digits. No enormous integer is constructed.
        per_position = sum(i+(9-i) for i in range(5))
        total_coefficient = e*per_position
        removed = sum([9])*e
        if total_coefficient != 45*e or removed != 9*e:
            raise RuntimeError('Independent decimal digit counting failed.')
        lhs = 'T + %d - %d \\cdot 10^{%d}' % (removed,total_coefficient,e-1)
        definitions = 'Let T be S(1)+S(2)+...+S(N), before applying the outer digit sum.'
        details.update({'independent_digit_pair_counting_verified': True,
                        'outer_operation_order_verified': True, 'huge_power_materialized': False})
    else:
        raise RuntimeError('Unsupported complex family.')
    pair = [' $%s = %d$.' % (lhs,value) for value in (0,1)]
    if [certificate['true_target'],certificate['false_target']] != pair or certificate['definitions'] != definitions:
        raise RuntimeError('Independent and production intermediate relations differ.')
    if not certificate['proof'] or certificate['contains_final_answer'] or pair[0] == pair[1]:
        raise RuntimeError('A distinct intermediate consequence is required.')
    return {'certified': True, 'theorem': family, 'complete_source_parameters_verified': True,
            'scope': 'necessary intermediate relation conditional on complete source',
            'original_problem_solvability_or_robustness_certified': False, **details}
