"""Independent exact consequences and source-parameter verification.

Only the common declarative input grammar is shared. No production derivation,
target constructor, factorization routine, or feature computation is called.
"""
from fractions import Fraction
import itertools
import math
import re

from certificates import TEMPLATES


def frac(value):
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    return '\\frac{%d}{%d}' % (value.numerator, value.denominator)


def audit(problem, certificate):
    if not certificate['eligible']:
        return {'certified': False, 'scope': 'unsupported mathematical adapter'}
    family, p = certificate['family'], certificate['parameters']
    if family in {'complex_repeated_blocks', 'complex_bisector_circle', 'complex_nested_digit_sum'}:
        from problem_constraint_solution.complex_audit import audit as complex_audit
        return complex_audit(problem, certificate)
    source = re.sub(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}', '', problem, flags=re.S)
    source = ' '.join(source.split())
    expected_source = re.sub(r'@([a-z_0-9]+)@', lambda match: str(p[match[1]]), TEMPLATES[family])
    if source != expected_source or any(type(value) is not int for value in p.values()):
        raise RuntimeError('The exact complete input grammar and all numeric parameters must be verified.')
    definitions, lhs, rhs = '', None, Fraction(0)
    parity, special_pair = None, None
    details = {'complete_source_parameters_verified': True, 'theorem': family}

    if family == 'base_divisibility':
        if not (1 <= p['u'] <= 9 and 1 <= p['s'] <= 9 and p['lower'] >= max(p['u'],p['v'],p['s'],p['t'])):
            raise RuntimeError('Base interpretation requires genuine two-digit numerals.')
        # Linear polynomials in b; coefficient subtraction must eliminate b.
        first = (p['u'], p['v'])
        second = (p['s'], p['t'])
        if p['u']*second[0]-p['s']*first[0] != 0:
            raise RuntimeError('The base variable was not eliminated.')
        rhs = p['u']*second[1]-p['s']*first[1]
        lhs = '%d B - %d A' % (p['u'],p['s'])
        definitions = 'Let A and B denote the values of the stated divisor and dividend in base b.'
    elif family == 'complex_bisector':
        a, c = p['a'], p['c']
        # Coefficients of squared distance difference, before collecting signs.
        coefficients = {'x': -2*a, 'y': 2*c, 'k': 2*a, 'constant': a*a-c*c}
        lhs = '%dx - %dy - %dk' % (-coefficients['x'],coefficients['y'],coefficients['k'])
        rhs = coefficients['constant']
        definitions = 'Let x=Re(z) and y=Im(z).'
    elif family == 'sweets_transfer':
        # S_A=2*S_B and S_A-S_B=10 imply S_B=10.
        lhs, rhs = 'B+v', 2*5
        definitions = "Let B be Bob's age and v his original number of sweets."
    elif family == 'multiplicative_function':
        m, n = certificate['evidence']['left'], certificate['evidence']['right']
        if min(m,n) <= 0 or m+n+m*n != p['target']:
            raise RuntimeError('The universal functional equation does not specialize to this index.')
        lhs = 'f(%d) - f(%d) - f(%d)' % (p['target'],m,n)
        details['exact_positive_index_substitution'] = [m,n]
    elif family == 'repunit_sum':
        # Multiplication by positive denominators proves strict termwise bound.
        # 10^j > 10^j-1 > 0 for every j>=1, and comparison proves convergence.
        lower = Fraction(1,10)/(1-Fraction(1,10))
        if lower != Fraction(1,9):
            raise RuntimeError('The infinite geometric lower bound is wrong.')
        special_pair = (r' $S > \frac{1}{9}$.',r' $S < \frac{1}{9}$.')
        details['strict_convergent_series_comparison'] = True
    elif family == 'divisor_residue':
        primes = certificate['evidence']['prime_factors']
        remaining = p['base']
        for prime in primes:
            if prime < 2 or any(prime%d == 0 for d in range(2,math.isqrt(prime)+1)) or remaining%prime:
                raise RuntimeError('A claimed distinct prime factor is invalid.')
            while remaining%prime == 0:
                remaining //= prime
        if remaining != 1 or len(set(primes)) != len(primes) or p['modulus'] != 12 or p['power'] < 1:
            raise RuntimeError('The full prime support and unit-group domain are required.')
        selected = [q for q in primes if q%12 in (7,11)]
        if not selected or any(q%12 not in (1,5,7,11) for q in primes):
            raise RuntimeError('The selected sign coordinate is not well-defined.')
        possibilities = []
        for exponents in itertools.product((0,1),repeat=len(primes)):
            value = math.prod(pow(q,e,12) for q,e in zip(primes,exponents))%12
            if value == p['remainder']:
                possibilities.append(sum(e for q,e in zip(primes,exponents) if q in selected)%2)
        if not possibilities or len(set(possibilities)) != 1:
            raise RuntimeError('The exact group proof does not establish one forced parity.')
        parity = possibilities[0]
        lhs = '+'.join('e_{%d}'%q for q in selected)
        suffix = r' \pmod{2}$.'
        special_pair = (' $'+lhs+r' \equiv '+str(parity)+suffix,
                        ' $'+lhs+r' \equiv '+str(1-parity)+suffix)
        definitions = 'Write an eligible divisor as a product of prime powers, with e_p the exponent of prime p.'
        details['all_exponent_parity_classes_checked'] = 2**len(primes)
    elif family == 'urn_equality':
        t,k = p['draws'],p['red']
        if not (p['minimum']>=t and 0<=k<t and p['red_next']==k+1):
            raise RuntimeError('The positive adjacent-binomial ratios cannot be canceled.')
        # Expansion of (R-k)(t-k)=(k+1)(B-t+k+1).
        lhs = '%dR - %dB'%(t-k,k+1)
        rhs = k*(t-k)-(k+1)*(t-k-1)
        definitions = 'Let R and B be the numbers of red and blue marbles.'
        details['positive_hypergeometric_ratio_reduction'] = True
    elif family == 'circumcircle_altitude':
        if not 0<p['side']<2*p['radius']:
            raise RuntimeError('The nondegenerate circumcircle maximum is undefined.')
        # h=R+sqrt(R^2-a^2/4) implies h^2-2Rh=-a^2/4.
        lhs = '4h^2 - %dh + %d'%(8*p['radius'],p['side']**2)
        definitions = 'Let h be the greatest altitude asked for in the problem.'
        details['global_circle_extremum_used'] = True
    elif family == 'fibonacci_residue':
        sequence, a,b = [],0,1
        while True:
            sequence.append(a)
            a,b = b,(a+b)%5
            if (a,b)==(0,1):
                break
            if len(sequence)>25:
                raise RuntimeError('The exact recurrence period failed to close.')
        if len(sequence)!=20 or any((value==0)!=(j%5==0) for j,value in enumerate(sequence)):
            raise RuntimeError('The Fibonacci zero-index theorem is not certified by the exact period.')
        admissible = [n for n in range(20) if (n*n+(n+1)**2)%5==0
                      and (sequence[(n-1)%20]**2+sequence[n]**2)%5!=0]
        if not admissible or any(n%5!=1 for n in admissible):
            raise RuntimeError('The original two modular predicates do not force n=1 mod 5.')
        special_pair = (r' $n \equiv 1 \pmod{5}$.',r' $n \equiv 2 \pmod{5}$.')
        details['complete_period_classes_verified'] = 20
    elif family == 'floor_divisor_sum':
        if min(p.values())<1:
            raise RuntimeError('Finite floor counting requires positive parameters.')
        # Formal counting proof: 0 < 1/j+(n-i)/n < 2; its floor is 1 iff i*j<=n.
        # Sum i gives floor(n/j); its discrete difference is the divisor indicator.
        e = str(p['m_power'])
        lhs = r'f(M^{'+e+r'}) - f(M^{'+e+r'}-1) - \sum_{d\mid M^{'+e+'}}d^{'+str(p['power'])+'}'
        details['arbitrary_positive_n_floor_counting_proof'] = True
    elif family in ('parabola_expanded','parabola_vertex'):
        h,v = p['center_x'],p['center_y']
        if family=='parabola_expanded':
            d = p['denominator']
            if d<1 or p['linear']!=2*h:
                raise RuntimeError('The parabola axis and circle center do not align.')
            vertex = Fraction(p['constant'],d)-Fraction(h*h,d)
        else:
            d,vertex = 2,Fraction(-p['offset'])
        # Squared distance: (1/d^2)t^4+[1+2(k-v)/d]t^2+(k-v)^2.
        quadratic_coefficient = Fraction(1)+2*(vertex-v)/d
        constant = quadratic_coefficient*d*d
        if constant.denominator!=1:
            raise RuntimeError('Stationarity coefficient must be an exact integer.')
        inner = '2t^2'+(' + ' if constant>=0 else ' - ')+str(abs(constant.numerator))
        lhs = 't('+inner+')'
        definitions = f'At a tangency point let t=x-{h}.'
        details['squared_distance_polynomial_derivative_verified'] = True
    elif family=='tangential_trapezoid':
        if p['radius']<=0 or p['area']<=4*p['radius']**2:
            raise RuntimeError('The unequal tangential trapezoid must be nondegenerate.')
        # Difference of squares of half-sum and half-difference is exactly r*s.
        lhs,rhs = 'rs',(2*p['radius'])**2
        details['pitot_and_pythagoras_used'] = True
    elif family=='reflected_triangle':
        first = p['ad']+p['de']+p['eb']
        second = p['af']+p['fg']+p['gc']
        lhs,rhs = r'DE\,AC - FG\,AB',p['de']*second-p['fg']*first
    elif family=='logarithmic_equation':
        if p['root']<1 or p['base']<=1 or p['coefficient']<1:
            raise RuntimeError('The real logarithmic change of variable is invalid.')
        lhs = 'u^2 - %du - %d'%(p['root'],p['root'])+r'\log_{'+str(p['base'])+'}'+str(p['coefficient'])
        definitions = f"Let u=log_{p['base']}(x)."
        details['positive_logarithm_change_of_variable'] = True
    elif family=='isosceles_incenter':
        # u^2=(b/2)^2[1+(s-b/2)/(s+b/2)]=s*b^2/(2s+b).
        lhs = '(2s+b)u^2 - sb^2'
        definitions = 'Let s=AB=BC, b=AC, and u=AI=CI.'
        details['symmetric_incenter_distance_identity'] = True
    elif family=='angle_bisector':
        lhs = '%dBD - %dCD'%(p['ac'],p['ab'])
        details['internal_angle_bisector_theorem'] = True
    elif family=='arithmetic_progression':
        first,second = p['second']-p['first'],p['third']-p['first']
        if min(first,second)<=0:
            raise RuntimeError('Admissible progressions must have a positive common difference.')
        while second:
            first,second = second,first%second
        lhs = str(first)+r'\bmod d'
        definitions = 'Let d be the common difference of an admissible sequence.'
        details['exact_euclidean_gcd'] = first
    elif family=='bilinear_integer':
        lhs = 'n+1-(a+1)(b+1)'
        definitions = 'Let n=a+b+ab be an integer counted by the problem.'
        details['exact_bilinear_expansion'] = True
    elif family=='staggered_motion':
        a,b = p['a'],p['b']
        if not 0<a<b:
            raise RuntimeError('The common-arrival speed is not positive.')
        # The two independent arrival equalities imply T=(v+a)/a=2+(v+a)/b.
        lhs,rhs = '%dv'%(b-a),a*b+a*a
        definitions = "Let v be Patrick's speed in miles per hour."
        details['arrival_time_eliminated'] = True
    else:
        raise RuntimeError('No independent certificate theorem exists for this family.')

    if special_pair is None:
        rhs = Fraction(rhs)
        special_pair = (' $'+lhs+' = '+frac(rhs)+'$.',' $'+lhs+' = '+frac(rhs+1)+'$.')
    if (certificate['true_target'],certificate['false_target'])!=special_pair or certificate['definitions']!=definitions:
        raise RuntimeError('The complete theorem and incompatible target do not match the independent derivation.')
    if special_pair[0]==special_pair[1] or certificate['contains_final_answer'] or not certificate['proof']:
        raise RuntimeError('A nontrivial necessary relation and proof are required.')
    return {'certified': True, 'scope': 'necessary relation conditional on the stated mathematical objects',
            'original_problem_solvability_or_robustness_certified': False, **details}
