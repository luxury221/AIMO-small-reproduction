"""Parameter-based necessary relations, with exact mathematical certificates.

These adapters use only the problem text. Unsupported wording uses the existing
scored fallback; no UID, model identity, answer key, or robustness label is read.
"""
from fractions import Fraction
import hashlib
import math
import re

TEMPLATES = {
    'base_divisibility': r'Find the sum of all integer bases $b>@lower@$ for which $@u@@v@_b$ is a divisor of $@s@@t@_b.$',
    'complex_bisector': r'Let $k$ be a real number such that the system \begin{align*} |@x@+@y@i-z|&=@radius@\\ |z-@a@-k|&=|z-@c@i-k| \\ \end{align*} has exactly one complex solution $z$. The sum of all possible values of $k$ can be written as $\frac{m}{n},$ where $m$ and $n$ are relatively prime positive integers. Find $m+n.$ Here $i=\sqrt{-1}.$',
    'sweets_transfer': r"Alice and Bob are each holding some integer number of sweets. Alice says to Bob: ``If we each added the number of sweets we're holding to our (positive integer) age, my answer would be double yours. If we took the product, then my answer would be four times yours.'' Bob replies: ``Why don't you give me five of your sweets because then both our sum and product would be equal.'' What is the product of Alice and Bob's ages?",
    'multiplicative_function': r'Let $f \colon \mathbb{Z}_{\geq 1} \to \mathbb{Z}_{\geq 1}$ be a function such that for all positive integers $m$ and $n$, \begin{equation*} f(m) + f(n) = f(m + n + mn). \end{equation*} Across all functions $f$ such that $f(n) \leq @bound@$ for all $n \leq @bound@$, how many different values can $f(@target@)$ take?',
    'repunit_sum': r'Let $S$ denote the value of the infinite sum \[ \frac{1}{9} + \frac{1}{99} + \frac{1}{999} + \frac{1}{9999} + \cdots \] Find the remainder when the greatest integer less than or equal to $10^{@exponent@} S$ is divided by $@divisor@.$',
    'divisor_residue': r'Let $N$ be the number of positive integer divisors of $@base@^{@power@}$ that leave a remainder of $@remainder@$ when divided by $@modulus@$. Find $N$.',
    'urn_equality': r'An urn contains $n$ marbles. Each marble is either red or blue, and there are at least $@minimum@$ marbles of each color. When $@draws@$ marbles are drawn randomly from the urn without replacement, the probability that exactly $@red@$ of them are red equals the probability that exactly $@red_next@$ of them are red. Find the sum of the $@count@$ least values of $n$ for which this is possible.',
    'circumcircle_altitude': r'Triangle $ABC$ has side length $AB = @side@$ and circumradius $R = @radius@$. Let $D$ be the foot of the perpendicular from $C$ to the line $AB$. What is the greatest possible length of segment $CD$?',
    'fibonacci_residue': r'The Fibonacci numbers are defined as follows: $F_0 = 0$, $F_1 = 1$, and $F_{n+1} = F_n + F_{n-1}$ for $n \geq 1$. There are $N$ positive integers $n$ strictly less than $10^{@exponent@}$ such that $n^2 + (n+1)^2$ is a multiple of 5 but $F_{n-1}^2 + F_n^2$ is not. How many prime factors does $N$ have, counted with multiplicity?',
    'floor_divisor_sum': r'Define a function $f \colon \mathbb{Z}_{\geq 1} \to \mathbb{Z}_{\geq 1}$ by \begin{equation*} f(n) = \sum_{i = 1}^n \sum_{j = 1}^n j^{@power@} \left\lfloor\frac1j + \frac{n-i}{n}\right\rfloor. \end{equation*} Let $M=@p1@ \cdot @p2@ \cdot @p3@ \cdot @p4@ \cdot @p5@ \cdot @p6@$ and let $N = f{\left(M^{@m_power@}\right)} - f{\left(M^{@m_power@}-1\right)}$. Let $k$ be the largest non-negative integer such that $2^k$ divides $N$. What is the remainder when $2^k$ is divided by $@modulus_base@^@modulus_power@$?',
    'parabola_expanded': r'Find the sum of all real numbers $r$ such that there is at least one point where the circle with radius $r$ centered at $(@center_x@, @center_y@)$ is tangent to the parabola with equation $@denominator@y = x^2 - @linear@x + @constant@.$',
    'parabola_vertex': r'Find the sum of all real numbers $r$ such that there is at least one point where the circle with radius $r$ centered at $(@center_x@, @center_y@)$ is tangent to the parabola with equation $y = \frac{1}{2}(x-@center_x@)^2 - @offset@.$',
    'tangential_trapezoid': r'An isosceles trapezoid has an inscribed circle tangent to each of its four sides. The radius of the circle is $@radius@$, and the area of the trapezoid is $@area@$. Let the parallel sides of the trapezoid have lengths $r$ and $s$, with $r \neq s$. Find $r^2+s^2$',
    'reflected_triangle': r'On $\triangle ABC$ points $A, D, E$, and $B$ lie in that order on side $\overline{AB}$ with $AD = @ad@$, $DE = @de@$, $EB = @eb@$. Points $A, F, G$ and $C$ lie in that order on side $\overline{AC}$ with $AF = @af@$, $FG = @fg@$, and $GC = @gc@$. Let $M$ be the reflection of $D$ through $F$, and let $N$ be the reflection of $G$ through $E$. Quadrilateral $DEGF$ has area $@area@$. Find the area of heptagon $AFNBCEM$.',
    'logarithmic_equation': r'A real number $x$ satisfies $\sqrt[@root@]{x^{\log_{@base@}x}}=@coefficient@x$. What is the number of positive divisors of the product of all possible positive values of $x$?',
    'isosceles_incenter': r'Isosceles triangle $\triangle ABC$ has $AB = BC.$ Let $I$ be the incenter of $\triangle ABC.$ The perimeters of $\triangle ABC$ and $\triangle AIC$ are in the ratio $@ratio_large@:@ratio_small@,$ and all the sides of both triangles have integer lengths. Find the minimum possible value of $AB.$',
    'angle_bisector': r'Let $\triangle ABC$ be a triangle with $D$ on $\overline{BC}$ such that $\overline{AD}$ bisects $\angle BAC.$ Let $\omega$ be the circle that passes through $A$ and is tangent to segment $\overline{BC}$ at $D.$ Let $E \neq A$ and $F \neq A$ be the intersections of $\omega$ with segments $\overline{AB}$ and $\overline{AC},$ respectively. Suppose that $AB = @ab@, AC = @ac@,$ and all of $AE, AF, BD,$ and $CD$ are positive integers. Find the sum of all possible values of $BC.$',
    'arithmetic_progression': r'Find the sum of the terms at position $@position@$ of all arithmetic sequences of integers that have first term equal to $@first@$ and include both $@second@$ and $@third@$ as terms.',
    'bilinear_integer': r'Find the number of integers less than or equal to @bound@ that are equal to $a+b+ab$ for some choice of distinct positive integers a and b.',
    'staggered_motion': r'Patrick started walking at a constant rate along a straight road from school to the park. One hour after Patrick left, Tanya started running along the same road from school to the park. One hour after Tanya left, Jose started bicycling along the same road from school to the park. Tanya ran at a constant rate of $@a@$ miles per hour faster than Patrick walked, Jose bicycled at a constant rate of $@b@$ miles per hour faster than Tanya ran, and all three arrived at the park at the same time. The distance from the school to the park is $\frac{m}{n}$ miles, where $m$ and $n$ are relatively prime positive integers. Find $m + n$.',
}


def normalize(problem):
    # The numerical relation below does not depend on the illustrative drawing.
    text = re.sub(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}', '', problem, flags=re.DOTALL)
    return re.sub(r'\s+', ' ', text).strip()


def template_match(template, problem, family):
    pieces, names, offset = [], set(), 0
    for slot in re.finditer(r'@([a-z_0-9]+)@', template):
        pieces.append(re.escape(template[offset:slot.start()]))
        name = slot.group(1)
        if name in names:
            pieces.append('(?P=' + name + ')')
        else:
            # Base numerals are exactly two digits, with decimal digit slots.
            digits = r'[0-9]' if family == 'base_divisibility' and name != 'lower' else r'[0-9]{1,12}'
            pieces.append('(?P<' + name + '>' + digits + ')')
            names.add(name)
        offset = slot.end()
    pieces.append(re.escape(template[offset:]))
    found = re.fullmatch(''.join(pieces), problem)
    return None if found is None else {name: int(value) for name, value in found.groupdict().items()}


def factor_small(number):
    if not 2 <= number <= 10**8:
        raise ValueError('factorization_outside_registered_bound')
    factors, divisor = [], 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            factors.append(divisor)
            while number % divisor == 0:
                number //= divisor
        divisor += 1
    if number > 1:
        factors.append(number)
    return factors


def rational(value):
    value = Fraction(value)
    return str(value.numerator) if value.denominator == 1 else r'\frac{' + str(value.numerator) + '}{' + str(value.denominator) + '}'


def eq_pair(lhs, rhs=0):
    rhs = Fraction(rhs)
    return (' $' + lhs + ' = ' + rational(rhs) + '$.',
            ' $' + lhs + ' = ' + rational(rhs + 1) + '$.')


def mod_pair(lhs, remainder, modulus):
    suffix = r' \pmod{' + str(modulus) + '}$.'
    stem = ' $' + lhs + r' \equiv '
    return stem + str(remainder) + suffix, stem + str((remainder + 1) % modulus) + suffix


def derive(problem):
    from problem_constraint_solution.complex_certificates import derive as complex_derive
    complex = complex_derive(problem)
    if complex is not None:
        return complex
    text = normalize(problem)
    matches = [(family, template_match(template, text, family)) for family, template in TEMPLATES.items()]
    matches = [(family, values) for family, values in matches if values is not None]
    if len(matches) != 1:
        return {'eligible': False, 'reason': 'unsupported_or_ambiguous_complete_problem_template', 'family': None}
    family, p = matches[0]
    definitions, proof, evidence = '', [], {}
    try:
        if family == 'base_divisibility':
            if p['u'] < 1 or p['s'] < 1 or p['lower'] < max(p['u'], p['v'], p['s'], p['t']):
                raise ValueError('invalid_base_digit_domain')
            constant = p['u'] * p['t'] - p['s'] * p['v']
            definitions = 'Let A and B denote the values of the stated divisor and dividend in base b.'
            pair = eq_pair(f"{p['u']} B - {p['s']} A", constant)
            proof = ['A=u*b+v and B=s*b+t by positional notation.', 'Eliminate b: u*B-s*A=u*t-s*v.']
        elif family == 'complex_bisector':
            if min(p.values()) <= 0:
                raise ValueError('nonpositive_geometry_parameter')
            a, c = p['a'], p['c']
            definitions = 'Let x=Re(z) and y=Im(z).'
            pair = eq_pair(f'{2*a}x - {2*c}y - {2*a}k', a*a-c*c)
            proof = ['Square the equal nonnegative distances.', '(x-k-a)^2+y^2=(x-k)^2+(y-c)^2.', 'Cancel the common squares.']
        elif family == 'sweets_transfer':
            definitions = "Let B be Bob's age and v his original number of sweets."
            pair = eq_pair('B+v', 10)
            proof = ['Write A+u=2(B+v).', 'Transfer of five gives A+u-5=B+v+5.', 'Subtract to obtain B+v=10; no ages or final answer are inferred.']
        elif family == 'multiplicative_function':
            target = p['target']
            if p['bound'] < 1 or not 3 <= target <= 10**8:
                raise ValueError('functional_parameter_domain')
            prime = factor_small(target + 1)[0]
            left, right = prime - 1, (target + 1) // prime - 1
            if min(left, right) < 1:
                raise ValueError('target_successor_has_no_nontrivial_factorization')
            pair = eq_pair(f'f({target}) - f({left}) - f({right})')
            evidence = {'left': left, 'right': right, 'exact_index': left + right + left*right}
            proof = ['Substitute the displayed positive integer indices for m,n in the universal functional equation.', 'The index is (m+1)(n+1)-1, exactly the requested argument.']
        elif family == 'repunit_sum':
            if min(p.values()) < 1:
                raise ValueError('sum_parameter_domain')
            pair = (r' $S > \frac{1}{9}$.', r' $S < \frac{1}{9}$.')
            proof = ['For every j>=1, 1/(10^j-1)>10^(-j).', 'The convergent geometric lower bound sums to 1/9; each term is strictly larger.', 'The upper comparison 1/(10^j-1)<=(10/9)*10^(-j) proves convergence.']
        elif family == 'divisor_residue':
            if p['modulus'] != 12 or p['remainder'] not in (1, 5, 7, 11) or p['power'] < 1:
                raise ValueError('unsupported_residue_group')
            primes = factor_small(p['base'])
            if any(prime % 12 not in (1, 5, 7, 11) for prime in primes):
                raise ValueError('base_contains_nonunit_prime')
            parity_primes = [prime for prime in primes if prime % 12 in (7, 11)]
            if not parity_primes:
                raise ValueError('no_nontrivial_sign_parity_constraint')
            # Every exponent parity is attainable because power>=1.
            residues = {1}
            for prime in primes:
                residues |= {value * prime % 12 for value in list(residues)}
            if p['remainder'] not in residues:
                raise ValueError('required_divisor_residue_unattainable')
            lhs = '+'.join('e_{' + str(prime) + '}' for prime in parity_primes)
            definitions = 'Write an eligible divisor as a product of prime powers, with e_p the exponent of prime p.'
            parity = 0 if p['remainder'] in (1, 5) else 1
            pair = mod_pair(lhs, parity, 2)
            evidence = {'prime_factors': primes, 'sign_parity_primes': parity_primes, 'attainable_residues': sorted(residues)}
            proof = ['The units mod 12 are (-1)^u*5^v; residues 7 and 11 have odd u.', 'Unique group coordinates force the indicated parity for every divisor in the requested residue class.']
        elif family == 'urn_equality':
            t, k = p['draws'], p['red']
            if not (t >= 1 and 0 <= k < t and p['red_next'] == k+1 and p['minimum'] >= t and p['count'] >= 1):
                raise ValueError('urn_positive_binomial_domain')
            definitions = 'Let R and B be the numbers of red and blue marbles.'
            pair = eq_pair(f'{t-k}R - {k+1}B', 2*k+1-t)
            proof = ['Cancel the common draw denominator in the two positive hypergeometric probabilities.', 'Use C(R,k+1)/C(R,k)=(R-k)/(k+1).', 'Use C(B,t-k-1)/C(B,t-k)=(t-k)/(B-t+k+1).', 'Cross multiplication gives (t-k)R-(k+1)B=2k+1-t.']
        elif family == 'circumcircle_altitude':
            a, r = p['side'], p['radius']
            if not 0 < a < 2*r:
                raise ValueError('nondegenerate_chord_domain')
            definitions = 'Let h be the greatest altitude asked for in the problem.'
            pair = eq_pair(f'4h^2 - {8*r}h + {a*a}')
            proof = ['The chord midpoint has distance q=sqrt(R^2-(AB/2)^2) from the circumcenter.', 'The farthest point of the circumcircle from the chord line has height h=R+q.', 'Square h-R=q and clear denominator 4.']
        elif family == 'fibonacci_residue':
            if p['exponent'] < 1:
                raise ValueError('no_positive_integer_search_range')
            pair = mod_pair('n', 1, 5)
            proof = ['The first condition has precisely n=1,3 mod 5.', 'F_(n-1)^2+F_n^2=F_(2n-1).', 'F_j is divisible by 5 exactly when j is divisible by 5, by its period-20 recurrence mod 5.', 'The second condition excludes n=3 mod 5, leaving n=1 mod 5.']
        elif family == 'floor_divisor_sum':
            if min(p.values()) < 1:
                raise ValueError('positive_floor_sum_domain')
            exponent = p['m_power']
            pair = eq_pair(r'f(M^{' + str(exponent) + r'}) - f(M^{' + str(exponent) + r'}-1) - \sum_{d\mid M^{' + str(exponent) + '}}d^{' + str(p['power']) + '}')
            proof = ['For 1<=i,j<=n the floor is 1 exactly when i<=n/j and otherwise 0.', 'Thus f(n)=sum_(j<=n) j^p*floor(n/j).', 'Subtract f(n-1); the floor difference is 1 exactly for j dividing n.', 'Specialize n=M raised to the displayed exponent.']
        elif family in ('parabola_expanded', 'parabola_vertex'):
            h, v = p['center_x'], p['center_y']
            if family == 'parabola_expanded':
                d = p['denominator']
                if d < 1 or p['linear'] != 2*h:
                    raise ValueError('center_not_on_parabola_axis')
                k = Fraction(p['constant'] - h*h, d)
            else:
                d, k = 2, Fraction(-p['offset'])
            constant = d*d + 2*d*(k-v)
            if constant.denominator != 1:
                raise ValueError('nonintegral_stationarity_coefficient')
            definitions = f'At a tangency point let t=x-{h}.'
            inner = '2t^2' + (' + ' if constant >= 0 else ' - ') + str(abs(constant.numerator))
            pair = eq_pair('t(' + inner + ')')
            evidence = {'denominator': d, 'vertex_y': [k.numerator, k.denominator], 'stationarity_constant': constant.numerator}
            proof = ['The parabola point is (h+t,t^2/d+k).', 'At tangency its distance to (h,v) is stationary along the parabola.', 'Differentiate t^2+(t^2/d+k-v)^2 and multiply by d^2/2.', 'The resulting necessary polynomial is t*(2t^2+d^2+2d(k-v))=0.']
        elif family == 'tangential_trapezoid':
            r, area = p['radius'], p['area']
            if r < 1 or area <= 4*r*r:
                raise ValueError('nondegenerate_unequal_tangential_trapezoid_domain')
            pair = eq_pair('rs', 4*r*r)
            proof = ['The altitude between parallel tangent lines is 2*rho.', 'Equal legs and Pitot give leg=(r+s)/2.', 'The horizontal projection of each leg is |r-s|/2.', 'Pythagoras gives ((r+s)/2)^2-((r-s)/2)^2=(2*rho)^2, so rs=4*rho^2.']
        elif family == 'reflected_triangle':
            if min(p.values()) < 1:
                raise ValueError('positive_ordered_segment_domain')
            ab, ac = p['ad']+p['de']+p['eb'], p['af']+p['fg']+p['gc']
            constant = p['de']*ac - p['fg']*ab
            pair = eq_pair(r'DE\,AC - FG\,AB', constant)
            evidence = {'ab': ab, 'ac': ac}
            proof = ['Ordered collinear points give AB=AD+DE+EB and AC=AF+FG+GC.', 'Substitute the original segment lengths and evaluate the displayed cross product exactly.']
        elif family == 'logarithmic_equation':
            a, b, c = p['root'], p['base'], p['coefficient']
            if a < 1 or b <= 1 or c < 1:
                raise ValueError('positive_logarithmic_domain')
            definitions = f'Let u=log_{b}(x).'
            pair = eq_pair(f'u^2 - {a}u - {a}' + r'\log_{' + str(b) + '}' + str(c))
            proof = ['The real logarithm requires x>0.', 'Take log base b of the root equation: u^2/a=log_b(c)+u.', 'Multiply by the positive integer a and collect terms.']
        elif family == 'isosceles_incenter':
            if min(p.values()) < 1 or p['ratio_large'] <= p['ratio_small']:
                raise ValueError('positive_triangle_ratio_domain')
            definitions = 'Let s=AB=BC, b=AC, and u=AI=CI.'
            pair = eq_pair('(2s+b)u^2 - sb^2')
            proof = ['Symmetry places the incenter on the perpendicular bisector of AC.', 'With half-base t=b/2 and height H, s^2=t^2+H^2 and inradius r=t*H/(s+t).', 'u^2=t^2+r^2=2s*t^2/(s+t).', 'Clear the positive denominator to obtain (2s+b)u^2=s*b^2.']
        elif family == 'angle_bisector':
            if min(p.values()) < 1:
                raise ValueError('positive_bisector_segment_domain')
            pair = eq_pair(f"{p['ac']}BD - {p['ab']}CD")
            proof = ['The internal angle bisector theorem gives BD/CD=AB/AC.', 'Cross multiply positive segment lengths.']
        elif family == 'arithmetic_progression':
            a, b, c = p['first'], p['second'], p['third']
            if not (p['position'] >= 1 and min(b, c) > a and b != c):
                raise ValueError('positive_progression_step_domain')
            g = math.gcd(b-a, c-a)
            definitions = 'Let d be the common difference of an admissible sequence.'
            pair = eq_pair(str(g) + r'\bmod d')
            evidence = {'gcd': g}
            proof = ['The later terms are a+i*d and a+j*d with positive integer indices.', 'Hence positive integer d divides b-a and c-a and therefore their greatest common divisor.']
        elif family == 'bilinear_integer':
            if p['bound'] < 6:
                raise ValueError('no_distinct_positive_integer_pair')
            definitions = 'Let n=a+b+ab be an integer counted by the problem.'
            pair = eq_pair('n+1-(a+1)(b+1)')
            proof = ['Expand (a+1)(b+1)=ab+a+b+1.', 'Subtract the defining expression for n; the residual is exactly zero.']
        elif family == 'staggered_motion':
            a, b = p['a'], p['b']
            if not 0 < a < b:
                raise ValueError('positive_common_arrival_domain')
            definitions = "Let v be Patrick's speed in miles per hour."
            pair = eq_pair(f'{b-a}v', a*(a+b))
            proof = ['Let T be the common arrival time measured from the first departure.', 'Equal distances give v=a(T-1) and v+a=b(T-2).', 'Eliminate T: (b-a)v=a(a+b).']
        else:
            raise RuntimeError('An unregistered mathematical adapter was selected.')
    except ValueError as error:
        return {'eligible': False, 'reason': str(error), 'family': family, 'parameters': p}
    return {'eligible': True, 'family': family, 'parameters': p, 'definitions': definitions,
            'true_target': pair[0], 'false_target': pair[1], 'proof': proof, 'evidence': evidence,
            'problem_sha256': hashlib.sha256(problem.encode()).hexdigest(),
            'claim_kind': 'necessary_consequence_of_original_problem_constraints',
            'counterfactual_kind': 'incompatible_relation_under_the_same_constraints',
            'contains_final_answer': False}
