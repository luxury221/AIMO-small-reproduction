"""Full-vocabulary BF16 normalization with exact integer multiplicities.

The softmax denominator still includes every vocabulary entry. Repeated
values are counted, and integer counts are split into powers of two so that
binary64 summands are scaled without introducing multiplication rounding.
"""
import math
import struct

import numpy as np


def normalize_and_histogram(bits, targets):
    rows, vocabulary = bits.shape
    pointers, values, counts, profiles = [0], [], [], []
    for index, row_bits in enumerate(bits):
        frequencies = np.bincount(row_bits, minlength=65536)
        active = np.flatnonzero(frequencies)
        multiplicities = frequencies[active]
        values.append(active.astype('<u2'))
        counts.append(multiplicities.astype('<u4'))
        pointers.append(pointers[-1] + len(active))
        logits = (active.astype('<u4') << 16).view('<f4').astype(np.float64)
        maximum = float(logits.max())
        exponentials = np.exp(logits - maximum)
        summands = []
        for exponential, count in zip(exponentials.tolist(), multiplicities.tolist()):
            while count:
                power = count & -count
                summands.append(math.ldexp(exponential, power.bit_length() - 1))
                count -= power
        partition = math.fsum(summands)
        target_bits = np.asarray([int(row_bits[targets[index]])], dtype='<u4')
        target_logit = float((target_bits << 16).view('<f4')[0])
        profiles.append(target_logit - maximum - math.log(partition))
    raw = (struct.pack('<III', rows, vocabulary, pointers[-1])
           + np.asarray(pointers, dtype='<u4').tobytes()
           + np.concatenate(values).tobytes()
           + np.concatenate(counts).tobytes())
    return profiles, raw
