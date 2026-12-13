import sys, numpy as np
def ld(p, amn):
    L = open(p).read().split('\n')[2:]
    v = [l.split() for l in L if l.strip()]
    if amn: return np.array([[float(x) for x in r[3:5]] for r in v])
    return np.array([[float(x) for x in r] for r in v if len(r) == 2])
a, b = sys.argv[1], sys.argv[2]
print('amn', np.abs(ld(a + '.amn', 1) - ld(b + '.amn', 1)).max(), 'mmn', np.abs(ld(a + '.mmn', 0) - ld(b + '.mmn', 0)).max())
