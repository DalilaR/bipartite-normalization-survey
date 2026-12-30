"""Compare the results you just computed with the reference values in ../results."""
import json, math, sys

def walk(a, b, path=''):
    if isinstance(b, dict):
        for k in b: yield from walk(a[k], b[k], f'{path}/{k}')
    elif isinstance(b, list):
        if len(a) != len(b): yield path, a, b; return
        for i, (x, y) in enumerate(zip(a, b)): yield from walk(x, y, f'{path}/{i}')
    elif isinstance(b, float) or isinstance(a, float):
        if not math.isclose(a, b, rel_tol=1e-3, abs_tol=2e-3): yield path, a, b
    elif a != b: yield path, a, b

bad = []
for f in ('results.json', 'extra.json'):
    mine, ref = json.load(open(f)), json.load(open(f'../results/{f}'))
    for d in (mine, ref):                       # run times differ between computers
        for k in d:
            if k.startswith('iters_'): d[k] = {m: v[0] for m, v in d[k].items()}
    bad += [(f + p, x, y) for p, x, y in walk(mine, ref)]
for p, x, y in bad[:20]: print(f'{p}: yours {x}, reference {y}')
print('All results match the reference values.' if not bad else f'{len(bad)} values differ.')
sys.exit(bool(bad))
