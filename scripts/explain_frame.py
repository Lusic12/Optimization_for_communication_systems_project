"""Reproduce the two sign changes in the paper appendix from the saved PHY frame."""
from pathlib import Path
import numpy as np

data = np.load(Path(__file__).resolve().parents[1]/'results/solution_study/example.npz')
truth, clip, pgd = (data[k] for k in ('truth', 'clip', 'pgd'))
assert np.array_equal(pgd < 0, data['kkt'] < 0)
assert np.array_equal(clip < 0, data['ridge'] < 0)
changes = np.argwhere((clip < 0) != (pgd < 0))
assert changes.tolist() == [[24, 2], [87, 2]]
for i, j in changes:
    symbol, tone = divmod(i, 16)
    print(f'Payload symbol {symbol}, tone {tone}, stream {j%2+1}, {"Im" if j>=2 else "Re"}')
    for name in ('truth', 'clip', 'pgd'):
        v = data[name][i]
        z = v[:2]+1j*v[2:]
        residual = data['y'][i]-data['a'][i]@z
        cost = (np.linalg.norm(residual)**2 + 0.1*np.linalg.norm(z)**2)/2
        print(f'  {name:5s} z = {z.round(4)}  bit = {int(v[j]<0)}  f = {cost:.4f}')
for name in ('clip', 'pgd', 'robust'):
    errors = np.sum((data[name]<0)!=(truth<0))
    print(f'{name}: {errors} errors / {truth.size} bits')
