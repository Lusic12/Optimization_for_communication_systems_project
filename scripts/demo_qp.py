"""Re-solve one frame without Torch, Sionna, CVXPY or archived active sets."""
from itertools import product
from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parents[1] / 'results/paper'
meta = json.loads((root/'input_frame.json').read_text())
data = np.load(root/'input_frame.npz')
c = 1/np.sqrt(2)
lam, eps = meta['noise_variance'], meta['epsilon95']
a = np.tile(data['effective_ls'].astype(complex), (12,1,1))
y = data['rx_data'].reshape(-1,4).astype(complex)
C = np.concatenate([np.concatenate([a.real,-a.imag],2),
                    np.concatenate([a.imag,a.real],2)],1)
b = np.c_[y.real,y.imag]
Q = C.transpose(0,2,1) @ C + lam*np.eye(4)
p = (C.transpose(0,2,1) @ b[...,None])[...,0]

def mv(M,x):
    return (M @ x[...,None])[...,0]

def dot(x,y):
    return (x*y).sum(1)

def norm(x):
    return np.linalg.norm(x,axis=1)

def saved(name):
    z = data['solution_'+name]
    return np.c_[z.real,z.imag]

def check(test, label):
    if not np.all(test):
        raise RuntimeError(label)

# Each coordinate is free, fixed at the lower bound or fixed at the upper bound.
ref = np.full_like(p,np.nan)
for state in product([-1,0,1],repeat=4):
    free = np.array(state)==0
    x = np.tile(c*np.array(state),(len(p),1))
    if free.any():
        rhs = (p-mv(Q,x))[:,free]
        x[:,free] = np.linalg.solve(Q[:,free][:,:,free],rhs[...,None])[...,0]
    grad = mv(Q,x)-p
    ok = (np.abs(x-np.clip(x-grad,-c,c)).max(1)<1e-10) & (abs(x).max(1)<=c+1e-12)
    ref[ok] = x[ok]
check(np.isfinite(ref),'Missing KKT solution')
ridge = np.linalg.solve(Q,p[...,None])[...,0]
check(abs(ridge-saved('lmmse'))<1e-6,'Ridge mismatch')
u = np.zeros_like(p)
alpha = 1/(np.sum(abs(a)**2,axis=(1,2))+lam)
for k in range(3001):
    step = np.clip(u-alpha[:,None]*(mv(Q,u)-p),-c,c)
    mapping = norm(u-step)/alpha/(1+norm(p))
    if mapping.max()<=1e-5:
        break
    u = step
else:
    raise RuntimeError('PGD did not converge')
print('Live PGD | iterations, max relative mapping',k,mapping.max())
check(abs(u-saved('box_pgd'))<1e-9,'Archived PGD mismatch')
w = saved('robust_1')
zero = norm(p)<=eps*norm(b)
check(zero==(norm(w)==0),'Zero test')
violation = max(0.,abs(u).max()-c,abs(w).max()-c)
check(violation<1e-12,'Box feasibility')
g = mv(Q,u)-p
# Choose nonnegative multipliers whose difference cancels the gradient.
gap = dot(g,u)+c*abs(g).sum(1)
def cost(x,r=0):
    return (norm(b-mv(C,x))+r*norm(x))**2+lam*dot(x,x)
err = (cost(u)-cost(ref))/2
check((err>=-1e-12)&(err<=gap+1e-12),'Dual bound')
check(cost(w,eps)<=cost(u,eps)+1e-7,'Robust objective')
truth = data['qpsk'].reshape(-1,2)
bits = np.c_[truth.real,truth.imag]<0
print('Rayleigh 10 dB | seed 7101 | frame 0 | 192 vectors')
print('Method             f          Phi95     bit errors / 768')
for name,x in [('Ridge',ridge),('Clipped',np.clip(ridge,-c,c)),('Box-PGD',u),('KKT reference',ref),('Robust95',w)]:
    print(f'{name:16s} {cost(x).mean()/2:.6f}   {cost(x,eps).mean():.6f}   {np.sum((x<0)!=bits)}')
print('Max box violation (PGD, Robust95)',violation)
print('Max PGD objective error, dual bound, distance',err.max(),gap.max(),norm(u-ref).max())
print('Sign disagreements vs KKT',np.sum((u<0)!=(ref<0)))
print('Certified zero vectors',zero.sum())
check((u<0)==(ref<0),'Sign disagreement')
radius = np.sqrt(2*np.maximum(gap,0)/np.linalg.eigvalsh(Q)[:,0])
stable = abs(u)>radius[:,None]
check((u[stable]<0)==(ref[stable]<0),'Sign certificate')
print('Signs certified by strong convexity',stable.sum(), 'of',u.size)

# Optional live conic solve using the original project implementation.
import sys
if '--solve' in sys.argv:
    sys.path.insert(0,str(root.parents[1]/'src'))
    from commopt_sionna.conic_receiver import solve_box_minimax
    z,mask,retries = solve_box_minimax(y,a,lam,eps)
    fresh = np.c_[z.real,z.imag]
    check(mask==zero,'Live zero mask')
    check((fresh<0)==(w<0),'Robust sign mismatch')
    check(abs(cost(fresh,eps)-cost(w,eps))<1e-6,'Robust objective mismatch')
    print('Live Robust95 | mean cost, errors, retries',cost(fresh,eps).mean(),
          np.sum((fresh<0)!=bits),retries)
