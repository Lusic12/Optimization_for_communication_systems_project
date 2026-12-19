"""Fresh paired Sionna experiment. Use independent KKT solves for every nominal QP."""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import torch
from sionna.phy.ofdm import ResourceGrid
from run_pilot_ofdm import generate_batch, exhaustive
from run_canonical_receiver import ROOT, pgd_until_converged, radius95, write_csv
from commopt_sionna.conic_receiver import solve_box_minimax

C = 1 / np.sqrt(2)
SEEDS = [12101,12102,12103,12104,12105]
CHANNELS = ['rayleigh','tdl_a','tdl_d']
SNRS = [0,5,10,15,20]
FRAMES = 20

def require(test, name):
    if not np.all(test):
        raise RuntimeError(name)

def real(z):
    return np.concatenate((z.real,z.imag),axis=-1)

def mv(A,u):
    return (A@u[...,None])[...,0]

def norm(u):
    return np.linalg.norm(u,axis=1)

def kkt(Q,p):
    """Enumerate lower/free/upper labels until each vector has a KKT witness."""
    x = np.empty_like(p)
    todo = np.arange(len(p))
    for state in product([0,-1,1],repeat=4):
        if not len(todo):
            break
        s = np.asarray(state)
        f = s==0
        H,r = Q[todo],p[todo]
        v = np.tile(C*s,(len(todo),1))
        if f.any():
            rhs = (r-mv(H,v))[:,f]
            v[:,f] = np.linalg.solve(H[:,f][:,:,f],rhs[...,None])[...,0]
        g = mv(H,v)-r
        ok = (np.abs(v-np.clip(v-g,-C,C)).max(1)<1e-10)&(abs(v).max(1)<=C+1e-12)
        x[todo[ok]] = v[ok]
        todo = todo[~ok]
    require(len(todo)==0,'KKT reference missing')
    return x

def trajectory(Q,p,ref,alpha,steps,out):
    x = np.zeros_like(p)
    rows = []
    for i in range(steps+1):
        g = mv(Q,x)-p
        nxt = np.clip(x-alpha[:,None]*g,-C,C)
        d = x-ref
        error = ((0.5*mv(Q,d)+mv(Q,ref)-p)*d).sum(1)
        gap = (x*g+C*abs(g)).sum(1)
        rows.append(dict(iteration=i,max_error=error.max(),max_gap=gap.max(),
                         max_mapping=(norm(nxt-x)/alpha/(1+norm(p))).max(),
                         sign_disagreements=np.sum((x<0)!=(ref<0))))
        if i<steps:
            x=nxt
    write_csv(out/'trace.csv',rows)
    return x

@torch.no_grad()
def batch(channel,snr,seed,grid,out):
    rs = seed*10000+100*CHANNELS.index(channel)
    Y,A,T,X,bits,_,_ = generate_batch(channel,snr,FRAMES,grid,'cpu',rs,2,4,1/np.sqrt(2),1.)
    Y,A = Y.reshape(-1,4).to(torch.complex128),A.reshape(-1,4,2).to(torch.complex128)
    y,a = Y.numpy(),A.numpy()
    lam = 10**(-snr/10)
    pg,mapping,_,steps = pgd_until_converged(Y,A,lam)
    u = real(pg.numpy())
    b = real(y)
    M = np.concatenate((np.concatenate((a.real,-a.imag),2),np.concatenate((a.imag,a.real),2)),1)
    Q = M.transpose(0,2,1)@M+lam*np.eye(4)
    p = mv(M.transpose(0,2,1),b)
    ref = kkt(Q,p)
    ridge = np.linalg.solve(Q,p[...,None])[...,0]
    clip = np.clip(ridge,-C,C)
    ml = real(exhaustive(Y,A).numpy())
    eps = radius95(lam)
    z,zero,retries = solve_box_minimax(y,a,lam,eps)
    w = real(z)
    require(zero==(norm(p)<=eps*norm(b)),'zero mismatch')
    truth = real(X.reshape(-1,2).numpy())
    require(np.array_equal((truth<0),bits.reshape(-1,2,2).transpose(1,2).reshape(-1,4).bool().numpy()),'bit order')
    g = mv(Q,u)-p
    gap = (g*u+C*abs(g)).sum(1)
    radius = np.sqrt(2*np.maximum(gap,0)/np.linalg.eigvalsh(Q)[:,0])
    stable = abs(u)>radius[:,None]
    diff = (u<0)!=(ref<0)
    def cost(v,r=0.):
        return (norm(b-mv(M,v))+r*norm(v))**2+lam*norm(v)**2
    fpg,fc,fref = cost(u)/2,cost(clip)/2,cost(ref)/2
    phip,phiw = cost(u,eps),cost(w,eps)
    err = fpg-fref
    violation = np.maximum(0,np.maximum(abs(u),abs(w)).max(1)-C)
    require((err>=-1e-11)&(err<=gap+1e-11),'duality')
    require(norm(u-ref)<=radius+1e-7,'distance')
    require(~(stable & diff),'certified sign mismatch')
    require((violation<=1e-12)&(phiw<=phip+1e-6)&(fpg<=fc+1e-7),'feasibility or cost')
    if (channel,snr,seed)==('rayleigh',10,SEEDS[0]):
        alpha = 1/(np.sum(abs(a)**2,axis=(1,2))+lam)
        check = trajectory(Q,p,ref,alpha,steps,out)
        require(abs(check-u)<1e-9,'PGD trace mismatch')
        # Save frame zero without selecting on receiver performance.
        np.savez_compressed(out/'example.npz',truth=truth[:192],y=y[:192],a=a[:192],
                  true_channel=T[0].numpy(),ridge=ridge[:192],clip=clip[:192],pgd=u[:192],
                  kkt=ref[:192],robust=w[:192],ml=ml[:192],zero=zero[:192])
    def frame(v,mode='sum'):
        return getattr(v.reshape(FRAMES,-1),mode)(axis=1)
    correct = (clip<0)!=(truth<0)
    errors = (u<0)!=(truth<0)
    cols = dict(clip_f=frame(fc,'mean'),pgd_f=frame(fpg,'mean'),ref_f=frame(fref,'mean'),
        pgd_phi=frame(phip,'mean'),robust_phi=frame(phiw,'mean'),max_cost_error=frame(abs(err),'max'),
        max_violation=frame(violation,'max'),max_gap=frame(gap,'max'),max_mapping=frame(mapping.numpy(),'max'),
        max_distance=frame(norm(u-ref),'max'),certified=frame(stable),sign_mismatches=frame(diff),
        rescued=frame(correct & ~errors),introduced=frame(errors & ~correct),zeros=frame(zero),
        ridge_outside=frame((abs(ridge)>C).any(1)),strict_gain=frame(fc-fpg>1e-8))
    for name,v in [('ridge',ridge),('clip',clip),('pgd',u),('ref',ref),('ml',ml),('robust',w)]:
        cols[name+'_errors'] = frame((v<0)!=(truth<0))
    return [dict(channel=channel,snr=snr,seed=seed,sim_seed=rs,frame=i,batch_steps=steps,
                 **{k:v[i] for k,v in cols.items()}) for i in range(FRAMES)],retries

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/solution_study')
    out = parser.parse_args().output
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    grid=ResourceGrid(num_ofdm_symbols=14,fft_size=16,subcarrier_spacing=30000,num_tx=1,
                      num_streams_per_tx=2,device='cpu')
    detail,summary=[],[]
    for channel,snr in product(CHANNELS,SNRS):
        rows=[]
        retries=0
        for seed in SEEDS:
            chunk,n=batch(channel,snr,seed,grid,out)
            rows.extend(chunk)
            retries+=n
        detail.extend(rows)
        stats=dict(channel=channel,snr=snr,frames=len(rows),vectors=len(rows)*192,bits=len(rows)*768,retries=retries)
        for key in list(rows[0])[5:]:
            vals=[r[key] for r in rows]
            fn=max if key.startswith('max_') or key=='batch_steps' else np.mean if key.endswith(('_f','_phi')) else sum
            stats[key]=fn(vals)
        stats['gain_percent']=100*(1-stats['pgd_f']/stats['clip_f'])
        summary.append(stats)
        print(channel,snr,'cost gain %',round(stats['gain_percent'],3),'bits in error (clip/PGD/KKT)',
              stats['clip_errors'],stats['pgd_errors'],stats['ref_errors'],flush=True)
    write_csv(out/'frames.csv',detail)
    write_csv(out/'summary.csv',summary)
    files=['scripts/run_solution_study.py','scripts/run_pilot_ofdm.py','scripts/run_canonical_receiver.py',
           'src/commopt_sionna/conic_receiver.py','src/commopt_sionna/robust_subprocess.py','src/commopt_sionna/robust_worker.py']
    meta=dict(seeds=SEEDS,frames_per_seed=FRAMES,channels=CHANNELS,snr_db=SNRS,
        platform=platform.platform(),python=platform.python_version(),
        versions={k:version(k) for k in ('numpy','torch','sionna-no-rt','clarabel','scipy')},
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files})
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    main()
