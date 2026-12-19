"""Sionna RT street example. Trace on Linux or replay the included physical channels."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse
import json
from importlib.metadata import version
from pathlib import Path
from itertools import product
import numpy as np
import torch
from sionna.phy.channel import cir_to_ofdm_channel
from run_pilot_ofdm import transmit_grid,pilot_ls
from run_canonical_receiver import ROOT, pgd_until_converged, write_csv

C = 1 / np.sqrt(2)
OUT=ROOT/'results/street'
TX=[-25.,-2.,5.]
RX=[[0.,0.,1.5],[25.,3.,1.5],[30.,20.,1.5]]

def require(test, name):
    if not np.all(test):
        raise ValueError(name)


def real(z):
    return np.concatenate((z.real, z.imag), axis=-1)


def mv(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def norm(vector):
    return np.linalg.norm(vector, axis=1)


def kkt(Q, p):
    """Check the four real coordinates of the street example against box KKT."""
    solution = np.empty_like(p)
    remaining = np.arange(len(p))
    for state in product([0, -1, 1], repeat=4):
        if not len(remaining):
            break
        bounds = np.asarray(state)
        free = bounds == 0
        matrix, linear = Q[remaining], p[remaining]
        candidate = np.tile(C * bounds, (len(remaining), 1))
        if free.any():
            rhs = (linear - mv(matrix, candidate))[:, free]
            block = matrix[:, free][:, :, free]
            candidate[:, free] = np.linalg.solve(block, rhs[..., None])[..., 0]
        gradient = mv(matrix, candidate) - linear
        residual = candidate - np.clip(candidate - gradient, -C, C)
        feasible = np.abs(candidate).max(axis=1) <= C + 1e-12
        valid = feasible & (np.abs(residual).max(axis=1) < 1e-10)
        solution[remaining[valid]] = candidate[valid]
        remaining = remaining[~valid]
    require(len(remaining) == 0, "Missing KKT reference")
    return solution


def trace(out):
    import sionna.rt as rt
    import mitsuba as mi
    scene=rt.load_scene(rt.scene.simple_street_canyon_with_cars)
    scene.frequency=3.5e9
    scene.add(rt.Transmitter(name='tx',position=TX,power_dbm=30))
    for i,pos in enumerate(RX):
        scene.add(rt.Receiver(name=f'rx{i+1}',position=pos))
    def array(n):
        return rt.PlanarArray(num_rows=1,num_cols=n,horizontal_spacing=.5,vertical_spacing=.5,
                              pattern='iso',polarization='V')
    scene.tx_array=array(2)
    scene.rx_array=array(4)
    paths=rt.PathSolver(deterministic=True)(scene,max_depth=3,samples_per_src=100000,
          max_num_paths_per_src=100000,seed=5331,synthetic_array=True)
    a,tau=paths.cir(out_type='torch',normalize_delays=True)
    np.savez_compressed(out/'paths.npz',cir=a.numpy(),tau=tau.numpy())
    camera=rt.Camera(position=[0.,4.,175.],look_at=[0.,6.,1.])
    scene.render_to_file(camera=camera,filename=str(out/'street.png'),paths=paths,
                         show_devices=True,resolution=[1280,880],num_samples=96)
    meta=dict(scene='simple_street_canyon_with_cars',carrier_hz=3500000000,tx=TX,rx=RX,seed=5331,
              samples=100000,depth=3,synthetic_array=True,backend=mi.variant(),
              versions={n:version(n) for n in ['sionna-rt','sionna-no-rt','mitsuba','drjit']})
    (out/'scene.json').write_text(json.dumps(meta,indent=2)+'\n')

@torch.no_grad()
def replay(out):
    data=np.load(out/'paths.npz')
    freq=torch.arange(-8,8,dtype=torch.float32)*30000.
    h=cir_to_ofdm_channel(freq,torch.tensor(data['cir'])[None],torch.tensor(data['tau'])[None],
                          normalize=False)[0,:,:,0,:,0,:].permute(0,3,1,2)
    require(tuple(h.shape)==(3,16,4,2),'Channel shape')
    # Normalize separately per site, preserving spatial conditioning and relative tone gains.
    rms=h.abs().square().mean((1,2,3)).sqrt()
    require(rms.numpy()>0,'No ray paths at a receiver')
    H=h/rms[:,None,None,None]
    gen=torch.Generator().manual_seed(13101)
    n=100
    lam=0.1
    bits=torch.randint(0,2,(n,12,16,2,2),generator=gen)
    grid,q=transmit_grid(bits,1.,C)
    truth=real(q.reshape(-1,2).numpy())<0
    noise=torch.randn((n,14,16,4),generator=gen,dtype=torch.complex64)*np.sqrt(lam)
    rows=[]
    for i,channel in enumerate(H):
        y=torch.einsum('frt,ntsf->nsfr',channel,grid[:,0])+noise
        ls=pilot_ls(y.permute(0,3,1,2)[:,None])
        A=(C*ls[:,None].expand(n,12,16,4,2)).reshape(-1,4,2).to(torch.complex128)
        Y=y[:,2:].reshape(-1,4).to(torch.complex128)
        z,mapping,_,steps=pgd_until_converged(Y,A,lam)
        u=real(z.numpy())
        gram=A.mH@A+lam*torch.eye(2,dtype=torch.complex128)
        p=real((A.mH@Y[...,None])[...,0].numpy())
        G=gram.numpy()
        Q=np.concatenate([np.concatenate([G.real,-G.imag],2),np.concatenate([G.imag,G.real],2)],1)
        clip=np.clip(np.linalg.solve(Q,p[...,None])[...,0],-C,C)
        ref=kkt(Q,p)
        def f(x):
            v=x[:,:2]+1j*x[:,2:]
            return (norm(Y.numpy()-mv(A.numpy(),v))**2+lam*norm(x)**2)/2
        fc,fu,fr=f(clip),f(u),f(ref)
        require((fu<=fc+1e-7)&(abs(fu-fr)<1e-6),'Street QP cost')
        require(np.max(abs(u))<=C+1e-12,'Box constraint')
        rows.append(dict(site=i+1,rms_db=20*np.log10(float(rms[i])),
             condition_dc=float(torch.linalg.cond(channel[8])),bits=truth.size,
             clip_errors=int(np.sum((clip<0)!=truth)),pgd_errors=int(np.sum((u<0)!=truth)),
             clip_f=fc.mean(),pgd_f=fu.mean(),gain_pct=100*(1-fu.mean()/fc.mean()),
             max_cost_error=abs(fu-fr).max(),max_mapping=float(mapping.max()),steps=steps,
             sign_mismatches=int(np.sum((u<0)!=(ref<0)))))
    write_csv(out/'sites.csv',rows)
    print((out/'sites.csv').read_text())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--trace',action='store_true',help='Regenerate paths and image using Sionna RT')
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.trace:
        trace(args.output)
    replay(args.output)
