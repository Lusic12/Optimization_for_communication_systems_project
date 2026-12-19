#!/usr/bin/env python3
"""One fixed, energy-accounted MIMO setup with pilot CSI for every detector."""
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
from scipy.stats import chi2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from commopt_sionna.robust_subprocess import solve_robust_batch
from run_pilot_ofdm import generate_batch,exhaustive

CONFIG=ROOT/'configs/project_canonical.json'
OUTPUT=ROOT/'results/canonical_receiver'

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def project(z):
    b=1/math.sqrt(2)
    return torch.complex(z.real.clamp(-b,b),z.imag.clamp(-b,b))

def pgd_until_converged(y,a,lam,tolerance=1e-5,max_steps=3000):
    """Stop on a dimensionless projected-gradient mapping at returned z.

    G_alpha=(z-Pi_B(z-alpha grad))/alpha; normalize by 1+||A^H y||.
    This stationarity check is not by itself a BER guarantee.
    """
    a=a.to(torch.complex128);y=y.to(torch.complex128)
    gram=a.mH@a;rhs=(a.mH@y[...,None]).squeeze(-1)
    alpha=1/(a.abs().square().sum((-2,-1))+lam).clamp_min(1e-15)
    normalizer=1+torch.linalg.vector_norm(rhs,dim=-1)
    z=torch.zeros_like(rhs);iterations=torch.zeros(len(y),dtype=torch.int64)
    for k in range(max_steps+1):
        grad=(gram@z[...,None]).squeeze(-1)-rhs+lam*z
        new=project(z-alpha[:,None]*grad)
        mapping=torch.linalg.vector_norm((z-new)/alpha[:,None],dim=-1)/normalizer
        done=mapping<=tolerance
        first=done&(iterations==0)
        iterations[first]=max(k,1)
        if bool(done.all()):return z,mapping,iterations,k
        if k==max_steps:break
        z=new
    raise RuntimeError(f'PGD did not converge: max relative mapping={mapping.max().item()}')

def radius95(nv,pilot_power=1.,data_power=1.,nt=2,nr=4,coverage=.95):
    return math.sqrt(data_power/nt)*math.sqrt(nv/pilot_power*chi2.ppf(coverage,2*nr*nt)/2)

def robust_with_exact_zero(y,a,nv,epsilon):
    """Unique zero optimum is handled analytically before numerical solves."""
    y=np.asarray(y,dtype=np.complex128);a=np.asarray(a,dtype=np.complex128)
    ahy=(a.conj().transpose(0,2,1)@y[...,None])[...,0]
    zero=np.linalg.norm(ahy,axis=1)<=epsilon*np.linalg.norm(y,axis=1)
    z=np.zeros((len(y),a.shape[-1]),dtype=np.complex128)
    if (~zero).any():
        z[~zero]=solve_robust_batch(y[~zero],a[~zero],np.full((~zero).sum(),nv),epsilon,chunk_size=1024)
    return z,zero

def objective(z,y,a,nv,epsilon=0.):
    residual=torch.linalg.vector_norm(y-(a@z[...,None]).squeeze(-1),dim=-1)
    return (residual+epsilon*torch.linalg.vector_norm(z,dim=-1)).square()+nv*z.abs().square().sum(-1)

def main():
    from sionna.phy.ofdm import ResourceGrid
    c=json.loads(CONFIG.read_text());OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'experiment.json').exists():raise RuntimeError('Completed output exists; use a new output directory before rerunning')
    (OUTPUT/'RUNNING').write_text('Incomplete until experiment.json is present.\n')
    torch.set_num_threads(1);nt,nr=c['num_tx'],c['num_rx']
    rg=ResourceGrid(num_ofdm_symbols=c['num_ofdm_symbols'],fft_size=c['fft_size'],subcarrier_spacing=c['subcarrier_spacing_hz'],num_tx=1,num_streams_per_tx=nt,device='cpu')
    amp=math.sqrt(c['data_total_power_per_symbol']/nt);pilot_amp=math.sqrt(c['pilot_power_per_active_symbol'])
    energy=nt*pilot_amp**2+(c['num_ofdm_symbols']-nt)*nt*amp**2
    assert abs(energy-c['frame_energy_per_subcarrier'])<1e-12
    conditions=[('primary',c['primary_channel'],s) for s in c['snr_db']]+[('transfer',c['holdout_channel'],c['holdout_snr_db'])]
    methods=c['detectors'];frame_rows=[];diag=[];solverchecks=[];timings=[]
    started=time.perf_counter()
    with torch.no_grad():
      for role,env,snr in conditions:
       nv=10**(-snr/10);epsilon=radius95(nv,pilot_amp**2,c['data_total_power_per_symbol'],nt,nr,c['robust_marginal_coverage'])
       for seed in c['seeds']:
        for bi,first in enumerate(range(0,c['frames_per_seed'],c['batch_frames'])):
         n=min(c['batch_frames'],c['frames_per_seed']-first)
         # Same Rayleigh realizations and random-noise directions across SNR;
         # no inter-SNR independence is claimed. TDL-A uses another seed stream.
         rs=seed*10000+(1000 if role=='transfer' else 0)+bi
         y,aa,atrue,x,b,hls,ht=generate_batch(env,snr,n,rg,'cpu',rs,nt,nr,amp,pilot_amp)
         yshape=y.shape;y=y.reshape(-1,nr).to(torch.complex128);aa=aa.reshape(-1,nr,nt).to(torch.complex128)
         bflat=b.reshape(-1,nt,2).bool();x=x.reshape(-1,nt).to(torch.complex128)
         estimates={}
         estimates['plugin_lmmse']=torch.linalg.solve(aa.mH@aa+nv*torch.eye(nt,dtype=aa.dtype),aa.mH@y[...,None]).squeeze(-1)
         z,mapping,iters,batch_steps=pgd_until_converged(y,aa,nv,c['pgd_relative_mapping_tolerance'],c['pgd_max_steps'])
         estimates['nominal_pgd']=z
         before=time.perf_counter();zr,zero=robust_with_exact_zero(y.numpy(),aa.numpy(),nv,epsilon)
         elapsed=time.perf_counter()-before
         timings.append(dict(role=role,environment=env,snr_db=snr,seed=seed,batch=bi,robust_wall_seconds_including_worker=elapsed,n_vectors=len(y)))
         estimates['robust95_cvx']=torch.from_numpy(zr)
         estimates['plugin_ml16']=exhaustive(y,aa)
         # Clipping the same linear estimate cannot change QPSK sign decisions.
         assert torch.equal(torch.stack((project(estimates['plugin_lmmse']).real<0,project(estimates['plugin_lmmse']).imag<0),-1),torch.stack((estimates['plugin_lmmse'].real<0,estimates['plugin_lmmse'].imag<0),-1))
         nom_risk=objective(z,y,aa,nv,epsilon)
         robust_risk=objective(estimates['robust95_cvx'],y,aa,nv,epsilon)
         max_violation=((robust_risk-nom_risk)/(1+nom_risk)).max().item()
         if max_violation>2e-5:raise RuntimeError(f'robust optimization objective failed: {max_violation}')
         error=amp*(hls-ht[:,0])
         coverage=torch.linalg.vector_norm(error.reshape(n,c['fft_size'],-1),dim=-1)<=epsilon
         sv=torch.linalg.svdvals(ht[:,0].to(torch.complex128))
         # One small CVX reference set for each setting, taken from actual data.
         if first==0:
             nn=8;zc=solve_robust_batch(y[:nn].numpy(),aa[:nn].numpy(),np.full(nn,nv),0.,chunk_size=nn)
             ref=torch.from_numpy(zc);fref=objective(ref,y[:nn],aa[:nn],nv)
             gap=(objective(z[:nn],y[:nn],aa[:nn],nv)-fref)/torch.maximum(torch.ones_like(fref),fref.abs())
             solverchecks.append(dict(role=role,environment=env,snr_db=snr,seed=seed,n_vectors=nn,max_relative_objective_gap=float(gap.max()),min_relative_objective_gap=float(gap.min()),max_mapping=float(mapping.max()),max_batch_steps=batch_steps,bit_decisions_different=int((torch.stack((z[:nn].real<0,z[:nn].imag<0),-1)!=torch.stack((ref.real<0,ref.imag<0),-1)).sum())))
             if gap.max().item()>2e-5:raise RuntimeError('PGD/CVX reference gap too high')
         for method,zz in estimates.items():
             pred=torch.stack((zz.real<0,zz.imag<0),-1)
             errors=(pred!=bflat).reshape(n,-1).sum(-1)
             smse=(zz-x).abs().square().reshape(n,-1).mean(-1)
             rn=objective(zz,y,aa,nv,epsilon).reshape(n,-1).mean(-1)
             for fi in range(n):
                 frame_rows.append(dict(role=role,environment=env,snr_db=snr,seed=seed,frame=first+fi,method=method,bit_errors=int(errors[fi]),total_bits=(c['num_ofdm_symbols']-nt)*c['fft_size']*nt*2,symbol_mse=float(smse[fi]),robust_objective=float(rn[fi])))
         it_frame=iters.reshape(n,-1).max(-1).values
         for fi in range(n):
             diag.append(dict(role=role,environment=env,snr_db=snr,seed=seed,frame=first+fi,raw_ls_mse=float((hls[fi]-ht[fi,0]).abs().square().mean()),theoretical_raw_ls_mse=nv/(pilot_amp**2),effective_channel_error_mse=float(error[fi].abs().square().mean()),marginal_coverage=float(coverage[fi].double().mean()),epsilon=epsilon,pgd_max_mapping=float(mapping.reshape(n,-1)[fi].max()),pgd_max_iteration=int(it_frame[fi]),robust_zero_fraction=float(zero.reshape(n,-1)[fi].mean()),sigma_min_median=float(sv[fi,:,-1].median()),condition_median=float((sv[fi,:,0]/sv[fi,:,-1]).median())))
         write_csv(OUTPUT/'partial_frame_metrics.csv',frame_rows);write_csv(OUTPUT/'partial_diagnostics.csv',diag)
         print(f'{role} {env} {snr:g}dB seed={seed} frames={first+n}/{c["frames_per_seed"]}; PGD mapping {mapping.max().item():.2g}, robust {elapsed:.1f}s',flush=True)
    write_csv(OUTPUT/'frame_metrics.csv',frame_rows);write_csv(OUTPUT/'diagnostics.csv',diag)
    write_csv(OUTPUT/'pgd_cvx_check.csv',solverchecks);write_csv(OUTPUT/'timing.csv',timings)
    summary=[];paired=[];rng=np.random.default_rng(78651)
    for role,env,snr in conditions:
        arrays=[]
        for seed in c['seeds']:
            arr=[]
            for method in methods:
                selected=[r for r in frame_rows if r['role']==role and r['snr_db']==snr and r['seed']==seed and r['method']==method]
                assert len(selected)==c['frames_per_seed']
                arr.append(np.array([r['bit_errors'] for r in selected]))
            arrays.append(np.stack(arr,axis=-1))
        bpf=selected[0]['total_bits'];total=bpf*c['frames_per_seed']*len(c['seeds'])
        point=sum(v.sum(0) for v in arrays)/total
        boot=np.zeros((c['bootstrap_repeats'],len(methods)))
        for arr in arrays:
            idx=rng.integers(0,len(arr),size=(len(boot),len(arr)))
            boot+=arr[idx].sum(1)
        boot/=total
        for j,method in enumerate(methods):
            selected=[r for r in frame_rows if r['role']==role and r['snr_db']==snr and r['method']==method]
            lo,hi=np.quantile(boot[:,j],[.025,.975])
            summary.append(dict(role=role,environment=env,snr_db=snr,method=method,frames=len(selected),seeds=len(c['seeds']),bit_errors=sum(r['bit_errors'] for r in selected),total_bits=total,ber=point[j],ci_low=lo,ci_high=hi,mean_symbol_mse=float(np.mean([r['symbol_mse'] for r in selected])),mean_robust_objective=float(np.mean([r['robust_objective'] for r in selected]))))
        for ma,mb in [('nominal_pgd','plugin_lmmse'),('robust95_cvx','nominal_pgd')]:
            ia,ib=methods.index(ma),methods.index(mb);lo,hi=np.quantile(boot[:,ia]-boot[:,ib],[.025,.975])
            paired.append(dict(role=role,environment=env,snr_db=snr,method_a=ma,method_b=mb,delta_ber=point[ia]-point[ib],ci_low=lo,ci_high=hi))
    write_csv(OUTPUT/'summary.csv',summary);write_csv(OUTPUT/'paired_differences.csv',paired)
    meta=dict(config=c,config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),seconds_total=time.perf_counter()-started,energy_per_subcarrier=energy,pilot_overhead=nt/c['num_ofdm_symbols'],payload_bits_per_frame=bpf,epsilon_selection='Analytical marginal 95% Frobenius radius under known iid AWGN pilot error; no true H, payload bits or test BER used to select epsilon. Coverage check uses simulated true H for audit only.',coverage_scope='Per tone, NOT simultaneous all tones or frame, and NOT BER/QoS guarantee. Correlated or mismatched pilot noise invalidates this exact model.',hard_decision='Standard Re/Im<0; exact zero maps to bit0. Robust unique zero optimum is identified analytically before solving, avoiding arbitrary solver jitter.',bootstrap='2000 paired frame resamples stratified by seed; conditional on fixed simulator and these seeds; no multiplicity correction; SNR conditions share underlying random streams.',timing='Robust wall time includes process startup, IPC, CVXPY and solver; NOT a fair detector-speed comparison.',versions={v:version(v) for v in ['sionna-no-rt','torch','numpy','scipy','cvxpy','clarabel']})
    meta['zero_error_bootstrap']='If no errors are observed, resampling yields [0,0], which is degenerate and is NOT a valid upper confidence bound for true BER; report errors and denominator, do not infer true BER=0.'
    (OUTPUT/'experiment.json').write_text(json.dumps(meta,indent=2)+'\n');(OUTPUT/'RUNNING').unlink()
    print('Completed canonical setup',OUTPUT,flush=True)

if __name__=='__main__':main()
