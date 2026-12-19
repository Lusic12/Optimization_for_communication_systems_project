#!/usr/bin/env python3
"""Paired pilot-based MIMO-OFDM experiment using Sionna frequency-domain channels.

Two full-band time-orthogonal pilot symbols, then uncoded QPSK data. The
channel is assumed constant for the whole frame (0 m/s). Results are per
resource element, not coded-block BLER, and do not model a complete NR link.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from commopt_sionna.snn_receiver import projected_gradient


def make_channel(env, rg, device, num_tx=2, num_rx=4):
    from sionna.phy.channel import OFDMChannel, RayleighBlockFading
    from sionna.phy.channel.tr38901 import TDL
    if env == "rayleigh":
        model = RayleighBlockFading(1, num_rx, 1, num_tx, device=device)
    elif env in ("tdl_a", "tdl_d"):
        model = TDL(model=env[-1].upper(), delay_spread=300e-9,
                    carrier_frequency=3.5e9, num_rx_ant=num_rx, num_tx_ant=num_tx,
                    min_speed=0., max_speed=0., spec_version="19.2", device=device)
    else:
        raise ValueError(env)
    return OFDMChannel(model, rg, normalize_channel=False, return_channel=True, device=device)


def transmit_grid(bits, pilot_amplitude=1., data_amplitude=1.):
    """bits=[frame, data time, frequency, stream, Re/Im bit]."""
    n, d, f, nt, _ = bits.shape
    if nt < 1 or pilot_amplitude <= 0 or data_amplitude <= 0:
        raise ValueError('positive antenna count and amplitudes required')
    x = torch.complex(1 - 2 * bits[..., 0].float(), 1 - 2 * bits[..., 1].float()) / math.sqrt(2)
    grid = torch.zeros((n, 1, nt, d + nt, f), dtype=torch.complex64, device=bits.device)
    for stream in range(nt):
        grid[:, 0, stream, stream, :] = pilot_amplitude
    grid[:, 0, :, nt:, :] = data_amplitude * x.permute(0, 3, 1, 2)
    return grid, x


def pilot_ls(y, pilot_amplitude=1., num_tx=2):
    """y=[frame,1,rx,time,f]; Hhat=[frame,f,rx,tx]."""
    if num_tx < 1 or y.shape[-2] < num_tx or pilot_amplitude <= 0:
        raise ValueError('insufficient pilot symbols or invalid amplitude')
    return y[:, 0, :, :num_tx, :].permute(0, 3, 1, 2) / pilot_amplitude


def exhaustive(y, h, chunk_size=512, max_tx=4):
    """Exact vector search, up to four streams; mismatched if h is estimated.

    Chunk observations to avoid allocating batch * candidates * Rx at once.
    """
    nt = h.shape[-1]
    if nt < 1 or nt > max_tx or max_tx > 4 or chunk_size < 1:
        raise ValueError('exact enumeration is deliberately limited to 1–4 streams')
    b = torch.tensor([[0,0], [0,1], [1,0], [1,1]], device=y.device)
    q = (torch.complex(1 - 2*b[:, 0].float(), 1 - 2*b[:, 1].float()) / math.sqrt(2)).to(h.dtype)
    indices = torch.arange(4**nt, device=y.device)
    candidates = torch.stack([(indices // (4**j)) % 4 for j in range(nt-1,-1,-1)], dim=-1)
    vectors = q[candidates]
    results=[]
    for start in range(0, y.shape[0], chunk_size):
        pred = torch.einsum('nrt,kt->nkr', h[start:start+chunk_size], vectors)
        idx = (pred - y[start:start+chunk_size, None, :]).abs().square().sum(-1).argmin(-1)
        results.append(vectors[idx])
    return torch.cat(results)


def self_check(device):
    """Fixed-H unbiasedness/MSE, pilots do not observe data, and exact mapping."""
    gen = torch.Generator(device=device).manual_seed(147)
    n = 40000
    h = torch.tensor([[1+1j, .2-.3j], [-.3+.2j, .9+.7j], [.7+.1j, .3+.6j], [-.1-.1j, .8-.4j]], device=device)
    nv = .2
    y = torch.zeros(n, 1, 4, 4, 1, dtype=torch.complex64, device=device)
    noise = torch.complex(torch.randn((n,4,2), generator=gen, device=device), torch.randn((n,4,2), generator=gen, device=device)) * math.sqrt(nv/2)
    y[:,0,:,0,0] = h[:,0] + noise[:,:,0]
    y[:,0,:,1,0] = h[:,1] + noise[:,:,1]
    est = pilot_ls(y)[:,0]
    bias = (est-h).mean(0).abs().max().item()
    mse = (est-h).abs().square().mean().item()
    y[:,:, :, 2:, :] = complex(1000., -2000.)
    assert torch.equal(pilot_ls(y)[:,0], est), 'LS improperly depends on data symbols'
    assert bias < .01 and abs(mse-nv) < .005, (bias, mse)
    bb = torch.tensor([[[[[0,0],[0,1]]]]], device=device)
    grid, x = transmit_grid(bb)
    assert grid[0,0,0,0,0] == 1 and grid[0,0,1,0,0] == 0
    assert grid[0,0,0,1,0] == 0 and grid[0,0,1,1,0] == 1
    assert torch.allclose(grid[0,0,:,2,0], x[0,0,0])
    return {'fixed_h_max_abs_empirical_bias':bias, 'fixed_h_error_variance':mse,
            'theoretical_error_variance':nv, 'pilot_only_data_leakage_check':'passed',
            'pilot_and_payload_mapping_check':'passed'}


def generate_batch(env, snr, frames, rg, device, seed, num_tx=2, num_rx=4, amplitude=1., pilot_amplitude=None):
    from sionna.phy import config
    config.device = device
    config.seed = seed
    rng = torch.Generator(device=device).manual_seed(seed + 173)
    if rg.num_ofdm_symbols <= num_tx:
        raise ValueError('grid must leave payload after time-orthogonal pilots')
    bits = torch.randint(0,2,(frames,rg.num_ofdm_symbols-num_tx,rg.fft_size,num_tx,2), generator=rng,device=device)
    pilot_amplitude = amplitude if pilot_amplitude is None else pilot_amplitude
    grid, x = transmit_grid(bits, pilot_amplitude=pilot_amplitude, data_amplitude=amplitude)
    no = 10 ** (-snr/10)
    y, htrue = make_channel(env, rg, device, num_tx, num_rx)(grid, torch.tensor(no,device=device))
    # Sionna gives H=[batch,1,rx,1,tx,time,f].
    htrue = htrue[:,0,:,0,:,:,:].permute(0,3,4,1,2)
    if (htrue - htrue[:,0:1]).abs().max().item() > 2e-5:
        raise RuntimeError('Static-channel assumption failed')
    hls = pilot_ls(y, pilot_amplitude, num_tx)
    ydata = y[:,0,:,num_tx:,:].permute(0,2,3,1)
    hdata = amplitude * htrue[:,num_tx:,:,:,:]
    hhat = (amplitude * hls[:,None,:,:,:]).expand_as(hdata)
    return ydata, hhat, hdata, x, bits, hls, htrue


def main():
    from sionna.phy.ofdm import ResourceGrid
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',type=int,default=2048)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--fft',type=int,default=16)
    p.add_argument('--symbols',type=int,default=8)
    p.add_argument('--snr',type=float,nargs='+',default=[0.,10.,20.])
    p.add_argument('--seeds',type=int,nargs='+',default=[2026,2027,2028])
    p.add_argument('--env',nargs='+',default=['rayleigh','tdl_a','tdl_d'],choices=['rayleigh','tdl_a','tdl_d'])
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',type=Path,default=ROOT/'results'/'pilot_ofdm')
    a=p.parse_args()
    if min(a.frames,a.batch,a.fft,a.steps)<1 or a.symbols<3 or min(a.seeds)<0 or len(a.seeds)!=len(set(a.seeds)) or len(a.env)!=len(set(a.env)) or len(a.snr)!=len(set(a.snr)) or not all(math.isfinite(s) for s in a.snr): p.error('invalid counts, seeds or conditions')
    torch.set_num_threads(1)
    rg=ResourceGrid(num_ofdm_symbols=a.symbols,fft_size=a.fft,subcarrier_spacing=30e3,num_tx=1,num_streams_per_tx=2,cyclic_prefix_length=0,device=a.device)
    a.output.mkdir(parents=True,exist_ok=True)
    checks=self_check(a.device)
    chk1=generate_batch('rayleigh',10.,2,rg,a.device,1234)
    chk2=generate_batch('rayleigh',10.,2,rg,a.device,1234)
    if not all(torch.equal(u,v) for u,v in zip(chk1,chk2)): raise RuntimeError('Reproducibility test failed')
    checks['deterministic_same_device_seed']='passed'
    checks['static_rayleigh_and_tdl_each_batch']='checked in generate_batch'
    rows=[]
    with torch.no_grad():
      for ei,env in enumerate(a.env):
       for si,snr in enumerate(a.snr):
        for seed in a.seeds:
         counts=defaultdict(int); mses=defaultdict(float); h_err=0.; h_elements=0; n_re=0
         for batch_idx,start in enumerate(range(0,a.frames,a.batch)):
          n=min(a.batch,a.frames-start)
          # Each setting has an independent, stable RNG stream; receivers share each realization.
          rng_seed=seed*1000000+ei*100000+si*10000+batch_idx
          y,hh,h,x,b,hls,ht=generate_batch(env,snr,n,rg,a.device,rng_seed)
          h_err+=(hls-ht[:,0]).abs().square().sum().item();h_elements+=hls.numel()
          y=y.reshape(-1,4);hh=hh.reshape(-1,4,2);h=h.reshape(-1,4,2); x=x.reshape(-1,2);b=b.reshape(-1,2,2)
          nt=x.shape[0];n_re+=nt
          hh_h=hh.conj().transpose(-2,-1)
          nv=10**(-snr/10)
          mat=hh_h@hh+nv*torch.eye(2,dtype=hh.dtype,device=a.device)
          lmmse=torch.linalg.solve(mat,(hh_h@y[...,None])).squeeze(-1)
          lam=torch.full((nt,),nv,device=a.device)
          pgd=projected_gradient(y,hh,lam,a.steps)
          methods={'ls_lmmse':lmmse, 'ls_pgd':pgd, 'ls_exhaustive_ml':exhaustive(y,hh), 'perfect_csi_exhaustive_ml':exhaustive(y,h)}
          for method,z in methods.items():
           zbits=torch.stack((z.real<0,z.imag<0),dim=-1)
           counts[method]+=(zbits!=b.bool()).sum().item()
           mses[method]+=(z-x).abs().square().sum().item()
         for method in methods:
          rows.append(dict(environment=env,snr_db=snr,seed=seed,frames=a.frames,method=method,bit_errors=counts[method],total_bits=4*n_re,ber=counts[method]/(4*n_re),symbol_mse=mses[method]/(2*n_re),channel_estimate_mse=h_err/h_elements))
         print(f'{env} {snr:g}dB seed={seed} frames={a.frames} LS-MSE={h_err/h_elements:.5g}; '+', '.join(f'{m}={counts[m]}/{4*n_re}' for m in methods),flush=True)
    grouped=defaultdict(list)
    for r in rows:grouped[(r['environment'],r['snr_db'],r['method'])].append(r)
    summ=[]
    for (env,snr,method),rr in grouped.items():
     bits=sum(r['total_bits'] for r in rr);errors=sum(r['bit_errors'] for r in rr)
     summ.append(dict(environment=env,snr_db=snr,method=method,seeds=len(rr),frames=sum(r['frames'] for r in rr),bit_errors=errors,total_bits=bits,ber=errors/bits,channel_estimate_mse=sum(r['channel_estimate_mse'] for r in rr)/len(rr),symbol_mse=sum(r['symbol_mse'] for r in rr)/len(rr)))
    for name,data in [('metrics_by_seed.csv',rows),('summary.csv',summ)]:
     with (a.output/name).open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    meta=dict(experiment='pilot-based MIMO OFDM frequency domain, uncoded', environments=a.env,snr_db=a.snr,seeds=a.seeds,frames_per_condition_seed=a.frames,batch=a.batch,fft_size=a.fft,num_ofdm_symbols=a.symbols,subcarrier_spacing_hz=30000,num_tx_ant=2,num_rx_ant=4,pilot_symbols=[0,1],pilot='time-orthogonal full-band one antenna at a time; amplitude=1; other antenna silent; pilot LS estimate held constant across data symbols',pilot_ofdm_symbol_fraction=2/a.symbols,active_pilot_antenna_re_fraction=1/a.symbols,payload_bits_per_frame=(a.symbols-2)*a.fft*4,pgd_steps=a.steps,pgd_lambda='noise variance per complex receive dimension',noise='CN(0, 10^(-EsN0_dB/10)) per receive element; unit Es per active stream, no pilot/CP energy correction',tdl='TR 38.901 v19.2 Sionna profiles A/D; 3.5GHz, 300ns RMS delay spread, 0 m/s',rayleigh='Sionna RayleighBlockFading, one path, zero delay',channel_normalization=False,device=a.device,limitations='Frequency-domain OFDM assumes no ICI/ISI, perfect synchronization and static channel across frame; FFT bins no guards/DC, no OFDM waveform/CP, coding, LDPC, 5G NR physical resource grid, channel interpolation or mobility. TDL tones are correlated and all tones in a frame share a channel: bits not independent. Perfect-CSI exhaustive ML is an oracle benchmark for vector ML, not necessarily minimum bit error.',versions={v:version(v) for v in ['sionna-no-rt','torch','numpy']},checks=checks)
    (a.output/'experiment.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    print('Saved',a.output,flush=True)

if __name__=='__main__':main()
