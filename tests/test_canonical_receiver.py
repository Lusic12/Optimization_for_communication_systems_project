"""Checks of the fixed frame budget, optimization stop rule and uncertainty model."""
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_canonical_receiver import pgd_until_converged,radius95,robust_with_exact_zero,project
from run_pilot_ofdm import transmit_grid,exhaustive

def test_energy_budget_counts_silent_pilot_antennas():
    c=json.loads((ROOT/'configs/project_canonical.json').read_text())
    bits=torch.zeros(3,12,16,2,2,dtype=torch.int64)
    grid,_=transmit_grid(bits,1.,1/math.sqrt(2))
    energy=grid.abs().square().sum(dim=(1,2,3))
    assert torch.allclose(energy,torch.full((3,16),14.),atol=2e-6)
    assert c['pilot_power_per_active_symbol']==c['data_total_power_per_symbol']==1

def test_pgd_stop_at_analytic_box_ridge_solution():
    a=torch.eye(2,dtype=torch.complex128).expand(3,-1,-1)
    y=torch.tensor([[.2+.4j,-.3+.1j],[3.+3j,2.-5j],[0j,0j]],dtype=torch.complex128)
    z,mapping,_,_=pgd_until_converged(y,a,.2,tolerance=1e-9)
    expected=project(y/1.2)
    assert torch.allclose(z,expected,atol=3e-9)
    assert mapping.max()<=1e-9

def test_analytic_radius_has_marginal_95_percent_coverage():
    rng=np.random.default_rng(6701);nv=.1;scale=1/math.sqrt(2)
    e=(rng.normal(size=(30000,4,2))+1j*rng.normal(size=(30000,4,2)))*math.sqrt(nv/2)*scale
    coverage=np.mean(np.linalg.norm(e.reshape(-1,8),axis=1)<=radius95(nv))
    assert abs(coverage-.95)<.006

def test_unique_zero_optimum_is_returned_exactly():
    a=np.zeros((2,4,2),dtype=np.complex128)
    y=np.ones((2,4),dtype=np.complex128)
    z,zero=robust_with_exact_zero(y,a,.1,.5)
    assert zero.all() and np.array_equal(z,np.zeros((2,2)))

def test_projection_of_linear_estimate_cannot_change_sign_bits():
    rng=np.random.default_rng(811)
    x=torch.from_numpy((rng.normal(size=(200,2))+1j*rng.normal(size=(200,2)))*4)
    assert torch.equal(torch.stack((x.real<0,x.imag<0),-1),torch.stack((project(x).real<0,project(x).imag<0),-1))

def test_double_precision_ml_uses_double_precision_candidates():
    q=torch.tensor([[1+1j,-1-1j]],dtype=torch.complex128)/math.sqrt(2)
    h=torch.eye(2,dtype=torch.complex128)[None]
    assert torch.allclose(exhaustive(q,h),q,atol=3e-8)
