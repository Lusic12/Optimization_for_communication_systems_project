"""Physical and estimator checks for the pilot-aided OFDM experiment."""
import importlib.util
from pathlib import Path

import pytest
import torch
from sionna.phy import config
from sionna.phy.ofdm import ResourceGrid

SPEC = importlib.util.spec_from_file_location('pilot_ofdm', Path(__file__).resolve().parents[1] / 'scripts' / 'run_pilot_ofdm.py')
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


@pytest.mark.parametrize('environment', ['rayleigh', 'tdl_a', 'tdl_d'])
def test_sionna_channel_matches_matrix_equation_and_pilots(environment):
    config.device='cpu'
    config.seed=812
    rg=ResourceGrid(num_ofdm_symbols=4, fft_size=8, subcarrier_spacing=30e3,
                    num_tx=1, num_streams_per_tx=2, device='cpu')
    rng=torch.Generator().manual_seed(813)
    bits=torch.randint(0,2,(4,2,8,2,2),generator=rng)
    grid, symbols=mod.transmit_grid(bits)
    y,h=mod.make_channel(environment,rg,'cpu')(grid, torch.tensor(0.))
    h=h[:,0,:,0,:,:,:].permute(0,3,4,1,2)
    expected=torch.einsum('ntfrk,ntfk->ntfr',h,grid[:,0].permute(0,2,3,1))
    actual=y[:,0].permute(0,2,3,1)
    assert torch.allclose(actual,expected,atol=1e-5,rtol=1e-5)
    assert torch.allclose(h,h[:,0:1].expand_as(h),atol=1e-5,rtol=1e-5)
    assert torch.allclose(mod.pilot_ls(y),h[:,0],atol=1e-5,rtol=1e-5)
    assert torch.equal(mod.exhaustive(actual[:,2:].reshape(-1,4),h[:,2:].reshape(-1,4,2)).reshape_as(symbols),symbols)


def test_pilot_estimator_ignores_payload():
    torch.manual_seed(44)
    y=torch.randn(7,1,4,6,8,dtype=torch.complex64)
    h=mod.pilot_ls(y)
    y[:,:,:,2:,:] = torch.randn_like(y[:,:,:,2:,:])*1000
    assert torch.equal(h,mod.pilot_ls(y))


def test_same_seed_same_data():
    rg=ResourceGrid(num_ofdm_symbols=4, fft_size=8, subcarrier_spacing=30e3,
                    num_tx=1, num_streams_per_tx=2, device='cpu')
    a=mod.generate_batch('rayleigh',10,3,rg,'cpu',1234)
    b=mod.generate_batch('rayleigh',10,3,rg,'cpu',1234)
    assert all(torch.equal(x,y) for x,y in zip(a,b))
