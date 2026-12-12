"""CPU checks for the T08 L2 adapters (omnimix.l2.adapters)."""
import torch
import torch.nn as nn

from omnimix.core import build_bridge_adapters, count_params
from omnimix.l2.adapters import GlobalLocalGatedAdapter, L2Conditioner, latent_frame_times


class _Blocks(nn.Module):
    def __init__(self, d: int, n: int):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(d, d) for _ in range(n)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


def _cond(B=1, M=8):
    torch.manual_seed(0)
    return (torch.randn(B, 8, 512), torch.ones(B, 8, dtype=torch.bool), torch.randn(B, M, 1024),
            torch.linspace(-1, 2, M)[None].repeat(B, 1), torch.ones(B, M, dtype=torch.bool))


def test_param_count_matches_core():
    c = L2Conditioner()
    _, ref = build_bridge_adapters(d_host=3072, n_blocks=30, d_cond=512, every=2, d_inner=512)
    assert len(c.adapters) == 15 and c.block_idx == list(range(1, 30, 2))
    assert count_params(c.adapters) == count_params(ref)
    assert 60e6 < count_params(c.adapters) < 70e6


def test_zero_gate_identity_and_gate_grad():
    torch.manual_seed(0)
    host = _Blocks(64, 4)
    c = L2Conditioner.__new__(L2Conditioner)
    nn.Module.__init__(c)
    c.block_idx = [1, 3]
    c.adapters = nn.ModuleList([GlobalLocalGatedAdapter(64, 512, 32, 4, 0.3) for _ in c.block_idx])
    c.music_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 512))
    c.type_emb = nn.Parameter(torch.zeros(2, 512))
    c._cond, c.handles = {}, []
    x = torch.randn(1, 3 * 5, 64)
    ref = host(x)
    c.attach(host.blocks)
    c.set_cond(*_cond(), n_latent=3, tokens_per_frame=5)
    out = host(x)
    assert torch.equal(out, ref)
    out.sum().backward()
    assert all(a.gate.grad is not None and a.gate.grad.abs().item() > 0 for a in c.adapters)
    c.detach()
    assert torch.equal(host(x), ref)


def test_window_masks_only_music_keys():
    ad = GlobalLocalGatedAdapter(16, 512, 32, 4, window=0.3)
    nn.init.constant_(ad.gate, 1.0)
    h = torch.randn(1, 6, 16)
    cond = torch.randn(1, 10, 512)
    qt = torch.zeros(1, 6)
    far = torch.full((1, 2), 5.0)   # music keys far from every query -> masked
    a = ad(h, cond, torch.ones(1, 10, dtype=torch.bool), qt, far, n_global=8)
    b = ad(h, cond[:, :8], torch.ones(1, 8, dtype=torch.bool), None, None, n_global=8)
    assert torch.allclose(a, b, atol=1e-5)          # music keys hidden, coupler keys still seen
    assert torch.isfinite(ad(h, cond, torch.zeros(1, 10, dtype=torch.bool), qt, far, n_global=8)).all()


def test_latent_times():
    t = latent_frame_times(9)
    assert t[0] == 0 and abs(float(t[-1]) - (32 - 1.5) / 24) < 1e-6
