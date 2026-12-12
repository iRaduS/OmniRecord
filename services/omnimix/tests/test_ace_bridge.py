"""CPU tests for the T06 ACE-Step bridge code (no model weights, no GPU)."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import torch

from omnimix.ace_lora import LORA_TARGET_REGEX, inject_lora, latest_checkpoint, load_lora, save_lora
from omnimix.audio_bridge import bridge_duration_s, tempo_at
from omnimix.captions import all_captions, audio_bridge_caption, audio_bridge_metas

ROOT = Path(__file__).resolve().parents[1]


def test_bridge_duration_constant_and_ramp() -> None:
    assert bridge_duration_s(8, 120.0, 120.0) == pytest.approx(16.0)
    d = bridge_duration_s(8, 120.0, 126.0)
    assert 32 * 60 / 126 < d < 16.0
    assert tempo_at(0.0, 120, 126) == pytest.approx(120)
    assert tempo_at(1.0, 120, 126) == pytest.approx(126)
    assert tempo_at(0.5, 120, 126) == pytest.approx(123)


def test_audio_bridge_caption_and_video_captions_intact() -> None:
    c = audio_bridge_caption(169.31, "G# major", 172.0, "C minor")
    assert c == "instrumental electronic dance music, DJ mix bridge, 169 BPM to 172 BPM, G# major into C minor"
    assert audio_bridge_metas(127.6, "A minor") == {"bpm": "128", "keyscale": "A minor", "timesignature": "4"}
    assert len(all_captions()) == 600  # T03 template untouched


def test_lora_regex_targets() -> None:
    rx = re.compile(LORA_TARGET_REGEX)
    for n in ["layers.0.self_attn.q_proj", "layers.23.cross_attn.o_proj", "layers.5.mlp.down_proj"]:
        assert rx.fullmatch(n), n
    for n in ["proj_in.1", "layers.0.self_attn_norm", "condition_embedder.linear_1", "time_embed.linear_1"]:
        assert not rx.fullmatch(n), n


class _Attn(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj, self.k_proj = torch.nn.Linear(8, 8), torch.nn.Linear(8, 4)
        self.v_proj, self.o_proj = torch.nn.Linear(8, 4), torch.nn.Linear(8, 8)


class _Mlp(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = (torch.nn.Linear(8, 16), torch.nn.Linear(8, 16),
                                                        torch.nn.Linear(16, 8))


class _Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn, self.cross_attn, self.mlp = _Attn(), _Attn(), _Mlp()


class _Dec(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj_in = torch.nn.Linear(8, 8)
        self.layers = torch.nn.ModuleList([_Layer(), _Layer()])


def test_inject_save_load_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    dec = _Dec().half()
    params, meta = inject_lora(dec, rank=4, alpha=4)
    assert meta["n_modules"] == 2 * 11
    assert all(p.dtype == torch.float32 and p.requires_grad for p in params)
    assert not any(p.requires_grad for n, p in dec.named_parameters() if "lora_" not in n)
    with torch.no_grad():
        for p in params:
            p.normal_()
    save_lora(dec, tmp_path / "ckpt_000010", meta)
    (tmp_path / "ckpt_000010" / "DONE").write_text("{}")
    (tmp_path / "ckpt_000020").mkdir()  # incomplete: no DONE marker
    assert latest_checkpoint(tmp_path) == tmp_path / "ckpt_000010"
    dec2 = _Dec().half()
    load_lora(dec2, tmp_path / "ckpt_000010")
    a = {n: p for n, p in dec.named_parameters() if "lora_" in n}
    b = {n: p for n, p in dec2.named_parameters() if "lora_" in n}
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_prep_sample_request() -> None:
    spec = importlib.util.spec_from_file_location("prep_ace_r3", ROOT / "scripts" / "prep_ace_r3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    s = {"audio_path": "/x/r3_a.flac", "repaint_start_s": 15.0, "repaint_end_s": 30.5, "bpm": 125.4,
         "bpm_y": 130.0, "keyscale": "A minor", "keyscale_y": "C major", "genre": "house"}
    r = mod.sample_request(s)
    assert r["bpm"] == 125 and r["keyscale"] == "A minor" and r["s0"] == 15.0 and r["s1"] == 30.5
    assert r["caption"] == "instrumental house dance music, DJ mix bridge, 125 BPM to 130 BPM, A minor into C major"
