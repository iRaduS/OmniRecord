#!/usr/bin/env python
"""Precompute umT5-XXL prompt embeddings (fp32) for every caption in data/v1/tags.csv (T03).

Embeddings are produced exactly like the Wan2.2-Fun inference pipeline does it:
``omnimix.patches.videox_t5_cache.encode_prompts`` calls
``Wan2_2FunInpaintPipeline._get_t5_prompt_embeds``
(src/third_party/VideoX-Fun/videox_fun/pipeline/pipeline_wan2_2_fun_inpaint.py: tokenizer with
padding="max_length", max_length=512, truncation=True, add_special_tokens=True; encoder output
trimmed to attention_mask.sum()) with the encoder in fp32.

Output: ONE file ``<out-dir>/cache.pt``::

    {"version": 1, "max_sequence_length": 512, "dtype": "float32",
     "entries": {caption: {"input_ids": list[int], "emb": fp32 Tensor [L, 4096] (CPU)}}}

plus ``<out-dir>/index.csv`` (caption, n_tokens). The entries always include "" (VideoX-Fun's
dataset replaces ``text_drop_ratio`` of the captions by "") and captions.NEGATIVE_PROMPT; a
training-side stub may key entries by ``tuple(input_ids)``. ``input_ids`` are the untruncated, unpadded
``tokenizer(caption, add_special_tokens=True)`` ids; they are checked to equal the non-pad part
of the padded ids and ``len(input_ids) == L``. Incremental (only missing captions are encoded,
saved atomically every ``--save-every`` new entries) and idempotent.

``--verify N``: for N cached captions recompute the embedding (a) as VideoX-Fun's
scripts/wan2.2_fun/train_lora.py does at training time (encoder cast to fp16, ~L1683-1698),
(b) via the pipeline path with the fp16 encoder, (c) via the pipeline path in fp32; report the
per-token cosine (mean/min) vs the cache, assert mean >= 0.999 for (a) and (b), and write
``results/T03/text_emb_verify.json``. The N captions are drawn (seed 0) from the training
captions only; captions.NEGATIVE_PROMPT is re-encoded too but reported as information only:
in fp16 the umT5 residual stream of that 126-token prompt exceeds 65504 from block 19 on and is
clamped by ``fp16_clamp`` (videox_fun/models/wan_text_encoder.py), so fp16 encodings of long
prompts are wrong -- always take inference/training embeddings from this fp32 cache.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import types
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
sys.path.insert(0, str(PROJ / "src"))
from omnimix import captions as C  # noqa: E402
from omnimix.patches.videox_t5_cache import encode_prompts  # noqa: E402

MAX_LEN = 512


def atomic_torch_save(obj, path: Path) -> None:
    """torch.save to a temp file in the same directory, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_index(cache: dict, path: Path) -> None:
    """index.csv: caption, n_tokens (atomic)."""
    df = pd.DataFrame([{"caption": c, "n_tokens": len(e["input_ids"])} for c, e in cache["entries"].items()])
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def token_ids(tokenizer, caption: str) -> List[int]:
    """Untruncated ids; asserted equal to the non-pad part of the padded max_length=512 ids."""
    ids = tokenizer(caption, add_special_tokens=True).input_ids
    pad = tokenizer(caption, padding="max_length", max_length=MAX_LEN, truncation=True, add_special_tokens=True,
                    return_tensors="pt")
    nonpad = pad.input_ids[0][pad.attention_mask[0].bool()].tolist()
    if ids != nonpad:
        raise ValueError(f"tokenisation mismatch (caption longer than {MAX_LEN} tokens?): {caption[:60]!r}")
    return ids


def per_token_cos(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    """Per-token cosine between [L,D] tensors (fp32): mean and min."""
    assert a.shape == b.shape, (a.shape, b.shape)
    c = torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)
    return {"mean": float(c.mean()), "min": float(c.min())}


@torch.no_grad()
def train_lora_embed(tokenizer, text_encoder, caption: str, device: torch.device) -> torch.Tensor:
    """Training-time path of VideoX-Fun scripts/wan2.2_fun/train_lora.py (~L1683-1698)."""
    prompt_ids = tokenizer([caption], padding="max_length", max_length=MAX_LEN, truncation=True,
                           add_special_tokens=True, return_tensors="pt")
    ids, mask = prompt_ids.input_ids, prompt_ids.attention_mask
    seq_lens = mask.gt(0).sum(dim=1).long()
    emb = text_encoder(ids.to(device), attention_mask=mask.to(device))[0]
    return [u[:v] for u, v in zip(emb, seq_lens)][0].float().cpu()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags-csv", type=Path, default=PROJ / "data/v1/tags.csv")
    ap.add_argument("--out-dir", type=Path, default=PROJ / "data/v1/text_emb")
    ap.add_argument("--model-dir", type=Path, default=PROJ / "models/alibaba-pai__Wan2.2-Fun-5B-InP")
    ap.add_argument("--config", type=Path, default=PROJ / "src/third_party/VideoX-Fun/config/wan2.2/wan_civitai_5b.yaml")
    ap.add_argument("--extra-captions", type=Path, default=None, help="optional text file, one caption per line")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--save-every", type=int, default=64)
    ap.add_argument("--verify", type=int, default=0, help="number of cached captions to re-encode and compare")
    ap.add_argument("--verify-json", type=Path, default=PROJ / "results/T03/text_emb_verify.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    cache_path, index_path = args.out_dir / "cache.pt", args.out_dir / "index.csv"

    # Always cached: "" (VideoX-Fun's dataset replaces text_drop_ratio=10% of captions by "") and the negative prompt.
    want: List[str] = ["", C.NEGATIVE_PROMPT]
    if args.tags_csv.exists():
        tags = pd.read_csv(args.tags_csv, keep_default_na=False)
        want += sorted(set(tags["caption"]) - {""})
    if args.extra_captions and args.extra_captions.exists():
        want += [ln.strip() for ln in args.extra_captions.read_text(encoding="utf-8").splitlines() if ln.strip()]
    want = list(dict.fromkeys(want))

    if cache_path.exists():
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        assert cache["version"] == 1 and cache["max_sequence_length"] == MAX_LEN and cache["dtype"] == "float32"
    else:
        cache = {"version": 1, "max_sequence_length": MAX_LEN, "dtype": "float32", "entries": {}}
    missing = [c for c in want if c not in cache["entries"]]
    print(f"[plan] captions wanted {len(want)}, cached {len(cache['entries'])}, missing {len(missing)}")
    if not missing and not args.verify:
        write_index(cache, index_path)
        return 0

    from omegaconf import OmegaConf
    from videox_fun.models import AutoTokenizer, WanT5EncoderModel
    from videox_fun.pipeline import Wan2_2FunInpaintPipeline

    cfg = OmegaConf.load(str(args.config))
    tk = cfg["text_encoder_kwargs"]
    dev = torch.device("cuda:0") if args.device == "cuda" else torch.device("cpu")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir / tk.get("tokenizer_subpath", "tokenizer")))
    t5 = WanT5EncoderModel.from_pretrained(str(args.model_dir / tk.get("text_encoder_subpath", "text_encoder")),
                                           additional_kwargs=OmegaConf.to_container(tk), low_cpu_mem_usage=True,
                                           torch_dtype=torch.float32).eval().requires_grad_(False)
    t5.to(dev)
    print(f"[load] umT5 fp32 on {dev} in {time.time() - t0:.1f}s")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # ---- encode missing captions (fp32)
    t1, n_new = time.time(), 0
    for i in range(0, len(missing), args.save_every):
        chunk = missing[i:i + args.save_every]
        embs = encode_prompts(Wan2_2FunInpaintPipeline, tokenizer, t5, chunk, dev, MAX_LEN)
        for c in chunk:
            emb = embs[(c, MAX_LEN)].contiguous()
            ids = token_ids(tokenizer, c)
            if len(ids) != emb.shape[0] or emb.shape[1] != 4096 or emb.dtype != torch.float32:
                raise ValueError(f"shape mismatch for {c[:60]!r}: ids {len(ids)} vs emb {tuple(emb.shape)}")
            cache["entries"][c] = {"input_ids": ids, "emb": emb}
        n_new += len(chunk)
        atomic_torch_save(cache, cache_path)
        print(f"[encode] {n_new}/{len(missing)} new ({(time.time() - t1) / n_new:.2f} s/caption)")
    write_index(cache, index_path)
    bad = [c for c, e in cache["entries"].items() if len(e["input_ids"]) != e["emb"].shape[0]]
    assert not bad, f"len(input_ids) != L for {len(bad)} entries"
    keys = {tuple(e["input_ids"]) for e in cache["entries"].values()}
    assert len(keys) == len(cache["entries"]), "two cached captions share the same input_ids"
    assert "" in cache["entries"] and C.NEGATIVE_PROMPT in cache["entries"]
    enc_s = time.time() - t1
    print(f"[done] cache entries {len(cache['entries'])} (+{n_new}); all len(input_ids)==L; "
          f"{cache_path} ({cache_path.stat().st_size / 2**20:.1f} MiB)")

    if args.verify:
        # Assert only on training captions (what train_lora.py encodes); the negative prompt is used only at
        # inference (from this fp32 cache) and is reported separately: fp16 umT5 overflows on it (residual
        # stream > 65504 in late blocks, clamped by fp16_clamp in videox_fun/models/wan_text_encoder.py).
        # "" (dropped caption) is a training input too: always verified and asserted on top of the N picks.
        caps = sorted(c for c in cache["entries"] if c not in (C.NEGATIVE_PROMPT, ""))
        rng = random.Random(0)
        pick = rng.sample(caps, min(args.verify, len(caps))) + ([""] if "" in cache["entries"] else [])
        info = [C.NEGATIVE_PROMPT] if C.NEGATIVE_PROMPT in cache["entries"] else []
        pick_all = pick + info
        ns32 = types.SimpleNamespace(tokenizer=tokenizer, text_encoder=t5, _execution_device=dev)
        rep: dict = {"captions": [], "max_sequence_length": MAX_LEN, "device": str(dev),
                     "cache": str(cache_path.relative_to(PROJ)) if cache_path.is_relative_to(PROJ) else str(cache_path)}
        fp32_out = {c: Wan2_2FunInpaintPipeline._get_t5_prompt_embeds(ns32, c, 1, MAX_LEN, dev, torch.float32)[0]
                    .float().cpu() for c in pick_all}
        t5.half()  # train_lora.py loads the encoder with torch_dtype=weight_dtype (fp16 under --mixed_precision fp16)
        ns16 = types.SimpleNamespace(tokenizer=tokenizer, text_encoder=t5, _execution_device=dev)
        for c in pick_all:
            ref = cache["entries"][c]["emb"]
            tr = train_lora_embed(tokenizer, t5, c, dev)
            pp = Wan2_2FunInpaintPipeline._get_t5_prompt_embeds(ns16, c, 1, MAX_LEN, dev, torch.float16)[0].float().cpu()
            finite = bool(torch.isfinite(tr).all() and torch.isfinite(pp).all())
            r = {"caption": c, "n_tokens": int(ref.shape[0]), "finite_fp16": finite,
                 "train_lora_fp16": per_token_cos(tr, ref),
                 "pipeline_fp16": per_token_cos(pp, ref),
                 "pipeline_fp32_recompute": per_token_cos(fp32_out[c], ref),
                 "train_vs_pipeline_fp16_maxabs": float((tr - pp).abs().max())}
            if c in info:
                r["note"] = ("informational, not asserted: fp16 umT5 overflows on this prompt; inference must use "
                             "the fp32 cache")
                rep["negative_prompt_info"] = r
            else:
                rep["captions"].append(r)
        m_tr = min(r["train_lora_fp16"]["mean"] for r in rep["captions"])
        m_pp = min(r["pipeline_fp16"]["mean"] for r in rep["captions"])
        rep["summary"] = {"worst_mean_cos_train_lora_fp16": m_tr, "worst_mean_cos_pipeline_fp16": m_pp,
                          "worst_min_cos_train_lora_fp16": min(r["train_lora_fp16"]["min"] for r in rep["captions"]),
                          "worst_min_cos_pipeline_fp16": min(r["pipeline_fp16"]["min"] for r in rep["captions"]),
                          "threshold_mean": 0.999,
                          "passed": bool(m_tr >= 0.999 and m_pp >= 0.999 and all(r["finite_fp16"] for r in rep["captions"]))}
        if dev.type == "cuda":
            rep["peak_gpu_mem_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)
        rep["encode_seconds_new"] = round(enc_s, 1)
        args.verify_json.parent.mkdir(parents=True, exist_ok=True)
        args.verify_json.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
        for r in rep["captions"] + ([rep["negative_prompt_info"]] if "negative_prompt_info" in rep else []):
            print(f"[verify{' INFO-neg' if 'note' in r else ''}] L={r['n_tokens']:3d} train_lora_fp16 {r['train_lora_fp16']} | pipeline_fp16 "
                  f"{r['pipeline_fp16']} | fp32 {r['pipeline_fp32_recompute']} :: {r['caption'][:50]}")
        print(f"[verify] summary {rep['summary']} -> {args.verify_json}")
        assert rep["summary"]["passed"], "verification failed (mean per-token cosine < 0.999 or non-finite)"
    return 0


if __name__ == "__main__":
    sys.exit(main())
