#!/usr/bin/env python
"""Tagger LoRA (T07): Qwen3-VL-8B-Instruct + PEFT LoRA on R9 agreement pseudo-labels.

- LoRA rank 16 / alpha 32 / dropout 0.05 on the language model's attention (q,k,v,o) and MLP
  (gate,up,down) projections; vision tower and everything else frozen.
- fp16 base weights, fp32 LoRA master weights, ``torch.autocast(float16)`` + dynamic loss scaling,
  gradient checkpointing (non-reentrant), SDPA attention, AdamW lr 1e-4 (linear warm-up, cosine to 10 %).
- Sample = one V1 train window (``N_FRAMES`` frames, <= 640 visual tokens) + the fixed tagging prompt.
  Target = canonical JSON of all fields; **only the values of fields where Qwen3-VL and SigLIP 2 agree
  are supervised** (other value tokens get label -100, so the model keeps emitting complete JSON).
- Checkpoint every ``--save-every`` steps into ``<out>/checkpoint-<step>`` (adapter + optimizer/scaler/
  scheduler/RNG state), keep the newest ``--keep``; older ones are moved to ``trash/``. Auto-resume from
  the newest complete checkpoint. Wall-clock guard ``--wall-min`` [min]: saves and exits cleanly.
  On normal end or guard: adapter copied to ``<out>/final``.
- Log: ``<out>/train_log.jsonl`` (step, loss, lr, s/step, loss scale, peak GiB).

Usage: python scripts/tagger/train_tagger.py [--out runs/tagger --max-steps 1000 --wall-min 90]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from omnimix import tagger as T

PROJ = T.PROJ
TARGET_MODULES = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


def build_target(r: Dict[str, Any]) -> Tuple[str, List[Tuple[int, int]]]:
    """Canonical compact JSON target (separators "," and ":") and char spans of value strings that are NOT supervised."""
    parts, masked, pos = ["{"], [], 1
    for i, f in enumerate(T.FIELDS):
        v = r["agreed"].get(f, r["qwen"].get(f, r["siglip"].get(f)))
        key = ("" if i == 0 else ",") + json.dumps(f) + ":"
        val = json.dumps(v)
        parts.append(key)
        pos += len(key)
        if f not in r["agreed"]:  # mask the value content only (quotes/colons stay supervised)
            q = 1 if val.startswith('"') else 0
            masked.append((pos + q, pos + len(val) - q))
        parts.append(val)
        pos += len(val)
    parts.append("}")
    return "".join(parts), masked


class TagData(Dataset):
    """Train windows with >= 1 agreed field -> (input_ids, labels, pixel_values_videos, video_grid_thw)."""

    def __init__(self, rows: List[Dict[str, Any]], processor: Any, max_pixels: int) -> None:
        self.rows, self.proc, self.max_pixels = rows, processor, max_pixels
        msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": T.PROMPT}]}]
        self.prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        self.im_end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        from transformers.video_utils import VideoMetadata

        r = self.rows[i]
        frames, idx, fps, tot = T.read_frames(PROJ / r["clip_path"], T.N_FRAMES)
        enc = self.proc(text=[self.prompt], videos=[frames], do_sample_frames=False,
                        video_metadata=[VideoMetadata(total_num_frames=tot, fps=fps, frames_indices=idx)],
                        size={"shortest_edge": 4096, "longest_edge": self.max_pixels}, return_tensors="pt")
        tgt, masked = build_target(r)
        te = self.proc.tokenizer(tgt, add_special_tokens=False, return_offsets_mapping=True)
        lab = [t if not any(s < e1 and e0 < e for e0, e1 in [o] for s, e in masked) else -100
               for t, o in zip(te["input_ids"], te["offset_mapping"])]
        p_ids = enc["input_ids"][0]
        ids = torch.cat([p_ids, torch.tensor(te["input_ids"] + [self.im_end])])
        labels = torch.cat([torch.full_like(p_ids, -100), torch.tensor(lab + [self.im_end])])
        return {"input_ids": ids, "labels": labels, "pixel_values_videos": enc["pixel_values_videos"],
                "video_grid_thw": enc["video_grid_thw"]}


def collate(b: List[Dict[str, torch.Tensor]], pad_id: int) -> Dict[str, torch.Tensor]:
    """Left-pad token sequences (targets end-aligned, see :func:`tail_loss`); concatenate video patches."""
    n = max(len(x["input_ids"]) for x in b)
    ids = torch.full((len(b), n), pad_id, dtype=torch.long)
    lab = torch.full((len(b), n), -100, dtype=torch.long)
    att = torch.zeros((len(b), n), dtype=torch.long)
    for i, x in enumerate(b):
        L = len(x["input_ids"])
        ids[i, n - L:], lab[i, n - L:], att[i, n - L:] = x["input_ids"], x["labels"], 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att,
            "pixel_values_videos": torch.cat([x["pixel_values_videos"] for x in b]),
            "video_grid_thw": torch.cat([x["video_grid_thw"] for x in b])}


def tail_loss(model: Any, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean token CE over supervised labels, computing logits only for the end-aligned target tail.

    With left padding every supervised token lies in the last ``keep - 1`` positions, so the LM head runs on
    ``keep`` positions instead of the full ~950-token sequence (saves ~2-5 GB of fp32 logits at batch 4).
    """
    lab = batch["labels"]
    n = lab.shape[1]
    sup = (lab != -100).any(0).nonzero()
    keep = n - int(sup[0]) + 1
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    logits = model(**inputs, logits_to_keep=keep, use_cache=False).logits  # [B, keep, V], positions n-keep..n-1
    tgt = lab[:, n - keep + 1:]
    return torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                             tgt.reshape(-1), ignore_index=-100)


def lr_at(step: int, max_steps: int, base: float, warm: int) -> float:
    """Linear warm-up then cosine decay to 10 % of ``base``."""
    if step < warm:
        return base * (step + 1) / warm
    p = min(1.0, (step - warm) / max(1, max_steps - warm))
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def latest_ckpt(out: Path) -> Path | None:
    """Newest complete checkpoint (has trainer_state.pt and the adapter)."""
    cks = [p for p in out.glob("checkpoint-*") if (p / "trainer_state.pt").exists()
           and (p / "adapter_model.safetensors").exists()]
    return max(cks, key=lambda p: int(p.name.split("-")[-1])) if cks else None


def save_ckpt(model: Any, opt: Any, scaler: Any, step: int, out: Path, keep: int, extra: Dict[str, Any]) -> Path:
    """Atomic save (tmp dir + rename); rotate old checkpoints into trash/."""
    d = out / f"checkpoint-{step}"
    tmp = out / f".tmp-checkpoint-{step}"
    if tmp.exists():
        shutil.move(str(tmp), str(PROJ / "trash" / f"T07_{tmp.name}_{int(time.time())}"))
    model.save_pretrained(str(tmp))
    torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step, **extra,
                "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state()}}, tmp / "trainer_state.pt")
    if d.exists():
        shutil.move(str(d), str(PROJ / "trash" / f"T07_{d.name}_{int(time.time())}"))
    tmp.rename(d)
    cks = sorted([p for p in out.glob("checkpoint-*")], key=lambda p: int(p.name.split("-")[-1]))
    (PROJ / "trash").mkdir(exist_ok=True)
    for p in cks[:-keep]:
        shutil.move(str(p), str(PROJ / "trash" / f"T07_{out.name}_{p.name}_{int(time.time())}"))
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(PROJ / "data/v1/tagger/labels.jsonl"))
    ap.add_argument("--out", default=str(PROJ / "runs/tagger"))
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--wall-min", type=float, default=90.0)
    ap.add_argument("--stop-at", type=int, default=0, help="exit (with a save) after this step; dry runs")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--mem-fraction", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t_start = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (PROJ / "trash").mkdir(exist_ok=True)
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    if a.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    rows = [json.loads(l) for l in Path(a.labels).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["split"] == "train" and r["n_agreed"] > 0]
    proc = AutoProcessor.from_pretrained(T.QWEN_DIR)
    model = Qwen3VLForConditionalGeneration.from_pretrained(T.QWEN_DIR, torch_dtype=torch.float16,
                                                            attn_implementation="sdpa", device_map={"": "cuda"})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, target_modules=TARGET_MODULES, bias="none")
    model = get_peft_model(model, cfg)  # adapters kept in fp32 (autocast_adapter_dtype=True)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert all(not p.requires_grad for n, p in model.named_parameters() if "visual" in n), "vision tower must be frozen"
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 14)
    step, epoch, pos = 0, 0, 0
    ck = latest_ckpt(out)
    if ck is not None:
        set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
        st = torch.load(ck / "trainer_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"]), scaler.load_state_dict(st["scaler"])
        step, epoch, pos = st["step"], st["epoch"], st["pos"]
        random.setstate(st["rng"]["py"]), np.random.set_state(st["rng"]["np"])
        torch.set_rng_state(st["rng"]["torch"]), torch.cuda.set_rng_state(st["rng"]["cuda"])
        print(f"resumed from {ck.name}: step {step} epoch {epoch} pos {pos}", flush=True)
    print(f"train rows {len(rows)}, trainable {n_tr / 1e6:.1f}M, load {time.time() - t_start:.0f}s", flush=True)
    ds = TagData(rows, proc, T.MAX_VISUAL_TOKENS * 32 * 32 * 2)
    pad = proc.tokenizer.pad_token_id
    log = (out / "train_log.jsonl").open("a")
    model.train()
    t_last, n_nonfinite, consecutive_bad, reason = time.time(), 0, 0, "max_steps"
    done = step >= a.max_steps
    while not done:
        perm = np.random.default_rng(a.seed + epoch).permutation(len(ds)).tolist()
        sub = torch.utils.data.Subset(ds, perm[pos:])
        dl = DataLoader(sub, batch_size=a.batch, shuffle=False, num_workers=a.workers, drop_last=True,
                        collate_fn=lambda b: collate(b, pad), persistent_workers=False, prefetch_factor=2)
        for batch in dl:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a.max_steps, a.lr, a.warmup)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = tail_loss(model, batch)
            lv = float(loss.detach())
            if not math.isfinite(lv):
                n_nonfinite += 1
                consecutive_bad += 1
                opt.zero_grad(set_to_none=True)
                if consecutive_bad > 20:
                    reason = "nonfinite_loss"
                    done = True
                    break
            else:
                consecutive_bad = 0
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            step += 1
            pos += a.batch
            now = time.time()
            rec = {"step": step, "loss": lv, "lr": opt.param_groups[0]["lr"], "s_step": round(now - t_last, 3),
                   "scale": scaler.get_scale(), "gn": round(gn, 4) if math.isfinite(lv) else None,
                   "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "epoch": epoch,
                   "wall_min": round((now - t_start) / 60, 2)}
            t_last = now
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % a.log_every == 0 or step <= 3:
                print(json.dumps(rec), flush=True)
            wall = (now - t_start) / 60 > a.wall_min
            stop = a.stop_at and step >= a.stop_at
            if step % a.save_every == 0 or wall or stop or step >= a.max_steps:
                d = save_ckpt(model, opt, scaler, step, out, a.keep, {"epoch": epoch, "pos": pos})
                print(f"saved {d.name} ({time.time() - now:.1f}s)", flush=True)
            if wall or stop or step >= a.max_steps:
                reason = "wall_guard" if wall else ("stop_at" if stop else "max_steps")
                done = True
                break
        else:
            epoch, pos = epoch + 1, 0
    log.close()
    if reason in ("wall_guard", "max_steps"):
        ck = latest_ckpt(out)
        if ck is not None:
            fin = out / "final"
            if fin.exists():
                shutil.move(str(fin), str(PROJ / "trash" / f"T07_final_{int(time.time())}"))
            shutil.copytree(ck, fin, ignore=shutil.ignore_patterns("trainer_state.pt"))
    summ = {"reason": reason, "step": step, "epoch": epoch, "n_nonfinite": n_nonfinite, "train_rows": len(rows),
            "trainable_M": round(n_tr / 1e6, 2), "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            "wall_min": round((time.time() - t_start) / 60, 2)}
    (out / f"run_summary_{int(time.time())}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)
    return 0 if reason != "nonfinite_loss" else 2


if __name__ == "__main__":
    sys.exit(main())
