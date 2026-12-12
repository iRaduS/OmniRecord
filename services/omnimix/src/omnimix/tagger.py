"""Clip tagger for festival footage (T07): Qwen3-VL-8B (+ optional LoRA) or SigLIP 2 zero-shot.

Public hook for the pipeline (``omnimix.pipeline.tagging``)::

    tag_clips(paths, mode="siglip" | "base" | "lora", lora=None) -> list[dict]

Every returned dict has the keys of :data:`FIELDS` (values normalised to :data:`FIELD_VALUES`)
plus ``"_source"`` (mode actually used for that clip) and ``"_valid"`` (the VLM output parsed as
complete JSON). ``scene`` / ``tod`` / ``camera`` use the :mod:`omnimix.captions` vocabulary, so the
pipeline can map them to cached bridge captions. A clip whose VLM output is not valid JSON gets
the SigLIP values for the missing fields (``_source = "<mode>+siglip"``).

Modes
- ``siglip``: SigLIP 2 so400m zero-shot on 3 frames (first/middle/last), prompt-ensembled labels
  (T03 vocabulary for scene/tod/camera + :data:`EXTRA_CONCEPTS`). Always available; the fallback.
- ``base``: Qwen3-VL-8B-Instruct zero-shot with :data:`PROMPT` (fp16, SDPA, greedy decoding).
- ``lora``: as ``base`` with the PEFT adapter from ``lora`` (default: newest under ``runs/tagger``).

V100 notes: fp16 weights, PyTorch SDPA, ``N_FRAMES = 4`` frames per clip, ``max_pixels`` chosen so
that a 832x480 clip costs <= ``MAX_VISUAL_TOKENS`` visual tokens (default 640; 598 in practice).
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from omnimix.captions import CAMERAS, SCENES, TIMES

PROJ = Path(os.environ.get("PROJ", Path(__file__).resolve().parents[2]))
QWEN_DIR = PROJ / "models" / "Qwen__Qwen3-VL-8B-Instruct"
SIGLIP_DIR = PROJ / "models" / "google__siglip2-so400m-patch16-384"
LORA_ROOT = PROJ / "runs" / "tagger"

N_FRAMES: int = 4                 # frames per clip given to the VLM (<= 8)
MAX_VISUAL_TOKENS: int = 640      # cap; one visual token = 32x32 px x 2 frames
MAX_NEW_TOKENS: int = 100

BOOL_FIELDS: Tuple[str, ...] = ("performer", "crowd", "pyro", "lasers", "confetti", "blur", "overexposed", "shake")
FIELDS: Tuple[str, ...] = ("scene", "tod", "camera", "performer", "crowd", "energy", "pyro", "lasers",
                           "confetti", "blur", "overexposed", "shake")
FIELD_VALUES: Dict[str, List[Any]] = {
    "scene": list(SCENES), "tod": list(TIMES), "camera": list(CAMERAS), "energy": ["low", "mid", "high"],
    **{f: [True, False] for f in BOOL_FIELDS},
}

PROMPT: str = (
    "You are tagging a short clip from a music-festival aftermovie. Look at the frames and answer with ONLY "
    "one JSON object (no other text) with exactly these keys in this order:\n"
    f'"scene": the dominant content, one of {FIELD_VALUES["scene"]};\n'
    '"tod": time of day, one of [day, sunset, night];\n'
    '"camera": camera type, one of [handheld, gimbal, drone, static];\n'
    '"performer": true if a performer, DJ or artist is visible;\n'
    '"crowd": true if an audience or crowd is visible;\n'
    '"energy": the energy of the moment, one of [low, mid, high];\n'
    '"pyro": true if fireworks, flames or sparks are visible;\n'
    '"lasers": true if laser beams are visible;\n'
    '"confetti": true if confetti or streamers are visible;\n'
    '"blur": true if the clip is noticeably blurry or out of focus;\n'
    '"overexposed": true if large areas are washed out by light;\n'
    '"shake": true if the camera shakes noticeably.\n'
    "Answer on ONE line of compact JSON (no spaces, no line breaks); use true/false for yes/no keys and "
    "lowercase strings for the others."
).replace("'", "")

#: SigLIP 2 zero-shot concepts beyond the T03 vocabulary: field -> {value: prompt texts}.
#: Binary fields are a 2-way softmax (positive prompts vs. a negative prompt set), energy is 3-way.
_GENERIC_NEG = ["a photo of a festival stage with normal stage lights", "a photo of an audience at a festival",
                "a photo of a festival site in daylight", "a photo of people talking at an event"]
EXTRA_CONCEPTS: Dict[str, Dict[Any, List[str]]] = {
    "performer": {True: ["a photo of a performer, singer or DJ on stage", "a photo of an artist performing at a concert",
                         "a photo of a musician performing live"],
                  False: ["a photo of an audience at a festival", "a scenic photo of the sky and landscape",
                          "a photo of an empty festival site with tents", "a photo of festival lights and decorations"]},
    "crowd": {True: SCENES["crowd"][1],
              False: ["a photo of a single person", "a photo of an empty stage", "a scenic photo of nature without people",
                      "a close-up photo of music equipment"]},
    "pyro": {True: SCENES["pyro"][1], False: _GENERIC_NEG},
    "lasers": {True: ["a photo of laser beams over a crowd", "a photo of green and blue laser beams in the dark",
                      "a photo of a laser light show"], False: _GENERIC_NEG},
    "confetti": {True: SCENES["confetti"][1], False: _GENERIC_NEG},
    "energy": {"low": ["a calm, quiet scene with little movement", "a relaxed, peaceful moment at a festival"],
               "mid": ["people casually enjoying a festival", "a moderately lively festival scene"],
               "high": ["an explosive, high-energy moment at a rave with a jumping crowd",
                        "an intense peak moment of a concert with pyro and lasers"]},
    "blur": {True: ["a blurry, out of focus photo", "a photo with strong motion blur"],
             False: ["a sharp, in focus photo", "a crisp and clear photo"]},
    "overexposed": {True: ["an overexposed, washed out photo", "a photo blown out by bright light"],
                    False: ["a well exposed photo", "a photo with balanced exposure"]},
    "shake": {True: ["a shaky handheld video frame with motion blur", "a frame from an unstable shaking camera"],
              False: ["a frame from a stable, steady camera shot", "a still frame from a tripod shot"]},
}


#: Binary SigLIP fields decided by a corpus z-score of the logit margin (pos - neg) instead of the plain
#: 2-way softmax, which is degenerate for these prompts (v1: performer/blur/overexposed ~always True).
#: Positive iff z > CALIB_Z[field]; mean/std over all 5,613 T03 V1 windows in :data:`CALIB_PATH`
#: (written by ``scripts/tagger/build_agreement.py``). Thresholds fixed a priori, not fitted to Qwen labels.
CALIB_Z: Dict[str, float] = {"performer": 0.5, "confetti": 1.0, "blur": 1.0, "overexposed": 1.0, "shake": 1.0}
CALIB_PATH = PROJ / "configs" / "tagger_siglip_calib.json"


# ------------------------------------------------------------------------------------------- frames / JSON
def read_frames(path: str | Path, n: int = N_FRAMES) -> Tuple[np.ndarray, List[int], float, int]:
    """Decode ``n`` uniformly spaced RGB frames. Returns (uint8 [n,H,W,3], frame indices, fps [Hz], total frames)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0) or 24.0
    frames: List[np.ndarray] = []
    if total <= 0:  # unknown length: read everything
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        total = len(frames)
        if total == 0:
            cap.release()
            raise IOError(f"no frames in {path}")
        idx = np.linspace(0, total - 1, n).round().astype(int).tolist()
        out = [frames[i] for i in idx]
    else:
        idx = np.linspace(0, total - 1, n).round().astype(int).tolist()
        out = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            if not ok:
                if not out:
                    cap.release()
                    raise IOError(f"cannot read frame {i} of {path}")
                f = out[-1]
            out.append(f)
    cap.release()
    arr = np.stack([o[:, :, ::-1] for o in out]).copy()
    return arr, idx, fps, total


def parse_tags(text: str) -> Tuple[Dict[str, Any], bool]:
    """Parse VLM output into normalised tags. Returns (tags with legal values only, complete & valid JSON)."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}, False
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}, False
    if not isinstance(raw, dict):
        return {}, False
    out: Dict[str, Any] = {}
    for f in FIELDS:
        v = raw.get(f)
        if f in BOOL_FIELDS:
            if isinstance(v, str) and v.lower() in ("true", "false", "yes", "no"):
                v = v.lower() in ("true", "yes")
            if isinstance(v, bool):
                out[f] = v
        elif isinstance(v, str) and v.strip().lower() in FIELD_VALUES[f]:
            out[f] = v.strip().lower()
    return out, len(out) == len(FIELDS)


def tags_to_json(tags: Dict[str, Any]) -> str:
    """Canonical JSON string (FIELDS order) used as the LoRA training target."""
    return json.dumps({f: tags[f] for f in FIELDS if f in tags}, separators=(",", ":"))


# ------------------------------------------------------------------------------------------- Qwen3-VL
def find_lora(root: Path = LORA_ROOT) -> Optional[Path]:
    """Newest tagger adapter dir: ``final`` > ``best`` > highest ``checkpoint-N`` with adapter weights."""
    def ok(d: Path) -> bool:
        return (d / "adapter_model.safetensors").exists() or (d / "adapter_model.bin").exists()
    for name in ("final", "best"):
        if ok(root / name):
            return root / name
    cks = [p for p in root.glob("checkpoint-*") if ok(p)]
    return max(cks, key=lambda p: int(p.name.split("-")[-1])) if cks else None


class QwenTagger:
    """Qwen3-VL-8B tagger (fp16, SDPA) with optional PEFT LoRA; batched greedy decoding."""

    def __init__(self, model_dir: Path = QWEN_DIR, lora: Optional[Path] = None, device: str = "cuda",
                 n_frames: int = N_FRAMES, max_visual_tokens: int = MAX_VISUAL_TOKENS,
                 mem_fraction: Optional[float] = None) -> None:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if mem_fraction and device.startswith("cuda"):
            torch.cuda.set_per_process_memory_fraction(mem_fraction)
        self.torch = torch
        self.device = device
        self.n_frames = n_frames
        self.max_pixels = max_visual_tokens * 32 * 32 * 2  # pixels summed over frames
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.processor.tokenizer.padding_side = "left"
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=torch.float16, attn_implementation="sdpa",
            device_map={"": device} if device.startswith("cuda") else None)
        if lora is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(lora))
        self.model = model.eval()
        self.lora = lora

    def prompt_text(self) -> str:
        """Chat-template prompt (user turn with one video + :data:`PROMPT`, generation prompt appended)."""
        msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": PROMPT}]}]
        return self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def encode(self, clips: Sequence[Tuple[np.ndarray, List[int], float, int]], texts: Optional[List[str]] = None):
        """Processor call for a batch of decoded clips (see :func:`read_frames`)."""
        from transformers.video_utils import VideoMetadata

        texts = texts or [self.prompt_text()] * len(clips)
        metas = [VideoMetadata(total_num_frames=tot, fps=fps, frames_indices=idx) for _, idx, fps, tot in clips]
        return self.processor(text=texts, videos=[c[0] for c in clips], video_metadata=metas, do_sample_frames=False,
                              size={"shortest_edge": 4096, "longest_edge": self.max_pixels},
                              padding=True, return_tensors="pt")

    def generate(self, clips: Sequence[Tuple[np.ndarray, List[int], float, int]]) -> List[str]:
        """Greedy JSON generation for a batch of decoded clips; returns raw texts."""
        torch = self.torch
        inputs = self.encode(clips).to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                      pad_token_id=self.processor.tokenizer.pad_token_id)
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)

    def unload(self) -> None:
        """Free GPU memory."""
        del self.model
        self.torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------- SigLIP 2
class SiglipTagger:
    """SigLIP 2 so400m zero-shot tags for :data:`FIELDS` (prompt-ensembled label embeddings, T03 rules)."""

    def __init__(self, model_dir: Path = SIGLIP_DIR, device: str = "cuda") -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = device
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(model_dir, torch_dtype=dtype, attn_implementation="sdpa").to(device).eval()
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.scale = float(self.model.logit_scale.exp().float().item())
        self.bias = float(self.model.logit_bias.float().item())
        self.labels = self._label_embs()
        self.calib: Dict[str, Dict[str, float]] = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}

    def _text_emb(self, prompts: List[str]):
        torch = self.torch
        t = self.processor.tokenizer(prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        with torch.inference_mode():
            e = self.model.get_text_features(input_ids=t.input_ids.to(self.device)).float()
        e = torch.nn.functional.normalize(e, dim=-1).mean(0)
        return torch.nn.functional.normalize(e, dim=0)

    def _label_embs(self) -> Dict[str, Tuple[List[Any], Any]]:
        torch = self.torch
        out: Dict[str, Tuple[List[Any], Any]] = {}
        for f, vocab in (("scene", SCENES), ("tod", TIMES), ("camera", CAMERAS)):
            keys = list(vocab)
            out[f] = (keys, torch.stack([self._text_emb(vocab[k][1]) for k in keys]))
        for f, d in EXTRA_CONCEPTS.items():
            keys = list(d)
            out[f] = (keys, torch.stack([self._text_emb(d[k]) for k in keys]))
        return out

    def margins(self, emb: np.ndarray) -> Dict[str, np.ndarray]:
        """Logit margin (positive minus negative prompt set) per binary field, [N] each."""
        torch = self.torch
        e = torch.from_numpy(np.asarray(emb, dtype=np.float32)).to(self.labels["scene"][1].device)
        out = {}
        for f in BOOL_FIELDS:
            keys, v = self.labels[f]
            lg = (e @ v.T * self.scale).cpu().numpy()
            out[f] = lg[:, keys.index(True)] - lg[:, keys.index(False)]
        return out

    def tags_from_emb(self, emb: np.ndarray, drone_min: float = 0.25, calibrated: bool = True) -> List[Dict[str, Any]]:
        """Zero-shot tags from image embeddings [N,1152] (mean of L2-normalised frames, as T03's windows.npy).

        Camera rule (T03): "drone" only if the scene is drone_aerial or its scene prob >= ``drone_min``;
        T03's motion-based "static" rule is not applied here (no motion metric for arbitrary clips).
        """
        torch = self.torch
        e = torch.from_numpy(np.asarray(emb, dtype=np.float32)).to(self.labels["scene"][1].device)
        probs = {f: torch.softmax(e @ v.T * self.scale + self.bias, dim=-1).cpu().numpy()
                 for f, (_, v) in self.labels.items()}
        scenes, cams = self.labels["scene"][0], self.labels["camera"][0]
        i_ds, i_dc = scenes.index("drone_aerial"), cams.index("drone")
        res: List[Dict[str, Any]] = []
        for j in range(e.shape[0]):
            t: Dict[str, Any] = {}
            for f, (keys, _) in self.labels.items():
                p = probs[f][j].copy()
                if f == "camera":
                    si = int(probs["scene"][j].argmax())
                    if si == i_ds:
                        p[:] = -1.0
                        p[i_dc] = 1.0
                    elif probs["scene"][j][i_ds] < drone_min:
                        p[i_dc] = -1.0
                t[f] = keys[int(p.argmax())]
                t[f + "_p"] = round(float(probs[f][j].max()), 4)
            res.append(t)
        if calibrated and self.calib:
            mg = self.margins(emb)
            for f, z in CALIB_Z.items():
                if f in self.calib:
                    zs = (mg[f] - self.calib[f]["mean"]) / max(self.calib[f]["std"], 1e-6)
                    for j, t in enumerate(res):
                        t[f] = bool(zs[j] > z)
                        t[f + "_p"] = round(float(zs[j]), 3)
        return res

    def image_emb(self, frames: np.ndarray) -> np.ndarray:
        """Mean of L2-normalised SigLIP image embeddings of ``frames`` (uint8 [T,H,W,3]) -> [1152]."""
        torch = self.torch
        inp = self.processor(images=list(frames), return_tensors="pt").to(self.device)
        with torch.inference_mode():
            e = self.model.get_image_features(pixel_values=inp["pixel_values"].to(self.model.dtype)).float()
        return torch.nn.functional.normalize(e, dim=-1).mean(0).cpu().numpy()

    def unload(self) -> None:
        """Free GPU memory."""
        del self.model
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------- hook
_CACHE: Dict[str, Any] = {}


def _get(kind: str, **kw: Any) -> Any:
    key = f"{kind}:{kw.get('lora')}"
    if key not in _CACHE:
        for k in list(_CACHE):  # keep at most one big model resident
            if k.split(":")[0] != "siglip":
                _CACHE.pop(k).unload()
        _CACHE[key] = SiglipTagger(**kw) if kind == "siglip" else QwenTagger(**kw)
    return _CACHE[key]


def tag_clips(paths: Sequence[str | Path], mode: str = "siglip", lora: Optional[str | Path] = None,
              batch_size: int = 4, device: Optional[str] = None) -> List[Dict[str, Any]]:
    """Tag festival clips. ``mode``: ``lora`` | ``base`` | ``siglip`` (fallback). One dict per path (see module doc).

    ``lora`` defaults to ``$OMX_TAGGER_CKPT`` or the newest adapter under ``runs/tagger``; if no adapter exists,
    ``mode="lora"`` raises ``FileNotFoundError`` (the pipeline then falls back to ``siglip``).
    """
    import torch

    if mode not in ("lora", "base", "siglip"):
        raise ValueError(f"mode must be lora|base|siglip, got {mode!r}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    paths = [str(p) for p in paths]
    clips = [read_frames(p, N_FRAMES) for p in paths]
    sig = _get("siglip", device=device)
    sig_tags = []
    for c in clips:
        three = c[0][[0, len(c[0]) // 2, -1]]
        sig_tags.append(sig.tags_from_emb(sig.image_emb(three)[None])[0])
    if mode == "siglip":
        return [{**{f: t[f] for f in FIELDS}, "_source": "siglip", "_valid": True} for t in sig_tags]
    ck: Optional[Path] = None
    if mode == "lora":
        ck = Path(lora or os.environ.get("OMX_TAGGER_CKPT") or "") if (lora or os.environ.get("OMX_TAGGER_CKPT")) \
            else find_lora()
        if ck is None or not ck.exists():
            raise FileNotFoundError("no tagger LoRA adapter under runs/tagger (mode='lora')")
    qt = _get("qwen", lora=ck, device=device)
    out: List[Dict[str, Any]] = []
    for i in range(0, len(clips), batch_size):
        texts = qt.generate(clips[i:i + batch_size])
        for t, s in zip(texts, sig_tags[i:i + batch_size]):
            tags, valid = parse_tags(t)
            src = mode if valid else f"{mode}+siglip"
            out.append({**{f: tags.get(f, s[f]) for f in FIELDS}, "_source": src, "_valid": valid, "_raw": t})
    return out


def unload() -> None:
    """Release every resident model (called by the pipeline after tagging)."""
    for k in list(_CACHE):
        _CACHE.pop(k).unload()


def timed_tag_clips(paths: Sequence[str | Path], mode: str = "siglip", **kw: Any) -> Tuple[List[Dict[str, Any]], float]:
    """:func:`tag_clips` plus wall-clock seconds per clip."""
    t0 = time.time()
    res = tag_clips(paths, mode=mode, **kw)
    return res, (time.time() - t0) / max(1, len(paths))


__all__ = ["FIELDS", "FIELD_VALUES", "PROMPT", "EXTRA_CONCEPTS", "read_frames", "parse_tags", "tags_to_json",
           "QwenTagger", "SiglipTagger", "find_lora", "tag_clips", "unload", "timed_tag_clips"]
