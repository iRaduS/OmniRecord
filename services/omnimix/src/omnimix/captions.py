"""Fixed caption vocabulary for OmniMix festival-video LoRA training and bridge inference (T03).

Every training caption and every inference prompt is produced by ONE template
(:data:`TEMPLATE`), so the umT5 embeddings of all captions can be precomputed once
(``scripts/v1/text_emb.py``) and the LoRA trigger token sequence is always identical:

    "omx festival footage, {scene phrase}, {time phrase}, {camera phrase}"
    + ", {transition phrase} transition"   (only if a transition kind is given)

Vocabulary sizes: 10 scenes x 3 times of day x 4 cameras x (1 + 4 transitions) = 600
unique captions at most.

The SigLIP prompt lists in :data:`SCENES`, :data:`TIMES` and :data:`CAMERAS` are used by
``scripts/v1/tag_siglip.py`` for zero-shot tagging (text embeddings of the prompts of one
label are L2-normalised, averaged and re-normalised).
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

TRIGGER: str = "omx festival footage"

#: scene key -> (caption phrase, SigLIP prompt texts). Order is fixed (tag index = position).
SCENES: "OrderedDict[str, Tuple[str, List[str]]]" = OrderedDict([
    ("crowd", ("a dense crowd dancing with raised hands", [
        "a photo of a huge crowd of people dancing at a music festival",
        "a photo of festival fans with their hands in the air",
        "a photo of an audience at a concert seen from within the crowd",
    ])),
    ("stage", ("a huge festival main stage with LED screens", [
        "a photo of a large festival main stage with giant LED screens",
        "a photo of a concert stage with a big stage design",
        "a wide photo of a music festival stage from the audience",
    ])),
    ("dj_booth", ("a DJ performing behind the decks", [
        "a photo of a DJ playing music behind the decks",
        "a photo of a DJ booth with mixer and turntables",
        "a photo of a DJ on stage raising hands",
    ])),
    ("closeup_performer", ("a close-up of a performer", [
        "a close-up photo of a performer's face",
        "a close-up portrait of a singer or musician on stage",
        "a close-up photo of a person at a festival",
    ])),
    ("drone_aerial", ("an aerial view over the festival grounds", [
        "an aerial drone photo of a music festival from above",
        "a bird's eye view of a festival site and crowd",
        "an aerial photo of stages and tents from high above",
    ])),
    ("pyro", ("fireworks and pyrotechnic flames", [
        "a photo of fireworks exploding in the sky",
        "a photo of pyrotechnic flames shooting up from a stage",
        "a photo of sparks and pyro effects at a concert",
    ])),
    ("lasers_lights", ("laser beams and colorful stage lights", [
        "a photo of laser beams over a crowd",
        "a photo of colorful stage lights and spotlights in the dark",
        "a photo of a light show with lasers and strobes",
    ])),
    ("confetti", ("confetti raining over the crowd", [
        "a photo of confetti falling over a crowd",
        "a photo of a confetti cannon blast at a concert",
        "a photo of streamers and confetti in the air",
    ])),
    ("backstage", ("a backstage behind-the-scenes moment", [
        "a backstage photo behind the scenes of a concert",
        "a photo of artists and crew backstage",
        "a photo of a green room or artist area at a festival",
    ])),
    ("landscape", ("a wide landscape around the festival site", [
        "a landscape photo of nature, sky and hills",
        "a photo of a beach, lake or mountains at a festival location",
        "a scenic wide photo of the surroundings without people",
    ])),
])

#: time of day key -> (caption phrase, SigLIP prompt texts).
TIMES: "OrderedDict[str, Tuple[str, List[str]]]" = OrderedDict([
    ("day", ("in bright daylight", [
        "a photo taken during the day in bright daylight",
        "a photo outdoors under a blue sky at daytime",
    ])),
    ("sunset", ("at golden hour sunset", [
        "a photo taken at sunset during golden hour",
        "a photo at dusk with an orange and pink sky",
    ])),
    ("night", ("at night", [
        "a photo taken at night in the dark",
        "a photo of a night scene lit by artificial lights",
    ])),
])

#: camera key -> (caption phrase, SigLIP prompt texts).
CAMERAS: "OrderedDict[str, Tuple[str, List[str]]]" = OrderedDict([
    ("handheld", ("handheld camera", [
        "a shaky handheld photo with motion blur",
        "a snapshot taken by hand from within a crowd",
    ])),
    ("gimbal", ("smooth gimbal shot", [
        "a smooth cinematic tracking shot",
        "a professional cinematic photo with shallow depth of field",
    ])),
    ("drone", ("drone shot", [
        "an aerial drone photo from high above",
        "a top-down view from a drone",
    ])),
    ("static", ("static camera", [
        "a photo from a fixed camera on a tripod",
        "a still wide shot from a fixed position",
    ])),
])

#: transition kind -> caption phrase (appended as ", {phrase} transition").
TRANSITIONS: "OrderedDict[str, str]" = OrderedDict([
    ("dissolve", "cross-dissolve"),
    ("fade", "fade through black"),
    ("flash", "white flash"),
    ("whip", "whip pan"),
])

TEMPLATE: str = "{trigger}, {scene}, {tod}, {camera}"
TRANSITION_SUFFIX: str = ", {transition} transition"

#: Negative prompt copied verbatim from
#: src/third_party/VideoX-Fun/examples/wan2.2_fun/predict_i2v_5b.py (line 120).
NEGATIVE_PROMPT: str = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def build_caption(scene: str, tod: str, camera: str, transition_kind: str = "") -> str:
    """Build the training caption from the fixed template.

    Args:
        scene: key of :data:`SCENES`.
        tod: key of :data:`TIMES`.
        camera: key of :data:`CAMERAS`.
        transition_kind: "" (intra-shot window) or a key of :data:`TRANSITIONS`.

    Returns:
        Caption string starting with :data:`TRIGGER`.

    Raises:
        KeyError: on an unknown key.
    """
    if scene not in SCENES:
        raise KeyError(f"unknown scene {scene!r}")
    if tod not in TIMES:
        raise KeyError(f"unknown time of day {tod!r}")
    if camera not in CAMERAS:
        raise KeyError(f"unknown camera {camera!r}")
    kind = (transition_kind or "").strip()
    cap = TEMPLATE.format(trigger=TRIGGER, scene=SCENES[scene][0], tod=TIMES[tod][0], camera=CAMERAS[camera][0])
    if kind:
        if kind not in TRANSITIONS:
            raise KeyError(f"unknown transition kind {kind!r}")
        cap += TRANSITION_SUFFIX.format(transition=TRANSITIONS[kind])
    return cap


def bridge_prompt(scene: str, tod: str, camera: str, transition_kind: str = "") -> str:
    """Inference prompt for a generated bridge clip; identical template to :func:`build_caption`."""
    return build_caption(scene, tod, camera, transition_kind)


def all_captions() -> List[str]:
    """Every caption the template can produce (600), in deterministic order."""
    out: List[str] = []
    for s in SCENES:
        for t in TIMES:
            for c in CAMERAS:
                for k in [""] + list(TRANSITIONS):
                    out.append(build_caption(s, t, c, k))
    return out


def label_prompts(vocab: "OrderedDict[str, Tuple[str, List[str]]]") -> Dict[str, List[str]]:
    """``{label: [SigLIP prompt texts]}`` for one of :data:`SCENES`/:data:`TIMES`/:data:`CAMERAS`."""
    return {k: list(v[1]) for k, v in vocab.items()}


# ---------------------------------------------------------------------------
# Audio-bridge captions for the ACE-Step 1.5 repaint LoRA (T06)
# ---------------------------------------------------------------------------
#: One template for every ACE-Step bridge caption: R3 training windows (``scripts/prep_ace_r3.py``)
#: and the pipeline's bridge requests (``omnimix.audio_bridge``) use the same text.
AUDIO_BRIDGE_TEMPLATE: str = ("instrumental {genre} dance music, DJ mix bridge, "
                              "{bpm_a:.0f} BPM to {bpm_b:.0f} BPM, {key_a} into {key_b}")


def audio_bridge_caption(bpm_a: float, key_a: str, bpm_b: float, key_b: str,
                         genre: str = "electronic") -> str:
    """ACE-Step caption for a bridge from deck A (tempo ``bpm_a`` in BPM, key ``key_a`` such as
    ``"G# major"``) to deck B (``bpm_b``, ``key_b``); ``genre`` is a lower-case tag."""
    return AUDIO_BRIDGE_TEMPLATE.format(genre=(genre or "electronic").strip().lower(),
                                        bpm_a=float(bpm_a), bpm_b=float(bpm_b),
                                        key_a=key_a or "unknown key", key_b=key_b or "unknown key")


def audio_bridge_metas(bpm_a: float, key_a: str) -> Dict[str, str]:
    """ACE-Step metadata for a bridge request: integer BPM and key of deck A, 4/4 time."""
    return {"bpm": str(int(round(float(bpm_a)))), "keyscale": key_a or "", "timesignature": "4"}
