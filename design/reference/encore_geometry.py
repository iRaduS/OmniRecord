# Reference geometry for the Encore charts, sigils and the mark, as used on the Claude Design canvas.
# Port to TypeScript in packages/ui (src/brand, src/charts). Sample data below is fictional.
# Shared data and SVG helpers for the OmniRecord identity-direction canvas.
import math, random

DUR = 181  # seconds, 3:01

PERSONAS = [  # weight, dark colour, light colour, sigil cut (alpha deg, offset)
    dict(key="rave", name="Rave Kid", w=0.28, d="#16A58F", l="#0E8C79", cut=(60, 0.25)),
    dict(key="superfan", name="Superfan", w=0.24, d="#4F7BF0", l="#3563D9", cut=(0, 0.30)),
    dict(key="casual", name="Casual Scroller", w=0.21, d="#E2742E", l="#C8611F", cut=(90, 0.45)),
    dict(key="purist", name="Audio Purist", w=0.15, d="#9275F0", l="#7650E0", cut=(150, 0.10)),
    dict(key="curator", name="Aesthetic Curator", w=0.12, d="#C29317", l="#9C7406", cut=(25, -0.35)),
]
CRIT = ["hook", "energy", "emotion", "artist", "crowd", "sound", "visual", "shareable"]
CRIT_LABEL = dict(hook="Hook", energy="Energy", emotion="Emotion", artist="Artist", crowd="Crowd",
                  sound="Sound", visual="Visual", shareable="Shareable")

CANDS = [
    dict(id="A", rank=1, feo=84, absolute=81, relative=88, craft=85, share=71, polar=False,
         crit=dict(hook=88, energy=86, emotion=82, artist=74, crowd=90, sound=79, visual=72, shareable=85),
         watched=dict(rave=(181, 181), superfan=(181, 181), casual=(74, 96), purist=(181, 166), curator=(142, 181)),
         note="Strong hook: the lights-up shot lands on the first downbeat. The second verse holds one angle for six seconds; trimming it would lift the middle.",
         clips=41, fans=33, top="that drop at 0:47 with the whole floor jumping. need to be in this crowd"),
    dict(id="B", rank=2, feo=79, absolute=77, relative=80, craft=82, share=63, polar=False,
         crit=dict(hook=80, energy=84, emotion=76, artist=81, crowd=78, sound=83, visual=80, shareable=74),
         watched=dict(rave=(181, 168), superfan=(181, 181), casual=(41, 58), purist=(120, 104), curator=(181, 181)),
         note="Best artist coverage of the set, with clean cuts on the beat. The intro takes eight seconds to reach the stage.",
         clips=37, fans=29, top="finally an edit where you actually see her on stage"),
    dict(id="C", rank=3, feo=71, absolute=72, relative=62, craft=80, share=54, polar=True,
         crit=dict(hook=58, energy=79, emotion=80, artist=77, crowd=75, sound=81, visual=76, shareable=70),
         watched=dict(rave=(150, 131), superfan=(181, 181), casual=(6, 9), purist=(181, 181), curator=(96, 77)),
         note="Great sound and a strong ending, but the first six seconds are a slow wide shot that loses casual viewers.",
         clips=35, fans=27, top="mix is perfect. wish it started faster"),
]

VERDICTS_A = dict(  # persona verdicts for the top candidate
    rave=("Watched all 3:01", "that drop at 0:47 with the whole floor jumping. need to be in this crowd",
          "The energy never dips and the drops are cut right on the beat."),
    superfan=("Watched all 3:01", "you can hear the entire arena sing the chorus. sending this to everyone who missed it",
              "Every big singalong is in, and the artist is clear at each peak."),
    casual=("Scrolled away at 1:14", "first minute had me, then it slowed down",
            "Shots 31 to 38 hold one angle for too long in the second verse."),
    purist=("Watched 2:54 on average", "mix sounds clean for once, no clipping on the drop",
            "Loudness is steady and the cuts never chop a vocal line."),
    curator=("Watched 2:42 on average", "the blue lights at 1:52 are unreal. a few shaky phones though",
             "Beautiful colour in the bridge; two handheld shots shake."),
)

EVENT = dict(artist="Selene Arcade", title="Live at Arena", city="Bucharest", date="12 Dec 2026", org="Northside Live")

GRAD_STOPS = [(0, "#3C5FCB"), (0.40, "#943498"), (0.72, "#DA677A"), (1, "#FA9452")]
GRAD_CSS = "linear-gradient(135deg, #3C5FCB 0%, #943498 40%, #DA677A 72%, #FA9452 100%)"

def fmt(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")

def disc_pieces(alpha=112.0, d=0.39, gap=0.10, r=50.0, cx=50.0, cy=50.0):
    a = math.radians(alpha)
    t = (math.cos(a), math.sin(a)); n = (t[1], -t[0])
    c0 = d * r; h = gap * r / 2
    def chord(c):
        k = math.sqrt(max(r * r - c * c, 0))
        p = (cx + c * n[0], cy + c * n[1])
        return (p[0] + k * t[0], p[1] + k * t[1]), (p[0] - k * t[0], p[1] - k * t[1])
    (a1, a2), (b1, b2) = chord(c0 - h), chord(c0 + h)
    la = 1 if (c0 - h) > 0 else 0
    lb = 1 if (c0 + h) < 0 else 0
    p1 = f"M{fmt(a1[0])} {fmt(a1[1])}L{fmt(a2[0])} {fmt(a2[1])}A{fmt(r)} {fmt(r)} 0 {la} 0 {fmt(a1[0])} {fmt(a1[1])}Z"
    p2 = f"M{fmt(b1[0])} {fmt(b1[1])}L{fmt(b2[0])} {fmt(b2[1])}A{fmt(r)} {fmt(r)} 0 {lb} 1 {fmt(b1[0])} {fmt(b1[1])}Z"
    return p1 + p2

MARK_D = disc_pieces()

def grad_def(gid, x1=10, y1=8, x2=92, y2=94):
    stops = "".join(f'<stop offset="{o}" stop-color="{c}"></stop>' for o, c in GRAD_STOPS)
    return (f'<linearGradient id="{gid}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" gradientUnits="userSpaceOnUse">'
            f'{stops}</linearGradient>')

def mark_svg(size, fill="#FFFFFF", gid=None, label="OmniRecord", extra_style=""):
    defs = f"<defs>{grad_def(gid)}</defs>" if gid else ""
    f = f"url(#{gid})" if gid else fill
    aria = f'role="img" aria-label="{label}"' if label else 'aria-hidden="true"'
    return (f'<svg {aria} width="{size}" height="{size}" viewBox="0 0 100 100" style="display: block; flex: none; {extra_style}">'
            f'{defs}<path fill="{f}" d="{MARK_D}"></path></svg>')

def sigil_svg(p, size, mode="d", label=True):
    a, off = p["cut"]
    col = p[mode]
    aria = f'role="img" aria-label="{p["name"]} sigil"' if label else 'aria-hidden="true"'
    return (f'<svg {aria} width="{size}" height="{size}" viewBox="0 0 100 100" style="display: block; flex: none">'
            f'<path fill="{col}" d="{disc_pieces(a, off, 0.16)}"></path></svg>')

def retention_steps(c):
    events = []
    for p in PERSONAS:
        for t in c["watched"][p["key"]]:
            events.append((t, p["w"] / 2, p))
    pts = []
    def ret(t):
        return sum(wt for (wt_t, wt, _) in events if wt_t >= t)
    times = sorted(set([0] + [e[0] for e in events if e[0] < DUR]))
    return [(t, ret(t if t == 0 else t + 0.001)) for t in times], events

def retention_svg(c, W, H, line, fill_top, fill_bot, grid, text, gid, drops=True, mode="d", font="inherit", hl=None):
    steps, events = retention_steps(c)
    X = lambda t: t / DUR * W
    Y = lambda r: (1 - r) * (H - 18) + 2
    d = f"M0 {fmt(Y(1))}"
    for i, (t, r) in enumerate(steps):
        if i == 0:
            continue
        d += f"H{fmt(X(t))}V{fmt(Y(r))}"
    d += f"H{fmt(W)}"
    area = d + f"V{fmt(H - 16)}H0Z"
    g = (f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
         f'<stop offset="0" stop-color="{fill_top}"></stop><stop offset="1" stop-color="{fill_bot}"></stop></linearGradient></defs>')
    gl = ""
    for r in (0.5,):
        gl += f'<line x1="0" x2="{W}" y1="{fmt(Y(r))}" y2="{fmt(Y(r))}" stroke="{grid}" stroke-width="1" stroke-dasharray="3 4"></line>'
    for t in (0, 60, 120, 180):
        lab = f"{t // 60}:{t % 60:02d}"
        anchor = "start" if t == 0 else ("end" if t == 180 else "middle")
        gl += f'<text x="{fmt(min(X(t), W))}" y="{H - 2}" font-size="11" fill="{text}" text-anchor="{anchor}" font-family="{font}">{lab}</text>'
    marks = ""
    if drops:
        seen = set()
        for (t, wt, p) in events:
            if t < DUR and p["key"] not in seen:
                seen.add(p["key"])
                r_after = sum(w for (tt, w, _) in events if tt > t)
                marks += (f'<circle cx="{fmt(X(t))}" cy="{fmt(Y(r_after))}" r="4.5" fill="{p[mode]}" stroke="{hl or fill_bot}" stroke-width="2">'
                          f'<title>{p["name"]} scrolls away at {t // 60}:{t % 60:02d}</title></circle>')
    return (f'<svg role="img" aria-label="Predicted retention for Video {c["id"]}" width="100%" height="{H}" viewBox="0 0 {W} {H}" preserveAspectRatio="none" style="display: block; overflow: visible">'
            f'{g}{gl}<path d="{area}" fill="url(#{gid})"></path>'
            f'<path d="{d}" fill="none" stroke="{line}" stroke-width="2" stroke-linejoin="round" vector-effect="non-scaling-stroke"></path>{marks}</svg>')

def radar_svg(c, S, stroke, fill, ring, text, font="inherit", labels=True, label_size=11):
    cx = cy = S / 2
    R = S / 2 - (30 if labels else 6)
    n = len(CRIT)
    ang = lambda i: -math.pi / 2 + i * 2 * math.pi / n
    rings = ""
    for f in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{fmt(cx + R * f * math.cos(ang(i)))},{fmt(cy + R * f * math.sin(ang(i)))}" for i in range(n))
        rings += f'<polygon points="{pts}" fill="none" stroke="{ring}" stroke-width="1"></polygon>'
    spokes = "".join(f'<line x1="{cx}" y1="{cy}" x2="{fmt(cx + R * math.cos(ang(i)))}" y2="{fmt(cy + R * math.sin(ang(i)))}" stroke="{ring}" stroke-width="1"></line>' for i in range(n))
    vals = [c["crit"][k] / 100 for k in CRIT]
    pts = " ".join(f"{fmt(cx + R * v * math.cos(ang(i)))},{fmt(cy + R * v * math.sin(ang(i)))}" for i, v in enumerate(vals))
    dots = "".join(f'<circle cx="{fmt(cx + R * v * math.cos(ang(i)))}" cy="{fmt(cy + R * v * math.sin(ang(i)))}" r="2.5" fill="{stroke}"></circle>' for i, v in enumerate(vals))
    labs = ""
    if labels:
        for i, k in enumerate(CRIT):
            lx = cx + (R + 15) * math.cos(ang(i)); ly = cy + (R + 15) * math.sin(ang(i)) + 4
            anchor = "middle" if abs(math.cos(ang(i))) < 0.3 else ("start" if math.cos(ang(i)) > 0 else "end")
            labs += f'<text x="{fmt(lx)}" y="{fmt(ly)}" font-size="{label_size}" fill="{text}" text-anchor="{anchor}" font-family="{font}">{CRIT_LABEL[k]}</text>'
    desc = ", ".join(f"{CRIT_LABEL[k]} {c['crit'][k]}" for k in CRIT)
    return (f'<svg role="img" aria-label="Criteria for Video {c["id"]}: {desc}" width="{S}" height="{S}" viewBox="0 0 {S} {S}" style="display: block; overflow: visible">'
            f'{rings}{spokes}<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="2" stroke-linejoin="round"></polygon>{dots}{labs}</svg>')

def scene_svg(seed, w, h, uid, hues=("#943498", "#3C5FCB", "#DA677A"), bg_top="#07040D", artist=True, phones=3, rx=0):
    rnd = random.Random(seed)
    h1, h2, h3 = hues
    parts = [f'<defs><linearGradient id="{uid}bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{bg_top}"></stop>'
             f'<stop offset="0.62" stop-color="{h1}" stop-opacity="0.55"></stop><stop offset="1" stop-color="{bg_top}"></stop></linearGradient>'
             f'<radialGradient id="{uid}glow" cx="0.5" cy="0.5" r="0.5"><stop offset="0" stop-color="{h3}" stop-opacity="0.95"></stop><stop offset="1" stop-color="{h3}" stop-opacity="0"></stop></radialGradient>'
             f'<linearGradient id="{uid}beam" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFFFFF" stop-opacity="0.55"></stop><stop offset="1" stop-color="#FFFFFF" stop-opacity="0"></stop></linearGradient>'
             f'<clipPath id="{uid}clip"><rect width="{w}" height="{h}" rx="{rx}"></rect></clipPath></defs>']
    g = [f'<rect width="{w}" height="{h}" fill="url(#{uid}bg)"></rect>']
    sy = h * rnd.uniform(0.40, 0.52)
    g.append(f'<ellipse cx="{fmt(w * rnd.uniform(0.38, 0.62))}" cy="{fmt(sy)}" rx="{fmt(w * 0.55)}" ry="{fmt(h * 0.16)}" fill="url(#{uid}glow)"></ellipse>')
    for i in range(rnd.randint(3, 5)):
        ox = w * rnd.uniform(0.1, 0.9); spread = w * rnd.uniform(0.10, 0.22); tilt = w * rnd.uniform(-0.35, 0.35)
        col = rnd.choice([h2, h3, "#FFFFFF"])
        g.append(f'<polygon points="{fmt(ox)},{-5} {fmt(ox + tilt - spread)},{fmt(sy + h * 0.1)} {fmt(ox + tilt + spread)},{fmt(sy + h * 0.1)}" fill="url(#{uid}beam)" opacity="{fmt(rnd.uniform(0.25, 0.5))}"></polygon>')
        g.append(f'<circle cx="{fmt(ox)}" cy="2" r="{fmt(w * 0.018)}" fill="{col}"></circle>')
    if artist:
        ax = w * rnd.uniform(0.42, 0.58); s = h * 0.075
        g.append(f'<g fill="#05030A" opacity="0.92"><circle cx="{fmt(ax)}" cy="{fmt(sy - s * 1.9)}" r="{fmt(s * 0.32)}"></circle>'
                 f'<path d="M{fmt(ax - s * 0.45)} {fmt(sy + s * 0.6)} L{fmt(ax - s * 0.35)} {fmt(sy - s * 1.45)} Q{fmt(ax)} {fmt(sy - s * 1.7)} {fmt(ax + s * 0.35)} {fmt(sy - s * 1.45)} L{fmt(ax + s * 0.45)} {fmt(sy + s * 0.6)} Z"></path>'
                 f'<path d="M{fmt(ax + s * 0.3)} {fmt(sy - s * 1.3)} L{fmt(ax + s * 0.95)} {fmt(sy - s * 2.4)}" stroke="#05030A" stroke-width="{fmt(s * 0.16)}" stroke-linecap="round"></path></g>')
    base = h * 0.80
    heads = ""
    x = -10
    while x < w + 10:
        r = rnd.uniform(h * 0.032, h * 0.05)
        y = base + rnd.uniform(-h * 0.03, h * 0.03)
        heads += f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="{fmt(r)}"></circle><rect x="{fmt(x - r * 1.5)}" y="{fmt(y + r * 0.6)}" width="{fmt(r * 3)}" height="{fmt(h)}" rx="{fmt(r)}"></rect>'
        x += r * rnd.uniform(1.7, 2.3)
    g.append(f'<g fill="#030208">{heads}</g>')
    for i in range(phones):
        px = w * rnd.uniform(0.1, 0.9); py = base - h * rnd.uniform(0.08, 0.16); pw = w * 0.07
        g.append(f'<g><line x1="{fmt(px)}" y1="{fmt(py + pw * 1.6)}" x2="{fmt(px + rnd.uniform(-8, 8))}" y2="{fmt(base + 6)}" stroke="#030208" stroke-width="{fmt(pw * 0.45)}" stroke-linecap="round"></line>'
                 f'<rect x="{fmt(px - pw / 2)}" y="{fmt(py)}" width="{fmt(pw)}" height="{fmt(pw * 1.7)}" rx="{fmt(pw * 0.18)}" fill="#030208"></rect>'
                 f'<rect x="{fmt(px - pw * 0.4)}" y="{fmt(py + pw * 0.12)}" width="{fmt(pw * 0.8)}" height="{fmt(pw * 1.46)}" rx="{fmt(pw * 0.1)}" fill="{h3}" opacity="0.9"></rect></g>')
    return (f'<svg aria-hidden="true" width="100%" height="100%" viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid slice" style="display: block">'
            f'{parts[0]}<g clip-path="url(#{uid}clip)">{"".join(g)}</g></svg>')

def page(title, body, helmet, props='{"$preview":{"width":1440,"height":900}}', logic="class Component extends DCLogic {\n  renderVals() {\n    return {};\n  }\n}"):
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<script src="./support.js"></script>
</head>
<body>
<x-dc>
<helmet>
{helmet}
</helmet>
{body}
</x-dc>
<script type="text/x-dc" data-dc-script data-props='{props}'>
{logic}
</script>
</body>
</html>
"""

REDUCED = "@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation-duration: 0.001ms !important; animation-iteration-count: 1 !important; transition-duration: 0.001ms !important; } }"
