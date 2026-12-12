# Encore token system: OKLCH-interpolated ramps, semantic light/dark tokens, contrast report.
import math, json, sys

def s2l(c): return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
def l2s(c): c = max(0.0, min(1.0, c)); return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
def hex2rgb(h): h = h.lstrip('#'); return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
def rgb2hex(r): return '#' + ''.join(f'{round(l2s(c) * 255):02X}' for c in r)
def to_oklch(h):
    r, g, b = [s2l(c) for c in hex2rgb(h)]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = [x ** (1 / 3) for x in (l, m, s)]
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    bb = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return L, math.hypot(a, bb), math.degrees(math.atan2(bb, a)) % 360
def from_oklch(L, C, H):
    a, b = C * math.cos(math.radians(H)), C * math.sin(math.radians(H))
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return rgb2hex([r, g, bl])
def lum(h): r, g, b = [s2l(c) for c in hex2rgb(h)]; return 0.2126 * r + 0.7152 * g + 0.0722 * b
def cr(a, b): x, y = sorted([lum(a), lum(b)], reverse=True); return (x + 0.05) / (y + 0.05)

STEPS = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 950]
def ramp(anchors):
    pts = sorted((s, to_oklch(h)) for s, h in anchors.items())
    out = {}
    for st in STEPS:
        if st in anchors: out[st] = anchors[st].upper(); continue
        lo = max((p for p in pts if p[0] < st), key=lambda p: p[0]); hi = min((p for p in pts if p[0] > st), key=lambda p: p[0])
        t = (st - lo[0]) / (hi[0] - lo[0])
        (L1, C1, H1), (L2, C2, H2) = lo[1], hi[1]
        dh = ((H2 - H1 + 180) % 360) - 180
        out[st] = from_oklch(L1 + (L2 - L1) * t, C1 + (C2 - C1) * t, (H1 + dh * t) % 360)
    return out

RAMPS = {
    "lilac":    ramp({50: "#FBF7FF", 100: "#F3EBFC", 200: "#E5DAF1", 300: "#CDBDDE", 500: "#8A7799", 600: "#5D4F6E", 800: "#2E1F3A", 900: "#1D1026", 950: "#120A18"}),
    "wine":     ramp({50: "#FFF1F6", 100: "#F7E1EB", 300: "#D9B9C9", 500: "#9A7088", 600: "#6B4560", 700: "#4E2843", 800: "#3A1B31", 900: "#2B1424", 950: "#1C0B16"}),
    "burgundy": ramp({50: "#FDF2F6", 100: "#F9E3EC", 200: "#F1BFD0", 300: "#E48AA6", 500: "#B24A6B", 700: "#7A2440", 800: "#5E1A31", 950: "#2A0B16"}),
    "violet":   ramp({50: "#F6F1FF", 100: "#EDE3FF", 300: "#B58CFF", 500: "#8B3DFF", 700: "#6D3AE8", 900: "#2E1470", 950: "#1B0B45"}),
    "green":    ramp({50: "#EEFBF3", 300: "#5BD08A", 700: "#1E7D46", 950: "#0B2A18"}),
    "amber":    ramp({50: "#FFF7E6", 300: "#F2B544", 700: "#8F5300", 950: "#2E1A00"}),
    "red":      ramp({50: "#FFF0EE", 300: "#FF7A6E", 700: "#B4232F", 950: "#3A0A0E"}),
}
R = RAMPS
LIGHT = {
    "background": R["lilac"][50], "surface": "#FFFFFF", "surface-sunken": R["lilac"][100], "surface-raised": "#FFFFFF",
    "border": R["lilac"][200], "border-strong": R["lilac"][500], "input": R["lilac"][500],
    "text": R["lilac"][900], "text-muted": R["lilac"][600],
    "primary": R["burgundy"][700], "primary-hover": R["burgundy"][800], "primary-fg": "#FFFFFF", "primary-soft": R["burgundy"][100], "primary-soft-fg": R["burgundy"][800],
    "accent": R["violet"][700], "accent-fg": "#FFFFFF", "accent-soft": R["violet"][100], "ring": R["violet"][700],
    "success": R["green"][700], "warning": R["amber"][700], "danger": R["red"][700], "danger-fg": "#FFFFFF",
}
DARK = {
    "background": R["wine"][950], "surface": R["wine"][900], "surface-sunken": "#14070F", "surface-raised": R["wine"][800],
    "border": R["wine"][700], "border-strong": R["wine"][500], "input": R["wine"][500],
    "text": R["wine"][50], "text-muted": R["wine"][300],
    "primary": R["burgundy"][300], "primary-hover": R["burgundy"][200], "primary-fg": R["wine"][950], "primary-soft": "#4A1A30", "primary-soft-fg": R["burgundy"][200],
    "accent": R["violet"][300], "accent-fg": R["wine"][950], "accent-soft": "#2E1A4A", "ring": R["violet"][300],
    "success": R["green"][300], "warning": R["amber"][300], "danger": R["red"][300], "danger-fg": R["wine"][950],
}
PERSONA = {"light": ["#0E8C79", "#3563D9", "#C8611F", "#7650E0", "#9C7406", "#C2307F"], "dark": ["#16A58F", "#4F7BF0", "#E2742E", "#9275F0", "#C29317", "#D9469A"]}

CHECKS = [  # (fg, bg, min, kind)
    ("text", "background", 4.5, "text"), ("text", "surface", 4.5, "text"), ("text", "surface-sunken", 4.5, "text"), ("text", "surface-raised", 4.5, "text"),
    ("text-muted", "background", 4.5, "text"), ("text-muted", "surface", 4.5, "text"), ("text-muted", "surface-sunken", 4.5, "text"),
    ("primary-fg", "primary", 4.5, "text"), ("primary-fg", "primary-hover", 4.5, "text"), ("primary-soft-fg", "primary-soft", 4.5, "text"),
    ("accent", "background", 4.5, "text"), ("accent", "surface", 4.5, "text"), ("accent-fg", "accent", 4.5, "text"),
    ("danger", "surface", 4.5, "text"), ("danger", "background", 4.5, "text"), ("success", "surface", 4.5, "text"), ("warning", "surface", 4.5, "text"),
    ("primary", "background", 3.0, "ui"), ("primary", "surface", 3.0, "ui"), ("ring", "background", 3.0, "ui"), ("ring", "surface", 3.0, "ui"),
    ("input", "surface", 3.0, "ui"), ("input", "background", 3.0, "ui"), ("border-strong", "surface", 3.0, "ui"),
]
def report(name, T):
    rows, ok = [], True
    for fg, bg, mn, kind in CHECKS:
        v = cr(T[fg], T[bg]); good = v >= mn; ok &= good
        rows.append((fg, bg, round(v, 2), mn, kind, good))
    for i, p in enumerate(PERSONA[name]):
        v = cr(p, T["surface"]); good = v >= 3; ok &= good
        rows.append((f"persona-{i + 1}", "surface", round(v, 2), 3.0, "ui", good))
    return rows, ok

if __name__ == "__main__":
    for k, r in RAMPS.items():
        print(f"{k:9s}", " ".join(f"{s}:{r[s]}" for s in STEPS))
    allok = True
    for name, T in (("light", LIGHT), ("dark", DARK)):
        rows, ok = report(name, T); allok &= ok
        bad = [r for r in rows if not r[5]]
        print(f"\n{name}: {'ALL PASS' if ok else 'FAILURES'} ({len(rows)} checks)")
        for r in bad: print("  FAIL", r)
        print("  min text:", min(r[2] for r in rows if r[4] == "text"), " min ui:", min(r[2] for r in rows if r[4] == "ui"))
    json.dump({"ramps": RAMPS, "light": LIGHT, "dark": DARK, "persona": PERSONA,
               "report": {n: report(n, T)[0] for n, T in (("light", LIGHT), ("dark", DARK))}}, open(sys.argv[1] if len(sys.argv) > 1 else "tokens.json", "w"), indent=1)
