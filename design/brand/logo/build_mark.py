# OmniRecord mark: a solid disc (the recording light, and the O of Omni) cut once by a straight,
# off-centre gap (the edit), trimming a sliver off the right side.
# Usage: python3 build_mark.py  (writes mark-*.svg, favicon.svg and a preview board.svg into the current folder;
# move favicon.svg to ../favicon/ and delete board.svg afterwards).
import math
def pieces(r=50.0, cx=50.0, cy=50.0, alpha=112.0, d=0.39, gap=0.10):
    a = math.radians(alpha)
    t = (math.cos(a), math.sin(a))          # cut direction (down-left in screen space)
    n = (t[1], -t[0])                       # normal, points right-down
    c0 = d * r; h = gap * r / 2
    def chord(c):
        k = math.sqrt(r * r - c * c)
        p = (cx + c * n[0], cy + c * n[1])
        return (p[0] + k * t[0], p[1] + k * t[1]), (p[0] - k * t[0], p[1] - k * t[1])
    f = lambda v: f"{v:.3f}".rstrip("0").rstrip(".")
    (a1, a2), (b1, b2) = chord(c0 - h), chord(c0 + h)
    big    = f"M{f(a1[0])} {f(a1[1])}L{f(a2[0])} {f(a2[1])}A{f(r)} {f(r)} 0 1 0 {f(a1[0])} {f(a1[1])}Z"
    sliver = f"M{f(b1[0])} {f(b1[1])}L{f(b2[0])} {f(b2[1])}A{f(r)} {f(r)} 0 0 1 {f(b1[0])} {f(b1[1])}Z"
    return big + sliver
GRAD = ('<defs><linearGradient id="g" x1="10" y1="8" x2="92" y2="94" gradientUnits="userSpaceOnUse">'
        '<stop offset="0" stop-color="#3C5FCB"/><stop offset=".4" stop-color="#943498"/>'
        '<stop offset=".72" stop-color="#DA677A"/><stop offset="1" stop-color="#FA9452"/></linearGradient></defs>')
def svg(fill, bg=None, gap=0.10, pad=0, defs=""):
    vb = f"{-pad} {-pad} {100+2*pad} {100+2*pad}"
    rect = f'<rect x="{-pad}" y="{-pad}" width="{100+2*pad}" height="{100+2*pad}" fill="{bg}"/>' if bg else ""
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}">{defs}{rect}<path fill="{fill}" fill-rule="evenodd" d="{pieces(gap=gap)}"/></svg>'
files = {
  "mark-white.svg":    svg("#FFFFFF"),
  "mark-violet.svg":   svg("#8B3DFF"),
  "mark-ink.svg":      svg("#0E0B1A"),
  "mark-gradient.svg": svg("url(#g)", defs=GRAD),
  "favicon.svg":       svg("url(#g)", gap=0.16, defs=GRAD),
}
for name, s in files.items(): open(name, "w").write(s)
# preview board: 4 tiles + favicon sizes
tiles = [("#0E0B1A","#FFFFFF"),("#0E0B1A","url(#g)"),("#FBF8FF","#0E0B1A"),("#8B3DFF","#FFFFFF")]
body = GRAD
for i,(bg,fg) in enumerate(tiles):
    x = i*260
    body += f'<rect x="{x}" y="0" width="250" height="250" rx="18" fill="{bg}"/>'
    body += f'<g transform="translate({x+55} 55) scale(1.4)"><path fill="{fg}" d="{pieces()}"/></g>'
open("board.svg","w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1030 250" width="1030" height="250">{body}</svg>')
