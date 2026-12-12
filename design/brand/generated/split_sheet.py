"""Split a generated contact sheet into panels at its dark gutters and save WebP crops.

python3 split_sheet.py <sheet.png> <cols> <rows> <out_prefix> [max_w]   (EVEN=1 skips gutter detection)
Gutters are found as runs of near-black columns/rows; if none are found the sheet is cut evenly.
"""
import os
import sys
from PIL import Image, ImageStat

def runs(values, thresh):
    dark = [v < thresh for v in values]
    out, start = [], None
    for i, d in enumerate(dark + [False]):
        if d and start is None:
            start = i
        elif not d and start is not None:
            out.append((start, i)); start = None
    return out

def cuts(im, axis, n):
    w, h = im.size
    g = im.convert('L')
    length = w if axis == 0 else h
    vals = []
    for i in range(length):
        box = (i, 0, i + 1, h) if axis == 0 else (0, i, w, i + 1)
        vals.append(ImageStat.Stat(g.crop(box)).mean[0])
    if os.environ.get('EVEN'):
        step = length / n
        return [(round(i * step), round((i + 1) * step)) for i in range(n)]
    gut = [r for r in runs(vals, 14) if 2 <= r[1] - r[0] <= length * 0.06 and r[0] > length * 0.05 and r[1] < length * 0.95]
    if len(gut) >= n - 1:
        gut = sorted(gut, key=lambda r: r[1] - r[0], reverse=True)[: n - 1]
        gut.sort()
        edges, prev = [], 0
        for a, b in gut:
            edges.append((prev, a)); prev = b
        edges.append((prev, length))
        return edges
    step = length / n
    return [(round(i * step), round((i + 1) * step)) for i in range(n)]

def trim(im, pad=6):
    """Drop dark borders the model may leave around a panel."""
    w, h = im.size
    return im.crop((pad, pad, w - pad, h - pad))

if __name__ == '__main__':
    src, cols, rows, prefix = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    max_w = int(sys.argv[5]) if len(sys.argv) > 5 else 720
    im = Image.open(src).convert('RGB')
    xs, ys = cuts(im, 0, cols), cuts(im, 1, rows)
    k = 0
    for (y0, y1) in ys:
        for (x0, x1) in xs:
            k += 1
            p = trim(im.crop((x0, y0, x1, y1)))
            if p.width > max_w:
                p = p.resize((max_w, round(p.height * max_w / p.width)), Image.LANCZOS)
            p.save(f'{prefix}-{k}.webp', 'WEBP', quality=80, method=6)
            print(f'{prefix}-{k}.webp', p.size)
