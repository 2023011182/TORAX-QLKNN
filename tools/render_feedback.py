"""Render the paired per-frame differences as a standalone, script-free SVG."""
import csv
import math
from html import escape
from pathlib import Path
import argparse
from statistics import mean

from audit_experiment import LABELS
from verify import ROOT, require

# Solid circles, dashed squares and dotted triangles also separate the curves in print.
SERIES = {17: ("#126581", ""), 21: ("#b44c12", "10 5"), 23: ("#6446a0", "3 5")}
INK = "#112d40"
MUTED = "#435f73"


def differences(traces):
    values = {(int(mw), label, int(time)): float(val) for mw, label, time, val in traces}
    require(len(values) == 960, "Expected scores for 8 paths, 3 powers and 40 frames")
    return {p: {s: 1000 * (values[p, LABELS["point_single"], s] - values[p, LABELS["point_multi"], s])
                for s in range(2, 81, 2)} for p in SERIES}


def limits(values, default):
    """Retain the published axis when possible. Expand it for other computers."""
    low, high = min(values), max(values)
    require(math.isfinite(low) and math.isfinite(high), "Non-finite score")
    if low >= default[0] and high <= default[-1]:
        return default
    low, high = min(low, 0.), max(high, 0.)
    interval = (high - low) / 5.
    step = 10. ** math.floor(math.log10(interval))
    spacing = next(s * step for s in (1, 2, 2.5, 5, 10, 20) if s * step >= interval)
    return [i * spacing for i in range(math.floor(low/spacing), math.ceil(high/spacing)+1)]


def render(traces):
    y = differences(traces)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="524" viewBox="0 0 1280 524" '
           'role="img" aria-labelledby="title desc">',
           '<title id="title">Effect of one state feedback on the 80-second rollout</title>',
           '<desc id="desc">Paired score differences at three test powers. '
           'Positive values favor multi-step training. Each panel uses its own scale.</desc>',
           '<rect width="1280" height="524" fill="#fff"/>',
           '<g font-family="Arial, Helvetica, Liberation Sans, sans-serif">']

    def label(x, v, s, size=18, anchor="start", color=MUTED, weight=400):
        svg.append(f'<text x="{x:.2f}" y="{v:.2f}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{escape(str(s))}</text>')

    def stroke(points, color, width, dash=""):
        at = " ".join(f"{a:.2f},{b:.2f}" for a, b in points)
        style = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<polyline points="{at}" fill="none" stroke="{color}" stroke-width="{width}" '
                   f'stroke-linejoin="round" stroke-linecap="round"{style}/>')

    def marker(x, v, p):
        style = f'stroke="{SERIES[p][0]}" stroke-width="2.4" fill="white"'
        if p == 17:
            svg.append(f'<circle cx="{x:.2f}" cy="{v:.2f}" r="4.6" {style}/>')
        elif p == 21:
            svg.append(f'<rect x="{x-4:.2f}" y="{v-4:.2f}" width="8" height="8" {style}/>')
        else:
            svg.append(f'<path d="M{x:.2f},{v-5.2:.2f} l5,9 h-10 Z" {style}/>')

    label(38, 45, "When does multi-step training help?", 32, color=INK, weight=700)
    label(38, 80, "Pointwise-tuned networks   /   Single-step score minus multi-step score  (×10⁻³)", 20)
    for i, (p, (color, style)) in enumerate(SERIES.items()):
        x = 835 + i*142
        stroke([(x, 45), (x+43, 45)], color, 3.2, style)
        marker(x+21, 45, p)
        label(x+53, 51, f"{p} MW", 19, color=INK, weight=600)
    stroke([(38, 105), (1242, 105)], "#d4dee5", 1.5)

    def panel(left, right, start, end, xticks, yticks, name, stride):
        steps = range(start, end+1, 2)
        yticks = limits([y[p][i] for p in SERIES for i in steps], yticks)
        avg = mean(y[p][i] for p in SERIES for i in steps)
        label(left, 146, name, 22, color=INK, weight=700)
        label(right, 146, f"Mean {avg:+.4f}".replace("-", "−"), 20, "end", INK, 600)

        def xpos(t):
            return left + (right-left) * (t-start)/(end-start)

        def ypos(z):
            return 419 - 237 * (z-yticks[0])/(yticks[-1]-yticks[0])

        for z in yticks:
            pos = ypos(z)
            stroke([(left, pos), (right, pos)], "#8297a8" if z == 0 else "#e1e8ed", 1.8 if z == 0 else 1.1)
            label(left-14, pos+6, f"{z:g}".replace("-", "−"), 17, "end")
        for t in xticks:
            label(xpos(t), 448, f"{t}", 17, "middle")
        for p, (color, style) in SERIES.items():
            pts = [(xpos(t), ypos(y[p][t])) for t in steps]
            require(all(181 <= v <= 420 for _, v in pts), "Regenerated scores need new axis limits")
            stroke(pts, color, 3, style)
            for j, (x, v) in enumerate(pts):
                if j % stride == 0 or j == len(pts)-1:
                    marker(x, v, p)
        label((left+right)/2, 476, "Simulation time (s)", 18, "middle")

    panel(81, 554, 2, 20, [2, 6, 10, 14, 18, 20], [0, 2, 4, 6, 8], "First 20 seconds", 1)
    panel(664, 1237, 22, 80, [22, 30, 40, 50, 60, 70, 80], [-.6, -.4, -.2, 0, .2, .4],
          "Remaining 60 seconds", 3)
    label(640, 510, "Positive values favor multi-step training. Each panel uses its own vertical scale.",
          17, "middle")
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="per_frame.csv from tools/reproduce.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        require(next(rows) == ["power_mw", "path", "time_s", "score"], "Unexpected CSV")
        figure = render(rows)
    require(not args.output.resolve().is_relative_to(ROOT / "coursework"), "Do not write into the archive")
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(figure)
