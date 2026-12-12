"""Диаграммы рассеяния в SVG. Масштаб одинаков по обеим осям."""
from math import ceil, floor, hypot, log10
from html import escape

COLORS = ("#1F659E", "#AE4814", "#078067", "#864B98", "#967000", "#424C67")
INK = "#172D40"


def draw(path, points, models, normalized=False, matrix=False):
    width = 520 * len(models)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="505" '
           f'viewBox="0 0 {width} 505"><rect width="100%" height="100%" fill="white"/>',
           f'<g font-family="Arial, sans-serif" fill="{INK}">']

    def label(x, y, text, size=18, anchor="middle", color=INK):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}">{escape(str(text))}</text>')

    def line(x, y, a, b, color, stroke=1, dash="none"):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{color}" '
                   f'stroke-width="{stroke}" stroke-dasharray="{dash}"/>')

    lo, hi, step = (-1, 1, 0.5) if normalized else (0, 100, 20)
    if matrix:
        coords = [0] + [v for point in points for v in point]
        coords.extend(v for _, model in models if model for n in model["neurons"]
                      for v in ((n["weight"] if normalized else n["endpoint"]) or ()))
        extent = max(coords) - min(coords)
        unit = 10 ** floor(log10(extent/7))
        step = next(s * unit for s in (1, 2, 5, 10) if s * unit >= extent/7)
        lo = floor((min(coords)-0.02*extent)/step)*step
        hi = ceil((max(coords)+0.02*extent)/step)*step
    for panel, (title, model) in enumerate(models):
        left = panel * 520 + 79
        top, side = 60, 380

        def xy(p):
            x, y = p
            return left + side * (x - lo) / (hi - lo), top + side * (hi - y) / (hi - lo)

        if title:
            label(left + side/2, 24, title, 23)
        xname, yname = ("x₁", "x₂") if matrix else ("Энергия", "Новизна")
        suffix = " / M" if normalized else ("" if matrix else ", баллы")
        label(left, 49, yname + suffix, 17, "start")
        label(left + side/2, 494, xname + suffix, 18)
        for i in range(round((hi - lo) / step) + 1):
            t = round(lo + step * i, 12)
            x, y = xy((t, t))
            color = "#7F93A0" if t == 0 else "#CFD9DE"
            line(x, top, x, top + side, color, 1.4)
            line(left, y, left + side, y, color, 1.4)
            tick = f"{t:g}".replace(".", ",").replace("-", "−")
            label(x, top + side + 23, tick)
            label(left - 10, y + 6, tick, 18, "end")
        radius = 4.7 if matrix else 6.7
        for i, point in enumerate(points):
            x, y = xy(point)
            color = COLORS[model["labels"][i]-1] if model else "#265578"
            svg.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}" stroke="white" '
                       f'stroke-width="1.4"><title>№ {i+1} ({point[0]:g}, {point[1]:g})</title></circle>')
        if not model:
            continue
        ox, oy = xy((0, 0))
        for n in model["neurons"]:
            j = n["neuron"]
            color = COLORS[j-1]
            end = n["weight"] if normalized else n["endpoint"]
            if end is None:
                continue
            x, y = xy(end)
            length = hypot(x-ox, y-oy)
            line(ox, oy, x, y, color, 2.8, "7 5" if not n["assigned"] else "none")
            if length:
                ux, uy = (x-ox)/length, (y-oy)/length
                a, b = x-10*ux, y-10*uy
                svg.append(f'<polygon points="{x},{y} {a+4*uy},{b-4*ux} '
                           f'{a-4*uy},{b+4*ux}" fill="{color}"/>')
            if not normalized:
                cx, cy = xy(n["centroid"])
                for c, s in (("white", 5), (INK, 2.6)):
                    line(cx-6, cy-6, cx+6, cy+6, c, s)
                    line(cx-6, cy+6, cx+6, cy-6, c, s)
            # Номер смещаем в свободное место рядом с концом вектора.
            offsets = [(17,-17), (-18,-17), (18,18), (-18,18), (0,-25), (25,0), (-25,0)]
            other = [xy(p) for p in points] + [(ox, oy)]
            def clearance(offset):
                u, v = x + offset[0], y + offset[1]
                return min(u-left, left+side-u, v-top, top+side-v,
                           min(hypot(u-i, v-k) for i, k in other))
            dx, dy = max(offsets, key=clearance)
            svg.append(f'<circle cx="{x+dx}" cy="{y+dy}" r="10.8" fill="white" fill-opacity="0.9"/>')
            label(x+dx, y+dy+6, j, 19, color=color)
    svg.append('</g></svg>')
    path.write_text("\n".join(svg), encoding="utf-8")


def charts(folder, raw, result):
    methods = result["methods"]
    panels = [("Классический WTA", methods["wta"]), ("WTA с утомляемостью", methods["fatigue"])]
    matrix = "variant" in result
    title = f"Вариант № {result['variant']}" if matrix else ""
    draw(folder / "points.svg", raw, [(title, None)], matrix=matrix)
    draw(folder / "normalized.svg", result["normalized_points"], panels, normalized=True, matrix=matrix)
    draw(folder / "scaled.svg", raw, panels, matrix=matrix)
