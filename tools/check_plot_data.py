"""Check the plotted paths against the numerical experiment in both TikZ galleries.

Tick marks provide the coordinate system. No reported number is inferred from
an image. Check the actual vertices, including lines split across TeX rows.
"""
import csv
import json
import re

import numpy as np

from audit_experiment import POWERS, audit_grid, data
from prepare_training import EXP, SOURCE
from verify import ROOT, require

EX = SOURCE / EXP
REFERENCE = SOURCE / "qlk_reference/deliverables"
PATHS = {"pre": "official", "loc": "point", "one": "point_single", "many": "point_multi"}
PAIR = r"\(([-0-9.]+),([-0-9.]+)\)"
TICK = re.compile(r"\\node\[tick,anchor=east\] at " + PAIR + r" \{(.+)\};")
AXIS = re.compile(r"\\draw\[axisline\] " + PAIR + " -- " + PAIR + ";")
LINE = re.compile(r"\\draw\[(\w+)curve[^\]]*\]\s*([^;]+);")
MARK = re.compile(r"\\symb([ABD])\{([\d.]+)\}\{([\d.]+)\}\{[\d.]+\}")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse(text, number):
    """Group curves by the axes that precede them in the manuscript source."""
    ticks, axes = [], []
    for row in text.splitlines():
        tick = TICK.fullmatch(row)
        if tick:
            number_text = tick[3].strip("$")
            log = re.fullmatch(r"10\^\{(-\d+)\}", number_text)
            value = 10.**int(log[1]) if log else float(number_text)
            ticks.append((value, float(tick[2])))
        line = AXIS.fullmatch(row)
        if line:
            x0, y0, x1, y1 = map(float, line.groups())
            if y0 == y1 and x1-x0 > 20:
                require(len(ticks) >= 2, f"Missing vertical scale in Figure {number}")
                axes.append((x0, x1, np.array(ticks), {}))
                ticks = []
        if number == 6 and axes:
            mark = MARK.fullmatch(row)
            if mark:
                axes[-1][3].setdefault(mark[1], []).append((float(mark[2]), float(mark[3])))
    # All other panels contain polylines. Read each multiline curve in its entirety.
    if number != 6:
        panels = [i.end() for i in AXIS.finditer(text) if float(i[3])-float(i[1]) > 20]
        require(len(panels) == len(axes), "Missing plot axes")
        for (_, _, _, curves), start, end in zip(axes, panels, panels[1:] + [len(text)]):
            for key, series in LINE.findall(text[start:end]):
                require(key not in curves, f"Duplicate {key} curve")
                curves[key] = np.array(re.findall(PAIR, series), dtype=float)
    return axes


def paper_xy(axis, limits, x, y, log=False):
    left, right, labels, _ = axis
    v, pos = labels.T
    if log:
        v, y = np.log10(v), np.log10(y)
    def linear(z, start, end, lo, hi):
        return lo + (np.asarray(z)-start) * (hi-lo) / (end-start)
    np.testing.assert_allclose(linear(v, v[0], v[-1], pos[0], pos[-1]), pos, atol=0.0002, rtol=0)
    return np.column_stack([linear(x, *limits, left, right), linear(y, v[0], v[-1], pos[0], pos[-1])])


def point_to_path(points, path):
    """Maximum distance of the supplied vertices to the nearest segment, in bp."""
    edge = np.diff(path, axis=0)
    d = points[:, None] - path[:-1]
    u = np.sum(d * edge, axis=-1) / np.maximum(np.sum(edge**2, axis=1), 1e-20)
    gap = d - np.clip(u, 0., 1.)[..., None]*edge
    return float(np.sqrt(np.min(np.sum(gap**2, axis=-1), axis=1).max()))


def difference(xy, shown, simplified):
    require(len(shown) >= 2 and np.isfinite(shown).all() and np.isfinite(xy).all(), "Missing or invalid curve")
    if simplified:
        # Long paths in the original Matplotlib vector output may have fewer
        # vertices. Compare the original data to that polyline in both directions.
        return max(point_to_path(xy, shown), point_to_path(shown, xy))
    require(xy.shape == shown.shape, "Unexpected number of vertices")
    return float(np.abs(xy-shown).max())


def source_curves(grid):
    """Return the values in plot units, in the original panel order."""
    reference, volumes, mask, _ = grid
    curves, rmse = {}, {}
    for power, figure in zip(POWERS, (13, 5, 14)):
        values = {"ref": reference[power]}
        for code, name in PATHS.items():
            with np.load(EX / f"metrics/profiles_{name}_{power}.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["reference"], values["ref"])
                values[code] = z["prediction"]
                rho = z["rho"]
            weights = volumes[power][1:, mask]
            weights = weights / weights.sum(axis=1, keepdims=True)
            error = (values[code]-values["ref"])[1:, mask]
            rmse[power, code] = np.sqrt((weights[..., None] * error**2).sum(axis=1)) / [1., 1., 1e19]
        curves[figure] = [((0., 1.), {k: (rho, v[step, :, i]/unit) for k, v in values.items()})
                          for i, unit in enumerate((1., 1., 1e19)) for step in (10, 20, 40)]

    times = np.arange(2, 81, 2)
    curves[12] = [((0., 81.), {k: (times, rmse[p, k][:, i]) for k in PATHS})
                  for i in range(3) for p in POWERS]
    curves[4] = [((0., 81.), {k: (times, (rmse[p, "one"][:, i] - rmse[p, "many"][:, i]) * factor)
                              for k, p in zip(("pre", "loc", "many"), POWERS)})
                 for i, factor in enumerate((1e3, 1e2, 1e3))]
    accepted = {k: data(REFERENCE / f"{p}MW/accepted_timesteps.json")
                for k, p in zip(("pre", "loc", "many"), (17, 20, 22))}
    curves[8] = [((0., 80.), {k: ([r["t"] for r in d], [100*r["maxdiff"][i] for r in d])
                              for k, d in accepted.items()}) for i in range(3)]
    local = read_csv(REFERENCE / "diagnostics/local_grid_22/matched.csv")
    refine = {}
    for code, key in zip(("pre", "loc", "many"), ("h2_h4", "h2_h8", "h4_h8")):
        keep = [v for v in local if v["pair"] == key]
        refine[code] = ([float(v["time_s"]) for v in keep], [float(v["Te_pct"]) for v in keep])
    curves[9] = [((18., 20.02), refine)]

    curves[11] = []
    vx = np.arange(0, 121, 20)
    for init in ("point", "official", "random"):
        y = {}
        for k, mode in (("one", "single"), ("many", "multi")):
            key = "valid_until_s" if init == "random" else "score"
            y[k] = np.array([data(EX / f"runs/{init}/val_{mode}_{v:03d}.json")[key] for v in vx])
        curves[11].append(((-6., 126.), {k: (vx, ys) for k, ys in y.items()}))
        if init != "random":
            curves[11].append(((-6., 126.), {"ref": (vx, (y["one"]-y["many"])*1e3)}))

    rows = read_csv(EX / "checks/fixed_gradient_diagnostic/all_windows.csv")
    require(len(rows) == 351 and all(r["accepted"] == "True" for r in rows), "Gradient records missing")
    curves[6] = []
    for init in ("official", "point", "random"):
        for key in ("trajectory_cos", "norm_ratio"):
            groups = {}
            for k, mw in zip("ABD", (18, 20, 22)):
                group = sorted((r for r in rows if r["root"] == init and int(r["power"]) == mw),
                               key=lambda r: float(r["start_s"]))
                x = [float(r["start_s"]) for r in group]
                np.testing.assert_array_equal(x, np.arange(0, 78, 2))
                y = np.array([float(r[key]) for r in group])
                groups[k] = (x, 1-y if key == "trajectory_cos" else y)
            curves[6].append(((-2., 78.), groups))
    return curves


def compare_figure(number, text, panels):
    axes = parse(text, number)
    require(len(axes) == len(panels), f"Missing panel in Figure {number}")
    distances, reduced, medians = [], [], []
    n = 0
    for index, (axis, (limits, series)) in enumerate(zip(axes, panels)):
        require(axis[3].keys() == series.keys(), f"Missing series in Figure {number}, panel {index+1}")
        if number == 6:
            values = np.concatenate([y for _, y in series.values()])
            medians.append(f"{np.median(1-values):.4f}" if index % 2 == 0 else f"{np.median(values):.3f}")
        for name, (x, y) in series.items():
            xy = paper_xy(axis, limits, x, y, log=(number == 6 and index % 2 == 0))
            actual = np.array(axis[3][name])
            simplified = number in (8, 9) and len(actual) < len(xy) and len(xy) > 128
            require(np.all(np.diff(actual[:, 0]) > 0), "Non-increasing plot coordinate")
            dist = difference(xy, actual, simplified)
            # Rendering limits in typographic points, unrelated to solver tolerances.
            require(dist <= (0.1 if simplified else 0.001),
                    f"Check Figure {number} panel {index+1}, series {name}: {dist:g} bp")
            (reduced if simplified else distances).append(dist)
            n += len(xy)
    if number == 6:
        printed = re.findall(r"(?:Median \$[ck]\$ =|中位数为) ([\d.]+)\};", text)
        require(printed == medians, "Wrong median labels in Figure 6")
    return dict(panels=len(axes), series=len(distances)+len(reduced), source_points=n, medians=len(medians),
                simplified_paths=len(reduced), max_vertex_delta_bp=max(distances, default=0.),
                max_simplified_delta_bp=max(reduced, default=0.))


def check(grid):
    inputs = source_curves(grid)
    result = {}
    for number, panels in sorted(inputs.items()):
        for language in ("en", "zh"):
            path, = (ROOT / "figures" / language).glob(f"{number:02d}_*.tex")
            result[f"{language}/{number}"] = compare_figure(number, path.read_text(encoding="utf-8"), panels)
        require(result[f"en/{number}"] == result[f"zh/{number}"], f"Gallery mismatch: {number}")
    return result


if __name__ == "__main__":
    print(json.dumps(check(audit_grid(SOURCE)), indent=2))
