"""Audit numerical labels in both manuscript galleries. No LaTeX or Pickles required."""
import csv
import re

import numpy as np

from audit_experiment import POWERS, audit_grid, data
import check_plot_data
from compare_run import FIXED, extended
from prepare_training import EXP, SOURCE
from verify import ROOT, digest, require

PLOTS = ROOT / "figures"
EXPERIMENT = SOURCE / EXP
SOURCE_PLOTS = {4, 5, 6, 8, 9, 11, 12, 13, 14}


def crossings():
    """Use only scan lines with a detected crossing for all three models."""
    base = EXPERIMENT / "metrics"
    published = data(base / "crossings_three_main.json")
    path = base / "threshold_lines.csv"
    require(digest(path) == published["source"], "Changed threshold data")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = []
    for ch, total, count, *targets in published["summary"]:
        maps = [{(r["axis"], r["grid"]): r for r in rows if r["path"] == p and r["channel"] == ch}
                for p in published["paths"]]
        require(len(maps) == 3 and all(len(m) == total and m.keys() == maps[0].keys() for m in maps),
                "Mismatched threshold grids")
        ids = [key for key in maps[0] if all(m[key]["abs_error"] for m in maps)]
        require(len(ids) == count and all(len({m[k]["reference"] for m in maps}) == 1 for k in ids),
                "Incorrect common scan set")
        mean = [np.mean([abs(float(m[k]["prediction"]) - float(m[k]["reference"])) for k in ids])
                for m in maps]
        np.testing.assert_allclose(mean, targets, rtol=1e-12)
        values.append((ch.split("_")[1].upper(), count, mean))
    return values


def check_language(folder, bars, improvements, scans):
    figures = {int(p.name[:2]): p.read_text(encoding="utf-8") for p in folder.glob("[0-9][0-9]_*.tex")}
    require(set(figures) == set(range(1, 15)), f"Incomplete gallery in {folder.name}")
    # Nine final panels were adapted from original vector figures. Their source
    # hashes refer to the archived PDFs, not to a re-render on another machine.
    source_plots = {}
    for index in sorted(SOURCE_PLOTS):
        found = re.findall(r" ([a-zA-Z_0-9]+\.pdf) \| SHA256 ([a-f0-9]{64})", figures[index])
        require(len(found) == 1, f"Expected one PDF source in figure {index}")
        name, expected = found[0]
        require(digest(EXPERIMENT / "figures_print" / name) == expected, f"Source changed: {name}")
        source_plots[index] = name

    labels = re.findall(r"\\node\[font=\\figsmall\].*? \{([0-9.]+)\};", figures[3])
    require(labels == [f"{x:.4f}" for x in bars.flat], f"Wrong RMSE labels: {folder.name}")
    heights = re.findall(r"\\path\[fill=\w+\] \([0-9.]+,11\) rectangle \([0-9.]+,([0-9.]+)\);", figures[3])
    top = 11 + 97 * np.round(bars, 5) / np.array([[.7], [.7], [.3]])
    np.testing.assert_allclose(np.array(heights, float), top.ravel(), rtol=0, atol=5.1e-5)

    labels = re.findall(r"text=(?:blue|teal)\].*? \{\$([-0-9.]+)\$\};", figures[7])
    require(labels == [f"{v:.2f}" for v in improvements.flat], f"Wrong reductions: {folder.name}")
    x = re.findall(r"\\symb[AD]\{([0-9.]+)\}\{[0-9.]+\}\{2\.(?:25|67)\}", figures[7])
    np.testing.assert_allclose(np.array(x, float), 203 + 130 * np.round(improvements.ravel(), 2),
                               atol=5.1e-5, rtol=0)

    series = re.findall(r"\{(ITG|TEM|ETG)[ （(]*(\d+)", figures[10])
    require(series == [(channel, str(count)) for channel, count, _ in scans], "Incorrect scan counts")
    labels = re.findall(r"inner sep=0\.4bp\].*? \{([0-9.]+)\};", figures[10])
    values = [f"{v:.4f}" for _, _, means in scans for v in means]
    require(labels == values, f"Wrong threshold labels: {folder.name}")
    positions = re.findall(r"\\symb[ABD]\{[0-9.]+\}\{([0-9.]+)\}\{2\.45\}", figures[10])
    np.testing.assert_allclose(np.array(positions, float), 8 + 89 * np.array(values, float) / 1.5,
                               atol=5.1e-5, rtol=0)
    return source_plots


def check(grid):
    results = extended(EXPERIMENT, FIXED, grid)
    means = {key: np.mean([results[key, p] for p in POWERS], axis=0) for key in {k for k, _ in results}}
    bars = np.stack([means[k][:3] for k in ("official", "point", "point_single", "point_multi")], axis=-1)
    gains = np.stack([100 * (1 - means[k+"_multi"] / means[k+"_single"]) for k in ("official", "point")],
                     axis=-1)
    scans = crossings()
    en, zh = (check_language(PLOTS / lang, bars, gains, scans) for lang in ("en", "zh"))
    require(en == zh and len(set(en.values())) == 9, "Language editions use different sources")
    return {"languages": ["en", "zh"], "numerical_labels_per_language": 29,
            "schematics": [1, 2], "label_and_position_checks": [3, 7, 10], "vector_source_hashes_verified": en,
            "plotted_curves": check_plot_data.check(grid),
            "common_scans": {ch: n for ch, n, _ in scans}}


if __name__ == "__main__":
    import json
    print(json.dumps(check(audit_grid(SOURCE)), indent=2))
