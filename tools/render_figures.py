"""Render the eleven archived vector figures from numeric inputs, outside the archive."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

from verify import ROOT, require, verify_manifest

EX = ROOT / "coursework/qlk_experiments"


def pdf_content(path):
    return re.sub(rb"/CreationDate\s*\(D:[^)]*\)", b"/CreationDate (omitted)", path.read_bytes())


def render(out, font=None):
    require(not sys.flags.optimize, "Run without -O so that the original layout checks are active")
    verify_manifest()
    out = out.resolve()
    require(not out.is_relative_to(ROOT / "coursework") and not out.exists(),
            "Choose a new output folder outside coursework")
    os.environ.setdefault("MPLBACKEND", "Agg")
    from matplotlib import font_manager
    if font:
        font_manager.fontManager.addfont(str(font.resolve(strict=True)))
    try:
        font_manager.findfont("WenQuanYi Zen Hei", fallback_to_default=False)
    except ValueError as e:
        raise SystemExit("Install fonts-wqy-zenhei or pass --font /path/to/wqy-zenhei.ttc") from e
    source = EX / "src/article_figures_print.py"
    spec = importlib.util.spec_from_file_location("archived_figures", source)
    plots = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plots)
    out.mkdir(parents=True)
    plots.F = out
    plots.manifest = {}
    plots.show22()
    doc = plots.obj(plots.M / "trajectory_metrics.json")
    require(len(doc["results"]) == 24, "Expected all 24 primary test records")
    plots.quality()
    plots.mainplots(doc)
    plots.valplot()
    plots.signal_figure()
    plots.traces(doc)
    plots.profileplots(doc)
    reference = EX / "figures_print"
    expected = plots.obj(reference / "figure_manifest.json")
    require(set(plots.manifest) == set(expected) and len(expected) == 11, "Figure set differs")
    comparison = {}
    for name, row in plots.manifest.items():
        for key in ("sources", "producer", "alt"):
            require(row[key] == expected[name][key], f"Different {key} for {name}")
        pdf = name + ".pdf"
        comparison[name] = pdf_content(out / pdf) == pdf_content(reference / pdf)
    for name, payload in (("figure_manifest", plots.manifest), ("same_pdf_except_date", comparison)):
        (out / (name + ".json")).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    print(f"OK  11 figures and all input digests. {sum(comparison.values())}/11 PDFs match except creation date.")
    if not all(comparison.values()):
        print("Renderer differences detected. Review same_pdf_except_date.json and compare the PDFs visually.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced/figures"))
    parser.add_argument("--font", type=Path, help="Path to wqy-zenhei.ttc, if not installed")
    args = parser.parse_args()
    render(args.output, args.font)
