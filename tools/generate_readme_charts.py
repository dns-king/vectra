"""Regenerate static README figures from RESULTS.md or --raw-root PATH."""
import argparse
import json
from pathlib import Path
from statistics import median
from xml.etree.ElementTree import Element, SubElement, indent, ElementTree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"
INK, BLUE, GREEN, GOLD = "#132d46", "#2761b0", "#00766b", "#a55209"


def table(heading):
    section = (ROOT / "RESULTS.md").read_text(encoding="utf8").split(heading + "\n", 1)[1]
    lines = section.split("\n| ", 1)[1].split("\n\n", 1)[0].splitlines()
    return [[s.strip() for s in line.strip("| ").split("|")] for line in lines[2:]]


def load(root):
    throughput = [row[2:5] for row in table("## Experimental transformer backends and selective Q8_0")]
    batching = [row[1:] for row in table("## MiniLM")]
    placement = [row[1:3] for row in table("### E5 placement repeat with hardware telemetry")]
    if root:
        def rate(path):
            return json.loads(path.read_text(encoding="utf-8-sig"))["documents_per_second"]

        runs = root / "minilm-balanced-1"
        names = ["candle", "controlled-f32", "controlled-q8-contraction"]
        measured = [[f"{median(rate(runs / f'block{i}-{group}-b{b}-{name}.jsonl') for i in range(1, 4)):.2f}"
                     for name in names] for group in ("short", "long") for b in (1, 4)]
        study = (root / "benchmark-study.jsonl").read_text(encoding="utf-8-sig")
        batches = [[f"{row[k]:.2f}" for k in ("documents_per_second", "p95_ms")]
                   for row in map(json.loads, study.splitlines())]
        runs = root / "placement-telemetry-1"
        blocks = [[f"{rate(runs / f'block{i}-{name}.jsonl'):.3f}" for name in ("unrestricted", "p_only")]
                  for i in range(1, 5)]
        if (measured, batches, blocks) != (throughput, batching, placement):
            raise ValueError("Raw results differ from published tables")
    return throughput, batching, placement


def figure(filename, title, subtitle, labels, columns, colors):
    height = 121 + 39 * len(labels)
    svg = Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 720 {height}",
                  width="720", height=str(height), role="img")
    SubElement(svg, "title").text = title
    SubElement(svg, "rect", width="720", height=str(height), fill="#f5f8fc", rx="12")

    def label(x, y, value, size=17, bold=False, anchor="start"):
        SubElement(svg, "text", x=str(x), y=str(y), fill=INK, **{
            "font-family": "Arial, sans-serif", "font-size": str(size),
            "font-weight": "bold" if bold else "normal", "text-anchor": anchor}).text = value

    label(20, 32, title, 23, True)
    label(20, 58, subtitle)
    for i, name in enumerate(labels):
        label(20, 125 + i * 39, name, bold=True)
    for x, (header, limit, values, color) in zip((176, 448), columns, strict=True):
        label(x, 92, header, 17, True)
        for i, value in enumerate(values):
            y = 110 + i * 39
            if not 0 <= float(value) <= limit:
                raise ValueError(value)
            for width, fill in [(182, "#dfe7f0"), (182 * float(value) / limit, color or colors[i])]:
                SubElement(svg, "rect", x=str(x), y=str(y), width=f"{width:.2f}",
                           height="18", rx="3", fill=fill)
            label(x + 251, y + 15, value, anchor="end")
    indent(svg)
    ElementTree(svg).write(OUT / (filename + ".svg"), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path)
    rates, batches, blocks = load(parser.parse_args().raw_root)
    OUT.mkdir(exist_ok=True)
    figure("throughput", "MiniLM   /   Median documents per second",
           "Core i5-12450H   ·   P cores   ·   Three blocks   ·   Independent scales",
           [f"{b}   {name}" for b in ("B1", "B4") for name in ("Candle F32", "Control F32", "FFN Q8_0")],
           [("11–14 tokens   /   0–250", 250, rates[0] + rates[1], None),
            ("170–256 tokens   /   0–10", 10, rates[2] + rates[3], None)], [BLUE, GREEN, GOLD] * 2)
    figure("batching", "MiniLM   /   Throughput and tail latency",
           "Candle F32   ·   11–14 tokens   ·   Three trials of 160 documents",
           [f"Batch {b}" for b in (1, 2, 4, 8)],
           [("Documents/s   /   0–110", 110, [r[0] for r in batches], BLUE),
            ("P95 batch ms   /   0–80", 80, [r[1] for r in batches], "#755095")], [])
    figure("placement", "Multilingual E5   /   CPU placement",
           "Core i5-12450H   ·   Passage role   ·   Batch 4   ·   Both scales 0–11 docs/s",
           [f"Block {i}" for i in range(1, 5)],
           [("Unrestricted", 11, [r[0] for r in blocks], "#536b82"),
            ("P cores only", 11, [r[1] for r in blocks], BLUE)], [])


if __name__ == "__main__":
    main()
