"""Collect runs/*/results.json into a table (mean +- std over seeds).

python -m experiments.aggregate --runs runs --metric miou
Seeds are grouped by run name '<config>_s<seed>'. A single seed prints no std (shown as n=1).
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def fmt(vals, scale=100):
    if len(vals) == 1:
        return f"{vals[0] * scale:.2f} (n=1)"
    return f"{statistics.mean(vals) * scale:.2f} +- {statistics.stdev(vals) * scale:.2f} (n={len(vals)})"


def value(result: dict, metric: str):
    if metric.startswith("dice_"):  # per size group, binary tasks only
        return (result.get("by_gt_area", {}).get(metric[5:]) or {}).get("dice")
    return result.get(metric)  # None when a run was evaluated by an older version: skipped in the table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--metric", default="miou", choices=["fg_dice", "fg_iou", "miou", "mdice", "boundary_f", "dice_small", "dice_medium", "dice_large", "pixel_acc", "hd95"])
    a = ap.parse_args()
    groups = defaultdict(list)
    for p in sorted(Path(a.runs).glob("*/results.json")):
        m = re.match(r"(.+)_s(\d+)$", p.parent.name)
        if m:
            groups[m.group(1)].append(json.loads(p.read_text()))
    if not groups:
        print("no results found")
        return
    splits = sorted({k for rs in groups.values() for r in rs for k in r if k != "efficiency"})
    scale = 1 if a.metric == "hd95" else 100
    print(f"metric: {a.metric} ({'pixels, lower is better' if scale == 1 else 'x100'})\n")
    print("| config | " + " | ".join(splits) + " | params (M) | latency (ms) |")
    print("|---|" + "---|" * (len(splits) + 2))
    for name, rs in groups.items():
        cells = []
        for s in splits:
            vals = [v for r in rs if s in r for v in [value(r[s], a.metric)] if v is not None]
            cells.append(fmt(vals, scale) if vals else "-")
        eff = rs[0]["efficiency"]
        print(f"| {name} | " + " | ".join(cells) + f" | {eff['params_M']} | {eff['latency_ms']} |")


if __name__ == "__main__":
    main()
