"""Evaluate a finished run on every test split listed in the data config.

python -m experiments.evaluate --run runs/e5_full_s0
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .build import build_model, seg_logits
from .dataset import SegFolderDataset, read_split
from .metrics import ConfusionMatrix, boundary_f, hd95


@torch.no_grad()
def evaluate_split(model, loader, device, num_classes, ignore):
    model.eval()
    cm, bf, area, dice, fiou, hd = ConfusionMatrix(num_classes, ignore), [], [], [], [], []
    for x, y in loader:
        pred = seg_logits(model(x.to(device))).argmax(1).cpu()
        cm.update(pred, y)
        for p, g in zip(pred.numpy(), y.numpy()):
            bf.append(boundary_f(p, g, tol=2, ignore=ignore))
            if num_classes == 2:  # binary: foreground (class 1) Dice and ground-truth area per image
                gt, pr = g == 1, p == 1
                area.append(gt.mean())
                dice.append((2 * (gt & pr).sum() + 1e-7) / (gt.sum() + pr.sum() + 1e-7))
                fiou.append(((gt & pr).sum() + 1e-7) / ((gt | pr).sum() + 1e-7))
                hd.append(hd95(pr, gt))
    s = cm.scores()
    s["boundary_f"] = sum(bf) / max(1, len(bf))
    s["n_images"] = len(bf)
    if area:
        # Size groups are fixed in advance: terciles of the ground-truth foreground area within this
        # test set (small / medium / large), decided before looking at any final result.
        # Foreground (polyp) Dice / IoU averaged over images: the usual polyp-segmentation "mDice"/"mIoU".
        # `miou`/`mdice` above average the background and polyp classes over the whole split instead.
        s["fg_dice"], s["fg_iou"] = float(np.mean(dice)), float(np.mean(fiou))
        s["hd95"] = float(np.mean(hd))  # pixels at the evaluation resolution, lower is better
        a, d = np.array(area), np.array(dice)
        q1, q2 = np.quantile(a, [1 / 3, 2 / 3])
        groups = {"small": a <= q1, "medium": (a > q1) & (a <= q2), "large": a > q2}
        s["by_gt_area"] = {
            k: {"n": int(m.sum()), "dice": float(d[m].mean()) if m.any() else None} for k, m in groups.items()
        }
        s["area_tercile_cuts"] = [float(q1), float(q2)]
    return s


@torch.no_grad()
def efficiency(model, size, device, runs=30):
    """Batch 1, fp32, at the evaluation input size. Params in millions, latency in ms."""
    x = torch.randn(1, 3, *size, device=device)
    model.eval()
    for _ in range(5):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(runs):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    ms = (time.time() - t0) / runs * 1000
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    return {
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "latency_ms": round(ms, 2), "fps": round(1000 / ms, 2),
        "input": list(size), "batch": 1, "device": gpu,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--keep-efficiency", action="store_true",
                    help="keep the efficiency block already in results.json (use when re-evaluating off the T4)")
    a = ap.parse_args()
    run = Path(a.run)
    cfg = yaml.safe_load(open(run / "config.yaml"))
    d = cfg["data"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, d["num_classes"], pretrained=False).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    res = {}
    for name, split in d["test_splits"].items():
        ds = SegFolderDataset(d["root"], read_split(split), tuple(d["size"]), d["mask_mode"], d["ignore_index"])
        res[name] = evaluate_split(model, DataLoader(ds, 1, num_workers=0), device, d["num_classes"], d["ignore_index"])
        print(name, {k: v for k, v in res[name].items() if k != "iou_per_class"}, flush=True)
    old = json.loads((run / "results.json").read_text()) if (run / "results.json").exists() else {}
    res["efficiency"] = old["efficiency"] if a.keep_efficiency and "efficiency" in old else efficiency(model, tuple(d["size"]), device)
    print(res["efficiency"])
    (run / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
