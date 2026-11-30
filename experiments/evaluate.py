"""Evaluate a finished run on every test split listed in the data config.

python -m experiments.evaluate --run runs/e5_full_s0
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from .build import build_model, seg_logits
from .dataset import SegFolderDataset, read_split
from .metrics import ConfusionMatrix, boundary_f


@torch.no_grad()
def evaluate_split(model, loader, device, num_classes, ignore):
    model.eval()
    cm, bf = ConfusionMatrix(num_classes, ignore), []
    for x, y in loader:
        pred = seg_logits(model(x.to(device))).argmax(1).cpu()
        cm.update(pred, y)
        for p, g in zip(pred.numpy(), y.numpy()):
            bf.append(boundary_f(p, g, tol=2, ignore=ignore))
    s = cm.scores()
    s["boundary_f"] = sum(bf) / max(1, len(bf))
    s["n_images"] = len(bf)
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
    res["efficiency"] = efficiency(model, tuple(d["size"]), device)
    print(res["efficiency"])
    (run / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
