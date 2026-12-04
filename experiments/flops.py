"""FLOPs of a run's model for one 352x352 image, counted with torch's FlopCounterMode.

python -m experiments.flops --runs runs/e0_segformer_s0 runs/e1star_capacity_s0 runs/e5_full_s0
Convolutions and matrix products are counted, a multiply-add as two operations.
"""
import argparse

import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode

from .build import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    for run in a.runs:
        cfg = yaml.safe_load(open(f"{run}/config.yaml"))
        d = cfg["data"]
        model = build_model(cfg, d["num_classes"], pretrained=False).eval()
        x = torch.randn(1, 3, *d["size"])
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x)
        print(f"{run}: {fc.get_total_flops() / 1e9:.2f} GFLOPs, input {tuple(d['size'])}")


if __name__ == "__main__":
    main()
