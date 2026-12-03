"""Qualitative figure: input, ground truth and the prediction of several trained runs.

python -m experiments.make_figure --runs runs/e0_segformer_s0 runs/e1star_capacity_s0 runs/e5_full_s0 \
    --labels E0 "E1*" E5 --sets etis colondb cvc300 --out report/figures/qualitative.png

The images are NOT hand-picked. For every test set the last run is the model of interest and the
second-to-last is its control. Three images are shown per set, chosen by a fixed rule:
  gain    the image where the model of interest beats the control by the largest Dice margin,
  loss    the image where it falls behind the control by the largest Dice margin,
  random  one image drawn with a fixed seed.
Per-image Dice of every run is written next to the figure so that the choice can be checked.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from .build import build_model, seg_logits
from .dataset import SegFolderDataset, read_split


@torch.no_grad()
def predict_all(run, items, cfg, device):
    d = cfg["data"]
    model = build_model(cfg, d["num_classes"], pretrained=False).to(device)
    model.load_state_dict(torch.load(Path(run) / "best.pt", map_location=device))
    model.eval()
    ds = SegFolderDataset(d["root"], items, tuple(d["size"]), d["mask_mode"], d["ignore_index"])
    preds = []
    for i in range(len(ds)):
        x, _ = ds[i]
        preds.append(seg_logits(model(x[None].to(device))).argmax(1)[0].cpu().numpy().astype(bool))
    return ds, preds


def dice(p, g):
    return float((2 * (p & g).sum() + 1e-7) / (p.sum() + g.sum() + 1e-7))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["etis", "colondb", "cvc300"])
    ap.add_argument("--data-config", default=None, help="default: config.yaml of the first run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert len(a.runs) == len(a.labels) >= 2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = yaml.safe_load(open(a.data_config or Path(a.runs[0]) / "config.yaml"))
    cfgs = [yaml.safe_load(open(Path(r) / "config.yaml")) for r in a.runs]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split_files = cfg["data"]["test_splits"]
    rng = random.Random(a.seed)
    rows, record = [], {}
    for name in a.sets:
        key = next(k for k in split_files if k.startswith(name))
        items = read_split(split_files[key])
        per_run = []
        for r, c in zip(a.runs, cfgs):
            ds, preds = predict_all(r, items, c, device)
            per_run.append(preds)
            print(key, r, "done", flush=True)
        gts = [ds[i][1].numpy() == 1 for i in range(len(ds))]
        dices = np.array([[dice(p, g) for p, g in zip(preds, gts)] for preds in per_run])  # runs x images
        margin = dices[-1] - dices[-2]
        pick = {"gain": int(margin.argmax()), "loss": int(margin.argmin())}
        rest = [i for i in range(len(items)) if i not in pick.values()]  # random must differ from gain and loss
        pick["random"] = rng.choice(rest)
        record[key] = {"picked": {k: items[v] for k, v in pick.items()},
                       "dice": {lab: dices[j].round(4).tolist() for j, lab in enumerate(a.labels)},
                       "items": items}
        for kind, i in pick.items():
            rows.append((key, kind, items[i], ds, i, [p[i] for p in per_run], gts[i], dices[:, i]))

    ncol = 2 + len(a.runs)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(1.9 * ncol, 1.9 * len(rows)))
    heads = ["Image", "Ground truth"] + a.labels
    for r, (key, kind, item, ds, i, preds, gt, dv) in enumerate(rows):
        x = ds[i][0].numpy().transpose(1, 2, 0) * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        panels = [np.clip(x, 0, 1), gt] + preds
        for c, img in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap=None if c == 0 else "gray")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(heads[c], fontsize=8)
            if c >= 2:
                ax.set_xlabel(f"Dice {dv[c - 2] * 100:.1f}", fontsize=7, labelpad=1)
        axes[r, 0].set_ylabel(f"{key.split('_')[0]}\n{kind}", fontsize=7)
    plt.tight_layout(pad=0.3)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
