"""Train one configuration.

python -m experiments.train --data experiments/configs/data_polyp.yaml \
    --model experiments/configs/models/e5_full.yaml --seed 0
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .build import Criterion, build_model, seg_logits
from .dataset import SegFolderDataset, read_split
from .metrics import ConfusionMatrix


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cfg(data_path, model_path):
    data, model = yaml.safe_load(open(data_path)), yaml.safe_load(open(model_path))
    return {**data, **model}


def make_loader(cfg, split_file, train, workers):
    d = cfg["data"]
    ds = SegFolderDataset(
        d["root"], read_split(split_file), tuple(d["size"]), d["mask_mode"], d["ignore_index"], train
    )
    bs = cfg["train"]["batch_size"] if train else cfg["train"].get("eval_batch_size", 1)
    return DataLoader(ds, bs, shuffle=train, num_workers=workers, drop_last=train)


@torch.no_grad()
def validate(model, loader, device, num_classes, ignore):
    model.eval()
    cm = ConfusionMatrix(num_classes, ignore)
    for x, y in loader:
        pred = seg_logits(model(x.to(device))).argmax(1)
        cm.update(pred, y)
    return cm.scores()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (smoke tests)")
    ap.add_argument("--epochs", type=int, default=None, help="override config")
    a = ap.parse_args()

    cfg = load_cfg(a.data, a.model)
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    set_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, t = cfg["data"], cfg["train"]
    out = Path(a.out or f"runs/{cfg['name']}_s{a.seed}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "seed": a.seed}))

    sp = Path(d["splits"])
    workers = t.get("num_workers", 2)
    tl = make_loader(cfg, sp / "train.txt", True, workers)
    vl = make_loader(cfg, sp / "val.txt", False, workers)

    model = build_model(cfg, d["num_classes"], pretrained=not a.no_pretrained).to(device)
    has_boundary = cfg["model"]["kind"] == "bcdf" and cfg["model"].get("boundary_mode", "full") != "none"
    crit = Criterion(cfg.get("loss", {}), d["ignore_index"], has_boundary).to(device)

    pre = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    new = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [{"params": pre, "lr": t["lr_pretrained"]}, {"params": new, "lr": t["lr_new"]}],
        weight_decay=t["weight_decay"],
    )
    total = t["epochs"] * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 - min(s, total - 1) / total) ** t["poly_power"])
    use_amp = bool(t.get("amp", True)) and device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best, log = -1.0, []
    for ep in range(t["epochs"]):
        model.train()
        t0, run = time.time(), 0.0
        for x, y in tqdm(tl, desc=f"epoch {ep}", leave=False):
            x, y = x.to(device), y.to(device)
            with torch.autocast(device, enabled=use_amp):
                o = model(x)
            o = tuple(v.float() for v in o) if isinstance(o, tuple) else o.float()
            loss = crit(o, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        sc = validate(model, vl, device, d["num_classes"], d["ignore_index"])
        rec = {"epoch": ep, "loss": run / max(1, len(tl)), "val_miou": sc["miou"], "val_mdice": sc["mdice"], "sec": round(time.time() - t0, 1)}
        log.append(rec)
        print(rec, flush=True)
        if sc["miou"] > best:  # checkpoint selected on validation only
            best = sc["miou"]
            torch.save(model.state_dict(), out / "best.pt")
        (out / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
