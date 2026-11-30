"""Create polyp split files under <root>/splits.

Train sets (kvasir, clinicdb) get a seeded train/val/seen-test split. Unseen sets (colondb, etis,
cvc300) are test only and never used for training, validation, or model selection.

Caveat: random split by image. CVC-ClinicDB frames come from video sequences, so neighbouring
frames can land in different splits. Replace with the PraNet split lists or a sequence-aware
split before reporting final numbers.

python -m experiments.make_splits --root data/polyp --seed 0
"""
import argparse
import random
from pathlib import Path

from .dataset import IMG_EXT

SEEN_TEST = {"kvasir": 100, "clinicdb": 62}
UNSEEN = ["colondb", "etis", "cvc300"]
VAL_FRACTION = 0.1


def stems(folder: Path) -> list[str]:
    return sorted(p.stem for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/polyp")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "splits"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    train, val = [], []
    for ds, n_test in SEEN_TEST.items():
        if not (root / ds / "images").exists():
            print(f"skip {ds}: {root / ds / 'images'} missing")
            continue
        s = stems(root / ds / "images")
        rng.shuffle(s)
        n_test = min(n_test, len(s) // 5)  # keeps tiny debug datasets usable
        test, rest = s[:n_test], s[n_test:]
        n_val = max(1, int(len(rest) * VAL_FRACTION))
        val += [f"{ds}/{x}" for x in rest[:n_val]]
        train += [f"{ds}/{x}" for x in rest[n_val:]]
        (out / f"test_{ds}.txt").write_text("\n".join(f"{ds}/{x}" for x in test) + "\n")
    (out / "train.txt").write_text("\n".join(train) + "\n")
    (out / "val.txt").write_text("\n".join(val) + "\n")
    for ds in UNSEEN:
        if (root / ds / "images").exists():
            (out / f"test_{ds}.txt").write_text("\n".join(f"{ds}/{x}" for x in stems(root / ds / "images")) + "\n")
        else:
            print(f"skip {ds}: missing")
    print(f"train={len(train)} val={len(val)}")


if __name__ == "__main__":
    main()
