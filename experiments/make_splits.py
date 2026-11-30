"""Create polyp split files under <root>/splits.

Two layouts are supported.

1. PraNet package (preferred; created by experiments.import_pranet): <root>/pranet_train holds the
   1450 PraNet training images (900 Kvasir-SEG + 550 CVC-ClinicDB). A seeded 10% of them is the
   validation set, the rest is the training set. The five PraNet test sets (kvasir, clinicdb,
   colondb, etis, cvc300) are test only: kvasir (100) and clinicdb (62) are the seen test sets,
   colondb, etis and cvc300 are unseen and are never used for training, validation, model
   selection, or hyperparameters.

2. Separate datasets: <root>/kvasir and <root>/clinicdb are split by seeded random image order.

Caveat for both: CVC-ClinicDB frames come from video sequences, and the file names carry no
sequence id, so neighbouring frames can fall into train, validation and the seen test set. The
validation score is therefore optimistic for ClinicDB, and the seen-test score is a within-source
score, not a measure of generalization. Only the unseen sets measure that.

python -m experiments.make_splits --root data/polyp --seed 0
"""
import argparse
import random
from pathlib import Path

from .dataset import IMG_EXT

TEST_SETS = ["kvasir", "clinicdb", "colondb", "etis", "cvc300"]
SEEN_TEST = {"kvasir": 100, "clinicdb": 62}  # only used by layout 2
VAL_FRACTION = 0.1


def stems(folder: Path) -> list[str]:
    return sorted(p.stem for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def write(path: Path, items: list[str]):
    path.write_text("\n".join(items) + "\n")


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

    if (root / "pranet_train" / "images").exists():
        s = stems(root / "pranet_train" / "images")
        rng.shuffle(s)
        n_val = max(1, int(len(s) * VAL_FRACTION))
        val = [f"pranet_train/{x}" for x in s[:n_val]]
        train = [f"pranet_train/{x}" for x in s[n_val:]]
        for ds in TEST_SETS:
            if (root / ds / "images").exists():
                write(out / f"test_{ds}.txt", [f"{ds}/{x}" for x in stems(root / ds / "images")])
            else:
                print(f"skip {ds}: missing")
    else:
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
            write(out / f"test_{ds}.txt", [f"{ds}/{x}" for x in test])
        for ds in TEST_SETS[2:]:
            if (root / ds / "images").exists():
                write(out / f"test_{ds}.txt", [f"{ds}/{x}" for x in stems(root / ds / "images")])
            else:
                print(f"skip {ds}: missing")
    write(out / "train.txt", train)
    write(out / "val.txt", val)
    print(f"train={len(train)} val={len(val)}")


if __name__ == "__main__":
    main()
