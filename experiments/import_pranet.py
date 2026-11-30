"""Convert the PraNet data package into this project's layout.

PraNet README links: TrainDataset.zip (Kvasir-SEG 900 + CVC-ClinicDB 550 images, folders image/ and
masks/) and TestDataset.zip (CVC-300, CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB, Kvasir, each
with images/ and masks/). These are third-party copies of the original datasets: cite and follow the
terms of the original datasets (Kvasir-SEG, CVC-ClinicDB, CVC-ColonDB, ETIS-Larib, EndoScene).

python -m experiments.import_pranet --train-dir <...>/TrainDataset --test-dir <...>/TestDataset --root data/polyp

Result:
  <root>/pranet_train/{images,masks}   the 1450 training images
  <root>/{kvasir,clinicdb,colondb,etis,cvc300}/{images,masks}   the five test sets
"""
import argparse
import shutil
from pathlib import Path

TEST_MAP = {
    "CVC-300": "cvc300",
    "CVC-ClinicDB": "clinicdb",
    "CVC-ColonDB": "colondb",
    "ETIS-LaribPolypDB": "etis",
    "Kvasir": "kvasir",
}


def pick(base: Path, *names: str) -> Path:
    for n in names:
        if (base / n).is_dir():
            return base / n
    raise FileNotFoundError(f"none of {names} found in {base}")


def copy_pairs(src_img: Path, src_msk: Path, dst: Path) -> int:
    imgs = {p.stem: p for p in sorted(src_img.iterdir()) if p.is_file() and not p.name.startswith(".")}
    msks = {p.stem: p for p in sorted(src_msk.iterdir()) if p.is_file() and not p.name.startswith(".")}
    both = sorted(set(imgs) & set(msks))
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "masks").mkdir(parents=True, exist_ok=True)
    for s in both:
        shutil.copy2(imgs[s], dst / "images" / imgs[s].name)
        shutil.copy2(msks[s], dst / "masks" / msks[s].name)
    extra = (len(imgs) - len(both), len(msks) - len(both))
    if any(extra):
        print(f"  WARNING {dst.name}: images without mask={extra[0]}, masks without image={extra[1]}")
    return len(both)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True, help="folder TrainDataset (contains image/ and masks/)")
    ap.add_argument("--test-dir", required=True, help="folder TestDataset (contains the five test sets)")
    ap.add_argument("--root", default="data/polyp")
    a = ap.parse_args()
    root, tr, te = Path(a.root), Path(a.train_dir), Path(a.test_dir)
    n = copy_pairs(pick(tr, "image", "images"), pick(tr, "masks"), root / "pranet_train")
    print(f"pranet_train: {n} pairs")
    for src_name, name in TEST_MAP.items():
        d = te / src_name
        if not d.is_dir():
            print(f"missing test set {src_name}")
            continue
        n = copy_pairs(pick(d, "images", "image"), pick(d, "masks"), root / name)
        print(f"{name}: {n} pairs")


if __name__ == "__main__":
    main()
