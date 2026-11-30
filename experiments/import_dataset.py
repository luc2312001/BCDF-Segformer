"""Copy a downloaded polyp dataset into the layout used by this project.

python -m experiments.import_dataset --name clinicdb --images "<dir with originals>" \
    --masks "<dir with ground-truth masks>" [--mask-suffix _mask] [--root data/polyp]

Result: <root>/<name>/images/<stem>.png and <root>/<name>/masks/<stem>.png (RGB / single-channel).
Masks are matched to images by file stem after removing --mask-suffix. Unmatched files are listed
and skipped, never guessed. Run check_data afterwards.
"""
import argparse
from pathlib import Path

from PIL import Image

from .dataset import IMG_EXT


def stems(folder: Path, suffix: str = "") -> dict[str, Path]:
    out = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            s = p.stem[: -len(suffix)] if suffix and p.stem.endswith(suffix) else p.stem
            out[s] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, choices=["kvasir", "clinicdb", "colondb", "etis", "cvc300"])
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--mask-suffix", default="")
    ap.add_argument("--root", default="data/polyp")
    a = ap.parse_args()
    imgs, msks = stems(Path(a.images)), stems(Path(a.masks), a.mask_suffix)
    both = sorted(set(imgs) & set(msks))
    out_i, out_m = Path(a.root) / a.name / "images", Path(a.root) / a.name / "masks"
    out_i.mkdir(parents=True, exist_ok=True)
    out_m.mkdir(parents=True, exist_ok=True)
    for s in both:
        Image.open(imgs[s]).convert("RGB").save(out_i / f"{s}.png")
        Image.open(msks[s]).convert("L").save(out_m / f"{s}.png")
    print(f"{a.name}: copied {len(both)} pairs; images without mask: {len(set(imgs) - set(msks))}, "
          f"masks without image: {len(set(msks) - set(imgs))}")
    for label, miss in (("image", sorted(set(imgs) - set(msks))), ("mask", sorted(set(msks) - set(imgs)))):
        if miss:
            print(f"  unmatched {label} examples: {miss[:5]}")


if __name__ == "__main__":
    main()
