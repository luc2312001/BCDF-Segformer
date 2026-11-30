"""Inspect the polyp datasets under <root>/<dataset>/{images,masks} (assignment Step 1).

python -m experiments.check_data --root data/polyp

Reports per dataset: image/mask counts, stems without a partner, image sizes, mask pixel values,
foreground fraction. Then looks for duplicates inside each dataset and across datasets, by exact
file hash and by an 16x16 average hash (near-duplicates). Cross-dataset duplicates between a
train set and an unseen test set are leakage and must be removed before reporting results.
"""
import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import IMG_EXT

DATASETS = ["pranet_train", "kvasir", "clinicdb", "colondb", "etis", "cvc300"]


def files(folder: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMG_EXT} if folder.exists() else {}


def ahash(img: Image.Image, n: int = 16) -> str:
    g = np.asarray(img.convert("L").resize((n, n), Image.BILINEAR), dtype=np.float32)
    return "".join("1" if v else "0" for v in (g > g.mean()).flatten())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/polyp")
    ap.add_argument("--no-hash", action="store_true", help="skip duplicate search")
    a = ap.parse_args()
    root = Path(a.root)
    exact, near = defaultdict(list), defaultdict(list)
    for ds in DATASETS:
        imgs, msks = files(root / ds / "images"), files(root / ds / "masks")
        if not imgs:
            print(f"[{ds}] missing: expected {root / ds / 'images'}")
            continue
        no_mask = sorted(set(imgs) - set(msks))
        no_img = sorted(set(msks) - set(imgs))
        sizes, fg, vals = Counter(), [], Counter()
        for stem in sorted(set(imgs) & set(msks)):
            im, mk = Image.open(imgs[stem]), Image.open(msks[stem]).convert("L")
            sizes[im.size] += 1
            arr = np.asarray(mk)
            fg.append((arr > 127).mean())
            vals.update(np.unique(arr).tolist()[:4])
            if not a.no_hash:
                exact[hashlib.md5(imgs[stem].read_bytes()).hexdigest()].append(f"{ds}/{stem}")
                near[ahash(im)].append(f"{ds}/{stem}")
        empty = sum(1 for f in fg if f == 0)
        print(f"[{ds}] images={len(imgs)} masks={len(msks)} paired={len(fg)} "
              f"no_mask={len(no_mask)} no_image={len(no_img)}")
        print(f"    sizes (top3): {sizes.most_common(3)}")
        print(f"    mask foreground fraction: mean={np.mean(fg):.3f} min={np.min(fg):.3f} max={np.max(fg):.3f}; "
              f"empty masks={empty}; distinct mask values seen: {sorted(vals)[:6]}")
        if no_mask[:3] or no_img[:3]:
            print(f"    unpaired examples: {no_mask[:3]} / {no_img[:3]}")
    if a.no_hash:
        return
    for title, table in (("exact duplicates", exact), ("near duplicates (aHash)", near)):
        groups = [g for g in table.values() if len(g) > 1]
        cross = [g for g in groups if len({x.split("/")[0] for x in g}) > 1]
        print(f"\n{title}: {len(groups)} groups, {len(cross)} across datasets")
        for g in cross[:10]:
            print("   ", g)


if __name__ == "__main__":
    main()
