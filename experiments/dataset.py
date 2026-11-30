import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def find_file(folder: Path, stem: str) -> Path:
    for ext in IMG_EXT:
        p = folder / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"{stem} not found in {folder}")


def read_split(path) -> list[str]:
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]


class SegFolderDataset(Dataset):
    """Folder dataset: <root>/<dataset>/images/<stem>.* and <root>/<dataset>/masks/<stem>.*

    Split files list items as '<dataset>/<stem>'.
    mask_mode:
      'binary': mask pixels > 127 are class 1, others class 0 (e.g. polyp masks)
      'index' : mask pixel values are class ids; ignore_index marks pixels to skip
                (e.g. Cityscapes *_labelTrainIds.png)
    size is (H, W). Training augmentation: horizontal flip and random scale + crop/pad.
    """

    def __init__(self, root, items, size, mask_mode="binary", ignore_index=255, train=False):
        self.root = Path(root)
        self.items = items
        self.h, self.w = size
        self.mask_mode = mask_mode
        self.ignore = ignore_index
        self.train = train

    def __len__(self):
        return len(self.items)

    def _load(self, i):
        ds, stem = self.items[i].split("/", 1)
        img = Image.open(find_file(self.root / ds / "images", stem)).convert("RGB")
        msk = Image.open(find_file(self.root / ds / "masks", stem)).convert("L")
        return img, msk

    def __getitem__(self, i):
        img, msk = self._load(i)
        scale = random.uniform(0.75, 1.25) if self.train else 1.0
        h, w = int(self.h * scale), int(self.w * scale)
        img = img.resize((w, h), Image.BILINEAR)
        msk = msk.resize((w, h), Image.NEAREST)
        img = np.asarray(img, dtype=np.float32) / 255.0
        m = np.asarray(msk)
        m = (m > 127).astype(np.int64) if self.mask_mode == "binary" else m.astype(np.int64)
        if self.train and random.random() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        img, m = self._fit(img, m)
        img = (img - MEAN) / STD
        return (
            torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
            torch.from_numpy(np.ascontiguousarray(m)),
        )

    def _fit(self, img, m):
        """Random crop (train) or centre crop, padding with zeros / ignore_index if too small."""
        h, w = m.shape
        if h < self.h or w < self.w:
            ph, pw = max(0, self.h - h), max(0, self.w - w)
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)))
            m = np.pad(m, ((0, ph), (0, pw)), constant_values=self.ignore)
            h, w = m.shape
        if self.train:
            y, x = random.randint(0, h - self.h), random.randint(0, w - self.w)
        else:
            y, x = (h - self.h) // 2, (w - self.w) // 2
        return img[y : y + self.h, x : x + self.w], m[y : y + self.h, x : x + self.w]
