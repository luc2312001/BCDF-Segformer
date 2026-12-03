import numpy as np
import torch
from scipy.ndimage import distance_transform_edt


class ConfusionMatrix:
    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.n = num_classes
        self.ignore = ignore_index
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.long)

    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        pred, gt = pred.flatten().cpu(), gt.flatten().cpu()
        keep = gt != self.ignore
        idx = gt[keep] * self.n + pred[keep]
        self.mat += torch.bincount(idx, minlength=self.n**2).reshape(self.n, self.n)

    def scores(self):
        tp = self.mat.diag().float()
        fp = self.mat.sum(0).float() - tp
        fn = self.mat.sum(1).float() - tp
        present = (tp + fn) > 0  # classes that occur in the ground truth
        iou = tp / (tp + fp + fn).clamp_min(1)
        dice = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
        return {
            "miou": iou[present].mean().item(),
            "mdice": dice[present].mean().item(),
            "pixel_acc": (tp.sum() / self.mat.sum().clamp_min(1)).item(),
            "iou_per_class": [round(v, 4) if p else None for v, p in zip(iou.tolist(), present.tolist())],
        }


def label_edges(lbl: np.ndarray, ignore: int = 255) -> np.ndarray:
    """Pixels whose 4-neighbourhood contains a different valid label."""
    edge = np.zeros(lbl.shape, dtype=bool)
    valid = lbl != ignore
    for ax in (0, 1):
        a = lbl.swapaxes(0, ax)
        v = valid.swapaxes(0, ax)
        diff = (a[1:] != a[:-1]) & v[1:] & v[:-1]
        e = np.zeros_like(a, dtype=bool)
        e[1:] |= diff
        e[:-1] |= diff
        edge |= e.swapaxes(0, ax)
    return edge


def boundary_f(pred: np.ndarray, gt: np.ndarray, tol: int = 2, ignore: int = 255) -> float:
    """Boundary F-score between label maps; edges match within `tol` pixels."""
    pe, ge = label_edges(pred, ignore), label_edges(gt, ignore)
    if pe.sum() == 0 and ge.sum() == 0:
        return 1.0
    if pe.sum() == 0 or ge.sum() == 0:
        return 0.0
    precision = (distance_transform_edt(~ge)[pe] <= tol).mean()
    recall = (distance_transform_edt(~pe)[ge] <= tol).mean()
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def hd95(pred_fg: np.ndarray, gt_fg: np.ndarray) -> float:
    """95th percentile Hausdorff distance in pixels between the boundaries of two binary masks.

    Distances from both boundaries to the other are pooled before the percentile (the usual convention).
    If exactly one mask is empty the distance is undefined and we use the image diagonal, the worst
    possible value; if both are empty it is 0.
    """
    p, g = pred_fg.astype(np.uint8), gt_fg.astype(np.uint8)
    pe, ge = label_edges(p), label_edges(g)
    if not pe.any() and not ge.any():
        return 0.0
    if not pe.any() or not ge.any():
        return float(np.hypot(*p.shape))
    d = np.concatenate([distance_transform_edt(~ge)[pe], distance_transform_edt(~pe)[ge]])
    return float(np.percentile(d, 95))
