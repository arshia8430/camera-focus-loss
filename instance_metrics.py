"""Screen-space overlap for instance maps with shared scene IDs."""
import numpy as np


def instance_overlap(candidate, target):
    """Compare equally sized integer label maps from the same scene.

    Positive IDs identify objects, 0 is background, and -1 is void. Pixels
    marked void in either view are excluded from both masks. Every object
    visible in either view contributes equally to macro IoU and macro Dice.
    Frames with no measurable objects have undefined overlap.
    """
    candidate, target = np.asarray(candidate), np.asarray(target)
    if candidate.ndim != 2 or candidate.shape != target.shape or not candidate.size:
        raise ValueError("Expected two nonempty instance maps with the same (H, W) shape")
    if candidate.dtype.kind not in "iu" or target.dtype.kind not in "iu":
        raise TypeError("Instance maps must contain integer labels")
    if any((labels < -1).any() or (labels > np.iinfo(np.int64).max).any()
           for labels in (candidate, target)):
        raise ValueError("Instance IDs must be -1, 0, or positive signed 64-bit integers")

    valid = (candidate != -1) & (target != -1)
    left, right = candidate[valid].astype(np.int64), target[valid].astype(np.int64)
    ids, inverse = np.unique(np.concatenate((left, right)), return_inverse=True)
    a, b = np.split(inverse, 2)
    same = a == b
    intersection = np.bincount(a[same], minlength=len(ids))
    total = np.bincount(a, minlength=len(ids)) + np.bincount(b, minlength=len(ids))
    foreground = ids > 0
    intersection, total = intersection[foreground], total[foreground]
    union = total - intersection
    return {
        "instance_miou": float(np.mean(intersection / union)) if len(union) else np.nan,
        "instance_dice": float(np.mean(2 * intersection / total)) if len(union) else np.nan,
        "instance_micro_iou": float(intersection.sum() / union.sum()) if len(union) else np.nan,
        "instances_in_union": len(union),
        "valid_pixels": int(valid.sum()),
    }
