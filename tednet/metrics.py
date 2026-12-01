"""PCK and MPJPE for 2D keypoints (COCO-17 order assumed).

PCK@a: a joint is correct if its error < a/100 * torso size,
torso size = distance(right shoulder, left hip) of the ground truth,
as in MetaFi/MM-Fi works. Check that this matches the protocol you compare to.
"""
import torch

R_SHOULDER, L_HIP = 6, 11


def torso_size(gt):
    return (gt[:, R_SHOULDER] - gt[:, L_HIP]).norm(dim=-1).clamp(min=1e-6)  # (B,)


def pck_counts(pred, gt, thresholds=(10, 20, 30, 40, 50)):
    """Returns dict a -> (B, J) bool tensor of correct joints."""
    err = (pred - gt).norm(dim=-1)                        # (B, J)
    size = torso_size(gt)[:, None]
    return {a: err < a / 100.0 * size for a in thresholds}


def mpjpe(pred, gt):
    return (pred - gt).norm(dim=-1).mean()
