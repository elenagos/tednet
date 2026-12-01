"""Train and evaluate TED-Net on prepared MM-Fi arrays.

Splits:
  time     - first 80% of frames of every (subject, action) sequence for train,
             last 20% for test. Closest to the TED-Net paper (10 subjects,
             1 environment, 80/20 by duration). Default with --envs 1.
  subject  - MM-Fi cross-subject lists (val: S05,S10,...,S40).
  env      - train E01-E03, test E04.

Example:
  python train.py --data data/mmfi --envs 1 --split time --epochs 100
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from tednet.metrics import mpjpe, pck_counts
from tednet.model import TEDNet

THRESHOLDS = (10, 20, 30, 40, 50)
VAL_SUBJECTS = {5, 10, 15, 20, 25, 30, 35, 40}


def split_masks(meta, split):
    env, subj, act, frame = meta.T
    if split == "time":
        test = np.zeros(len(meta), bool)
        keys = subj.astype(np.int64) * 100 + act
        for k in np.unique(keys):
            idx = np.where(keys == k)[0]
            idx = idx[np.argsort(frame[idx])]
            test[idx[int(0.8 * len(idx)):]] = True
    elif split == "subject":
        test = np.isin(subj, list(VAL_SUBJECTS))
    elif split == "env":
        test = env == 4
    else:
        raise ValueError(split)
    return ~test, test


def evaluate(model, loader, scale, device):
    model.eval()
    hits = {a: [] for a in THRESHOLDS}
    errs = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device).float(), y.to(device)
            p = (model(x) + 1) / 2 * scale          # back to pixels
            g = (y + 1) / 2 * scale
            for a, h in pck_counts(p, g, THRESHOLDS).items():
                hits[a].append(h.float().cpu())
            errs.append(mpjpe(p, g).item() * len(x))
    per_joint = {a: torch.cat(h).mean(0) * 100 for a, h in hits.items()}
    n = sum(len(h) for h in hits[THRESHOLDS[0]])
    return {
        "pck": {a: v.mean().item() for a, v in per_joint.items()},
        "pck_per_joint": {a: [round(x, 1) for x in v.tolist()] for a, v in per_joint.items()},
        "mpjpe_px": sum(errs) / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--envs", type=int, nargs="*", default=[1])
    ap.add_argument("--split", choices=["time", "subject", "env"], default="time")
    ap.add_argument("--img-w", type=float, default=640)
    ap.add_argument("--img-h", type=float, default=520)  # MM-Fi y reaches ~500
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--shared-encoder", action="store_true")
    ap.add_argument("--out", default="runs/tednet")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")
    csi = np.load(os.path.join(args.data, "csi.npy"), mmap_mode="r")
    kpt = np.load(os.path.join(args.data, "kpt.npy"))
    meta = np.load(os.path.join(args.data, "meta.npy"))

    keep = np.isin(meta[:, 0], args.envs)
    csi, kpt, meta = np.asarray(csi[keep]), kpt[keep], meta[keep]
    scale = torch.tensor([args.img_w, args.img_h])
    print(f"frames {len(meta)}, keypoint x range {kpt[..., 0].min():.0f}..{kpt[..., 0].max():.0f}, "
          f"y range {kpt[..., 1].min():.0f}..{kpt[..., 1].max():.0f} (check --img-w/--img-h)")
    y = torch.from_numpy(kpt) / scale * 2 - 1       # [-1, 1] for the tanh head

    tr, te = (torch.from_numpy(m) for m in split_masks(meta, args.split))
    x = torch.from_numpy(csi)
    train_dl = DataLoader(TensorDataset(x[tr], y[tr]), args.batch, shuffle=True, drop_last=True)
    test_dl = DataLoader(TensorDataset(x[te], y[te]), 1024)
    print(f"train {tr.sum()}  test {te.sum()}  device {device}")

    model = TEDNet(shared_encoder=args.shared_encoder).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    os.makedirs(args.out, exist_ok=True)
    scale = scale.to(device)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device).float(), yb.to(device)
            loss = F.mse_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        res = evaluate(model, test_dl, scale, device)
        pck = res["pck"]
        print(f"epoch {epoch:3d}  loss {total / len(train_dl):.5f}  "
              + "  ".join(f"PCK@{a} {pck[a]:.1f}" for a in THRESHOLDS)
              + f"  MPJPE {res['mpjpe_px']:.1f}px  {time.time() - t0:.0f}s", flush=True)
        if pck[20] > best:
            best = pck[20]
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
            with open(os.path.join(args.out, "best_metrics.json"), "w") as f:
                json.dump({"epoch": epoch, **res, "args": vars(args)}, f, indent=1)
    print(f"best PCK@20 {best:.1f}; saved to {args.out}")


if __name__ == "__main__":
    main()
