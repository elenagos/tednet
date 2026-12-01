"""Convert MM-Fi (wifi-csi + 2D RGB keypoints) into compact arrays.

Reads  <root>/E0x/S0y/A0z/wifi-csi/frameNNN.mat  (key 'CSIamp')
and    <root>/E0x/S0y/A0z/rgb/frameNNN.npy        (17 x 2 keypoints, pixels)
Writes <out>/csi.npy (N, 3, 114, 10) float16, kpt.npy (N, 17, 2) float32,
       meta.npy (N, 4) int16: env, subject, action, frame.

Frames with an empty or missing file in either modality are skipped.
CSI cleaning follows the official MM-Fi loader (inf -> NaN -> slice mean,
then per-frame min-max), but fills NaNs in every slice.

Usage: python prepare_mmfi.py --root /data/MMFi --out data/mmfi
"""
import argparse
import os
import re
from glob import glob

import numpy as np
import scipy.io as scio


def clean_csi(a):
    a = np.asarray(a, dtype=np.float32)
    if a.shape != (3, 114, 10):
        raise ValueError(f"unexpected CSI shape {a.shape}")
    a[~np.isfinite(a)] = np.nan
    for i in range(a.shape[2]):
        s = a[:, :, i]
        bad = np.isnan(s)
        if bad.any():
            s[bad] = np.nanmean(s) if (~bad).any() else 0.0
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo + 1e-8)


def num(tag):
    return int(re.sub(r"\D", "", tag))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    csi, kpt, meta, skipped = [], [], [], 0
    for adir in sorted(glob(os.path.join(args.root, "E*", "S*", "A*"))):
        env, subj, act = (num(p) for p in adir.split(os.sep)[-3:])
        for mat in sorted(glob(os.path.join(adir, "wifi-csi", "frame*.mat"))):
            stem = os.path.splitext(os.path.basename(mat))[0]
            npy = os.path.join(adir, "rgb", stem + ".npy")
            try:
                if os.path.getsize(mat) == 0 or os.path.getsize(npy) == 0:
                    raise ValueError("empty file")
                c = clean_csi(scio.loadmat(mat)["CSIamp"])
                k = np.load(npy).astype(np.float32).reshape(-1, 2)[:17]
                if k.shape != (17, 2) or not np.isfinite(k).all():
                    raise ValueError("bad keypoints")
            except (OSError, ValueError, KeyError):
                skipped += 1
                continue
            csi.append(c.astype(np.float16))
            kpt.append(k)
            meta.append((env, subj, act, num(stem)))
        print(f"{adir}: total {len(csi)}, skipped {skipped}", flush=True)

    np.save(os.path.join(args.out, "csi.npy"), np.stack(csi))
    np.save(os.path.join(args.out, "kpt.npy"), np.stack(kpt))
    np.save(os.path.join(args.out, "meta.npy"), np.array(meta, dtype=np.int16))
    print(f"saved {len(csi)} frames, skipped {skipped}")


if __name__ == "__main__":
    main()
