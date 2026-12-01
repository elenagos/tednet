# TED-Net on MM-Fi

Baseline reimplementation of TED-Net ([Cho et al., 2025](https://arxiv.org/abs/2504.16655)) for 2D pose estimation from Wi-Fi CSI, trained on [MM-Fi](https://github.com/ybhbingo/MMFi_dataset). The authors did not publish code, so this repository is written from the paper's Table I.

Goal: reproduce the paper's MM-Fi result. Average PCK (%) reported by the paper:

| PCK@10 | PCK@20 | PCK@30 | PCK@40 | PCK@50 |
|---|---|---|---|---|
| 73.8 | 87.0 | 91.9 | 94.5 | 96.0 |

The paper used 10 MM-Fi subjects, all 27 actions, one environment, and an 80/20 split by duration within each sequence.

## Setup

```bash
pip install -r requirements.txt
```

Download MM-Fi from the links in the [official repository](https://github.com/ybhbingo/MMFi_dataset) and unzip all parts into one folder (`E01/S01/A01/...`). Only `wifi-csi/` and `rgb/` are needed.

## Run

```bash
python tednet/model.py                                    # shape check: output (4, 17, 2)
python prepare_mmfi.py --root /path/to/MMFi --out data/mmfi
python train.py --data data/mmfi --envs 1 --split time    # paper setting
python train.py --data data/mmfi --envs 1 2 3 4 --split subject   # new people
python train.py --data data/mmfi --envs 1 2 3 4 --split env       # new room
```

`train.py` prints the keypoint coordinate range on start. Defaults are `--img-w 640 --img-h 520`, because MM-Fi keypoints reach y ≈ 500; change them if the range does not fit. Use `--device cpu` if MPS fails on a Mac.

Results go to `runs/tednet/best_metrics.json`: average and per-joint PCK, MPJPE in pixels.

## What follows the paper and what is assumed

| | Source |
|---|---|
| Encoder shapes, kernels, strides, padding | Paper, Table I |
| 34 tokens × 384, Transformer 2 layers, 8 heads | Paper |
| Decoder 64×68 → 32×136, flatten 4352, FC 34 + tanh | Paper |
| MSE, Adam, batch 512 | Paper |
| BatchNorm + ReLU, separate encoder per antenna, dropout 0.1, feed-forward 4×384 | Assumption |
| Learning rate 1e-3, cosine schedule, 100 epochs | Assumption (not in paper) |
| CSI cleaning and min-max per frame | Official MM-Fi loader |
| PCK relative to the right shoulder – left hip distance, COCO-17 joint order | Assumption, check against MM-Fi |
| Subjects S01–S10 = environment E01 | Assumption of which 10 subjects the paper used |

## Status

The code has not been run yet; first run will need fixes. Next steps after the baseline: input of several consecutive frames, velocity head, cross-subject and cross-environment tests, then adaptation to ESP32 data (6 links × 52 subcarriers).
