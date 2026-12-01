"""TED-Net (Cho et al., arXiv 2504.16655), Table I.

Per receiver input (1, 114, 10) -> CNN encoder -> (128, 17, 2)
concat 3 receivers -> (384, 17, 2) -> 34 tokens of size 384
-> Transformer (2 layers, 8 heads) -> 2 transposed 1D convs (64x68, 32x136)
-> flatten 4352 -> FC 34 + tanh -> (17, 2).

The paper does not state: normalization/activation inside the blocks,
whether receivers share the encoder, dropout, feed-forward size.
Our choices: BatchNorm + ReLU, separate encoders (shared=False), dropout 0.1,
feed-forward 4*d.
"""
import torch
import torch.nn as nn


def conv_block(c_in, c_out, kernel):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=2, padding=(2, 1)),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def make_encoder():
    return nn.Sequential(
        conv_block(1, 64, (4, 3)),     # (64, 58, 5)
        conv_block(64, 128, (2, 3)),   # (128, 31, 3)
        conv_block(128, 128, (2, 3)),  # (128, 17, 2)
    )


class TEDNet(nn.Module):
    def __init__(self, receivers=3, subcarriers=114, samples=10, joints=17,
                 heads=8, layers=2, dropout=0.1, shared_encoder=False):
        super().__init__()
        self.receivers, self.joints = receivers, joints
        n_enc = 1 if shared_encoder else receivers
        self.encoders = nn.ModuleList(make_encoder() for _ in range(n_enc))

        with torch.no_grad():
            h, w = self.encoders[0](torch.zeros(1, 1, subcarriers, samples)).shape[2:]
        d = 128 * receivers                 # 384
        n_tok = h * w                       # 34
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers)

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(d, 64, 3, stride=2, padding=1, output_padding=1),   # (64, 68)
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose1d(64, 32, 3, stride=2, padding=1, output_padding=1),  # (32, 136)
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Flatten(),                                                           # 4352
        )
        self.head = nn.Sequential(nn.Linear(32 * n_tok * 4, joints * 2), nn.Tanh())

    def forward(self, x):
        """x: (B, receivers, subcarriers, samples) -> (B, joints, 2) in [-1, 1]."""
        feats = []
        for r in range(self.receivers):
            enc = self.encoders[0 if len(self.encoders) == 1 else r]
            # .contiguous(): strided views crash conv2d on MPS with macOS 14
            feats.append(enc(x[:, r:r + 1].contiguous()))  # (B, 128, 17, 2)
        f = torch.cat(feats, dim=1)                        # (B, 384, 17, 2)
        tokens = f.flatten(2).transpose(1, 2)              # (B, 34, 384)
        z = self.transformer(tokens + self.pos)
        out = self.head(self.decoder(z.transpose(1, 2)))   # (B, 34)
        return out.view(-1, self.joints, 2)


if __name__ == "__main__":
    m = TEDNet()
    y = m(torch.randn(4, 3, 114, 10))
    print("output", tuple(y.shape), "params", sum(p.numel() for p in m.parameters()))
