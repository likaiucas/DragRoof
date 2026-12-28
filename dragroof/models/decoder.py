"""DragRoof decoder. Preserve FM4Foot parameter names and token order."""

import torch
from torch import nn

from .common import LayerNorm2d
from .transformer import TwoWayTransformer


class MLP(nn.Module):
    def __init__(self, d, out):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, out)])

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = layer(x).relu()
        return self.layers[-1](x)


class Decoder(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.transformer = TwoWayTransformer(2, d, 8, d * 8)
        self.iou_token = nn.Embedding(1, d)
        self.mask_tokens = nn.Embedding(4, d)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(d, d // 4, 2, 2),
            LayerNorm2d(d // 4),
            nn.GELU(),
            nn.ConvTranspose2d(d // 4, d // 8, 2, 2),
            nn.GELU(),
        )
        self.output_hypernetworks_mlps = nn.ModuleList(MLP(d, d // 8) for _ in range(4))
        # Compatibility with the original SAM checkpoint.
        self.iou_prediction_head = MLP(d, 4)
        self.offset_query = nn.Embedding(1, d)
        self.fcs = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(8))
        self.fc_offset = nn.Linear(d, 2, bias=False)
        self.osm2foot_query = nn.Embedding(1, d)
        self.osm2foot_fc = nn.Linear(d, 2, bias=False)
        self.end_token = nn.Embedding(1, d)
        self.end_token_fc = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(4))
        self.end_token_fc_out = nn.Linear(d, 1, bias=False)
        for layer in [self.fc_offset, self.osm2foot_fc, self.end_token_fc_out]:
            nn.init.normal_(layer.weight, std=0.01)

    def forward(self, image, pe, dense, with_masks=False):
        queries = torch.cat(
            [
                t.weight
                for t in (
                    self.iou_token,
                    self.mask_tokens,
                    self.offset_query,
                    self.end_token,
                    self.osm2foot_query,
                )
            ]
        )
        n, c, h, w = dense.shape
        hs, src = self.transformer(
            image + dense, pe.expand(n, -1, -1, -1), queries.expand(n, -1, -1)
        )
        # Checkpoint routing is positional. The last query predicts continuation.
        x = hs[:, 5]
        for layer in self.fcs:
            x = layer(x).relu()
        global_xy = self.fc_offset(x)
        residual = self.osm2foot_fc(hs[:, 6])
        x = hs[:, 7]
        for layer in self.end_token_fc:
            x = layer(x).relu()
        logits = self.end_token_fc_out(x).flatten()
        masks = None
        if with_masks:
            up = self.output_upscaling(src.transpose(1, 2).reshape(n, c, h, w))
            hyper = torch.stack(
                [head(hs[:, i + 1]) for i, head in enumerate(self.output_hypernetworks_mlps)], 1
            )
            masks = (hyper @ up.flatten(2)).reshape(n, 4, h * 4, w * 4)
        return global_xy, residual, logits, masks
