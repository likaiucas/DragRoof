"""Single-image, multi-instance inference in the FMFoot coordinate convention."""

import torch
from torch import nn
from torch.nn import functional as F

from .models.decoder import Decoder
from .models.image_encoder import ImageEncoderViT
from .models.prompt_encoder import PromptEncoder

SCALE = 150.0


def shift(masks, xy):
    """Translate each mask by xy mask pixels. Outside pixels are zero."""
    n, _, h, w = masks.shape
    a = torch.eye(2, 3, device=masks.device, dtype=masks.dtype).repeat(n, 1, 1)
    a[:, :, 2] = -2 * xy / xy.new_tensor([w, h])
    grid = F.affine_grid(a, masks.shape, align_corners=False)
    return F.grid_sample(masks, grid, mode="nearest", align_corners=False)


def fuse(globals_xy, residuals, stop, threshold=0.5):
    """N x K x 2, N x K x 2, N x K -> RFOV, number of predictions."""
    active = stop > threshold
    hit = active.any(1)
    k = torch.where(hit, active.long().argmax(1) + 1, stop.shape[1])
    t = torch.arange(stop.shape[1], device=k.device)[None, :]
    total = (globals_xy * (t < k[:, None]).unsqueeze(-1)).sum(1)
    moved = (residuals * (t < k[:, None] - 1).unsqueeze(-1)).sum(1)
    extra = (hit & (k > 1))[:, None]
    return (total - extra * moved) / (k[:, None] + extra), k


class DragRoof(nn.Module):
    def __init__(self, tiny=False):
        super().__init__()
        self.tiny = tiny
        size = 64 if tiny else 1024
        self.size = size
        d = 32 if tiny else 256
        self.image_encoder = ImageEncoderViT(
            img_size=size,
            embed_dim=64 if tiny else 768,
            depth=2 if tiny else 12,
            num_heads=4 if tiny else 12,
            out_chans=d,
            use_rel_pos=True,
            window_size=2 if tiny else 14,
            global_attn_indexes=(1,) if tiny else (2, 5, 8, 11),
        )
        self.prompt_encoder = PromptEncoder(d, (size // 16,) * 2, (size,) * 2, 16)
        self.mask_decoder = Decoder(d)

    def decode(self, features, prompts, with_masks=False):
        dense = self.prompt_encoder.mask_downscaling(prompts)
        return self.mask_decoder(features, self.prompt_encoder.get_dense_pe(), dense, with_masks)

    def forward(self, image, prompts):
        return self.decode(self.image_encoder(image), prompts, True)

    @torch.no_grad()
    def predict(self, image, prompts, steps=5, threshold=0.5, chunk=8, legacy_shift=False):
        """Image is normalized BCHW with B=1. Masks are N x 1 x size/4 x size/4."""
        if steps < 1 or chunk < 1 or not 0 <= threshold <= 1:
            raise ValueError("Invalid step count, chunk size or threshold")
        if image.shape != (1, 3, self.size, self.size) or prompts.shape[1:] != (
            1,
            self.size // 4,
            self.size // 4,
        ):
            raise ValueError("Invalid image or prompt dimensions")
        if not len(prompts):
            return image.new_empty((0, 2)), image.new_empty((0,), dtype=torch.long)
        features = self.image_encoder(image)
        output = []
        for initial in prompts.split(chunk):
            current = initial
            g, r, s = [], [], []
            done = torch.zeros(len(initial), device=image.device, dtype=torch.bool)
            for i in range(steps):
                xy, delta, logits, _ = self.decode(features, current)
                g.append(xy * SCALE)
                r.append(delta * SCALE)
                s.append(1 - logits.sigmoid())
                done |= s[-1] > threshold
                if done.all() or i + 1 == steps:
                    break
                # Historical code reapplied cumulative shifts to the last mask.
                current = shift(current if legacy_shift else initial, sum(r) / 4)
            output.append(fuse(torch.stack(g, 1), torch.stack(r, 1), torch.stack(s, 1), threshold))
        return tuple(torch.cat(parts) for parts in zip(*output))


def load_model(path, device="cpu"):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in obj.get("state_dict", obj).items()}
    for k in ("pixel_mean", "pixel_std"):
        state.pop(k, None)
    model = DragRoof(tiny=bool(obj.get("tiny", False)))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
