"""Train with one image and multiple roof prompts per optimizer step."""

import random
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

from .data import image_path, prepare, read_data
from .model import SCALE, DragRoof, load_model


def mask_loss(pred, target):
    # Point sampling follows the uncertainty sampling convention used by FMFoot.
    n = len(pred)
    points = min(112**2, pred.shape[-1] ** 2)
    hard = int(0.75 * points)

    def sample(x, coords):
        return F.grid_sample(x[:, None], 2 * coords[:, None] - 1, align_corners=False)[:, 0, 0]

    with torch.no_grad():
        candidates = torch.rand(n, 3 * points, 2, device=pred.device)
        idx = sample(pred, candidates).abs().topk(hard, largest=False).indices
        coords = torch.cat(
            (
                candidates.gather(1, idx[..., None].expand(-1, -1, 2)),
                torch.rand(n, points - hard, 2, device=pred.device),
            ),
            1,
        )
    return F.binary_cross_entropy_with_logits(sample(pred, coords), sample(target, coords))


def losses(outputs, full, residual, continuation, masks):
    g, r, c, pred = outputs
    return {
        "global": 16 * F.smooth_l1_loss(g, full / SCALE),
        "residual": 16 * F.smooth_l1_loss(r, residual / SCALE),
        "continue": F.binary_cross_entropy_with_logits(c, continuation),
        "masks": sum(w * mask_loss(pred[:, i], masks[:, i]) for i, w in enumerate((1, 1, 1, 0.05))),
    }


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = read_data(args.annotations)
    if not data:
        raise ValueError("Empty training dataset")
    model = (
        load_model(args.weights, args.device)
        if args.weights
        else DragRoof(args.tiny).to(args.device)
    )
    model.train()
    if args.freeze_encoder:
        model.image_encoder.requires_grad_(False).eval()
    opt = torch.optim.SGD(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
        momentum=0.9,
        weight_decay=0.0001,
    )
    dst = Path(args.output)
    dst.mkdir(parents=True, exist_ok=True)
    step = 0
    for epoch in range(args.epochs):
        random.shuffle(data)
        total = 0
        for im, anns in data:
            rows = random.sample(anns, min(len(anns), args.max_prompts))
            with Image.open(image_path(args.images, im)) as image:
                batch = prepare(image, rows, model.size, train=True, flip=random.random() < 0.5)
            x, p, *targets = [v.to(args.device) for v in batch]
            warmup = min(1.0, 0.001 + 0.999 * step / 500)
            opt.param_groups[0]["lr"] = (
                args.lr * warmup * (0.1 ** sum(epoch >= m for m in (32, 44)))
            )
            opt.zero_grad(set_to_none=True)
            loss = sum(losses(model(x, p), *targets).values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 35, error_if_nonfinite=True)
            opt.step()
            total += loss.item()
            step += 1
        print(f"Epoch {epoch + 1} mean loss {total / len(data):.6f}", flush=True)
        torch.save(
            {"state_dict": model.state_dict(), "tiny": model.tiny, "epoch": epoch + 1},
            dst / "last.pth",
        )
