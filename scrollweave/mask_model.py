"""Optional small stationary-UI mask predictor.

The predictor reads a short RGB frame stack, outputs one byte mask per frame
(255 marks screen-fixed UI pixels), and feeds ``stitch_basic`` through its
optional UI mask input. PyTorch is imported only when this module is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from .api import Image, InvalidArgumentError, PriorMasks, _images

MODEL_MAX_SIDE = 512
MODEL_MULTIPLE = 16
_MODEL = None
_MODEL_KEY = None


def _bucket_size(width: int, height: int) -> tuple[int, int]:
    scale = MODEL_MAX_SIDE / max(width, height)
    target_w = max(MODEL_MULTIPLE, int(round(width * scale / MODEL_MULTIPLE)) * MODEL_MULTIPLE)
    target_h = max(MODEL_MULTIPLE, int(round(height * scale / MODEL_MULTIPLE)) * MODEL_MULTIPLE)
    return target_w, target_h


def _build_model():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ConvBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.GroupNorm(8, out_c),
                nn.SiLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.GroupNorm(8, out_c),
                nn.SiLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)

    class TinyUNet(nn.Module):
        def __init__(self, in_c: int = 9, base: int = 16):
            super().__init__()
            self.e1 = ConvBlock(in_c, base)
            self.e2 = ConvBlock(base, base * 2)
            self.e3 = ConvBlock(base * 2, base * 4)
            self.e4 = ConvBlock(base * 4, base * 6)
            self.b = ConvBlock(base * 6, base * 8)
            self.d4 = ConvBlock(base * 8 + base * 6, base * 6)
            self.d3 = ConvBlock(base * 6 + base * 4, base * 4)
            self.d2 = ConvBlock(base * 4 + base * 2, base * 2)
            self.d1 = ConvBlock(base * 2 + base, base)
            self.head = nn.Conv2d(base, 1, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(F.max_pool2d(e1, 2))
            e3 = self.e3(F.max_pool2d(e2, 2))
            e4 = self.e4(F.max_pool2d(e3, 2))
            b = self.b(F.max_pool2d(e4, 2))
            u4 = F.interpolate(b, scale_factor=2, mode='bilinear', align_corners=False)
            d4 = self.d4(torch.cat([u4, e4], 1))
            u3 = F.interpolate(d4, scale_factor=2, mode='bilinear', align_corners=False)
            d3 = self.d3(torch.cat([u3, e3], 1))
            u2 = F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=False)
            d2 = self.d2(torch.cat([u2, e2], 1))
            u1 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False)
            d1 = self.d1(torch.cat([u1, e1], 1))
            return self.head(d1)

    return TinyUNet()


def _load_model():
    global _MODEL, _MODEL_KEY
    try:
        import torch
    except ImportError as error:
        raise InvalidArgumentError(
            'mask_model requires PyTorch; install the optional mask dependencies'
        ) from error
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if _MODEL is None or device != _MODEL_KEY:
        model = _build_model()
        path = Path(__file__).with_name('mask_model.pt')
        payload = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(payload['state_dict'])
        model.eval()
        model.to(device)
        _MODEL = model
        _MODEL_KEY = device
    return _MODEL, device


def _guided_refine(prob, guide, radius: int, eps: float):
    import torch.nn.functional as F

    kernel = 2 * radius + 1

    def box(tensor):
        return F.avg_pool2d(tensor, kernel, 1, padding=radius, count_include_pad=False)

    gray = guide[:, 0:1] * 0.299 + guide[:, 1:2] * 0.587 + guide[:, 2:3] * 0.114
    mean_i = box(gray)
    mean_p = box(prob)
    corr_i = box(gray * gray)
    corr_ip = box(gray * prob)
    a = (corr_ip - mean_i * mean_p) / (corr_i - mean_i * mean_i + eps)
    b = mean_p - a * mean_i
    return (box(a) * gray + box(b)).clamp(0.0, 1.0)


def predict_ui_masks(
    images: Sequence[str | Path | Image],
    *,
    threshold: float = 0.01,
    vote_fraction: float = 0.1,
    edge_refine: bool = True,
    refine_radius: int = 3,
    refine_eps: float = 1e-3,
    close_radius: int = 6,
) -> PriorMasks:
    """Predict stationary-UI masks (1 byte per pixel) shared across equal-sized frames.

    ``threshold`` and ``vote_fraction`` turn per-frame probabilities into one mask: a
    pixel is UI when at least ``vote_fraction`` of the frames exceed ``threshold``.
    ``close_radius`` fills gaps up to twice the radius inside the mask.
    """
    if not 0 < threshold < 1:
        raise InvalidArgumentError('threshold must be in (0, 1)')
    if not 0 < vote_fraction <= 1:
        raise InvalidArgumentError('vote_fraction must be in (0, 1]')
    if close_radius < 0:
        raise InvalidArgumentError('close_radius must be non-negative')
    frames = _images(images)
    if not frames:
        raise InvalidArgumentError('predict_ui_masks: at least one image is required')
    width, height = frames[0].width, frames[0].height
    if any(frame.width != width or frame.height != height for frame in frames):
        raise InvalidArgumentError('predict_ui_masks requires identical frame dimensions')
    torch = __import__('torch')
    import torch.nn.functional as F

    model, device = _load_model()
    bucket_w, bucket_h = _bucket_size(width, height)
    count = len(frames)
    small = []
    for frame in frames:
        tensor = torch.frombuffer(bytearray(frame.rgb), dtype=torch.uint8)
        tensor = tensor.reshape(height, width, 3).permute(2, 0, 1).float().unsqueeze(0)
        tensor = F.interpolate(
            tensor, size=(bucket_h, bucket_w), mode='bilinear', align_corners=False, antialias=True
        )
        small.append(tensor[0] / 255.0)
    required = max(1, math.ceil(vote_fraction * count - 1e-9))
    votes = None
    with torch.inference_mode():
        batch_size = 8
        for start in range(0, count, batch_size):
            indices = list(range(start, min(count, start + batch_size)))
            batch = []
            for k in indices:
                previous = k - 1 if k > 0 else k
                following = k + 1 if k + 1 < count else k
                batch.append(torch.cat([small[previous], small[k], small[following]], dim=0))
            stacked = torch.stack(batch, dim=0).to(device)
            logits = model(stacked)
            probability = torch.sigmoid(logits)
            full = F.interpolate(
                probability, size=(height, width), mode='bilinear', align_corners=False
            )
            if edge_refine and refine_radius > 0:
                guides = []
                for k in indices:
                    frame = frames[k]
                    guide = torch.frombuffer(bytearray(frame.rgb), dtype=torch.uint8)
                    guide = guide.reshape(height, width, 3).permute(2, 0, 1).float() / 255.0
                    guides.append(guide)
                guide_batch = torch.stack(guides, dim=0).to(device)
                full = _guided_refine(full, guide_batch, refine_radius, refine_eps)
            hits = (full[:, 0] > threshold).sum(dim=0)
            votes = hits if votes is None else votes + hits
        selected = (votes >= required).to(torch.float32)
        if close_radius > 0:
            kernel = 2 * close_radius + 1
            padded = F.pad(selected[None, None], (kernel - 1,) * 4)
            grown = F.max_pool2d(padded, kernel, 1)
            selected = -F.max_pool2d(-grown, kernel, 1)[0, 0]
        mask = (selected > 0.5).to(torch.uint8).cpu().numpy().tobytes()
    return PriorMasks(width=width, height=height, frames=(mask,) * count)
