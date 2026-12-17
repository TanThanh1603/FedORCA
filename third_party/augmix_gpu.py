# Batched GPU port of the official AugMix code (github.com/google-research/augmix, verbatim copy in
# augmix_official.py); same defaults and per-pixel equal to Pillow, only the random source differs

import math

import torch
from torch.nn import functional as F

_CACHE = {}  # pixel grids and rotation matrices per size and device
OPS = ("autocontrast", "equalize", "posterize", "rotate", "solarize", "shear_x", "shear_y", "translate_x",
       "translate_y")


def _uniform(n, low, high, generator, device):
    draw = torch.rand(n, generator=generator, device=generator.device, dtype=torch.float64)
    return (low + (high - low) * draw).to(device)


def sample_level(n, severity, generator, device):
    return _uniform(n, 0.1, float(severity), generator, device)  # np.random.uniform(low=0.1, high=n)


def int_parameter(level, maxval):
    return torch.floor(level * maxval / 10)  # int(level * maxval / 10); level > 0


def float_parameter(level, maxval):
    return level * maxval / 10.


def _sign(n, generator, device):
    # `if np.random.uniform() > 0.5: level = -level`
    draw = torch.rand(n, generator=generator, device=generator.device, dtype=torch.float64).to(device)
    return torch.where(draw > 0.5, -1.0, 1.0)


# ImageOps.autocontrast (cutoff 0) per image and channel
def autocontrast(img):
    x = img.double()
    lo = x.amin((2, 3), keepdim=True)
    hi = x.amax((2, 3), keepdim=True)
    scale = 255.0 / (hi - lo).clamp_min(1)
    offset = -lo * scale
    out = torch.trunc(x * scale + offset).clamp(0, 255)
    return torch.where(hi <= lo, x, out).to(torch.uint8)


# ImageOps.equalize per image and channel
def equalize(img):
    n, c = img.shape[:2]
    flat = img.reshape(n * c, -1).long()
    hist = torch.zeros(n * c, 256, dtype=torch.long, device=img.device)
    hist.scatter_add_(1, flat, torch.ones_like(flat))
    present = hist > 0
    count = present.sum(1)
    last = 255 - torch.flip(present, (1,)).long().argmax(1)  # highest present value
    step = (hist.sum(1) - hist.gather(1, last[:, None]).squeeze(1)) // 255
    safe = step.clamp_min(1)
    exclusive = torch.cumsum(hist, 1) - hist
    lut = ((safe // 2)[:, None] + exclusive) // safe[:, None]
    identity = torch.arange(256, device=img.device).expand(n * c, 256)
    lut = torch.where(((count <= 1) | (step == 0))[:, None], identity, lut).clamp(0, 255)
    return lut.gather(1, flat).reshape(img.shape).to(torch.uint8)


# ImageOps.posterize with bits per image
def posterize(img, bits):
    mask = (~(2 ** (8 - bits.long()) - 1)) & 0xFF
    return img & mask.to(torch.uint8)[:, None, None, None]


# ImageOps.solarize with a threshold per image
def solarize(img, threshold):
    return torch.where(img.long() >= threshold.long()[:, None, None, None], 255 - img, img)


# PIL Image.transform(AFFINE, BILINEAR), fill 0, as in Pillow's libImaging/Geometry.c; matrix N x 6
def affine(img, matrix):
    n, c, h, w = img.shape
    device = img.device
    key = ("grid", h, w, str(device))
    if key not in _CACHE:
        _CACHE[key] = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float64) + 0.5,
                                     torch.arange(w, device=device, dtype=torch.float64) + 0.5, indexing="ij")
    ys, xs = _CACHE[key]
    a, b, cc, d, e, f = (matrix[:, i, None, None] for i in range(6))
    xin = a * xs + b * ys + cc
    yin = d * xs + e * ys + f
    inside = (xin >= 0) & (xin < w) & (yin >= 0) & (yin < h)
    xin, yin = xin - 0.5, yin - 0.5
    x0, y0 = torch.floor(xin), torch.floor(yin)
    dx, dy = (xin - x0)[:, None], (yin - y0)[:, None]
    x0, y0 = x0.long(), y0.long()
    col0, col1 = x0.clamp(0, w - 1), (x0 + 1).clamp(0, w - 1)
    row0 = y0.clamp(0, h - 1)
    row1_ok = (y0 + 1 >= 0) & (y0 + 1 < h)
    row1 = torch.where(row1_ok, y0 + 1, row0).clamp(0, h - 1)
    flat = img.reshape(n, c, h * w).double()

    def take(row, col):
        return flat.gather(2, (row * w + col).reshape(n, 1, h * w).expand(n, c, h * w)).reshape(n, c, h, w)

    v1 = take(row0, col0)
    v1 = v1 + (take(row0, col1) - v1) * dx
    v2 = take(row1, col0)
    v2 = v2 + (take(row1, col1) - v2) * dx
    v2 = torch.where(row1_ok[:, None], v2, v1)
    v = v1 + (v2 - v1) * dy
    return torch.where(inside[:, None], torch.trunc(v), torch.zeros_like(v)).clamp(0, 255).to(torch.uint8)


# Image.rotate's inverse matrix, computed with Python floats as Pillow does
def _pil_rotate_matrix(degrees, w, h):
    angle = -math.radians(degrees % 360.0)
    m = [round(math.cos(angle), 15), round(math.sin(angle), 15), 0.0,
         round(-math.sin(angle), 15), round(math.cos(angle), 15), 0.0]
    cx, cy = w / 2, h / 2
    m[2], m[5] = m[0] * -cx + m[1] * -cy + m[2], m[3] * -cx + m[4] * -cy + m[5]
    m[2] += cx
    m[5] += cy
    return m


# Per-image rotation matrices for integer degrees in [-30, 30]
def rotate_matrix(degrees, w, h):
    key = ("rotate", h, w, str(degrees.device))
    if key not in _CACHE:
        _CACHE[key] = torch.tensor([_pil_rotate_matrix(k, w, h) for k in range(-30, 31)], dtype=torch.float64,
                                   device=degrees.device)
    return _CACHE[key][(degrees.round().long() + 30).clamp(0, 60)]


# One AugMix operation on a batch, with its own level per image
def apply_op(img, op, severity, generator, image_size):
    n, device = len(img), img.device
    if op == "autocontrast":
        return autocontrast(img)
    if op == "equalize":
        return equalize(img)
    level = sample_level(n, severity, generator, device)
    zeros, ones = torch.zeros(n, device=device, dtype=torch.float64), torch.ones(n, device=device, dtype=torch.float64)
    if op == "posterize":
        return posterize(img, 4 - int_parameter(level, 4))
    if op == "solarize":
        return solarize(img, 256 - int_parameter(level, 256))
    if op == "rotate":
        degrees = int_parameter(level, 30) * _sign(n, generator, device)
        out = affine(img, rotate_matrix(degrees, img.shape[-1], img.shape[-2]))
        return torch.where((degrees % 360 == 0)[:, None, None, None], img, out)  # PIL: angle 0 returns a copy
    if op in ("shear_x", "shear_y"):
        shear = float_parameter(level, 0.3) * _sign(n, generator, device)
        matrix = torch.stack([ones, shear, zeros, zeros, ones, zeros] if op == "shear_x" else
                             [ones, zeros, zeros, shear, ones, zeros], 1)
        return affine(img, matrix)
    shift = int_parameter(level, image_size / 3) * _sign(n, generator, device)
    matrix = torch.stack([ones, zeros, shift, zeros, ones, zeros] if op == "translate_x" else
                         [ones, zeros, zeros, zeros, ones, shift], 1)
    return affine(img, matrix)


# `aug` of imagenet.py for a batch in [0, 1]; one draw of the run's generator seeds a CPU generator
def aug(x, generator, mixture_width=3, mixture_depth=-1, aug_severity=1):
    n, device = len(x), x.device
    seed = int(torch.randint(0, 2 ** 62, (1,), generator=generator, device=generator.device))
    cpu = torch.Generator().manual_seed(seed)
    image = (x * 255).round().clamp(0, 255).to(torch.uint8)
    exponential = -torch.log(torch.rand(n, mixture_width, generator=cpu, dtype=torch.float64).clamp_min(1e-300))
    ws = (exponential / exponential.sum(1, keepdim=True)).float().to(device)  # Dirichlet([1] * width)
    m = torch.rand(n, generator=cpu).to(device)  # Beta(1, 1)
    mix = torch.zeros_like(x)
    for i in range(mixture_width):
        image_aug = image.clone()
        depth = torch.full((n,), mixture_depth) if mixture_depth > 0 else torch.randint(1, 4, (n,), generator=cpu)
        for step in range(int(depth.max())):
            choice = torch.randint(0, len(OPS), (n,), generator=cpu)
            for k, op in enumerate(OPS):
                selected = ((choice == k) & (depth > step)).nonzero().squeeze(1)
                if len(selected):
                    index = selected.to(device)
                    image_aug[index] = apply_op(image_aug[index], op, aug_severity, cpu, x.shape[-1])
        # Preprocessing commutes since all coefficients are convex
        mix += ws[:, i, None, None, None] * (image_aug.float() / 255)
    return (1 - m[:, None, None, None]) * (image.float() / 255) + m[:, None, None, None] * mix


# One AugMix image per image (AugMix as FedORCA's image view)
def augmix_view(x, generator):
    return aug(x.detach(), generator).clamp(0, 1)


# `count` AugMix images per image (FedAvg + AugMix), in one call on the repeated batch
def augmix_views(x, count, generator):
    return list(aug(x.detach().repeat(count, 1, 1, 1), generator).clamp(0, 1).split(len(x)))


# Jensen-Shannon consistency, verbatim from imagenet.py train()
def augmix_jsd(logits_clean, logits_aug1, logits_aug2):
    p_clean, p_aug1, p_aug2 = F.softmax(
        logits_clean, dim=1), F.softmax(
            logits_aug1, dim=1), F.softmax(
                logits_aug2, dim=1)

    # Clamp mixture distribution to avoid exploding KL divergence
    p_mixture = torch.clamp((p_clean + p_aug1 + p_aug2) / 3., 1e-7, 1).log()
    return 12 * (F.kl_div(p_mixture, p_clean, reduction='batchmean') +
                 F.kl_div(p_mixture, p_aug1, reduction='batchmean') +
                 F.kl_div(p_mixture, p_aug2, reduction='batchmean')) / 3.
