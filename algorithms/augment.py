import math

import torch
from torch.nn import functional as F

GREY = (0.299, 0.587, 0.114)


def _rescale(x):
    low = x.flatten(1).amin(1)[:, None, None, None]
    high = x.flatten(1).amax(1)[:, None, None, None]
    return (x - low) / (high - low).clamp_min(1e-6)


# Family 0: random colour mixing with a random grey blend
def colour_mix(x, generator):
    n = len(x)
    mix = torch.eye(3, device=x.device) + 0.5 * torch.randn(n, 3, 3, device=x.device, generator=generator)
    grey = torch.tensor(GREY, device=x.device)[None, None].expand(n, 3, 3)
    weight = torch.rand(n, 1, 1, device=x.device, generator=generator)
    mix = (1 - weight) * mix + weight * grey
    return _rescale(torch.einsum("bij,bjhw->bihw", mix, x))


@torch.no_grad()
def mean_amplitude(cache, indices, device, batch_size=256):
    # Client's mean amplitude spectrum [3, H, W], the only statistic uploaded for IIA
    total = None
    for i in range(0, len(indices), batch_size):
        amplitude = torch.fft.fft2(cache.batch(indices[i:i + batch_size], device)).abs().sum(0)
        total = amplitude if total is None else total + amplitude
    return total / len(indices)


# Crop/zoom, rotation and mirror in one resampling
def affine_view(x, scale_w, scale_h, centre_x, centre_y, angle, flip):
    cos, sin = angle.cos(), angle.sin()
    theta = torch.stack([torch.stack([scale_w * flip * cos, -scale_w * sin, centre_x], 1),
                         torch.stack([scale_h * flip * sin, scale_h * cos, centre_y], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


# Geometric axis: random-resized crop, small rotation and horizontal flip
def geometric(x, generator, min_area=0.5, max_ratio=4 / 3, max_degrees=15.0):
    n, dev, g = len(x), x.device, generator
    area = min_area + (1 - min_area) * torch.rand(n, device=dev, generator=g)
    ratio = ((torch.rand(n, device=dev, generator=g) * 2 - 1) * math.log(max_ratio)).exp()
    scale_w, scale_h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)
    centre_x = (torch.rand(n, device=dev, generator=g) * 2 - 1) * (1 - scale_w)
    centre_y = (torch.rand(n, device=dev, generator=g) * 2 - 1) * (1 - scale_h)
    angle = (torch.rand(n, device=dev, generator=g) * 2 - 1) * math.radians(max_degrees)
    flip = torch.where(torch.rand(n, device=dev, generator=g) < 0.5, -1.0, 1.0)
    return affine_view(x, scale_w, scale_h, centre_x, centre_y, angle, flip)


# Family 2: random convolution (local texture), kernel size 1-7 per image
def _random_conv_raw(x, generator):
    out = torch.empty_like(x)
    sizes = torch.randint(0, 4, (len(x),), device=x.device, generator=generator) * 2 + 1
    for k in sizes.unique().tolist():
        mask = sizes == k
        part = x[mask]
        n, c, h, w = part.shape
        weight = torch.randn(n * c, c, k, k, device=x.device, generator=generator) / math.sqrt(c * k * k)
        out[mask] = _rescale(F.conv2d(part.reshape(1, n * c, h, w), weight, padding=k // 2, groups=n)
                             .reshape(n, c, h, w))
    return out


# Family 1: move the amplitude toward another client's mean spectrum, keep the phase
def _amplitude_to(x, spectra, weight):
    spectrum = torch.fft.fft2(x)
    amplitude = (1 - weight) * spectrum.abs() + weight * spectra
    return torch.fft.ifft2(amplitude * torch.exp(1j * torch.angle(spectrum))).real.clamp(0, 1)


def _gaussian_blur(x, sigma):
    size = int(2 * math.ceil(3 * sigma) + 1)
    t = torch.arange(size, device=x.device, dtype=x.dtype) - size // 2
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (size // 2,) * 4, mode="reflect"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


# Line drawing: dark Sobel edges of the grey image on white
def _sobel_lines(x):
    g = F.pad((x * torch.tensor(GREY, device=x.device)[None, :, None, None]).sum(1, keepdim=True), (1, 1, 1, 1),
              mode="reflect")
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device, dtype=x.dtype)
    gx, gy = F.conv2d(g, kx.view(1, 1, 3, 3)), F.conv2d(g, kx.T.reshape(1, 1, 3, 3))
    mag = (gx ** 2 + gy ** 2).sqrt()
    q = mag.flatten(1).quantile(0.99, dim=1).clamp_min(1e-6)[:, None, None, None]
    return (1 - (mag / q).clamp(0, 1)).expand_as(x)


# Family 3 (cue removal): per image a Gaussian blur, a posterization or a line drawing
def cue_removal(x, generator):
    n = len(x)
    op = torch.randint(0, 3, (n,), device=x.device, generator=generator)
    level = torch.randint(0, 4, (n,), device=x.device, generator=generator)
    out = torch.empty_like(x)
    for i, sigma in enumerate((2.0, 3.0, 4.0, 5.0)):
        if (mask := (op == 0) & (level == i)).any():
            out[mask] = _gaussian_blur(x[mask], sigma)
    for levels in (2, 3, 4):
        if (mask := (op == 1) & (level % 3 == levels - 2)).any():
            out[mask] = (_gaussian_blur(x[mask], 1.5).clamp(0, 1) * (levels - 1)).round() / (levels - 1)
    if (mask := op == 2).any():
        out[mask] = _sobel_lines(x[mask])
    return out


# Blend one appearance family into the images with a per-image strength
def _apply_family(x, family, strength, foreign_spectra, generator):
    blend = strength[:, None, None, None]
    if family == 0:
        return (1 - blend) * x + blend * colour_mix(x, generator)
    if family == 1:
        pick = torch.randint(0, len(foreign_spectra), (len(x),), device=x.device, generator=generator)
        return _amplitude_to(x, foreign_spectra[pick], blend)
    if family == 3:
        return (1 - blend) * x + blend * cue_removal(x, generator)
    return (1 - blend) * x + blend * _random_conv_raw(x, generator)


# IIA view: geometric transform, then one or two appearance families
@torch.no_grad()
def trifactor_v2(x, foreign_spectra, generator, hardness, min_strength=0.3, use_geometric=True, cue=False,
                 families=None):
    n, dev, g = len(x), x.device, generator
    hardness = torch.as_tensor(hardness, dtype=x.dtype, device=dev).expand(n)
    out = geometric(x, g) if use_geometric else x.clone()
    # Hardness raises the lower bound of the strength and the chance of a second family
    low = min_strength + hardness * (1 - min_strength) * 0.5
    strength = low + (1 - low) * torch.rand(n, device=dev, generator=g)
    if families is None:
        families = [0, 1, 2] if foreign_spectra is not None and len(foreign_spectra) else [0, 2]
        families = families + [3] if cue else families
    families = list(families)
    m = len(families)
    first = torch.randint(0, m, (n,), device=dev, generator=g)
    if m > 1:
        second = (first + 1 + torch.randint(0, m - 1, (n,), device=dev, generator=g)) % m
        compose = torch.rand(n, device=dev, generator=g) < hardness
    else:
        second, compose = first, torch.zeros(n, dtype=torch.bool, device=dev)
    for choice, active in ((first, torch.ones_like(compose)), (second, compose)):
        for slot, family in enumerate(families):
            mask = active & (choice == slot)
            if mask.any():
                out[mask] = _apply_family(out[mask], family, strength[mask], foreign_spectra, g)
    return out.clamp(0, 1)


# Hardness from an EMA of the client's view CE: rises as the view gets easy
class HardnessController:
    def __init__(self, high=0.7, low=0.05, momentum=0.98):
        self.high, self.low, self.momentum, self.ema = high, low, momentum, None

    @property
    def level(self):
        if self.ema is None:
            return 0.0
        return min(1.0, max(0.0, (self.high - self.ema) / (self.high - self.low)))

    def update(self, loss):
        self.ema = loss if self.ema is None else self.momentum * self.ema + (1 - self.momentum) * loss
