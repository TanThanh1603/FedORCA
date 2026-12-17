# Re-implemented from the FedSPA paper (Zhang et al., Neurocomputing 2026); no official code is public.
# Details the paper leaves open follow the FedAlign code it builds on.

import torch
from torch import nn
from torch.nn import functional as F

from ..model import IMAGENET_MEAN, IMAGENET_STD, normalize_imagenet
from .fedavg import FedAvgClient

LAMBDAS = {"pacs": (1.0, 1.5, 1.5), "officehome": (2.0, 0.5, 1.0),
           "minidomainnet": (0.2, 0.1, 0.1)}  # paper Table 1: (MSE, SupCon, JS)
AGCF_HIDDEN = 128


# Adaptive gated cross-fusion (Eqs. 21-23)
class AGCF(nn.Module):
    def __init__(self, dim, hidden=AGCF_HIDDEN):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(2 * dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, dim),
                                  nn.Sigmoid())
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, original, augmented):
        return original + self.gamma * self.gate(torch.cat([original, augmented], 1)) * (augmented - original)


# Spatial and frequency AGCF modules, trained and aggregated with the student
def attach_agcf(model):
    dim = model.classifier.in_features
    model.agcf_spa, model.agcf_freq = AGCF(dim), AGCF(dim)
    return model


def _denormalize(x):
    mean = torch.tensor(IMAGENET_MEAN, device=x.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=x.device)[:, None, None]
    return x * std + mean


def _amplitude(x):
    return torch.fft.fft2(x).abs()


@torch.no_grad()
def client_descriptors(cache, indices, device, ratio, pool_size, generator, eps=1e-6, batch_size=128):
    # Channel mean / std and pooled centred amplitude of a random share of the client's images (Eqs. 8-11)
    chosen = indices[torch.randperm(len(indices), generator=generator)[:max(1, int(len(indices) * ratio))]]
    mus, sigmas, amplitudes = [], [], []
    for i in range(0, len(chosen), batch_size):
        x = normalize_imagenet(cache.batch(chosen[i:i + batch_size], device))
        mus.append(x.mean((2, 3)))
        sigmas.append((x.var((2, 3)) + eps).sqrt())
        centred = torch.fft.fftshift(_amplitude(x), dim=(-2, -1))
        amplitudes.append(F.adaptive_avg_pool2d(centred, pool_size))
    return torch.cat(mus), torch.cat(sigmas), torch.cat(amplitudes)


# Spatial branch (Eqs. 14-17): mix the image's statistics with the reference ones
def spatial_view(x, mu_ref, sigma_ref, lam, eps=1e-6):
    mu = x.mean((2, 3), keepdim=True)
    sigma = (x.var((2, 3), keepdim=True) + eps).sqrt()
    lam = lam[:, None, None, None]
    mu_mix = lam * mu + (1 - lam) * mu_ref[..., None, None]
    sigma_mix = lam * sigma + (1 - lam) * sigma_ref[..., None, None]
    return (x - mu) / (sigma + eps) * sigma_mix + mu_mix


# Frequency branch (Eqs. 18-20): mix the amplitude toward the reference, keep the phase
def frequency_view(x, amplitude_ref, lam, eps=1e-6):
    spectrum = torch.fft.fft2(x)
    amplitude, phase = spectrum.abs(), torch.angle(spectrum)
    upsampled = torch.fft.ifftshift(F.interpolate(amplitude_ref, size=x.shape[-2:], mode="bilinear",
                                                  align_corners=False), dim=(-2, -1))
    normed = upsampled * amplitude.mean((2, 3), keepdim=True) / (upsampled.mean((2, 3), keepdim=True) + eps)
    lam = lam[:, None, None, None]
    mixed = (1 - lam) * amplitude + lam * normed
    return torch.fft.ifft2(mixed * torch.exp(1j * phase)).real


# SupCon (Eq. 25) with the original features as anchors
def supervised_contrastive(augmented, original, labels, temperature):
    samples = torch.cat((F.normalize(original, dim=1), F.normalize(augmented, dim=1)))
    both = torch.cat((labels, labels))
    n = len(labels)
    sim = samples[:n] @ samples.T / temperature
    self_mask = torch.zeros_like(sim, dtype=torch.bool)
    self_mask[:, :n] = torch.eye(n, dtype=torch.bool, device=sim.device)
    log_prob = sim - torch.logsumexp(sim.masked_fill(self_mask, float("-inf")), 1, keepdim=True)
    positive = (labels[:, None] == both[None, :]) & ~self_mask
    return -((log_prob * positive).sum(1) / positive.sum(1)).mean()


# Eq. 29: CE over the four views + MSE + SupCon + JS
def fedspa_loss(model, x, y, pool, lambdas, alpha, temperature, generator):
    n = len(y)
    pick = torch.randint(len(pool[0]), (n,), device=x.device, generator=generator)
    beta = torch.distributions.Beta(torch.tensor(float(alpha), device=x.device), torch.tensor(float(alpha), device=x.device))
    normalised = normalize_imagenet(x)
    x_spa = _denormalize(spatial_view(normalised, pool[0][pick], pool[1][pick], beta.sample((n,))))
    x_freq = _denormalize(frequency_view(normalised, pool[2][pick], beta.sample((n,))))
    logits, f_orig = model(x)
    logits_spa, f_spa = model(x_spa)
    logits_freq, f_freq = model(x_freq)
    fused = f_orig + (model.agcf_spa(f_orig, f_spa) - f_orig) + (model.agcf_freq(f_orig, f_freq) - f_orig)
    views = [logits, logits_spa, logits_freq, model.classifier(fused)]
    ce = sum(F.cross_entropy(v, y) for v in views) / len(views)
    mse = F.mse_loss(f_spa, f_orig) + F.mse_loss(f_freq, f_orig)
    supcon = (supervised_contrastive(f_spa, f_orig, y, temperature)
              + supervised_contrastive(f_freq, f_orig, y, temperature)) / 2
    probs = [v.softmax(1) for v in views]
    mean = (sum(probs) / len(probs)).clamp(1e-7, 1).log()
    js = sum(F.kl_div(mean, p, reduction="batchmean") for p in probs) / len(probs)
    loss = ce + lambdas[0] * mse + lambdas[1] * supcon + lambdas[2] * js
    parts = dict(ce=F.cross_entropy(logits, y).detach(), ce_view=sum(F.cross_entropy(v, y) for v in views[1:]).detach() / 3,
                 mse=mse.detach(), supcon=supcon.detach(), consistency=js.detach())
    return loss, parts


class FedSPAClient(FedAvgClient):
    def descriptors(self, cache, generator):
        return client_descriptors(cache, self.indices, self.device, self.args.fedspa_ratio, self.args.fedspa_pool_size,
                                  generator)

    def loss(self, model, x, y, device_generator=None, descriptors=None, **context):
        args = self.args
        return fedspa_loss(model, x, y, descriptors, args.fedspa_lambdas, args.fedspa_alpha, args.fedspa_tau,
                           device_generator)
