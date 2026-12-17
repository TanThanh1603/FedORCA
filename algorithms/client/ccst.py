# CCST (Chen et al., WACV 2023) in the online form of the FedAlign code base (github.com/sunnyinAI/FedALign,
# algorithm/client/ccst.py): each round a style bank from the other clients, and k ~ U{0..K} stylised copies of every
# batch. The style transfer follows the official CCST code (github.com/JeremyCJM/CCST): AdaIN on [0, 1] images,
# per-channel single-image and overall styles; the stylised image is clipped to [0, 1] as CCST saves it to disk.

import random

import torch
from torch.nn import functional as F

from third_party.adain import adain_style_stat, calc_sum, style_from_sums
from .fedavg import FedAvgClient


# A client's styles from VGG relu4-1 features: one per image (single) and one over all its images (overall)
@torch.no_grad()
def client_styles(vgg, batches):
    means, stds, sums = [], [], None
    for x in batches:
        feat = vgg(x).double()
        mean, std = style_from_sums(feat.sum((2, 3), keepdim=True), (feat ** 2).sum((2, 3), keepdim=True),
                                    feat.shape[2] * feat.shape[3])
        means.append(mean.float())
        stds.append(std.float())
        part = calc_sum(feat)
        sums = part if sums is None else tuple(a + b for a, b in zip(sums, part))
    overall_mean, overall_std = style_from_sums(*sums)
    return (torch.cat(means), torch.cat(stds)), (overall_mean.float(), overall_std.float())


# Official CCSTClient.style_transfer: single or overall bank with probability 0.5, one sampled style per image
@torch.no_grad()
def style_transfer(vgg, decoder, x, banks):
    single, overall = banks
    mu, std = single if random.uniform(0, 1) < 0.5 else overall
    num = len(x)
    if num > len(mu):
        indices = torch.randint(0, len(mu), (num,))
    else:
        indices = torch.randperm(len(mu))[:num]
    indices = indices.to(mu.device)
    feat = adain_style_stat(vgg(x), (mu[indices], std[indices]))
    return decoder(feat).clamp(0, 1)


class CCSTClient(FedAvgClient):
    def train(self, model, cache, generators, **context):
        self.view_sum, self.view_images = 0.0, 0
        stats = super().train(model, cache, generators, **context)
        # Mean CE over the stylised images only (batches with k = 0 have none)
        stats["ce_view"] = self.view_sum / max(self.view_images, 1)
        return stats

    def loss(self, model, x, y, adain=None, banks=None, **context):
        logits, _ = model(x)
        ce = F.cross_entropy(logits, y)
        loss = ce
        for _ in range(random.randint(0, self.args.ccst_k)):
            pred, _ = model(style_transfer(*adain, x, banks))
            ce_view = F.cross_entropy(pred, y)
            loss = loss + ce_view
            self.view_sum += float(ce_view) * len(y)
            self.view_images += len(y)
        return loss, dict(ce=ce.detach())
