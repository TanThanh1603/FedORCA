# Ported from the official FedAlign code (algorithm/client/fedalign.py, model/models.py MixStyle).
# Not ported: the statistic pool + KMeans (overwritten by the released MixStyle) and the domain
# discriminator (its loss is never added); neither changes the trained model.

import torch
from torch.nn import functional as F
from torchvision import transforms
from torchvision.transforms import _functional_tensor

from ..model import IMAGENET_MEAN, IMAGENET_STD, normalize_imagenet
from .fedavg import FedAvgClient

LAMBDAS = (0.1, 0.1, 0.1)  # --lambda1 (SupCon), --lambda2 (JS), --lambda3 (consistency)
TEMPERATURE = 0.1          # -t (SupCon temperature)
MIXSTYLE_ALPHA, MIXSTYLE_EPS, DIFFICULTY_K = 0.1, 1e-6, 15.0


# Released MixStyle.forward with p = 1: in-batch statistics, difficulty-weighted lambda
def mixstyle(x, alpha=MIXSTYLE_ALPHA, eps=MIXSTYLE_EPS, k=DIFFICULTY_K):
    B = x.size(0)
    mu = x.mean(dim=[2, 3], keepdim=True)
    var = x.var(dim=[2, 3], keepdim=True)
    std = (var + eps).sqrt()
    mu, std = mu.detach(), std.detach()
    x_normed = (x - mu) / std
    perm = torch.randperm(B)
    mu2 = mu[perm].to(x.device)
    std2 = std[perm].to(x.device)
    difficulty_score = 1 - torch.softmax(x_normed.mean(dim=[2, 3]), dim=1).max(dim=1)[0].unsqueeze(-1).unsqueeze(
        -1).unsqueeze(-1)
    beta = torch.distributions.Beta(torch.tensor(alpha), torch.tensor(alpha))
    lmda = torch.sigmoid(k * difficulty_score) * beta.sample((B, 1, 1, 1)).to(x.device)
    mu_mix = mu * lmda + mu2 * (1 - lmda)
    sig_mix = std * lmda + std2 * (1 - lmda)
    return x_normed * sig_mix + mu_mix


TENSOR_EQUALIZE = _functional_tensor.equalize


# torchvision's tensor equalize for a CUDA batch in one pass: same output, without the per-image/channel loop and
# its host syncs (slow when several runs share a GPU)
def equalize(img):
    if img.ndim != 4 or not img.is_cuda:
        return TENSOR_EQUALIZE(img)
    b, c, h, w = img.shape
    flat = img.reshape(b * c, h * w)
    index = flat.long()
    hist = torch.zeros(b * c, 256, device=img.device).scatter_add_(1, index, torch.ones(index.shape, device=img.device))
    last = 255 - (hist != 0).flip(1).float().argmax(1, keepdim=True)
    step = torch.div(hist.sum(1, keepdim=True) - hist.gather(1, last), 255, rounding_mode="floor")
    divisor = torch.where(step == 0, torch.ones_like(step), step)
    lut = torch.div(hist.cumsum(1) + torch.div(step, 2, rounding_mode="floor"), divisor, rounding_mode="floor")
    lut = F.pad(lut, [1, 0])[:, :-1].clamp(0, 255)
    out = torch.where(step == 0, flat, lut.gather(1, index).to(torch.uint8))
    return out.reshape(b, c, h, w)


# Released AugMixAugmentation: normalised -> uint8 -> torchvision AugMix() -> normalised
def augmix(x):
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).reshape(1, -1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).reshape(1, -1, 1, 1)
    images = ((x * std + mean) * 255.0).to(torch.uint8)
    _functional_tensor.equalize = equalize
    try:
        mixed = transforms.AugMix()(images).float().div(255.0)
    finally:
        _functional_tensor.equalize = TENSOR_EQUALIZE
    return transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(mixed)


# Released FedAlignClient.supervised_contrastive_loss, verbatim
def supervised_contrastive_loss(x, y, label, temperature):
    x_norm = torch.norm(x, dim=1, keepdim=True)
    y_norm = torch.norm(y, dim=1, keepdim=True)
    x = x / x_norm
    y = y / y_norm
    samples = torch.cat((x, y), dim=0)
    label = torch.cat((label, label), dim=0)
    same_label_matrix = torch.eq(label.unsqueeze(1), label.unsqueeze(0)).float()
    sim = torch.matmul(samples, samples.T) / temperature
    same_label_sim = sim * same_label_matrix
    same_label_num = torch.sum(same_label_matrix, dim=1)
    negative_sim = torch.exp(sim)
    negative_sum = torch.log(torch.sum(negative_sim, dim=1) - negative_sim.diag())
    positive_sum = torch.sum(same_label_sim, dim=1) / same_label_num
    return torch.mean(-positive_sum + negative_sum)


class FedAlignClient(FedAvgClient):
    def loss(self, model, x, y, **context):
        lambda1, lambda2, lambda3 = self.args.fedalign_lambdas
        temperature = self.args.fedalign_tau
        data = normalize_imagenet(x)
        feature_1 = model.base(data)
        output = model.classifier(feature_1)
        ce = F.cross_entropy(output, y)
        loss = ce
        output = F.softmax(output, dim=1)
        mix_output, mix_feature, ce_views = [], [], []
        generated = data
        # Two chained views: view 2 restyles view 1
        for _ in range(2):
            generated = augmix(mixstyle(generated))
            feature = model.base(generated)
            pred = model.classifier(feature)
            ce_view = F.cross_entropy(pred, y)
            loss = loss + ce_view
            ce_views.append(ce_view.detach())
            mix_output.append(F.softmax(pred, dim=1))
            mix_feature.append(feature)
        # Feature consistency, JS over the predictions and SupCon
        consistency_loss = 0.0
        for mix_feat in mix_feature:
            consistency_loss += F.mse_loss(mix_feat, feature_1)
        consistency_loss = consistency_loss / len(mix_feature)
        loss = loss + lambda3 * consistency_loss
        M = torch.clamp((output + mix_output[0] + mix_output[1]) / 3, 1e-7, 1).log()
        js = (F.kl_div(M, output, reduction="batchmean") + F.kl_div(M, mix_output[0], reduction="batchmean")
              + F.kl_div(M, mix_output[1], reduction="batchmean")) / 3
        loss = loss + lambda2 * js
        supcon = (supervised_contrastive_loss(mix_feature[0], feature_1, y, temperature)
                  + supervised_contrastive_loss(mix_feature[1], feature_1, y, temperature)) / 2
        loss = loss + lambda1 * supcon
        return loss, dict(ce=ce.detach(), ce_view=sum(ce_views) / 2, mse=consistency_loss.detach(),
                          supcon=supcon.detach(), consistency=js.detach())
