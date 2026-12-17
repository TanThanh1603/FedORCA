import torch
from torch.nn import functional as F

from third_party.augmix_gpu import augmix_view

from ..augment import HardnessController, mean_amplitude, trifactor_v2
from ..model import pretrained_kd
from .fedavg import FedAvgClient


class FedORCAClient(FedAvgClient):
    def __init__(self, args, index, data, model, cache, device, teacher=None):
        super().__init__(args, index, data, model, cache, device)
        self.teacher = teacher
        self.spectrum = self.hardness = None
        if args.trifactor:
            # Mean amplitude spectrum, uploaded once for IIA
            self.spectrum = mean_amplitude(cache, self.indices, device)
            # EMA momentum scaled so its time constant in images does not depend on the batch size
            self.hardness = HardnessController(*args.hardness_band, momentum=0.98 ** (args.batch_size / 32))

    def train(self, model, cache, generators, **context):
        if self.args.kd_autoscale > 0 and self.teacher is not None:
            # --kd-autoscale c: this round's PKC weight is cut so its gradient is at most c times the clean-CE gradient
            self.kd_auto = self.pkc_cap(model, cache)
            context = dict(context, kd_scale=context.get("kd_scale", 1.0) * self.kd_auto)
        return super().train(model, cache, generators, **context)

    # Gradient norms of PKC and of the clean CE at the received model on the client's first 64 images (eval mode: no BN update, no
    # random draw), the cap factor min(1, c * |grad CE| / |grad PKC|)
    def pkc_cap(self, model, cache):
        args, n = self.args, min(64, self.size)
        params = [p for p in model.parameters() if p.requires_grad]
        g_ce, g_kd = [torch.zeros_like(p) for p in params], [torch.zeros_like(p) for p in params]
        model.eval()
        for b in range(0, n, 32):
            x = cache.batch(self.indices[b:min(n, b + 32)], self.device)
            y = self.labels_device[b:min(n, b + 32)]
            logits, features = model(x)
            ce = F.cross_entropy(logits, y) * len(y) / n
            kd = pretrained_kd(features, self.teacher, x, args.kd_temperature, self.teacher(x)) * len(y) / n
            for total, grad in zip(g_ce, torch.autograd.grad(ce, params, retain_graph=True, allow_unused=True)):
                if grad is not None:
                    total += grad
            for total, grad in zip(g_kd, torch.autograd.grad(kd, params, allow_unused=True)):
                if grad is not None:
                    total += grad
        model.train()
        n_ce = torch.sqrt(sum(g.float().pow(2).sum() for g in g_ce))
        n_kd = torch.sqrt(sum(g.float().pow(2).sum() for g in g_kd))
        return float(min(1.0, args.kd_autoscale * n_ce / (n_kd + 1e-12)))

    def loss(self, model, x, y, device_generator=None, foreign_spectra=None, kd_scale=1.0, **context):
        args = self.args
        logits, features = model(x)
        ce = F.cross_entropy(logits, y)
        loss, parts = ce, dict(ce=ce.detach())
        if self.teacher is not None:
            # PKC: KD toward the frozen ImageNet teacher on the clean image
            kd = pretrained_kd(features, self.teacher, x, args.kd_temperature, self.teacher(x))
            loss = loss + args.kd_weight * kd_scale * kd
            parts["kd"] = kd.detach()
            if args.kd_autoscale > 0:
                parts["kd_auto"] = torch.tensor(getattr(self, "kd_auto", 1.0))
        level = 0.0
        if args.trifactor:
            # View: IIA image (or AugMix in the comparison run)
            if args.image_aug == "augmix":
                augmented = augmix_view(x, device_generator)
            else:
                level = self.hardness.level if args.hardness == "adaptive" else 0.0
                augmented = trifactor_v2(x, foreign_spectra, device_generator, level, min_strength=args.min_strength,
                                         use_geometric=args.geometric, cue=args.iia_cue, families=args.iia_families)
            logits_view, features_view = model(augmented)
            ce_view = F.cross_entropy(logits_view, y)
            loss = loss + ce_view
            parts["ce_view"] = ce_view.detach()
            if args.view_consistency > 0:
                # AVC: pull the view's features toward the detached clean features (one-way; the other modes are controls)
                if args.view_consistency_mode == "symmetric":
                    mse = F.mse_loss(features_view, features)
                elif args.view_consistency_mode == "reverse":
                    mse = F.mse_loss(features_view.detach(), features)
                else:
                    mse = F.mse_loss(features_view, features.detach())
                loss = loss + args.view_consistency * mse
                parts["mse"] = mse.detach()
            self.hardness.update(float(ce_view.detach()))
        parts["hardness"] = level
        return loss, parts
