import torch
from torch.nn import functional as F

from ..augment import geometric
from ..data import random_batches

# Losses logged every round (0 when a method has no such term)
LOSSES = ("ce", "ce_view", "kd", "mse", "supcon", "consistency", "hardness", "l2r", "cmi", "penalty", "kd_auto",
          "gate_bce", "gate_mean")


# Adam (MobileNetV3 setting) or SGD with momentum (ResNet setting)
def make_optimizer(params, args):
    if args.optimizer == "sgd":
        return torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    return torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)


class FedAvgClient:
    min_batch = 1  # smaller batches are skipped (the official FedProx / FedSR / GA / FedIIR loops skip single images)

    def __init__(self, args, index, data, model, cache, device):
        self.args, self.device = args, device
        self.index, self.domain = index, data["domain"]
        self.name = f"{self.domain}#{index}"
        self.indices, self.labels = data["indices"], data["labels"]
        self.labels_device = self.labels.to(device)
        self.size = len(self.indices)
        # Each client keeps its own optimizer and cosine schedule across rounds
        self.optimizer = make_optimizer(model.parameters(), args)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,
                                                                    T_max=args.rounds * args.local_epochs)

    @property
    def lr(self):
        return self.optimizer.param_groups[0]["lr"]

    def train(self, model, cache, generators, **context):
        generator, device_generator = generators
        model.train()
        totals = dict.fromkeys(LOSSES, 0.0)
        examples = 0
        for _ in range(self.args.local_epochs):
            for local in random_batches(self.size, self.args.batch_size, generator):
                if len(local) < self.min_batch:
                    continue
                x = cache.batch(self.indices[local], self.device)
                if getattr(self.args, "train_aug", "none") == "geometric":
                    # Baselines + G: IIA's geometric transform on the training batch
                    x = geometric(x, device_generator)
                y = self.labels_device[local.to(self.device)]
                loss, parts = self.loss(model, x, y, cache=cache, device_generator=device_generator, **context)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss on client {self.name}")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.before_step(model)
                self.optimizer.step()
                examples += len(y)
                for key, value in parts.items():
                    totals[key] += float(value) * len(y)
            self.scheduler.step()
            self.after_epoch()
        return {key: value / examples for key, value in totals.items()}

    # After backward, before the optimizer step
    def before_step(self, model):
        pass

    # After each local epoch's scheduler step
    def after_epoch(self):
        pass

    def loss(self, model, x, y, **context):
        logits, _ = model(x)
        ce = F.cross_entropy(logits, y)
        return ce, dict(ce=ce.detach())
