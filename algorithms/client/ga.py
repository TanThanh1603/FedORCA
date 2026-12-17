# Ported from the FedAlign code base (github.com/sunnyinAI/FedALign, algorithm/client/GA.py)

import math

import torch
from torch.nn import functional as F

from ..data import random_batches
from .fedavg import FedAvgClient


class GAClient(FedAvgClient):
    min_batch = 2

    @property
    def batches(self):
        return math.ceil(self.size / self.args.batch_size)

    def train(self, model, cache, generators, **context):
        self.batch_losses = []
        stats = super().train(model, cache, generators, **context)
        # Mean batch loss of the last local epoch; a skipped batch counts as 0, as in the official loop
        last = self.batch_losses[-1][0]
        self.train_loss = sum(loss for epoch, loss in self.batch_losses if epoch == last) / self.batches
        return stats

    def loss(self, model, x, y, **context):
        loss, parts = super().loss(model, x, y, **context)
        # Tagged with the local epoch (the scheduler steps once per epoch)
        self.batch_losses.append((self.scheduler.last_epoch, float(loss)))
        return loss, parts

    # Generalization gap: the aggregated model's loss on the client's training images (eval mode, shuffled
    # batches) minus the client's last-epoch training loss
    @torch.no_grad()
    def generalization_gap(self, model, cache, generator):
        model.eval()
        total = 0.0
        batches = random_batches(self.size, self.args.batch_size, generator)
        for local in batches:
            logits, _ = model(cache.batch(self.indices[local], self.device))
            total += float(F.cross_entropy(logits, self.labels_device[local.to(self.device)]))
        return total / len(batches) - self.train_loss
